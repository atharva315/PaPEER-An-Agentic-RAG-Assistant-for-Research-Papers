from __future__ import annotations

import json
import os
import tempfile
import unittest
import sys
from pathlib import Path

# Make evaluation/common.py importable under unittest discovery from repo root.
EVALUATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVALUATION_DIR))

from common import (
    citation_and_source_audit,
    expected_metric_names,
    get_case_state,
    load_dataset,
    is_gemini_503_error,
    is_transient_connection_error,
    GeminiRequestPacer,
    metric_record_is_successful,
    result_payload,
    prepare_run,
    reference_evidence_text,
    save_case_state,
    update_case_status,
)

DATASET = Path(os.environ.get(
    "PAPEER_EVAL_DATASET",
    r"C:\PaPEER\private-eval-inputs\PaPEER_Evaluation_Dataset_Final_v1.json",
))


class EvaluationCommonTests(unittest.TestCase):
    def setUp(self):
        # Tests use the real finalized attached dataset when copied beside the package;
        # temporary copies keep test output isolated.
        if DATASET.exists():
            self.dataset_path = DATASET
        else:
            self.skipTest("Copy finalized dataset next to the evaluation package to run this test.")
        self.dataset, self.dataset_hash = load_dataset(self.dataset_path)

    def test_q1_applicability(self):
        q1 = self.dataset["cases"][0]
        self.assertEqual(q1["case_id"], "PAP-EVAL-001")
        self.assertEqual(expected_metric_names(q1), ["answer_correctness", "answer_relevancy"])

    def test_retrieval_cases_have_all_six_metrics(self):
        for case in self.dataset["cases"][1:]:
            self.assertEqual(len(expected_metric_names(case)), 6)

    def test_context_reference_uses_verified_reference_contexts(self):
        case = self.dataset["cases"][1]
        expected = "\n\n".join(case["reference_contexts"])
        self.assertEqual(reference_evidence_text(case), expected)
        self.assertNotEqual(reference_evidence_text(case), case["expected_output"])

    def test_q8_source_scope_failure_is_visible(self):
        q8 = next(c for c in self.dataset["cases"] if c["case_id"] == "PAP-EVAL-008")
        audit = citation_and_source_audit(q8)
        self.assertEqual(audit["expected_source_group"], "rag_survey")
        self.assertEqual(audit["generation_context_source_counts"].get("ragas"), 2)
        self.assertEqual(len(audit["unexpected_generation_context_sources"]), 2)

    def test_503_classifier_only_matches_service_unavailable(self):
        class Fake503(Exception):
            status_code = 503

        class Fake429(Exception):
            status_code = 429

        self.assertTrue(is_gemini_503_error(Fake503("temporarily unavailable")))
        self.assertTrue(is_gemini_503_error(Exception("503 UNAVAILABLE")))
        self.assertFalse(is_gemini_503_error(Fake429("quota exceeded")))
        self.assertFalse(is_gemini_503_error(ValueError("invalid input")))

    def test_nan_result_is_rejected_and_not_a_saved_success(self):
        class FakeResult:
            value = float("nan")
            reason = None

        with self.assertRaisesRegex(ValueError, "non-finite score"):
            result_payload(FakeResult())
        self.assertFalse(metric_record_is_successful({"status": "ok", "score": float("nan")}))
        self.assertFalse(metric_record_is_successful({"status": "error", "score": 0.9}))
        self.assertTrue(metric_record_is_successful({"status": "ok", "score": 0.9}))

    def test_run_directory_never_overwrites_different_signature(self):
        case = self.dataset["cases"][0]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_dir, signature = prepare_run(
                framework="test",
                run_id="resume-test",
                dataset_path=self.dataset_path,
                dataset_sha=self.dataset_hash,
                model_name="test-model",
                embedding_model="test-embedding",
                package_version="0.0-test",
                cases=[case],
                output_root=out,
            )
            state = get_case_state(run_dir, case, signature)
            state["metrics"]["answer_correctness"] = {"status": "ok", "score": 0.9}
            update_case_status(state, expected_metric_names(case))
            save_case_state(run_dir, state)
            loaded = json.loads((run_dir / "cases" / "PAP-EVAL-001.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["metrics"]["answer_correctness"]["score"], 0.9)

            with self.assertRaises(RuntimeError):
                prepare_run(
                    framework="test",
                    run_id="resume-test",
                    dataset_path=self.dataset_path,
                    dataset_sha=self.dataset_hash,
                    model_name="different-model",
                    embedding_model="test-embedding",
                    package_version="0.0-test",
                    cases=[case],
                    output_root=out,
                )

    def test_transient_connection_classifier_does_not_match_429(self):
        class RemoteProtocolError(Exception):
            pass

        class Fake429(Exception):
            status_code = 429

        self.assertTrue(
            is_transient_connection_error(
                RemoteProtocolError("Server disconnected without sending a response.")
            )
        )
        self.assertFalse(is_transient_connection_error(Fake429("quota exhausted")))
        self.assertFalse(is_transient_connection_error(ValueError("invalid input")))

    def test_pacer_validates_interval_and_shares_reservations(self):
        pacer = GeminiRequestPacer(0.01)
        self.assertAlmostEqual(pacer.min_interval_seconds, 0.01)
        with self.assertRaises(ValueError):
            GeminiRequestPacer(0)
        with self.assertRaises(ValueError):
            GeminiRequestPacer(61)


if __name__ == "__main__":
    unittest.main()
