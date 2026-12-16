from __future__ import annotations

import sys
from pathlib import Path

from common import (
    build_parser,
    expected_metric_names,
    get_case_state,
    metric_record_is_successful,
    run_with_transient_retry,
    load_dataset,
    load_google_environment,
    package_version,
    prepare_run,
    result_payload,
    reference_evidence_text,
    safe_error,
    save_case_state,
    update_case_status,
    configure_deepeval_isolated_storage,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def build_metrics(judge_model):
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.test_case import SingleTurnParams

    metrics = {
        "answer_correctness": GEval(
            name="Answer Correctness",
            criteria=(
                "Judge the factual correctness and essential coverage of the actual answer against the expected answer. "
                "Allow semantically equivalent paraphrases and different wording. Do not require exact lexical overlap. "
                "Penalize incorrect facts, contradictions, missing essential facts, and materially unsupported additions. "
                "Use the input to understand the question's scope. Do not reward verbosity by itself."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge_model,
            threshold=None,
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            model=judge_model,
            threshold=None,
            include_reason=True,
            async_mode=False,
        ),
        "faithfulness": FaithfulnessMetric(
            model=judge_model,
            threshold=None,
            include_reason=True,
            async_mode=False,
        ),
        "context_precision": ContextualPrecisionMetric(
            model=judge_model,
            threshold=None,
            include_reason=True,
            async_mode=False,
        ),
        "context_recall": ContextualRecallMetric(
            model=judge_model,
            threshold=None,
            include_reason=True,
            async_mode=False,
        ),
        "context_relevancy": ContextualRelevancyMetric(
            model=judge_model,
            threshold=None,
            include_reason=True,
            async_mode=False,
        ),
    }
    return metrics


def main() -> int:
    parser = build_parser("Run DeepEval on the fixed PaPEER captured dataset (serial, resumable).")
    args = parser.parse_args()

    dataset, dataset_sha = load_dataset(args.dataset)
    cases = dataset["cases"]
    if args.case_id:
        requested = set(args.case_id)
        cases = [case for case in cases if case["case_id"] in requested]
        missing = requested - {case["case_id"] for case in cases}
        if missing:
            raise SystemExit(f"Unknown case IDs: {sorted(missing)}")
    api_key, model_name, embedding_model = load_google_environment(REPO_ROOT)
    deepeval_version = package_version("deepeval")
    if deepeval_version != "4.3.7":
        raise SystemExit(
            f"Expected isolated DeepEval 4.3.7, found {deepeval_version}. "
            "Install evaluation/requirements-evaluation.txt in evaluation/.venv."
        )

    run_dir, signature_payload = prepare_run(
        framework="deepeval",
        run_id=args.run_id,
        dataset_path=args.dataset.resolve(),
        dataset_sha=dataset_sha,
        model_name=model_name,
        embedding_model=embedding_model,
        package_version=deepeval_version,
        cases=cases,
        output_root=args.output_root,
    )
    configure_deepeval_isolated_storage(run_dir)

    from deepeval.models import GeminiModel
    from deepeval.test_case import LLMTestCase

    # Do not set temperature: Gemini 3.5 Flash-Lite ignores sampling controls,
    # and DeepEval's current Gemini docs warn against forcing temperature on Gemini 3 models.
    judge_model = GeminiModel(model=model_name, api_key=api_key)
    metrics = build_metrics(judge_model)

    total_calls = sum(len(expected_metric_names(case)) for case in cases)
    done_calls = 0
    print(f"DeepEval {deepeval_version}; judge={model_name}; cases={len(cases)}; serial mode")
    print(f"Private output: {run_dir}")

    for case in cases:
        required = expected_metric_names(case)
        state = get_case_state(run_dir, case, signature_payload)
        test_case = LLMTestCase(
            input=case["input"],
            actual_output=case["actual_output_for_metrics"],
            expected_output=case["expected_output"],
            retrieval_context=case["retrieved_contexts"] if case["route"] == "retrieve" else None,
        )
        # Retrieval metrics use the manually verified reference evidence,
        # while answer correctness keeps the concise expected answer.
        context_test_case = None
        if case["route"] == "retrieve":
            context_test_case = LLMTestCase(
                input=case["input"],
                actual_output=case["actual_output_for_metrics"],
                expected_output=reference_evidence_text(case),
                retrieval_context=case["retrieved_contexts"],
            )
        for metric_name in required:
            existing = state["metrics"].get(metric_name, {})
            if metric_record_is_successful(existing):
                done_calls += 1
                print(f"[{done_calls}/{total_calls}] {case['case_id']} {metric_name}: already saved; skip")
                continue
            if existing.get("status") == "ok":
                # Previous runs could incorrectly save NaN as success. Invalidate only this metric.
                state["metrics"][metric_name] = {
                    "status": "error",
                    "error": "Previous run saved a missing/non-finite score; this metric will be re-evaluated.",
                }
                save_case_state(run_dir, state)
            try:
                metric = metrics[metric_name]
                metric_case = (
                    context_test_case
                    if metric_name in {"context_precision", "context_recall"}
                    else test_case
                )

                def evaluate_current_metric():
                    metric.measure(metric_case)
                    return {
                        "value": metric.score,
                        "reason": metric.reason,
                    }

                result, attempts = run_with_transient_retry(
                    evaluate_current_metric, case_id=case["case_id"], metric_name=metric_name
                )
                payload = {
                    "status": "ok",
                    "attempts": attempts,
                    "score": float(result["value"]),
                    "reason": str(result["reason"]) if result["reason"] is not None else None,
                }
                if not __import__("math").isfinite(payload["score"]):
                    raise ValueError(
                        f"DeepEval returned a non-finite score ({payload['score']!r}); this is not a valid success."
                    )
            except Exception as exc:  # preserve other metrics; non-503 errors fail fast
                payload = {"status": "error", "error": safe_error(exc, api_key)}
            state["metrics"][metric_name] = payload
            update_case_status(state, required)
            save_case_state(run_dir, state)
            done_calls += 1
            detail = (
                f" ({payload.get('score')})" if payload.get("status") == "ok"
                else f" | {payload.get('error', '')[:260]}"
            )
            print(f"[{done_calls}/{total_calls}] {case['case_id']} {metric_name}: {payload['status']}{detail}")

        update_case_status(state, required)
        save_case_state(run_dir, state)

    print(f"DeepEval run finished. Results: {run_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed metrics were saved per case and will be skipped on resume.", file=sys.stderr)
        raise SystemExit(130)
