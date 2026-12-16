#!/usr/bin/env python3
"""Read-only completeness validator for the PaPEER DeepEval/Ragas pilot.

This script never calls Gemini and never modifies evaluation result files.
It counts valid metrics individually, even when another metric in the same
case has failed. A metric is valid only when status == 'ok' and score is a
finite number in [0, 1], allowing a tiny floating-point boundary tolerance.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ANSWER_METRICS = ("answer_correctness", "answer_relevancy")
RETRIEVAL_METRICS = (
    "faithfulness",
    "context_precision",
    "context_recall",
    "context_relevancy",
)
FRAMEWORKS = ("deepeval", "ragas")
# Accept machine-precision noise around the mathematical score boundaries.
# Example: 1.0000000000000007 is the float representation of a value rounded
# infinitesimally above 1.0, not a genuinely out-of-range metric score.
SCORE_BOUND_TOLERANCE = 1e-9


def redact(text: Any) -> str:
    """Avoid printing API keys or overly long provider exception payloads."""
    value = str(text if text is not None else "Missing or invalid result")
    value = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", value)
    value = re.sub(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,}]+", r"\1[REDACTED]", value)
    return value[:700]


def classify_error(error: Any) -> str:
    value = str(error or "").lower()
    if "429" in value or "resource_exhausted" in value:
        return "429_QUOTA_OR_RATE_LIMIT"
    if "503" in value or "service unavailable" in value:
        return "503_SERVICE_OVERLOAD"
    if "non-finite" in value or "nan" in value:
        return "NON_FINITE_SCORE"
    if "401" in value or "403" in value or "unauthorized" in value or "permission_denied" in value:
        return "AUTHENTICATION_OR_PERMISSION"
    if "timeout" in value or "timed out" in value:
        return "TIMEOUT"
    if "remoteprotocolerror" in value or "server disconnected" in value:
        return "CONNECTION_INTERRUPTION"
    return "OTHER_ERROR"


def expected_metrics(case: dict[str, Any]) -> list[str]:
    metrics = list(ANSWER_METRICS)
    if case.get("route") == "retrieve":
        metrics.extend(RETRIEVAL_METRICS)
    return metrics


def valid_metric(record: Any) -> tuple[bool, str | None]:
    if not isinstance(record, dict):
        return False, "Missing or invalid metric record"
    if record.get("status") != "ok":
        return False, record.get("error") or f"status={record.get('status', 'missing')}"
    try:
        score = float(record["score"])
    except (KeyError, TypeError, ValueError):
        return False, "Missing or non-numeric score"
    if not math.isfinite(score):
        return False, f"Non-finite score: {score}"
    if score < -SCORE_BOUND_TOLERANCE or score > 1.0 + SCORE_BOUND_TOLERANCE:
        return False, f"Score outside expected [0, 1] range beyond floating-point tolerance: {score}"
    # Do not edit the persisted result. Treat values within epsilon of either
    # boundary as the corresponding boundary value for validation purposes.
    return True, None


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_framework(
    framework: str,
    cases: list[dict[str, Any]],
    output_root: Path,
    run_id: str,
) -> tuple[dict[str, Any], list[str]]:
    case_dir = output_root / framework / run_id / "cases"
    total_expected = 0
    valid_total = 0
    complete_cases = 0
    failures: list[dict[str, str]] = []
    categories: Counter[str] = Counter()
    case_summaries: list[dict[str, Any]] = []

    for case in cases:
        case_id = str(case.get("case_id", "UNKNOWN_CASE"))
        required = expected_metrics(case)
        total_expected += len(required)
        result_path = case_dir / f"{case_id}.json"

        if not result_path.is_file():
            for metric_name in required:
                failures.append({
                    "case_id": case_id,
                    "metric": metric_name,
                    "category": "MISSING_RESULT_FILE",
                    "error": f"Missing file: {result_path}",
                })
                categories["MISSING_RESULT_FILE"] += 1
            case_summaries.append({"case_id": case_id, "valid": 0, "expected": len(required)})
            continue

        try:
            result = load_json(result_path)
        except Exception as exc:  # malformed JSON is a failed case artifact
            for metric_name in required:
                failures.append({
                    "case_id": case_id,
                    "metric": metric_name,
                    "category": "INVALID_RESULT_JSON",
                    "error": redact(exc),
                })
                categories["INVALID_RESULT_JSON"] += 1
            case_summaries.append({"case_id": case_id, "valid": 0, "expected": len(required)})
            continue

        metrics = result.get("metrics", {}) if isinstance(result, dict) else {}
        valid_in_case = 0
        for metric_name in required:
            ok, error = valid_metric(metrics.get(metric_name) if isinstance(metrics, dict) else None)
            if ok:
                valid_total += 1
                valid_in_case += 1
            else:
                category = classify_error(error)
                categories[category] += 1
                failures.append({
                    "case_id": case_id,
                    "metric": metric_name,
                    "category": category,
                    "error": redact(error),
                })

        if valid_in_case == len(required):
            complete_cases += 1
        case_summaries.append({"case_id": case_id, "valid": valid_in_case, "expected": len(required)})

    summary = {
        "framework": framework,
        "complete_cases": complete_cases,
        "total_cases": len(cases),
        "valid_metrics": valid_total,
        "expected_metrics": total_expected,
        "failed_metrics": total_expected - valid_total,
        "categories": dict(categories),
        "case_summaries": case_summaries,
        "failures": failures,
        "case_directory": str(case_dir),
    }
    lines = [
        f"{framework.upper()}: {complete_cases}/{len(cases)} complete cases; "
        f"{valid_total}/{total_expected} valid metrics; "
        f"{total_expected - valid_total} failed metrics"
    ]
    return summary, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    if not args.dataset.is_file():
        print(f"ERROR: dataset not found: {args.dataset}", file=sys.stderr)
        return 2

    try:
        dataset = load_json(args.dataset)
    except Exception as exc:
        print(f"ERROR: could not parse dataset JSON: {redact(exc)}", file=sys.stderr)
        return 2

    cases = dataset.get("cases") if isinstance(dataset, dict) else None
    if not isinstance(cases, list) or len(cases) != 10:
        print("ERROR: expected dataset JSON with exactly 10 cases in top-level 'cases'.", file=sys.stderr)
        return 2

    seen_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict) or not case.get("case_id"):
            print("ERROR: dataset contains a case without case_id.", file=sys.stderr)
            return 2
        case_id = str(case["case_id"])
        if case_id in seen_ids:
            print(f"ERROR: duplicate case_id in dataset: {case_id}", file=sys.stderr)
            return 2
        seen_ids.add(case_id)
        if case.get("route") not in ("direct_answer", "retrieve"):
            print(f"ERROR: unsupported/missing route for {case_id}: {case.get('route')}", file=sys.stderr)
            return 2

    print(f"Run ID: {args.run_id}")
    print(f"Dataset: {args.dataset}")
    print(f"Expected cases: {len(cases)}")
    print("Expected metric count: 56 per framework (Q1=2; Q2-Q10=6 each)")
    print(f"Score validation: finite [0, 1], boundary tolerance={SCORE_BOUND_TOLERANCE:g}")
    print("Mode: read-only; no Gemini calls; no result files modified\n")

    all_passed = True
    for framework in FRAMEWORKS:
        summary, _ = validate_framework(framework, cases, args.output_root, args.run_id)
        print("=" * 72)
        print(framework.upper())
        print("=" * 72)
        print(f"Complete cases: {summary['complete_cases']}/{summary['total_cases']}")
        print(f"Valid metrics:  {summary['valid_metrics']}/{summary['expected_metrics']}")
        print(f"Failed metrics: {summary['failed_metrics']}")

        if summary["categories"]:
            print("\nFailure categories:")
            for category, count in sorted(summary["categories"].items()):
                print(f"  {category}: {count}")

        if summary["failures"]:
            print("\nIndividual failures:")
            for failure in summary["failures"]:
                print(f"  {failure['case_id']} | {failure['metric']} | {failure['category']}")
                print(f"    {failure['error']}")

        print()
        if summary["valid_metrics"] != summary["expected_metrics"]:
            all_passed = False

    if all_passed:
        print("PASS: both frameworks have 56/56 valid metrics. Report generation may proceed.")
        return 0

    print("INCOMPLETE: do not generate the final comparison report yet.")
    print("Resume only the failed metrics with the same run ID, then rerun this validator.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
