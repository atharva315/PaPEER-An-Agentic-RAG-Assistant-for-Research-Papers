from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

METRIC_LABELS = {
    "answer_correctness": "Answer correctness",
    "answer_relevancy": "Answer relevance",
    "faithfulness": "Faithfulness",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
    "context_relevancy": "Context relevance",
}


def read_cases(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    if not path.exists():
        return result
    for file in sorted((path / "cases").glob("PAP-EVAL-*.json")):
        item = json.loads(file.read_text(encoding="utf-8"))
        result[item["case_id"]] = item
    return result


def score_of(case_result: dict[str, Any] | None, metric: str) -> float | None:
    if not case_result:
        return None
    metric_result = (case_result.get("metrics") or {}).get(metric) or {}
    if metric_result.get("status") != "ok":
        return None
    score = metric_result.get("score")
    return float(score) if score is not None else None


def fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build question-level DeepEval/Ragas comparison report.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, default=Path(r"C:\PaPEER\evaluation-runs"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    deepeval_dir = args.output_root / "deepeval" / args.run_id
    ragas_dir = args.output_root / "ragas" / args.run_id
    deepeval = read_cases(deepeval_dir)
    ragas = read_cases(ragas_dir)
    if not deepeval and not ragas:
        raise SystemExit("No result files found for this run ID.")

    ids = sorted(set(deepeval) | set(ragas))
    rows: list[dict[str, Any]] = []
    md = [
        f"# PaPEER evaluation comparison — {args.run_id}",
        "",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
        "This report evaluates the fixed, checkpoint-captured answers and generation contexts. It does not rerun PaPEER retrieval or answer generation.",
        "",
        "## Aggregate results",
        "",
        "Means use only successfully scored, applicable cases. N/A values are excluded. The ten-case pilot is diagnostic, not statistically representative.",
        "",
        "| Metric | DeepEval mean (n) | Ragas mean (n) |",
        "|---|---:|---:|",
    ]
    for metric, label in METRIC_LABELS.items():
        dvals = [score_of(deepeval.get(cid), metric) for cid in ids]
        rvals = [score_of(ragas.get(cid), metric) for cid in ids]
        dvals = [v for v in dvals if v is not None]
        rvals = [v for v in rvals if v is not None]
        dmean = statistics.mean(dvals) if dvals else None
        rmean = statistics.mean(rvals) if rvals else None
        md.append(f"| {label} | {fmt(dmean)} ({len(dvals)}) | {fmt(rmean)} ({len(rvals)}) |")

    md.extend([
        "",
        "## Question-level results",
        "",
        "| Case | Route | DE correctness | R correctness | DE relevance | R relevance | DE faithfulness | R faithfulness | DE precision | R precision | DE recall | R recall | DE context rel. | R context rel. |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cid in ids:
        d = deepeval.get(cid)
        r = ragas.get(cid)
        route = (d or r or {}).get("route", "?")
        metrics = [
            score_of(d, "answer_correctness"), score_of(r, "answer_correctness"),
            score_of(d, "answer_relevancy"), score_of(r, "answer_relevancy"),
            score_of(d, "faithfulness"), score_of(r, "faithfulness"),
            score_of(d, "context_precision"), score_of(r, "context_precision"),
            score_of(d, "context_recall"), score_of(r, "context_recall"),
            score_of(d, "context_relevancy"), score_of(r, "context_relevancy"),
        ]
        md.append("| " + " | ".join([cid, route] + [fmt(v) for v in metrics]) + " |")
        row = {"case_id": cid, "route": route}
        metric_order = [
            "deepeval_answer_correctness", "ragas_answer_correctness",
            "deepeval_answer_relevancy", "ragas_answer_relevancy",
            "deepeval_faithfulness", "ragas_faithfulness",
            "deepeval_context_precision", "ragas_context_precision",
            "deepeval_context_recall", "ragas_context_recall",
            "deepeval_context_relevancy", "ragas_context_relevancy",
        ]
        row.update(dict(zip(metric_order, metrics)))
        rows.append(row)

    md.extend(["", "## Per-case interpretation notes", ""])
    for cid in ids:
        case_result = deepeval.get(cid) or ragas.get(cid) or {}
        md.append(f"### {cid}")
        md.append("")
        md.append(f"**Question:** {case_result.get('question', '(not present in result)')}")
        md.append("")
        note = case_result.get("manual_assessment")
        if note:
            md.append(f"**Dataset manual assessment:** {note}")
            md.append("")
        audit = case_result.get("citation_source_audit") or {}
        if audit.get("applicable"):
            md.append(
                "**Deterministic citation/source audit:** "
                f"inline IDs={audit.get('inline_citation_ids', [])}; "
                f"unmapped IDs={audit.get('unmapped_inline_citation_ids', [])}; "
                f"missing inline citations={audit.get('missing_inline_citations')}; "
                f"generation-context source counts={audit.get('generation_context_source_counts', {})}."
            )
            if audit.get("unexpected_generation_context_sources"):
                md.append("**Unexpected generation-context sources:** " + json.dumps(audit["unexpected_generation_context_sources"], ensure_ascii=False))
            md.append("")
        if cid == "PAP-EVAL-008":
            md.append(
                "**Known negative case:** retain this abstention as a retrieval/context-coverage failure. "
                "Do not interpret a faithfulness score in isolation as evidence that the requested fact was retrieved. "
                "Inspect context recall, context precision/relevance, cross-document source scope, and citation audit together."
            )
            md.append("")
        for framework_name, result in (("DeepEval", deepeval.get(cid)), ("Ragas", ragas.get(cid))):
            if result:
                errors = {k: v.get("error") for k, v in result.get("metrics", {}).items() if v.get("status") == "error"}
                if errors:
                    md.append(f"**{framework_name} metric errors:** " + json.dumps(errors, ensure_ascii=False))
                    md.append("")

    md.extend([
        "## Interpretation and limitations",
        "",
        "- DeepEval answer correctness uses G-Eval against the manually prepared expected answer; Ragas AnswerCorrectness combines factual and semantic comparison. Equal numeric values are not guaranteed to mean identical judgments.",
        "- DeepEval contextual relevancy and Ragas ContextRelevance have different scoring designs. Compare their trends and per-case explanations, not as interchangeable measurements.",
        "- Answer relevancy is not factual correctness. Read it alongside correctness and faithfulness.",
        "- Faithfulness measures support in the exact context supplied to answer generation; correct parametric knowledge absent from that context can still score as unfaithful.",
        "- Q1 is direct-answer and intentionally has no retrieval/context scores. Q8 is intentionally retained as a known retrieval/context-coverage failure.",
        "- Citation/source mapping is a separate deterministic audit, not an LLM-judge score.",
        "- The pilot contains 10 questions over five papers from one captured session. Do not present aggregate averages as statistically representative production validation.",
        "",
        "## Run completeness",
        "",
        f"DeepEval case results saved: {len(deepeval)}/10; Ragas case results saved: {len(ragas)}/10.",
        "",
    ])

    out_dir = args.out or (args.output_root / "comparison" / args.run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    if rows:
        with (out_dir / "case_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Comparison report: {out_dir / 'comparison.md'}")
    print(f"Case CSV: {out_dir / 'case_comparison.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
