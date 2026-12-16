from __future__ import annotations

import sys
from pathlib import Path

from common import (
    build_parser,
    expected_metric_names,
    get_case_state,
    metric_record_is_successful,
    run_with_transient_retry,
    build_rate_limited_genai_client,
    load_dataset,
    load_google_environment,
    package_version,
    prepare_run,
    result_payload,
    reference_evidence_text,
    safe_error,
    save_case_state,
    update_case_status,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = build_parser("Run Ragas on the fixed PaPEER captured dataset (serial, resumable).")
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
    ragas_version = package_version("ragas")
    if ragas_version != "0.4.4":
        raise SystemExit(
            f"Expected isolated Ragas 0.4.4, found {ragas_version}. "
            "Install evaluation/requirements-evaluation.txt in evaluation/.venv."
        )

    run_dir, signature_payload = prepare_run(
        framework="ragas",
        run_id=args.run_id,
        dataset_path=args.dataset.resolve(),
        dataset_sha=dataset_sha,
        model_name=model_name,
        embedding_model=embedding_model,
        package_version=ragas_version,
        cases=cases,
        output_root=args.output_root,
    )

    # Imports stay inside the evaluator so this code remains isolated from production app imports.
    from ragas.embeddings import GoogleEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        ContextRelevance,
        Faithfulness,
    )

    client, request_pacer = build_rate_limited_genai_client(api_key)
    llm = llm_factory(model_name, provider="google", client=client)
    embeddings = GoogleEmbeddings(client=client, model=embedding_model)

    metrics = {
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "faithfulness": Faithfulness(llm=llm),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "context_relevancy": ContextRelevance(llm=llm),
    }

    total_calls = sum(len(expected_metric_names(case)) for case in cases)
    done_calls = 0
    print(f"Ragas {ragas_version}; judge={model_name}; cases={len(cases)}; serial mode")
    print(
        f"Gemini request pacing: {request_pacer.min_interval_seconds:.1f}s minimum between "
        f"all generation/embedding HTTP requests (~{60/request_pacer.min_interval_seconds:.1f} RPM maximum)."
    )
    print(f"Embeddings={embedding_model}; private output={run_dir}")

    for case in cases:
        required = expected_metric_names(case)
        state = get_case_state(run_dir, case, signature_payload)
        common_inputs = {
            "user_input": case["input"],
            "response": case["actual_output_for_metrics"],
            "reference": case["expected_output"],
        }
        # Context metrics compare the retrieved context to human-verified
        # reference evidence, not to the generated/expected answer text.
        context_reference = reference_evidence_text(case)
        retrieval_inputs = {"retrieved_contexts": case["retrieved_contexts"]}
        context_reference_inputs = {
            **retrieval_inputs,
            "reference": context_reference,
        }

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
                def evaluate_current_metric():
                    if metric_name == "answer_correctness":
                        return metrics[metric_name].score(**common_inputs)
                    if metric_name == "answer_relevancy":
                        return metrics[metric_name].score(
                            user_input=case["input"],
                            response=case["actual_output_for_metrics"],
                        )
                    if metric_name == "faithfulness":
                        return metrics[metric_name].score(
                            user_input=case["input"],
                            response=case["actual_output_for_metrics"],
                            **retrieval_inputs,
                        )
                    if metric_name in {"context_precision", "context_recall"}:
                        return metrics[metric_name].score(
                            user_input=case["input"],
                            **context_reference_inputs,
                        )
                    if metric_name == "context_relevancy":
                        return metrics[metric_name].score(
                            user_input=case["input"],
                            **retrieval_inputs,
                        )
                    raise KeyError(f"Unexpected metric: {metric_name}")

                def evaluate_with_one_nan_retry():
                    for nan_attempt in range(2):
                        result = evaluate_current_metric()
                        try:
                            return result_payload(result)
                        except ValueError as score_error:
                            if "non-finite score" not in str(score_error) or nan_attempt == 1:
                                raise
                            print(
                                f"[invalid score retry] {case['case_id']} {metric_name}: "
                                "judge returned NaN; retrying this metric once after 5s.",
                                flush=True,
                            )
                            import time
                            time.sleep(5.0)
                    raise RuntimeError("Unreachable NaN retry state.")

                metric_payload, attempts = run_with_transient_retry(
                    evaluate_with_one_nan_retry,
                    case_id=case["case_id"],
                    metric_name=metric_name,
                )
                payload = {"status": "ok", "attempts": attempts, **metric_payload}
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

    print(f"Ragas run finished. Results: {run_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed metrics were saved per case and will be skipped on resume.", file=sys.stderr)
        raise SystemExit(130)
