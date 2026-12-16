# PaPEER fixed-dataset evaluation (DeepEval + Ragas)

This isolated evaluation harness scores the ten finalized, checkpoint-captured PaPEER answers. It does not import production modules, call Qdrant or Tavily, rerun retrieval, or regenerate answers.

## Data and privacy

Keep the finalized dataset at `C:\\PaPEER\\private-eval-inputs\\PaPEER_Evaluation_Dataset_Final_v1.json` and evaluation outputs under `C:\\PaPEER\\evaluation-runs`, both outside the repository. Never commit the dataset, full answers, generation contexts, extracted passages, reference-context text, per-case result JSON, private comparison report/CSV, credentials, logs, sessions, databases, caches, or document assets.

The harness uses a separate `evaluation/.venv`; do not install its dependencies into the production environment or modify production dependency locks. The required versions are DeepEval 4.3.7, Ragas 0.4.4, and google-genai 3.9.0. The configured judge is `gemini-3.5-flash-lite`; Ragas uses `gemini-embedding-001`. Credentials are read from the local root `.env` and are never printed or written to artifacts.

## Metric applicability and reference policy

- Q1 is `direct_answer`: answer correctness and answer relevance only. Retrieval-dependent metrics are N/A, not zero.
- Q2–Q10 are `retrieve`: answer correctness, answer relevance, faithfulness, context precision, context recall, and context relevance.
- This produces 56 applicable metric results per framework.
- `expected_output` is the reference for answer correctness.
- `reference_contexts` are the manually verified evidence references for context precision and context recall.
- The exact saved generation context is used for faithfulness and context-based evaluation; it is not recreated by a new retrieval call.
- PAP-EVAL-008 remains the known negative retrieval/context-coverage case and must not be removed or rewritten.

DeepEval and Ragas metrics with similar names may use different scoring designs. Interpret each framework separately; answer relevance is not correctness, and faithfulness does not establish retrieval completeness. Citation/source mapping is a separate deterministic audit, not part of the metric count.

## Install and test

From the repository root in PowerShell:

```powershell
$sourcePy = ".\\.venv\\Scripts\\python.exe"
& $sourcePy -m venv evaluation\\.venv
$py = ".\\evaluation\\.venv\\Scripts\\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r evaluation\\requirements-evaluation.txt

$env:PAPEER_EVAL_DATASET = "C:\\PaPEER\\private-eval-inputs\\PaPEER_Evaluation_Dataset_Final_v1.json"
& $py -m unittest discover -s evaluation\\tests -v
Remove-Item Env:PAPEER_EVAL_DATASET
```

## Run and resume

Run frameworks sequentially, never in parallel. Use the same run ID to resume only failed/incomplete metrics:

```powershell
$py = ".\\evaluation\\.venv\\Scripts\\python.exe"
$dataset = "C:\\PaPEER\\private-eval-inputs\\PaPEER_Evaluation_Dataset_Final_v1.json"
$out = "C:\\PaPEER\\evaluation-runs"
$run = "initial-pilot-20261216"

& $py evaluation\\run_deepeval.py --dataset $dataset --output-root $out --run-id $run
& $py evaluation\\run_ragas.py --dataset $dataset --output-root $out --run-id $run
& $py evaluation\\validate_runs.py --dataset $dataset --output-root $out --run-id $run
& $py evaluation\\report.py --run-id $run --output-root $out
```

The runner persists each metric and skips successful finite scores when resuming the same run/configuration. Ragas uses a shared 6-second Google GenAI request pacer; HTTP 503 and transient connection failures receive bounded/unbounded retry as implemented, while HTTP 429 fails fast. Google quotas are project-scoped, so changing API keys within the same project does not increase quota. Do not enable paid Priority inference for this evaluation.

## Validation and report

`validate_runs.py` is read-only: it makes no Gemini calls and does not modify result files. It checks all expected case/metric records for finite scores in [0, 1], allowing only 1e-9 floating-point boundary tolerance. A pass means the applicable metrics were present and numerically valid; it is not a quality threshold or production certification.

`report.py` writes a private comparison report and CSV beneath the output root. Review those locally. Only publish sanitized aggregate and case-ID results that contain no question text, answer content, retrieved passages, reference-context paraphrases, or private citation audit details. The public summary and limitations are in [EVALUATION.md](../EVALUATION.md).

## Pilot limitations

The initial run is a ten-question diagnostic sample from one session and five papers. It is not statistically representative. The observed PAP-EVAL-008 failure is recorded as a finding only; this evaluation phase does not authorize another retrieval-improvement or evaluation cycle.
