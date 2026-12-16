# PaPEER document-QA evaluation toolkit

The `evaluation/` directory contains the isolated DeepEval and Ragas runners, result validation, reporting utilities and unit tests used for the initial evaluation summarized in [EVALUATION.md](../EVALUATION.md). This toolkit is separate from the production chat and retrieval path.

## Evaluation scope and references

The evaluation scores ten saved PaPEER answers from one captured session and five research papers. Retrieval and answer generation are not rerun during scoring.

- Q1 uses the `direct_answer` route and is scored for answer correctness and answer relevance.
- Q2–Q10 use the `retrieve` route and are scored for all six applicable metrics.
- This produces 56 applicable metric results per framework.
- `expected_output` is the manually verified reference for answer correctness.
- `reference_contexts` are manually verified evidence references for context precision and context recall.
- The exact saved generation context is used for faithfulness and context-based evaluation.

The captured evaluation includes PAP-EVAL-008 as a negative retrieval/context-coverage finding. The aggregate results, case-level summary and interpretation are documented in [EVALUATION.md](../EVALUATION.md).

DeepEval and Ragas metrics with similar names may use different scoring designs. Interpret each framework independently. Answer relevance is not correctness, and faithfulness does not establish retrieval completeness. Citation/source mapping is a separate deterministic audit, not part of the metric count.

## Data and privacy

The private evaluation dataset and raw per-case outputs are intentionally excluded from this public repository. They contain saved answers, generation contexts, source-derived passages and manually prepared references. Store the dataset and generated reports outside the repository. Do not commit evaluation inputs, raw results, reports containing private source text, credentials, logs, sessions, databases, caches or document assets.

The evaluation scripts read credentials from the local environment. They do not write credentials to evaluation artifacts.

## Install and test

Create an isolated environment from the repository root and install the pinned evaluation dependencies:

```powershell
python -m venv evaluation/.venv
evaluation/.venv/Scripts/python.exe -m pip install --upgrade pip
evaluation/.venv/Scripts/python.exe -m pip install -r evaluation/requirements-evaluation.txt
evaluation/.venv/Scripts/python.exe -m unittest discover -s evaluation/tests -v
```

## Run the evaluation

Run DeepEval and Ragas sequentially with the same private dataset and run identifier. Keep all outputs outside the repository:

```powershell
$py = ".\evaluation\.venv\Scripts\python.exe"
$dataset = "<path-to-private-evaluation-dataset>"
$out = "<path-to-private-evaluation-output>"
$run = "initial-pilot-20261216"

& $py evaluation\run_deepeval.py --dataset $dataset --output-root $out --run-id $run
& $py evaluation\run_ragas.py --dataset $dataset --output-root $out --run-id $run
& $py evaluation\validate_runs.py --dataset $dataset --output-root $out --run-id $run
& $py evaluation\report.py --run-id $run --output-root $out
```

The validator is read-only. It checks that expected metric results are present and finite within the [0, 1] range. A validation pass confirms metric completeness and numeric validity; it is not a quality threshold or production certification.

The public evaluation summary and its interpretation are maintained in [EVALUATION.md](../EVALUATION.md).