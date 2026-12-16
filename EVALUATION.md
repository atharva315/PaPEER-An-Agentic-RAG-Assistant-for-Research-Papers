# PaPEER initial document-QA evaluation

**Evaluation run:** `initial-pilot-20261216`  
**Evaluation date:** 16 December 2026  
**Status:** Both evaluation frameworks completed all applicable metric calculations. This is a diagnostic pilot, not a production-quality certification.

## Scope

This evaluation measures PaPEER's already-saved document question-answering outputs. It uses 10 fixed questions across five ingested research papers from one captured chat session: one `direct_answer` route and nine `retrieve` routes. The saved answer bodies and evidence contexts were evaluated as captured; PaPEER retrieval and answer generation were not rerun.

The evaluation harness is isolated from production modules and writes result files outside the repository. The private dataset, full answers, generation contexts, extracted passages, reference-context text, raw per-case results and private comparison report are not part of this public repository.

## Frameworks and configuration

| Component | Configuration |
|---|---|
| DeepEval | 4.3.7 |
| Ragas | 0.4.4 |
| LLM judge | `gemini-3.5-flash-lite` |
| Ragas embedding model | `gemini-embedding-001` |
| Execution | Serial framework runs; per-metric persistence and resumability |

The evaluation-only dependency pins and runner version checks enforce the stated DeepEval and Ragas versions. API credentials are read from the local environment and are never included in result artifacts or repository files.

## Evaluation inputs and reference policy

The same captured question, saved answer, and applicable evidence records are supplied to both frameworks. The evaluation distinguishes three reference roles:

- `expected_output` is the concise manually verified answer reference for answer correctness.
- `reference_contexts` are manually verified, source-grounded evidence paraphrases used as the reference for context precision and context recall.
- The exact saved generation context, represented by its per-document context segments, is used for faithfulness and context-based evaluation. It is not reconstructed by a new retrieval call.

Q1 is a direct-answer turn and has no retrieval context. It is scored only for answer correctness and answer relevance. Retrieval-dependent metrics are marked **N/A**, not zero. Q2–Q10 are retrieval turns and each has all six metrics applicable. This yields 56 applicable metric scores per framework (2 for Q1 and 6 for each of Q2–Q10).

## Validation completeness

| Framework | Complete cases | Valid applicable metrics | Failed metrics |
|---|---:|---:|---:|
| DeepEval | 10/10 | 56/56 | 0 |
| Ragas | 10/10 | 56/56 | 0 |
| **Total** | **20 framework-case evaluations** | **112/112** | **0** |

The read-only validator accepts finite scores in the [0, 1] range, with a strict 1e-9 tolerance for floating-point representation noise at the boundaries. This validation confirms that the expected metric results were present and numerically valid. It does **not** impose a quality threshold or imply that all answers or retrieval results were correct.

## Aggregate scores

Means are calculated from available applicable case scores. N/A results are excluded. `n` is the number of cases contributing to the mean.

| Metric | DeepEval mean (n) | Ragas mean (n) |
|---|---:|---:|
| Answer correctness | 0.900 (10) | 0.740 (10) |
| Answer relevance | 0.905 (10) | 0.865 (10) |
| Faithfulness | 1.000 (9) | 0.944 (9) |
| Context precision | 0.757 (9) | 0.819 (9) |
| Context recall | 0.889 (9) | 0.778 (9) |
| Context relevance | 0.586 (9) | 1.000 (9) |

These values are framework-specific judge outputs, not interchangeable measurements. In particular, DeepEval's G-Eval answer-correctness rubric and Ragas AnswerCorrectness use different scoring designs. DeepEval ContextualRelevancy and Ragas ContextRelevance also use different implementations. The perfect Ragas context-relevance mean should therefore not be interpreted as proof of complete retrieval: Q8 below shows why context relevance must be read with context recall and source coverage.

## Per-case answer scores

Scores are rounded to three decimal places for display. The underlying raw scores were retained in the private run artifacts; the public table includes only case IDs and routes, not question text or answer content.

| Case | Route | DE correctness | Ragas correctness | DE relevance | Ragas relevance |
|---|---|---:|---:|---:|---:|
| PAP-EVAL-001 | direct_answer | 1.000 | 0.298 | 1.000 | 0.895 |
| PAP-EVAL-002 | retrieve | 1.000 | 0.981 | 1.000 | 0.933 |
| PAP-EVAL-003 | retrieve | 1.000 | 0.482 | 1.000 | 1.000 |
| PAP-EVAL-004 | retrieve | 1.000 | 0.979 | 1.000 | 0.948 |
| PAP-EVAL-005 | retrieve | 1.000 | 0.986 | 1.000 | 1.000 |
| PAP-EVAL-006 | retrieve | 1.000 | 0.879 | 1.000 | 0.951 |
| PAP-EVAL-007 | retrieve | 1.000 | 0.795 | 1.000 | 0.932 |
| PAP-EVAL-008 | retrieve | 0.000 | 0.187 | 0.250 | 0.000 |
| PAP-EVAL-009 | retrieve | 1.000 | 0.994 | 1.000 | 1.000 |
| PAP-EVAL-010 | retrieve | 1.000 | 0.822 | 0.800 | 0.993 |

## Per-case retrieval/context scores

Q1 is a direct-answer case with no retrieval context, so every retrieval-dependent metric is **N/A**. Q2–Q10 show the scores from the evidence context captured at answer-generation time.

| Case | DE faithfulness | Ragas faithfulness | DE precision | Ragas precision | DE recall | Ragas recall | DE context relevance | Ragas context relevance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PAP-EVAL-001 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| PAP-EVAL-002 | 1.000 | 1.000 | 0.887 | 0.867 | 1.000 | 1.000 | 0.786 | 1.000 |
| PAP-EVAL-003 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 |
| PAP-EVAL-004 | 1.000 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.400 | 1.000 |
| PAP-EVAL-005 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 |
| PAP-EVAL-006 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 0.600 | 1.000 |
| PAP-EVAL-007 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 |
| PAP-EVAL-008 | 1.000 | 0.500 | 0.091 | 0.000 | 0.000 | 0.000 | 0.406 | 1.000 |
| PAP-EVAL-009 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 |
| PAP-EVAL-010 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.579 | 1.000 |

## Notable diagnostic finding: PAP-EVAL-008

PAP-EVAL-008 is intentionally retained as a known negative retrieval/context-coverage case. The system abstained rather than answering. The reference evidence needed for the question was absent from the bounded context supplied to answer generation, and the supplied context also included records from a separate paper outside the intended source scope.

The scores reflect this failure: context recall is 0.000 in both frameworks; context precision is 0.091 for DeepEval and 0.000 for Ragas; DeepEval answer correctness is 0.000 and Ragas answer correctness is 0.187. DeepEval faithfulness is 1.000 and Ragas faithfulness is 0.500, but these values must not be read as evidence that the requested content was retrieved. A faithful abstention can still be a failed answer because the supporting evidence was not available. Ragas context relevance is 1.000 for this case, illustrating why the metric must not be interpreted alone.

This is a single observed failure case in this pilot. The public results record the finding; they do not start a separate retrieval-improvement or re-evaluation cycle.

## Metric interpretation

- **Answer correctness** assesses the factual alignment of the generated answer with the manually prepared answer reference. DeepEval uses a G-Eval rubric; Ragas uses its AnswerCorrectness metric, including factual and semantic components.
- **Answer relevance** assesses whether the answer addresses the question. Relevance is not the same as correctness.
- **Faithfulness** assesses whether the answer is supported by the context supplied to generation. It does not measure whether retrieval found all necessary evidence.
- **Context precision** and **context recall** compare retrieved generation context with the manually verified reference evidence.
- **Context relevance** assesses context/query relevance. The two framework implementations differ, so scores should be compared as separate framework outputs rather than identical scales.

Citation/source mapping is a separate deterministic audit in the private report, not an LLM-judge metric, and it is not included in the 56-metric count.

## Limitations

- Ten questions from one captured session are a small diagnostic sample, not a statistically representative benchmark.
- The five-paper sample does not establish performance across all research domains, document formats, session sizes or user queries.
- LLM-as-a-judge scores have model- and prompt-dependent variability and are not ground truth.
- The two frameworks use different scoring implementations; similar metric names do not guarantee equivalent scales.
- A high mean can conceal an individual retrieval failure. Per-case scores and source coverage must be considered alongside aggregates.
- These results do not certify production readiness, latency, cost, security or reliability outside this fixed dataset.

## Reproducibility and privacy

Evaluation runner source and tests are provided under [`evaluation/`](evaluation/). The finalized dataset and private evaluation output folder remain outside version control. The public repository intentionally excludes raw answers, question text, retrieved passages, reference-context paraphrases, raw per-case result JSON, private report files, credentials, and runtime/session state.
