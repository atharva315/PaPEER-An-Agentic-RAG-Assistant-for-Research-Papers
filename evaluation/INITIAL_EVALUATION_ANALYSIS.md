# PaPEER Initial Evaluation — Execution Analysis

**Status:** Analysis completed; preliminary reference dataset prepared. DeepEval and Ragas are not configured or run in this phase.

**Baseline:** `main` at `b746b4e2cd35a2bf8182df2052a8b9541c41589f`  
**Working branch:** `feature/initial-rag-evaluation-dataset`  
**Captured completed turns:** 10  
**Documents in active session:** 5

## Scope and interpretation

This review uses the submitted session Graph State export, the ten answer texts supplied in the conversation, and the source papers. The ten unique `turn_audit` records are treated as the ten completed executions.

Q1 selected `direct_answer`. As requested, this is treated as an intentional direct-answer path, not as a retrieval failure. Retrieval metrics and evidence faithfulness are not applicable to Q1; assess answer correctness and relevance instead.

## Per-question findings

| Case | Document | Route | Outcome | Main finding |
|---|---|---|---|---|
| Q1 | Attention Is All You Need | direct_answer | Accept, with nuance | Core explanation of self-attention and parallelization is broadly correct. The answer expands beyond the paper into vanishing gradients and analogies. It also overgeneralizes “entire sequence simultaneously”: the paper's decoder remains autoregressive at generation time. Do not score retrieval/faithfulness for this direct-answer case. |
| Q2 | Attention Is All You Need | retrieve | Correct | Six encoder and six decoder layers; encoder has two sub-layers and decoder three. Qdrant dense + native BM25 with RRF, source title scope, two retrieval calls, relevant evidence, valid S1/S2 citations. Figure metadata has two entries carrying the Figure 1 caption with different figure indexes; inspect later, but this is not yet a confirmed citation defect. |
| Q3 | BERT | retrieve | Correct | Correctly identifies MLM and NSP. One retrieval attempt, relevant result, citations point to the pretraining-task section and the explanatory text. |
| Q4 | BERT | retrieve | Correct | Correct 15% result. The source wording is “15% of all WordPiece tokens in each sequence”; generated answer says “tokens in each batch”, a minor terminology imprecision. |
| Q5 | RAGAS paper | retrieve | Correct | Correctly identifies reference-free automated evaluation of RAG pipelines and describes retrieval context, faithfulness and answer relevance. One retrieval attempt and valid S1 mapping. |
| Q6 | RAGAS paper | retrieve | Correct | Correctly gives faithfulness, answer relevance and context relevance. Retrieval required two cycles/three calls in the audit but ultimately found the conclusion passage and emitted S1. |
| Q7 | RAG evaluation survey | retrieve | Correct | Correctly identifies Retrieval and Generation and outlines their sub-processes. One retrieval attempt and valid S1 mapping. |
| Q8 | RAG evaluation survey | retrieve | **Retrieval failure** | The survey abstract explicitly names relevance, accuracy and faithfulness. PaPEER did not retrieve this passage despite three retrieval attempts and one rewrite; it eventually searched across the session and brought in the separate RAGAS paper. It abstained rather than inventing an answer, but did not answer a question supported by the requested survey. No inline citation was emitted. |
| Q9 | FLARE paper | retrieve | Correct | Correct expansion of FLARE. One completed turn-audit record; the raw message list repeats the HumanMessage, but no second completed audit record exists. |
| Q10 | FLARE paper | retrieve | Correct | Correctly describes temporary next-sentence generation, low-probability token thresholding and retrieving/regenerating, and mentions the instruction-based variant. Two retrieval calls, relevant evidence and valid S1 mapping. |

### Overall diagnostic reading

- **Q1:** Direct-answer behaviour is acceptable for this general conceptual question. Treat it separately from the document-retrieval group.
- **Q2–Q7 and Q9–Q10:** The final answers are materially correct against the expected source passages.
- **Q8:** The clearest observed system failure. The answer's abstention is safer than unsupported fabrication, but retrieval missed the relevant abstract evidence and the eventual search drifted to another document.
- No automated metric scores have been calculated. These are manual, source-grounded findings only.

## Q8 reference correction

The expected answer for Q8 is:

> The survey discusses relevance, accuracy and faithfulness as examples of quantifiable metrics for the Retrieval and Generation components of RAG benchmarks.

This comes from the abstract of *Evaluation of Retrieval-Augmented Generation: A Survey*:  
https://arxiv.org/abs/2405.07437

Do not confuse this with Q6's RAGAS-specific triad (faithfulness, answer relevance and context relevance). They are related but come from different papers and are not interchangeable.

## Graph State and dataset completeness

The submitted export is useful for route and audit analysis, but it does **not** contain a full retrieval context for every turn:

- `turn_audit` contains ten completed turns and per-turn retrieval attempts, queries, relevance outcomes, manifests and bounded result previews.
- `tool_trace.tool_results` previews are capped at approximately 1,200 characters.
- Citation-manifest snippets are bounded (about 320 characters; snippet samples about 240 characters).
- The top-level `retrieved_docs` field contains the six exact chunks for the final turn (Q10) only. Previous turns' complete selected contexts are not retained there.
- Assistant messages in the serialized state are also truncated; the complete answers supplied in the conversation are the source for the answer summaries in the preliminary dataset.
- The raw message array repeats some HumanMessage entries for Q5, Q6 and Q9. The ten unique `turn_audit` records are the better unit of analysis and were used to avoid double-counting.

**Consequence:** The current dataset is a reference/annotation scaffold, not yet a complete execution-ready RAG dataset. Q2–Q9 have context previews, not exact full retrieved contexts. We must not feed those previews to DeepEval/Ragas as if they were the full contexts. Before running faithfulness, contextual precision/recall or context-relevancy metrics, capture exact per-turn retrieved contexts. Q10 has its exact current-turn context; Q1 has no retrieval context by design.

## Prepared artifact

- `evaluation/initial_dataset_v1.json`: ten cases with source, ingestion method, route, actual-answer summary, manually grounded expected answer, expected evidence, retrieval/citation previews, route metadata and metric applicability.
- The dataset deliberately has no evaluation scores yet.

## Next phase boundary

This phase ends after analysis and dataset preparation. It does not add evaluation dependencies, configure Gemini as a judge, execute DeepEval/Ragas, change production RAG behaviour, or modify runtime/session/Qdrant data.

Before metric execution, the next evaluation implementation should preserve exact retrieved contexts per turn and use:
- Q1: answer correctness/relevance only.
- Q2–Q10: answer and retrieval metrics, after exact contexts are available.
- Q8: a known retrieval/coverage failure case that should remain in the regression set.


## Read-only checkpoint recovery utility

Added `scripts/export_evaluation_contexts.py` and its unit tests. The utility:
- Opens the original `checkpoints.db` in SQLite read-only mode.
- Uses SQLite's online backup API to create a temporary consistent copy (including committed WAL state).
- Opens the temporary copy through the existing `build_graph` implementation.
- Iterates LangGraph checkpoint history for the evaluation thread and selects one completed snapshot per `turn_audit.turn_id`, matching the snapshot's `original_query` to that audit record so the next turn's reset state is not mistaken for the prior turn.
- Exports the full saved answer, retrieved document content/metadata, citation manifest and turn audit for each recovered turn.

This is an extraction utility, not a production graph change. It does not write to the original `checkpoints.db`, `checkpoints.db-wal`, or `checkpoints.db-shm`. The export defaults to the system temporary folder and should be reviewed before sharing.

The abbreviated actual-answer summaries file was removed because the actual answer text must be recovered from the full checkpoint `answer` value, not approximated from the chat-state serialization, which truncates message content for display.


## Latest local handoff and exporter correction

The local folder screenshot confirms the project root contains `.venv/`, `scripts/`, `evaluation/`, `checkpoints.db`, `checkpoints.db-wal`, and `checkpoints.db-shm`. It also shows an existing `eval_results.json`; do not overwrite or delete that file during this preparation phase. Inspect it separately before deciding whether it belongs to this evaluation.

The initial local execution failed because Python was launched from the scripts folder without the repository root on its import path. The exporter was corrected to add its repository root to `sys.path` before importing `backend.rag_graph`.

The exporter now also calls PaPEER's own `_dedupe_docs` and `_prepare_answer_context` functions against each historical completed checkpoint. This is intended to export both:
- Full deduplicated retrieved document contents and metadata.
- The exact formatted evidence context (including PaPEER's per-document character limit and 12-document selection) assembled for answer generation.

After pulling the latest feature branch, run the exporter using the project virtual environment from the repository root:

```powershell
.\.venv\Scripts\python.exe .\scripts\export_evaluation_contexts.py --checkpoint-db .\checkpoints.db --thread-id "965e82e3-4a4d-4400-80e5-b77b49c6d143" --expected-turns 10 --output "$env:TEMP\papeer_eval_retrieval_contexts.json"
```

The export should be reviewed for 10 unique completed turns, each having the expected question and a complete saved answer. Q1 should have route `direct_answer` and no retrieval context. Q2-Q10 should have route `retrieve` and their saved generation context, including an empty context only if the original execution genuinely had no usable evidence. Do not evaluate from partial manifest previews.

CI run for the corrected exporter and tests: https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49780144541 (success).
