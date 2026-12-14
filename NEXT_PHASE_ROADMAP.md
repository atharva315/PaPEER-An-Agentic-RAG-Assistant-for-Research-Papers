# PaPEER — Next-Phase Roadmap and New-Chat Handoff

**Last updated:** 14 December 2026  
**Repository:** https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers  
**Local project folder:** C:\PaPEER\rag-papeer-project-main  
**Historical local/remote checkpoint:** `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`  
**Main-chat streaming merge commit:** `196e19e6f083fb535d05f6f2f138a36248751f45` (PR #8)  
**Current status:** Milestone S main-chat streaming is merged into `main`. GitHub Actions PR run [49244988080](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49244988080) passed 55 tests, parser smoke checks and compilation. The owner confirmed visible streaming in the local app for a mixed Meridian Qdrant+Tavily request. GitHub `main` is at the merge commit above; the Windows local checkout still needs a safe fast-forward-only sync. After sync, stop development as requested. Tasks 2A, 2B and 3 remain planned; do not start them during this handoff.

## 1. Purpose and execution order

This document transfers the complete current position of PaPEER into a fresh development chat. It records completed and merged milestones, the latest local streaming check, the remaining Git synchronization step, and the ordered future improvement plan.

The next work must follow this order:

1. **Task 2A — Qdrant document-retrieval precision** — diagnose and improve document candidate quality, ranking, redundancy and evidence coverage using a measured baseline.
2. **Task 2B — Tavily web-retrieval quality and efficiency** — improve authority, freshness, result selection and repeated-search behaviour for ordinary web retrieval.
3. **Task 3 — claim-verification redesign** — redesign the evidence-gathering and verdict process only after retrieval improvements are tested and accepted.

Do not combine all of these into one large feature branch. Complete, test, document and merge each focused milestone before starting the next. Task 2A and 2B are separate logical workstreams; keep their changes attributable and measurable. Task 3 must not begin before both Task 2 workstreams are accepted.

This ordering is intentional: streaming improves the user-facing interaction without changing the retrieval methodology; retrieval then improves the evidence foundation; claim verification depends on that evidence foundation.

## 2. Current project and repository baseline

PaPEER is a personal-use, single-user research-paper assistant built with Streamlit, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily and SQLite. The canonical repository is the URL at the top of this document.

The merged implementation baseline already includes:

- **Part 1 — document ingestion and resumable indexing:** page-aware PDF extraction, Markdown/HTML/TXT ingestion, table and figure records, optional cached Gemini Vision descriptions, batched Qdrant indexing, deterministic point IDs, retry/backoff and resumable jobs.
- **Part 2 — document-aware routing and retrieval feedback:** router context includes uploaded document titles, automatic retrieval-tool choice, active-turn tool context, bounded Qdrant/Tavily evidence previews, optional exact document-title scoping using bounded client-side filtering, relevance assessment, one evidence-preserving query rewrite and grounded answer prompts.
- **Task 1 — citation and graph-state traceability:** merged through PR #7. It adds deterministic per-turn source manifests, source/location grouping, duplicate table-location collapse, canonical arXiv source grouping while retaining exact alternate URLs, guarded citation-only repair, verification search traces and a bounded 25-turn audit history.

- **Milestone S — main-chat streaming (merged through PR #8):** `backend.streaming.stream_graph_response()` consumes only safe custom events and reads the final answer from the same session checkpoint. `direct_answer` and `retrieve` use one `llm.stream()` generation; `verify_claim` retains its structured-verdict method and streams safe progress plus deterministic formatted output. Citation repair, source-map finalization, `citation_manifest`, `turn_audit`, `assistant_final`, session/thread IDs and `/btw` behaviour are preserved. Mocked route/helper tests and a compiled LangGraph + temporary SQLite checkpoint integration test passed as part of the 55-test CI suite.

### Task 1 merge and CI

- PR: [#7 — Add citation and graph-state traceability](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7)
- Merge commit: `fb69afb49ca3265beaa8d8e077e0f3e89dfa1c2e`
- Final feature head merged by PR: `b07258aa87230baafbe500fce1376476bad5eaf5`
- PR CI: [run 49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661) — 48 tests passed, including parser smoke checks and Python compilation.
- Post-merge main CI: [run 49236072242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49236072242) — 48 tests passed, parser smoke imports and compilation.

The final Task 1 implementation also fixed a subtle audit bug: citations written as comma-separated groups, for example [S1, S3], are now expanded into individual IDs by the parser. The same helper is used for source-map validation, guarded repair and turn-audit extraction. Tests cover extraction, ordering, deduplication and grouped-ID validation.

### Local Git synchronization status

The owner previously verified local `main` and `origin/main` at `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`; that is historical only. After PR #8, GitHub `main` was verified at `196e19e6f083fb535d05f6f2f138a36248751f45`. This session cannot access the Windows folder, so local `HEAD` has not been verified at the merge SHA.

The remaining operation is a clean-tree, fast-forward-only pull of `origin main`, then verification that local `HEAD` equals `origin/main`. Preserve all local runtime data. If the working tree is dirty, stop and inspect instead of overwriting changes.

## 3. Latest Task 1 live retest — five mixed questions

The owner reviewed the generated answers together with the full LangGraph state and audit output. The five latest test cases covered Qdrant document retrieval, Tavily web retrieval, claim verification and direct answering.

| Test | Route and observed result | Interpretation / remaining follow-up |
|---|---|---|
| Meridian performance bonus | Qdrant retrieval. The final result was correct: ₹1,72,800. The source manifest no longer emitted duplicate source entries for the same page-6 bonus table location. | Task 1 source grouping worked. Continue watching candidate-level duplicate/redundant retrieval in Task 2A; source-manifest deduplication does not itself guarantee optimal Qdrant ranking. |
| DKGE entity/relation contexts and paths | Qdrant retrieval. One source ID, [S1], represented the same ArXiv HTML paper with seven contributing chunk indexes. | Source grouping and chunk-index traceability worked. Some explanatory repetition remained in the answer; answer concision and retrieval evidence selection can be reviewed in Task 2A, without treating this as a Task 1 blocker. |
| LangGraph SQLite persistence/checkpointer/thread_id | Tavily retrieval. The audit captured two searches, including a targeted official-documentation query, and the answer/source records mapped. The answer still included weak/tertiary material and a questionable constructor claim. | Traceability is working, but the answer demonstrates Task 2B work: prefer authoritative/official sources, distinguish supported API statements from uncertain claims, and avoid weak sources dominating the synthesis. |
| Verify the DKGE paper claim about longer relation paths | verify_claim. Four unique web/paper source records were retained, the original arXiv paper identity was canonicalized across URL variants, and all emitted source IDs mapped. The verdict was inconclusive rather than claiming the original finding was proved. | Task 1 traceability worked. The search coverage, primary-paper inspection and evidence-comparison method remain Task 3. |
| Explain softmax | direct_answer. No retrieval calls or citation manifest were used; the answer and numerical example were appropriate. | The direct-answer path remains a no-retrieval path; streamed direct-answer text is covered by mocked and compiled-graph/SQLite CI. |
| Meridian L3 bonus + official update check (streaming acceptance) | Owner confirmed progressive output. The final response mapped three manual records: formula/section and the L3 target/multiplier tables (pages 6 and 14); it also returned three Tavily records—one Facebook post about Meridian Health Services and two SEC exhibits for unrelated agreements. | Main-chat streaming is visibly working on a mixed Qdrant+Tavily turn. Task 2A baseline: confirm which formula and table rows/chunks were candidates, whether the required CTC/rating/company multiplier values exist, and whether the final answer identifies missing inputs. Task 2B baseline: investigate why unrelated web records are candidates and measure topic relevance, authority and freshness. Do not treat the unrelated web records or absence of an official result as proof that no Meridian Arcworks policy update exists. |

This is a qualitative, five-question functional retest, not a statistically representative accuracy benchmark. It establishes that the tested paths ran and that the trace records were useful; it does not certify general factual accuracy.

## 4. Current implementation boundaries that must be understood

### 4.1 Main-chat streaming (merged through PR #8)

The normal chat in `app.py` uses `graph.stream(input_state, config, stream_mode="custom", version="v2")` through `backend.streaming.stream_graph_response()`. Only explicitly-authored `status` and `answer_delta` custom events reach the UI; graph `messages`/`updates`, internal retrieval-agent messages and raw tool arguments are filtered out.

For `direct_answer` and `retrieve`, `generate_answer_node()` uses one `llm.stream()` call for visible answer text. Existing citation repair, source-map creation, `citation_manifest`, `turn_audit` and the final `assistant_final` message are completed afterward. For `verify_claim`, the existing structured verifier remains unchanged; safe search/assessment progress is shown, followed by progressive display of the completed formatted result (not fabricated model-token streaming).

After graph completion, the helper reads the final `answer` from the same session checkpoint using the existing `thread_id`. Streamlit replaces transient output with this exact answer and saves the same text to chat history. Partial output is not committed as a completed assistant turn after an error/interruption. The UI reports time to first visible answer chunk and total time. The separate `/btw` side channel is unchanged.

### 4.2 Retrieval baseline

The current retrieval path is already more capable than the original baseline:
- The top-level router selects retrieve, verify_claim or direct_answer.
- For retrieve, the agent chooses between Qdrant and Tavily; the router itself does not choose the specific tool.
- The retrieval agent uses automatic tool choice and may stop when evidence is sufficient.
- At most three sequential tool calls are allowed in a retrieval cycle.
- One query rewrite is allowed when relevance checking judges the evidence insufficient/off-topic; useful first-pass evidence is retained.
- Qdrant title scoping uses bounded client-side filtering over one ordinary similarity search because existing collections cannot be assumed to have a payload index.
- Evidence is deduplicated and bounded before the final answer, with source labels and a deterministic source map.

Part 2 is implemented and merged. Task 2A/2B are follow-on quality improvements; do not rewrite the entire Part 2 architecture without identifying a concrete failure in the trace.

### 4.3 Task 1 traceability boundaries

The citation manifest maps a displayed source ID to a retrieved Qdrant or Tavily record/location. Grouping identical HTML/ArXiv source identities and table locations reduces duplicate source labels. The per-turn audit retains route, relevant tool/search traces, manifest, citation IDs, repair flags and answer preview.

This proves source-ID-to-record mapping, not semantic entailment. It does not independently prove that a cited record supports the particular sentence beside it. Semantic citation-entailment validation is not part of Task 1 and should not be silently claimed as implemented.

## 5. Milestone S — Main-chat streaming (merged and complete)

**PR:** [#8 — Implement progressive main-chat streaming](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8)  
**Feature branch:** `feature/main-chat-streaming`  
**Feature head:** `d1b19c2c20ddd86fb70e239cd4a3b9ab116a064a`  
**Merge commit:** `196e19e6f083fb535d05f6f2f138a36248751f45`  
**Status:** Merged. Owner confirmed visible progressive output in the local Streamlit app for a mixed Meridian Qdrant+Tavily request.

### Implemented design

- `backend.streaming.stream_graph_response()` executes the graph once using LangGraph `stream_mode="custom"` and v2 stream events.
- Only custom event payloads explicitly tagged as `status` or `answer_delta` reach the UI; general `messages` and `updates`, agent outputs, tool arguments and internal model messages are ignored.
- `direct_answer` and `retrieve` each use one `llm.stream()` answer-generation call. Citation repair, deterministic source map, `citation_manifest`, turn audit and final assistant message are completed after model text generation.
- `verify_claim` keeps its structured-output verification method unchanged. Safe progress is displayed during search/assessment, then the already-computed formatted result is displayed in segments; this is not represented as streamed verifier tokens.
- The helper reads `answer` from the same session checkpoint using the existing `thread_id`. Streamlit replaces transient text with that exact checkpointed answer and appends the same string to chat history.
- Interrupted/failed generation is not appended as a successful completed turn. First visible answer-chunk and total request time are shown.
- Existing session UUIDs/thread IDs and the separate `/btw` path are unchanged. Retrieval algorithms, Qdrant schema/data, embeddings, ingestion and claim-verification methodology were not modified.

### Automated validation

- PR CI [run 49244988080](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49244988080): **55 tests passed**, parser smoke imports and Python compilation passed.
- Feature push CI [run 49244166106](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49244166106): **55 tests passed**, parser smoke imports and Python compilation passed.
- Mocked tests cover safe event filtering, chunk order, empty checkpoint, interruption, one model generation per direct/retrieve answer, citation/source-map/audit finalization and structured claim-verification display.
- A compiled LangGraph integration test uses a temporary SQLite checkpointer and real custom stream writer, verifying final `answer`, one `assistant_final` message, `turn_audit` and the same thread ID.

### Owner local result

The owner confirmed that progressive output appeared in the local app and supplied the final result for this mixed request: calculate the L3 bonus from the uploaded Meridian Arcworks Policy Manual and search for official live-web updates.

- The response mapped the payout formula `bonus target × individual multiplier × company multiplier`, the 10% L3 target of CTC, rating-based individual multiplier information and the separately announced company multiplier.
- It did not calculate a numeric payout because no concrete CTC, employee rating-to-multiplier value, or announced company multiplier value was included in the answer. This is a useful answer-quality check: state missing inputs explicitly rather than inventing a payout.
- The uploaded-manual source map included three records: formula/section plus the page-6 and page-14 tables.
- The three returned Tavily records were described as a Facebook post about Meridian Health Services and SEC exhibits for unrelated agreements. These are not evidence of an update to the Meridian Arcworks manual.

This confirms visible streaming for a mixed retrieval turn; it is not a broad accuracy benchmark. The result is a baseline for Task 2A (retrieved policy/table evidence coverage, candidate redundancy and calculation-input completeness) and Task 2B (irrelevant web candidates, source authority and topicality). An irrelevant/empty result set must not be interpreted as proof that no official update exists.

### Local synchronization pending

GitHub `main` was verified at merge commit `196e19e6f083fb535d05f6f2f138a36248751f45`. This development session cannot access the Windows checkout; the local sync is not claimed. Safely fast-forward local `main`, verify exact `HEAD`/`origin/main` SHA equality and a clean working tree, then stop development as requested. Task 2A, Task 2B and Task 3 remain planned and must not be started during this handoff.

## 6. Task 2A — Qdrant document-retrieval precision

**Suggested branch:** `feature/qdrant-retrieval-precision`  
**Status:** Planned; start only after the owner resumes development and the local `main` synchronization is verified.

### Observed reason for this work

Meridian and DKGE questions generally retrieved useful document-specific evidence. The traces nevertheless showed repeat/overlapping retrieval of the same source/page and, in earlier tests, formatted and flattened versions of the same table. Task 1 now collapses identical table locations in the citation manifest, but that does not guarantee the Qdrant candidate set itself is free from redundant or poorly ranked passages.

Part 2's source-title filter is a bounded client-side post-filter. It can return fewer than k results if the requested title is not represented in its over-fetched candidate set. The relevance check is LLM-based and bounded; its judgement and evidence coverage need live measurement.

### Scope to investigate

1. Inspect Qdrant candidate traces for the same questions, including score, source, title, page, section, element type, chunk index and duplicate/overlap characteristics.
2. Determine whether the main problem is embedding similarity, chunk granularity, candidate over-fetch, source-title filtering, duplicate passages, document diversity or relevance assessment. Do not assume a reranker is the answer.
3. Improve evidence coverage for multi-part questions while reducing repeated chunks from the same page/table/location.
4. Assess whether exact source selection behaves correctly in a chat containing several papers/documents, including cases where one named source has no candidate within the bounded over-fetch.
5. Compare options only after establishing a baseline: current dense search, metadata-aware post-processing, diversified candidate selection, query variants, lightweight reranking or hybrid lexical+dense retrieval. Add complexity only when measured gains justify latency, cost and operational burden.
6. Check whether the relevance evaluator is too lenient, too strict or missing one sub-question. Preserve the original question and current audit evidence.
7. Keep source citation mappings consistent with the exact records selected for answer generation.

### Guardrails

- Do not change gemini-embedding-001, its 3,072 dimension, task types or embedding cache namespace as part of an unplanned experiment.
- Do not change existing Qdrant collection names, vector dimensions, distance metric, payload schema/indexes, point IDs or stored vectors without an explicit migration plan.
- Preserve session isolation and all existing documents.
- Do not modify document ingestion/chunking in the same change unless the trace proves ingestion is the cause and the owner explicitly approves the scope.
- Keep the retrieval call ceiling and added LLM/API calls bounded; report latency and cost trade-offs.
- Do not add a reranker, new external provider or hybrid index solely because it is fashionable.

### Evaluation

Use the existing Meridian policy and DKGE paper sessions plus a multi-document session if available. Include precise lookup, table/numeric, multi-part conceptual and cross-document/source-specific questions. Review actual candidate traces and graph audits, not only polished final answers.

Report at minimum: relevant evidence coverage, precision of the top-k candidates, duplicate/redundancy rate, source/page coverage for multi-part questions, citation-to-selected-record mapping, retrieval calls and end-to-end latency. Define practical acceptance criteria with the owner before implementation.

## 7. Task 2B — Tavily web-retrieval quality and efficiency

**Suggested branch:** `feature/tavily-retrieval-quality`  
**Status:** Planned; start after Task 2A is accepted, unless the owner explicitly changes the sequence.

### Observed reason for this work

The LangGraph SQLite persistence answer used third-party blogs/Q&A where official LangGraph documentation should have been preferred. The Gemini embedding-model answer mixed official documentation with outdated or experimental model names. In the latest SQLite retest, the audit showed two Tavily searches, including a targeted official-documentation search, but weak sources and a questionable constructor assertion still appeared in the final answer.

This is an ordinary Tavily retrieval-path problem. It is separate from the claim-verification algorithm, which remains Task 3.

### Scope to investigate

1. Inspect raw Tavily results and queries in the per-turn audit, including title, exact URL, snippet, published date, score and search intent.
2. Improve query formulation so it targets the relevant official documentation, primary source or original publication where appropriate.
3. Evaluate authority and source class: official documentation/vendor references, primary research papers, standards/government sources, credible secondary analysis and low-quality/tertiary sources.
4. Evaluate freshness: distinguish publication/update dates from event dates, current APIs from archived/experimental versions, and sources that are relevant but stale.
5. Deduplicate repeated/near-identical results and canonicalize URL variants without discarding the exact source URLs needed for attribution.
6. Reduce superficial query rewrites and repeated searches for the same information. Use evidence sufficiency and targeted missing-information searches to stop early.
7. Improve the answer's source selection and uncertainty language; an authoritative source should support the exact API/version claim, not merely share the topic.

### Guardrails and evaluation

- Keep Task 2B focused on the ordinary retrieve route and its web_search tool. Do not redesign verify_claim query strategy or verdict methodology here.
- Do not claim a source is official or current without inspecting its domain and content/date.
- Do not treat Tavily relevance scores alone as proof of authority or truth.
- Keep calls, retries, added model steps and latency bounded. No new provider without owner approval.
- Test the LangGraph SQLite/checkpointer question and current Gemini embedding API/model questions, plus additional current-information queries selected with the owner.
- Report source-authority mix, freshness/date coverage, relevant-primary-source hit rate, duplicate result rate, number of searches/tool calls, answer-source alignment and total latency.

## 8. Task 3 — claim-verification redesign

**Suggested branch:** `feature/claim-verification-redesign`  
**Status:** Planned; do not begin until Task 2A and Task 2B are validated and accepted.

### Existing prototype and observed limitations

The current verify_claim route performs a general Tavily search and an arXiv-targeted search. The current query patterns are broad, and Gemini synthesizes a structured ClaimVerificationResult from returned search records. Task 1 now preserves search traces and maps returned source IDs, including multiple URL forms of one arXiv paper, to canonical source identities.

Task 1 improved traceability, not scientific verification quality. The recent mixed tests showed both an improved, properly inconclusive DKGE result and older cases with generic conclusions, weak secondary sources or no meaningful paper list. A lack of returned papers is not proof that the original claim remains correct. The current flow also does not first inspect the claim's original passage in the active Qdrant corpus.

### Design goals for the redesign

1. Extract the exact claim being checked and preserve its scope, conditions, dataset, model/version, metric and comparison baseline. Do not broaden a narrow claim into a different proposition.
2. Identify the original paper/source and its exact supporting passage or reported result when available. Decide how to use the active Qdrant corpus before or alongside external discovery.
3. Break compound claims into testable subclaims where needed; preserve relationships between them.
4. Search for relevant later work that supports, contradicts, qualifies, reproduces, fails to reproduce or supersedes the original finding. Search coverage should not be limited to arXiv if stronger sources exist elsewhere.
5. Inspect source identity, publication date, version, publication venue/source type and exact supporting passage where available. Distinguish a preprint from a peer-reviewed version and avoid counting URL mirrors as independent papers.
6. Build an evidence matrix that distinguishes supporting, contradictory, qualifying and unrelated evidence, with title, year/date, source URL, study type and a concise evidence summary.
7. Define calibrated verdict semantics with the owner before coding. Candidate states may include supported, contradicted, partially supported/qualified and inconclusive/insufficient evidence; this list is a design proposal, not an already-approved implementation contract.
8. Explain search coverage and limitations. Never infer "still valid" from an empty search result or lack of a directly superseding paper.
9. Ensure every named paper and factual claim maps to the exact evidence record; retain uncertainty where the available source snippets or full text are insufficient.
10. Use live test claims with known supporting, contradictory, qualifying and inconclusive evidence, and inspect the source papers rather than judging only the prose.

### Separation from Task 1 and Task 2

Task 1 supplies traceable source records and audit trails. Task 2A improves Qdrant evidence retrieval; Task 2B improves ordinary Tavily web retrieval. Task 3 redesigns how those sources are discovered, compared and translated into a calibrated claim-verification outcome. Do not retroactively describe the current prototype as satisfying these goals.

## 9. Protected data and non-destructive Git rules

Preserve all existing local and remote state:

- Project .env file and API credentials.
- sessions.json.
- checkpoints.db and its SQLite WAL/SHM files.
- ingestion_jobs.sqlite3 and its SQLite WAL/SHM files.
- embedding_cache/, document_assets/ and visual_cache/.
- Existing Qdrant collections, documents, vectors, payloads and IDs.
- Existing session UUIDs and LangGraph configurable thread_id values.

Never use git clean, git reset --hard, destructive folder deletion or manual Qdrant collection recreation as a shortcut. Before switching branches, inspect git status --short --branch. Prefer git pull --ff-only. If tracked local changes exist, stop and inspect them rather than overwriting them. Do not re-upload already indexed documents merely to test retrieval.

The app is personal-use only and has no authentication/per-user authorization boundary. Do not expose it as a public multi-user service as part of these milestones.

## 10. Handoff checklist for the next chat

1. Read README.md, PROJECT_HANDOFF.md, this document, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, DOCUMENT_INGESTION.md and DOCKER_GUIDE.md.
2. Inspect the current implementation and tests before any future changes. Main-chat streaming is complete and merged through PR #8; do not recreate or reimplement it.
3. First complete the remaining safe local Git synchronization to merge commit `196e19e6f083fb535d05f6f2f138a36248751f45`. Inspect status, fast-forward-only pull `origin main`, and verify exact local/remote SHA equality. Preserve all ignored runtime data.
4. After successful sync, stop development and take the planned break. Do not start Task 2A, Task 2B or Task 3 during this handoff.
5. When the owner later resumes development, start with Task 2A on its own branch. Establish the Qdrant baseline first, including the Meridian bonus question and the relevant evidence/table candidates. Task 2B remains a separate later branch. Task 3 must wait until both Task 2 workstreams are accepted.
6. Use actual graph-state traces, tests and measurable comparisons before modifying retrieval algorithms. Keep documentation synchronized with verified code.

## 11. New-chat starter prompt

Use the following prompt in the new chat:

> You are continuing my PaPEER project. Read README.md, PROJECT_HANDOFF.md, NEXT_PHASE_ROADMAP.md, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, DOCUMENT_INGESTION.md and DOCKER_GUIDE.md. Understand the complete architecture and merged milestones: Part 1 ingestion, Part 2 retrieval/routing, Task 1 citation/graph traceability and Milestone S main-chat streaming (PR #8).
>
> Local project: C:\PaPEER\rag-papeer-project-main. Preserve .env/API credentials, sessions.json, checkpoints.db and WAL/SHM files, ingestion_jobs.sqlite3 and WAL/SHM files, embedding_cache, document_assets, visual_cache, existing session/thread IDs and every Qdrant Cloud collection/data. Never use git clean or git reset --hard. Never re-upload already-indexed documents merely to test.
>
> First verify the local working tree. The latest verified GitHub main merge commit is 196e19e6f083fb535d05f6f2f138a36248751f45. Safely switch to main and fast-forward-only pull origin main, then verify local HEAD equals origin/main. If local tracked/untracked changes exist, stop and inspect rather than discarding them.
>
> Once synchronization is confirmed, stop and let the owner take a break. Do not start another milestone in this handoff. When the owner later explicitly resumes development, begin with Task 2A Qdrant retrieval precision on a separate feature branch. Establish measured baselines before changing retrieval algorithms. Include the new Meridian L3 bonus question: inspect exact Qdrant candidates, source/page/table/row coverage, duplicate/overlapping chunks, missing calculation inputs and answer evidence alignment. Task 2B Tavily quality/efficiency is a separate later branch; use the Meridian test’s unrelated Facebook/SEC records as a relevance/authority diagnostic. Task 3 claim-verification redesign must wait until Task 2A and 2B are accepted.
>
> Use graph-state traces and test results rather than guessing, keep milestones separate, and update documentation only with verified implementation/results.

---

**End of roadmap.** The planned milestones above are not implementation claims. The live repository code and tests remain the source of truth.
