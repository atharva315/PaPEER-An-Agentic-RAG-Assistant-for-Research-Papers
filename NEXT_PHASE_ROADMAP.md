# PaPEER — Next-Phase Roadmap and New-Chat Handoff

**Last updated:** 14 December 2026  
**Repository:** https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers  
**Local project folder:** C:\PaPEER\rag-papeer-project-main  
**Historical local/remote checkpoint:** `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`  
**Main-chat streaming merge commit:** `196e19e6f083fb535d05f6f2f138a36248751f45` (PR #8)  
**Current status:** Task 2 is complete and merged into `main` through PR #9 at `28d7c7006bd1c588cad143c1a75cad101abd98a9`; feature CI passed 76 tests (2 warnings), post-merge main CI #130 succeeded, and the owner confirmed local main synchronization and passing local tests. Task 3 is implemented on `feature/claim-verification-redesign`. Its latest code/test run #175 passed **111 tests (2 warnings)** at `2a27ec414cd14e844b536c073292b555c7b1dd71`; two later commits only updated the Task 3 design document. Owner local/live acceptance remains pending; no Task 3 PR or merge exists. Fetch current refs and inspect exact ancestry before integrating `main`'s documentation follow-ups.

## 1. Purpose and execution order

This document transfers the complete current position of PaPEER into a fresh development chat. It records completed and merged milestones, the latest local streaming check, the remaining Git synchronization step, and the ordered future improvement plan.

The next work must follow this order:

1. **Task 2 — combined Qdrant + ordinary Tavily retrieval improvement:** complete and merged into `main` through PR #9 (`28d7c7006bd1c588cad143c1a75cad101abd98a9`). Do not reapply the Task 2 branch.
2. **Task 3 — claim-verification redesign:** active on `feature/claim-verification-redesign`; inspect the current branch head, validate its post-CI changes, rerun full CI and complete owner local/live acceptance before any merge.

Keep Task 3 separate from ordinary retrieval and ingestion. Do not change unrelated retrieval or persistence behavior while validating the claim-verification work.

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

After PR #8, GitHub `main` was verified at `196e19e6f083fb535d05f6f2f138a36248751f45`. The owner subsequently reported completing the local `main` sync before the planned break. This chat cannot inspect the Windows working tree directly. The current feature branch must now be fetched locally after a clean-tree check; do not merge to `main` until local testing and owner acceptance. Preserve all local runtime data.

## 3. Latest Task 1 live retest — five mixed questions

The owner reviewed the generated answers together with the full LangGraph state and audit output. The five latest test cases covered Qdrant document retrieval, Tavily web retrieval, claim verification and direct answering.

| Test | Route and observed result | Interpretation / remaining follow-up |
|---|---|---|
| Meridian performance bonus | Qdrant retrieval. The final result was correct: ₹1,72,800. The source manifest no longer emitted duplicate source entries for the same page-6 bonus table location. | Task 1 source grouping worked. Continue watching candidate-level duplicate/redundant retrieval in Task 2; source-manifest deduplication does not itself guarantee optimal Qdrant ranking. |
| DKGE entity/relation contexts and paths | Qdrant retrieval. One source ID, [S1], represented the same ArXiv HTML paper with seven contributing chunk indexes. | Source grouping and chunk-index traceability worked. Some explanatory repetition remained in the answer; answer concision and retrieval evidence selection can be reviewed in Task 2, without treating this as a Task 1 blocker. |
| LangGraph SQLite persistence/checkpointer/thread_id | Tavily retrieval. The audit captured two searches, including a targeted official-documentation query, and the answer/source records mapped. The answer still included weak/tertiary material and a questionable constructor claim. | Traceability is working, but the answer demonstrates Task 2 work: prefer authoritative/official sources, distinguish supported API statements from uncertain claims, and avoid weak sources dominating the synthesis. |
| Verify the DKGE paper claim about longer relation paths | verify_claim. Four unique web/paper source records were retained, the original arXiv paper identity was canonicalized across URL variants, and all emitted source IDs mapped. The verdict was inconclusive rather than claiming the original finding was proved. | Task 1 traceability worked. The search coverage, primary-paper inspection and evidence-comparison method remain Task 3. |
| Explain softmax | direct_answer. No retrieval calls or citation manifest were used; the answer and numerical example were appropriate. | The direct-answer path remains a no-retrieval path; streamed direct-answer text is covered by mocked and compiled-graph/SQLite CI. |
| Meridian L3 bonus + official update check (streaming acceptance) | Owner confirmed progressive output. The final response mapped three manual records: formula/section and the L3 target/multiplier tables (pages 6 and 14); it also returned three Tavily records—one Facebook post about Meridian Health Services and two SEC exhibits for unrelated agreements. | Main-chat streaming is visibly working on a mixed Qdrant+Tavily turn. Task 2 baseline: confirm which formula and table rows/chunks are candidates, whether the required CTC/rating/company multiplier values exist, whether the final answer identifies missing inputs, and why unrelated web records appear. Do not treat the unrelated web records or absence of an official result as proof that no Meridian Arcworks policy update exists. |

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
- The merged `main` baseline used dense similarity search with bounded client-side title filtering. The Task 2 feature branch adds native BM25 text prefetch on the existing `page_content` payload and RRF fusion, while retaining bounded title filtering.
- Evidence is deduplicated and bounded before the final answer, with source labels and a deterministic source map.

Part 2 is implemented and merged. Task 2 is the focused retrieval-quality improvement currently in progress; do not rewrite the entire Part 2 architecture without identifying a concrete failure in the trace.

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

This confirms visible streaming for a mixed retrieval turn; it is not a broad accuracy benchmark. The result is a combined Task 2 baseline: inspect policy/table evidence coverage, candidate redundancy, calculation-input completeness, and why unrelated web candidates appeared. An irrelevant/empty result set must not be interpreted as proof that no official update exists.

### Local synchronization pending

GitHub `main` was verified at merge commit `196e19e6f083fb535d05f6f2f138a36248751f45`. The owner subsequently reported completing the local `main` synchronization. The current development branch is `feature/task-2-retrieval-quality`; it must be fetched and tested locally before any merge. This chat cannot access the Windows checkout directly.

## 6. Task 2 — Qdrant and ordinary Tavily retrieval quality

**Branch:** `feature/task-2-retrieval-quality`  
**Status:** Complete and merged into `main` through [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9), squash commit `28d7c7006bd1c588cad143c1a75cad101abd98a9`. Feature CI passed 76 tests (2 warnings); post-merge main CI run #130 succeeded; owner confirmed local main synchronization and passing local tests.

Task 2 combines the two retrieval workstreams. The branch keeps the existing retrieval agent, three-tool-call ceiling, Gemini model and embedding model. It improves how Qdrant and the ordinary Tavily tool return evidence. It does not modify claim verification.

### 6.1 Qdrant target architecture

`Dense vector prefetch + native BM25 text prefetch → Qdrant RRF fusion → existing deduplication/relevance/evidence selection`

- Keep Gemini `gemini-embedding-001`, its 3,072-dimensional vectors, retrieval task types, cache namespace, cosine metric and default dense vector.
- Add Qdrant-native BM25 scoring on the existing LangChain `page_content` payload field. Qdrant creates a full-text index with BM25 scoring enabled and computes keyword scores from text already stored in payloads.
- Execute dense and BM25 prefetches in a single Qdrant Query API request and combine rankings with `Fusion.RRF`.
- Keep the current `k` response limit. Use a bounded candidate pool of 12–40 for session-wide queries and 24–60 for named-document queries; apply exact source-title matching locally after RRF.
- When the agent supplies `source_title`, apply exact `metadata.title` matching as a bounded client-side post-filter after RRF. Do not send unindexed metadata filters to Qdrant Cloud strict mode and do not add a persistent `metadata.title` index.
- Keep the existing `_dedupe_docs`, relevance evaluator and evidence-preview path after retrieval. Do not add ColBERT, a cross-encoder, a second LLM reranker, or another embedding provider.

### 6.2 Native BM25 index and protected data

- The BM25 index is created lazily, once per active Qdrant session collection, on the first retrieval.
- Existing `page_content` payloads are indexed in place. Do not recreate collections, re-upload documents, regenerate dense vectors, change point IDs, or change the ingestion pipeline.
- The branch checks the Qdrant server version before creating the index. Native text-query/BM25 support requires server API 1.20.0 or newer. If the connected cluster is older or the payload field has an incompatible existing index, retrieval fails with an explicit compatibility error rather than deleting/replacing data or silently falling back to dense-only results. If a text index already exists without BM25 scoring, its tokenizer and other settings are preserved while BM25 scoring is enabled; if those settings cannot be read safely, the index is not rebuilt with guessed defaults.
- The first retrieval against a previously unindexed session collection includes the one-time index-build operation and additional text-index storage. Subsequent searches reuse it; no second embedding model is invoked.
- The owner's live Meridian retest confirmed Qdrant Cloud server version 1.20.3, Dense + native BM25 + RRF, existing BM25 index reuse and bounded client-side source-title filtering. The formula, L3 target and rating multiplier were returned with correct citations. Some unrelated chunks remain in the source manifest, but they are not cited in the answer; do not continue Qdrant ranking work unless a new defect appears.
- The returned-chunk metadata and Graph turn audit expose strategy, RRF, server version, BM25 index-created/reused status, candidate limits, source-filter mode and RRF scores.

### 6.3 Ordinary Tavily retrieval

- Keep Tavily and the existing Basic search mode, agent-selected result limit and graph call ceiling.
- Improve the retrieval-agent instructions: formulate entity-specific and version-specific queries; prefer primary/official sources where appropriate; use `site:` only when the domain is known; disambiguate similarly named organizations/products; inspect returned content rather than trusting keyword overlap.
- Preserve Tavily's returned order and score. Expose the score to the agent as a relevance hint, never as proof of truth or source authority. Do not introduce an arbitrary score threshold or custom score reranker.
- Retain the exact original URL for citations; separately compute a canonical URL for deduplication (tracking parameters, host casing, optional `www.`, trailing slash and fragment normalization).
- Deduplicate within one Tavily response and against Tavily pages already retrieved earlier in the same user turn.
- Preserve available publication date and domain in evidence metadata/previews.
- For a named entity, pass `entity_name` (the shortest distinctive exact name) to the Tavily tool. Accept result evidence only when that entity is found in the title, content or URL; a shared generic word is insufficient.
- Keep mismatched results in Graph State as diagnostic-only records for canonical-URL deduplication across retries, but remove them before relevance checks, answer context and citation manifests.
- Record `entity_name`, match status/method, domain and publication date in the tool/citation trace. Show excluded-hit counts and titles/domains in the tool feedback so the agent can refine its query without treating them as evidence.
- Enforce explicit web-only requests structurally: deterministic source-mode detection bypasses the mixed router, a dedicated model is bound only to `web_search`, and a separate `ToolNode([web_search])` prevents Qdrant calls. Preserve this mode and the three-call budget through query rewriting. If no relevant web evidence survives, suppress document evidence/source maps and state that the returned web results did not establish an update; do not claim that no update exists.
- The previous Meridian query's three unrelated Facebook/SEC hits are captured in `tests/fixtures/tavily_entity_mismatch_results.json`; expected accepted count is zero.
- Do not enable Advanced search by default, fetch full page content for every result, add another provider, or add another LLM call.

### 6.4 Task 2 validation and owner workflow

The feature branch passed CI in run [#127](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49319015721): **76 tests passed, 2 warnings**, including:
- Qdrant server-version and existing-index compatibility guards.
- Reuse of an existing compatible BM25 index.
- Dense + BM25 prefetch, RRF fusion, metadata reconstruction and bounded client-side source-title filtering.
- Tavily Basic mode, exact URL retention, canonical deduplication within and across searches, entity-mismatch rejection, matched-result provenance, rejected-URL deduplication across retries, content checks and source metadata in evidence previews.
- Explicit web-only regression checks: a loaded document must not cause Qdrant retrieval; the model and ToolNode must expose only Tavily; the source mode and three-call budget must survive a rewrite; and a no-evidence answer must not cite or disclose uploaded-document sources.
- Existing ingestion, retrieval, streaming, graph and citation tests.

Task 2 was accepted and merged through PR #9. Its implementation branch is historical; do not reapply it. The live validation cases recorded below are retained as historical test guidance. The next active milestone is Task 3.
1. Meridian L3 bonus/manual question (tables, percentages, exact rows, document scope and missing numeric inputs).
2. DKGE paper questions (technical terms, concepts and multi-chunk evidence).
3. A specific exact-name/identifier/value question.
4. A multi-document session with one explicitly named source.
5. An ordinary Tavily current-information question that previously surfaced weak or unrelated sources.
6. A mixed Qdrant + Tavily question. For Tavily, explicitly ask for a recent update about a named entity and inspect that `entity_name` is populated, unrelated hits are excluded, official-source matches are retained, and excluded URLs are not repeated on follow-up searches.
7. A strict live-web-only request while the fictional Meridian Arcworks manual is loaded. Confirm the trace records `web_only_mode=true`, calls `web_search` only, contains no `retrieve_from_vectorstore` call, emits no policy-manual citation/source map when no relevant web result exists, and does not treat a failed search as proof that no announcement exists.

Inspect Graph State/audit and actual result metadata, not just polished answers. Confirm the Qdrant cluster accepts the one-time BM25 index creation, retrieved candidates preserve page/table metadata, repeated URLs are suppressed, sources are relevant, citations resolve, and the app still restores existing sessions. Record latency and any one-time first-search index delay.

Task 2 has been accepted and merged into `main`. Continue to Task 3 using the accepted main baseline.

## 7. Task 3 — claim-verification redesign

**Branch:** `feature/claim-verification-redesign`  
**Status:** Implementation present; latest code/test CI run #175 passed 111 tests (2 warnings) at `2a27ec414cd14e844b536c073292b555c7b1dd71`. Owner local/live acceptance is pending; no PR/merge exists. Current `main` has received documentation-only follow-ups since the Task 3 branch point; inspect exact ancestry after fetching, integrate them safely, then rerun CI.

### Original prototype and the problems Task 3 addresses

The current verify_claim route performs a general Tavily search and an arXiv-targeted search. The current query patterns are broad, and Gemini synthesizes a structured ClaimVerificationResult from returned search records. Task 1 now preserves search traces and maps returned source IDs, including multiple URL forms of one arXiv paper, to canonical source identities.

Task 1 improved traceability, not scientific verification quality. The recent mixed tests showed both an improved, properly inconclusive DKGE result and older cases with generic conclusions, weak secondary sources or no meaningful paper list. A lack of returned papers is not proof that the original claim remains correct. The current flow also does not first inspect the claim's original passage in the active Qdrant corpus.

### Implemented Task 3 design

The current feature branch implements the claim-verification redesign in `backend/claim_verification.py`, with contracts in `backend/models.py` and the `verify_claim` graph integration in `backend/rag_graph.py`.

- Retrieves original passages from the active session's existing Qdrant collection. A missing collection is recorded as skipped; it is not created and no points are written.
- Extracts a source-grounded proposition, original-paper identity and important scope fields; rejects a generic instruction masquerading as the claim and conservatively falls back to the parent claim when a decomposition drops scope anchors.
- Runs four focused Tavily Basic searches for original/exact claim, independent reproduction, contradictory/qualifying evidence, and subsequent work. Canonicalizes DOI/arXiv/URL identities and preserves query coverage and dates as reported metadata.
- Requires known evidence IDs, valid subclaim mapping and exact 8–35-word quotations from the same returned source text. Snippets without raw page content cannot determine a verdict; reviews, secondary summaries and unknown study designs are context only.
- Derives supported, contradicted, partially supported and inconclusive outcomes in Python. Empty searches, missing source text and provider failures never prove the original claim remains valid.
- **Compound-claim handling:** one source can support one subclaim and contradict or qualify another. Identical duplicate source/subclaim assessments are deduplicated. Conflicting quote-verified classifications for the same source/subclaim are labelled ambiguous and excluded from the verdict. Coverage distinguishes unique evidence sources from eligible source/subclaim assessment rows.
- Preserves evidence matrix, citation manifests, source IDs/URLs, query coverage, verification traces and per-turn graph audit without persisting full raw page text in the checkpoint.

The latest code/test CI run #175 passed 111 tests (2 warnings). It covers mocked behavior only; live source accuracy, publication status, study comparability, session isolation and latency still require owner acceptance against existing runtime data.

### Local acceptance gate

Use the Windows checkout at `C:\\PaPEER\\rag-papeer-project-main`. First inspect `git status --short --branch`, fetch latest refs, and protect `.env`, `sessions.json`, SQLite databases and WAL/SHM files, caches, extracted assets, existing session/thread IDs and all Qdrant collections. Integrate main's documentation follow-ups safely, then run `uv run --no-sync pytest -q tests/`. Use existing sessions and already indexed documents to test one known supporting, contradictory, qualifying and inconclusive claim. Inspect the cited source pages and full Graph State. Do not re-upload documents or merge until the owner accepts the results.

### Separation from Task 1 and Task 2

Task 1 supplies traceable source records and audit trails. Task 2 improves Qdrant and ordinary Tavily evidence retrieval. Task 3 separately redesigns how evidence is discovered, compared and translated into a calibrated claim-verification outcome. Do not retroactively describe the current verification prototype as satisfying those goals.

## 8. Protected data and non-destructive Git rules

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

## 9. Handoff checklist for the next chat

1. Read README.md, PROJECT_HANDOFF.md, this document, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, DOCUMENT_INGESTION.md and DOCKER_GUIDE.md.
2. Inspect the current implementation and tests before any future changes. Main-chat streaming is complete and merged through PR #8; do not recreate or reimplement it.
3. First complete the remaining safe local Git synchronization to merge commit `196e19e6f083fb535d05f6f2f138a36248751f45`. Inspect status, fast-forward-only pull `origin main`, and verify exact local/remote SHA equality. Preserve all ignored runtime data.
4. Task 2 is complete and merged through PR #9; do not reapply its feature branch.
5. Task 3 is active on `feature/claim-verification-redesign`. Inspect the current remote head (not just the prior CI commit), fetch it safely after checking the working tree, run the full local suite and perform the live claim/source acceptance cases in Section 7. Do not merge until the owner accepts the latest CI and local evidence.
6. Use actual graph-state traces, tests and measurable comparisons before modifying retrieval algorithms. Keep documentation synchronized with verified code.

## 10. New-chat starter prompt

Use the following prompt in the new chat:

> You are continuing my PaPEER project. Read README.md, PROJECT_HANDOFF.md, NEXT_PHASE_ROADMAP.md, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, DOCUMENT_INGESTION.md and DOCKER_GUIDE.md. Understand the complete architecture and merged milestones: Part 1 ingestion, Part 2 retrieval/routing, Task 1 citation/graph traceability and Milestone S main-chat streaming (PR #8).
>
> Local project: C:\PaPEER\rag-papeer-project-main. Preserve .env/API credentials, sessions.json, checkpoints.db and WAL/SHM files, ingestion_jobs.sqlite3 and WAL/SHM files, embedding_cache, document_assets, visual_cache, existing session/thread IDs and every Qdrant Cloud collection/data. Never use git clean or git reset --hard. Never re-upload already-indexed documents merely to test.
>
> First verify the local working tree. The latest verified GitHub main merge commit is 196e19e6f083fb535d05f6f2f138a36248751f45. Safely switch to main and fast-forward-only pull origin main, then verify local HEAD equals origin/main. If local tracked/untracked changes exist, stop and inspect rather than discarding them.
>
> Task 2 is complete and merged into main through PR #9 at `28d7c7006bd1c588cad143c1a75cad101abd98a9`; do not reapply it. Task 3 is implemented on `feature/claim-verification-redesign`. Latest code/test CI run #175 passed 111 tests (2 warnings) at `2a27ec414cd14e844b536c073292b555c7b1dd71`; later feature commits only updated the design document. Current `main` has documentation-only follow-ups since the Task 3 branch point. Fetch refs, inspect exact ancestry, integrate them safely, rerun CI, then proceed to owner local/live validation. Preserve all local runtime files, existing session/thread IDs and all Qdrant data. Check `git status --short --branch` before switching or pulling. Run the full test suite and test known supporting, contradictory, qualifying and inconclusive claims against existing sessions without re-uploading documents. Inspect exact source-page quotes, paper identity, date/version/status, study design and comparability. Do not merge until the owner accepts current-head CI and live local results. Never interpret quote occurrence as proof of semantic entailment.
>
> Use graph-state traces and test results rather than guessing, keep milestones separate, and update documentation only with verified implementation/results.

---

**End of roadmap.** The planned milestones above are not implementation claims. The live repository code and tests remain the source of truth.


## 11. Current Task 3 branch checkpoint (14 December 2026)

- Repository `main`: `28d7c7006bd1c588cad143c1a75cad101abd98a9` (Task 2 PR #9 merge).
- Feature branch: `feature/claim-verification-redesign`, latest remote head `88cb5251327c39f3a047febead5dc2f6e0acff8f`.
- Merge base with `main`: Task 2 merge `28d7c7006bd1c588cad143c1a75cad101abd98a9`. `main` has received documentation-only follow-ups in README, project handoff and roadmap since the Task 3 branch point; fetch current refs and calculate exact ancestry at sync time.
- Latest code/test CI run #175 passed 111 tests, 2 warnings, at `2a27ec414cd14e844b536c073292b555c7b1dd71`. Subsequent feature commits only updated `CLAIM_VERIFICATION_DESIGN.md`. This supersedes the older 97/108-test runs.
- Before PR creation, safely integrate the three documentation-only commits from updated `main` and rerun CI on the resulting feature head. Preserve runtime files and avoid destructive resets.
- The latest code is documented in `CLAIM_VERIFICATION_DESIGN.md`. It requires owner local/live validation with existing sessions before a PR is opened or merged.
