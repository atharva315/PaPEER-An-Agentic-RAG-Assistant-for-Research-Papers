# PaPEER — Next-Phase Roadmap and New-Chat Handoff

**Last updated:** 14 December 2026  
**Repository:** https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers  
**Local project folder:** C:\PaPEER\rag-papeer-project-main  
**Historical local/remote checkpoint:** `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`  
**Main-chat streaming merge commit:** `196e19e6f083fb535d05f6f2f138a36248751f45` (PR #8)  
**Current status:** Task 2 retrieval quality is merged into `main` through [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9), squash commit `28d7c7006bd1c588cad143c1a75cad101abd98a9`. Feature CI passed 76 tests (2 warnings); post-merge `main` CI [run #130](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49327143217) succeeded. The owner reported that local `main` sync and tests passed. Task 3 claim-verification redesign is now active on `feature/claim-verification-redesign`; it is not merged; feature CI run #153 passed 97 tests (2 warnings), and owner local/live validation remains pending.

## 1. Purpose and execution order

This document records the current verified PaPEER repository state, completed milestones, protected data boundaries and the remaining owner acceptance work.

Completed and merged into main: Part 1 ingestion, Part 2 retrieval/routing, Task 1 citation and Graph State traceability, Milestone S main-chat streaming, and Task 2 Qdrant/Tavily retrieval quality (PR #9).

Current work: Task 3 claim-verification redesign is implemented on the dedicated branch feature/claim-verification-redesign. GitHub Actions run #153 passed 97 tests with 2 warnings. The branch is not merged. The next step is for the owner to pull it locally, run the full test suite, and inspect live claim-verification evidence against existing sessions and already-indexed Qdrant data.

Keep Task 3 isolated from ordinary retrieval, document ingestion, streaming and persistence. Merge only after owner acceptance of local and live evidence results.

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

**Status:** Complete and merged into main through PR #9 as squash commit 28d7c7006bd1c588cad143c1a75cad101abd98a9. Post-merge main CI run #130 succeeded. The owner confirmed local main synchronization and the local test suite passed. The previous feature branch is retained as history; do not merge or reapply it.

Task 2 preserved the existing retrieval agent and tool-call limits. Its implemented behavior and regression coverage are recorded below.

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

### 6.4 Validation and merge outcome

The Task 2 feature branch passed CI runs #127 and #128 with 76 tests passed and 2 warnings. PR #9 was squash-merged into main as 28d7c7006bd1c588cad143c1a75cad101abd98a9. Post-merge main CI run #130 succeeded. The owner confirmed the local main branch was synchronized and the local tests passed.

The owner also accepted the live Qdrant Meridian retest and the live strict-web-only Tavily scenario. In the latter, PaPEER used only web results, rejected unrelated entity hits and did not expose the fictional uploaded policy manual or claim that no announcement existed. Task 2 is closed for the agreed scope. Reopen it only if a new defect appears.
## 7. Task 3 — claim-verification redesign

**Active branch:** feature/claim-verification-redesign  
**Base:** Task 2 merge commit 28d7c7006bd1c588cad143c1a75cad101abd98a9  
**Status:** Implementation and regression tests are complete for this iteration. GitHub Actions run #153 passed 97 tests, 2 warnings. The feature branch is not merged; owner local and live validation is still required.

### Diagnosis of the old verifier

The old verifier made only two broad Tavily searches (general web and arXiv) and relied on one structured Gemini synthesis. It did not first retrieve the original claim passage from the active session's Qdrant collection. It could assess short snippets as though they were evidence, did not decompose compound claims into testable subclaims, and lacked explicit evidence relationships for support, contradiction, qualification, reproduction or failed reproduction. Source-ID mapping showed which records had been returned, not whether the cited source contained the claimed passage. A missing search result could also be read as evidence that the claim remained valid. That inference is invalid.

### Current implementation

- A separate claim-verification pipeline in backend/claim_verification.py extracts claim scope, retrieves original-session passages, performs external discovery, validates evidence, builds an evidence matrix and derives a calibrated verdict.
- Structured contracts in backend/models.py cover extracted claim scope, subclaims, per-source evidence assessments and overall assessment.
- Qdrant retrieval is read-only and scoped to the active session ID. The code checks that the existing collection is present before searching. It never creates a missing collection or writes/re-embeds points. A focused second retrieval runs only after a testable claim has been extracted.
- Claim extraction preserves paper identity, dataset, model/method/version, metric, baseline, conditions and time scope where grounded. Generic instructions such as “check whether the paper's central finding is still valid” are not accepted as the claim. A paraphrased claim must preserve numeric anchors and sufficient textual anchors from the quoted original passage. Subclaim IDs are reassigned uniquely and duplicate subclaim text is removed.
- Four focused Tavily Basic searches target the original paper/claim, independent reproduction, contradictory or qualifying evidence, and subsequent work. Results are grouped by DOI/arXiv identity or canonical URL. Ranked results are interleaved across search categories before the ten-source cap, and assessment context interleaves active-session documents with web records.
- A secondary uploaded document that happens to quote the original claim is classified as an unconfirmed original-source candidate unless title or explicit DOI/arXiv identity matches the original paper. It is not counted as the original paper or independent confirmation.
- An evidence record can influence a verdict only when its source ID and subclaim IDs are valid and it contains an exact contiguous 8–35-word quotation from that same source's extracted page text. Search snippets are discovery-only. Original-paper passages establish what the original paper said; they do not independently validate the claim.
- Per-subclaim summaries are deterministic. The final verdict is computed from quote-verified direct evidence, not copied from Gemini's overall verdict. The four outcomes are supported, contradicted, partially supported and inconclusive.
- Source metadata includes dates, source URLs, search-category provenance and a cautious publication/source-type label. Publisher-domain recognition uses exact host/subdomain boundaries, not substring matches.
- Failed extraction, provider errors, missing raw page content, missing Qdrant collection, empty results and lack of a newer paper never establish that a claim is true. No direct verified evidence means inconclusive.

### Regression coverage and CI

The new tests cover active-session Qdrant isolation, original-source retrieval and focused lookup, four Basic search categories, URL/DOI/arXiv mirror grouping, source budget fairness, balanced assessment context, original-source identity and candidate handling, claim scope/numerical anchors, instruction-only claim rejection, unique subclaim IDs, exact source quotes, invalid source/subclaim IDs, snippets without raw content, deterministic subclaim summaries, publisher host boundaries, no-result/provider-failure behavior, and router/answer/audit integration.

GitHub Actions run #153 passed 97 tests with 2 warnings, including Python compilation and parser import smoke checks. The test suite uses mocks; it does not prove that live Gemini/Tavily/Qdrant results are scientifically correct.

### Required owner acceptance

1. Check the Windows working tree before switching branches. If it is dirty, inspect and protect those changes.
2. Fetch and check out feature/claim-verification-redesign without force-resetting or deleting local data.
3. Run the full local test suite using uv run --no-sync pytest -q tests/.
4. Start the app with existing credentials and sessions. Do not re-upload already-indexed documents.
5. Test claims with known supporting, contradictory, qualifying and inconclusive evidence. For each, inspect the actual Graph State fields: claim_scope, claim_evidence_matrix, claim_subclaim_outcomes, claim_coverage, verification_trace, citation_manifest and turn_audit.
6. Open the source URLs and manually check exact quoted passages, original-paper identity, publication/version status, study design and comparability of conditions.
7. Confirm an empty search remains inconclusive, active-session data isolation is preserved, existing checkpoints and Qdrant contents remain intact, and latency is acceptable.

### Known limitations

An exact quotation proves only that the quoted words occur in the returned source text; it does not prove that the quotation semantically entails Gemini's proposed relationship. Gemini still proposes source relationships and study comparability. High-impact claims therefore require human inspection of source passages and study conditions. Tavily search is not exhaustive, publication metadata can be incomplete, and distinct mirrors without shared identifiers may not always be deduplicated. This is a research-assistance workflow, not a substitute for domain-expert judgement.

Task 1 provides source traceability; Task 2 improves ordinary Qdrant/Tavily retrieval; Task 3 improves claim-verification methodology. Keep those responsibilities separate.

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

## 9. Handoff checklist

1. Task 2 is complete and merged to main through PR #9. Do not reapply that branch.
2. Task 3 is active on feature/claim-verification-redesign and has passed GitHub Actions run #153 (97 tests passed, 2 warnings).
3. The owner must pull Task 3 into the Windows checkout only after checking for local changes. Preserve credentials, session files, SQLite databases/WAL/SHM, caches, document assets and all Qdrant data.
4. Run the full local test suite and inspect live Graph State/source evidence for known supporting, contradictory, qualifying and inconclusive claims.
5. Do not merge Task 3 to main until the owner accepts both local automated tests and live source evidence.
6. Keep README.md, PROJECT_HANDOFF.md, this roadmap and CLAIM_VERIFICATION_DESIGN.md synchronized with the actual verified branch state.

## 10. New-chat starter prompt

Use the following prompt in the new chat:

> Continue my PaPEER project. Read README.md, PROJECT_HANDOFF.md, NEXT_PHASE_ROADMAP.md, CLAIM_VERIFICATION_DESIGN.md, DOCUMENT_INGESTION.md, DOCKER_GUIDE.md, RETRIEVAL_ANSWER_QUALITY.md and CITATION_GRAPH_STATE_TRACEABILITY.md. Understand the merged milestones and current GitHub baseline.
>
> Local project folder: C:\PaPEER\rag-papeer-project-main. Preserve .env/API credentials, sessions.json, checkpoints.db and WAL/SHM files, ingestion_jobs.sqlite3 and WAL/SHM files, embedding_cache, document_assets, visual_cache, session/thread IDs and every Qdrant Cloud collection and its vectors/payloads/point IDs. Never use git clean or git reset --hard. Never re-upload already-indexed documents just to test.
>
> Task 2 is complete and merged into main through PR #9. Accepted main SHA: 28d7c7006bd1c588cad143c1a75cad101abd98a9. The owner already synchronized local main and confirmed the local test suite passed after that merge.
>
> Task 3 is on feature/claim-verification-redesign. Its latest verified code/test run is GitHub Actions #153: 97 passed, 2 warnings. Main is untouched. Check the current remote feature head before pulling; documentation-only commits may follow the CI-tested code commit.
>
> First inspect git status --short --branch. If tracked/untracked changes exist, stop and inspect; do not discard or stash blindly. Fetch origin. If the local feature branch does not exist, create a tracking branch from origin/feature/claim-verification-redesign. If it already exists, switch to it and use git pull --ff-only origin feature/claim-verification-redesign. Do not force-reset.
>
> Run uv run --no-sync pytest -q tests/. Then test live claim verification with already indexed documents and existing session IDs. Inspect claim_scope, claim_evidence_matrix, claim_subclaim_outcomes, claim_coverage, verification_trace, citation_manifest and turn_audit. Test known support, contradiction, qualification and inconclusive cases. Inspect exact source quotes, source identity, publication type/version, study design and comparable conditions. Do not rely only on polished answer text.
>
> Do not merge to main until the owner explicitly accepts local and live results. No Qdrant reset, data deletion, re-ingestion or session/checkpoint migration is authorized. Keep the semantic-entailment limitation visible: quote matching proves provenance, not that the relationship interpretation is correct.

---

**End of roadmap.** The planned milestones above are not implementation claims. The live repository code and tests remain the source of truth.


### Task 3 implementation progress (feature branch)

The Task 3 implementation is active on feature/claim-verification-redesign, based on main commit 28d7c7006bd1c588cad143c1a75cad101abd98a9. Code is in backend/claim_verification.py; structured schemas are in backend/models.py; routing, answer formatting and audit integration are in backend/rag_graph.py.

The current implementation and tests cover:
- Two structured Gemini stages: claim/scope extraction followed by source-by-source evidence assessment. Python calculates the final verdict from validated direct evidence.
- Read-only Qdrant retrieval from the active session's existing collection, with an existence guard and optional focused follow-up query.
- Instruction-only claim rejection; numerical/text anchors for paraphrased claims; normalized, unique subclaim IDs.
- Four focused Tavily Basic searches, round-robin result selection across search types, DOI/arXiv/canonical URL grouping and balanced document/web assessment context.
- Identity-matched original-source classification and a separate unconfirmed candidate state for quotes found in secondary uploaded documents.
- Valid source IDs, known subclaim IDs and exact 8–35-word same-source quotations required before evidence can affect the verdict.
- Deterministic subclaim summary wording, cautious publication-source type labelling and four calibrated verdicts.
- Empty/failed searches, missing content, failed extraction and missing Qdrant collection do not prove that an original claim remains true.

GitHub Actions run #153 passed 97 tests with 2 warnings. The latest code/test CI SHA was 67488301cfe12c0e07f569338e07df3abadaefb4. Documentation updates follow that code/test run. The owner must now pull the feature branch locally, run the full tests and perform live validation against the existing Gemini/Tavily/Qdrant setup. No Task 3 PR or merge has been created. Main remains unchanged.

