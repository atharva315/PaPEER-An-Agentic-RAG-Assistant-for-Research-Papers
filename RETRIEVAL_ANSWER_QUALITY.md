# PaPEER — Retrieval and Answer Quality

**Status:** Merged into `main` through [PR #4](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/4).  
**Merge commit:** `f7b78e52ff5d5e5cfb10f1ca1141389e11f2dfbe`  
**Feature head:** `84857a10bf89db1205abc6518ce64b47cddbdb94`  
**Original baseline:** `ed8e8fe1633acc6b9aee6e5b15ba417eb1f0b62c`  
**Scope:** Part 2 of the PaPEER improvement roadmap. This document describes the merged implementation and its observed limitations, not a live-service accuracy guarantee.

## 1. Problem being addressed

The baseline retrieval workflow had several interacting weaknesses:

1. Router instructions focused on research papers and could send document-specific questions to `direct_answer`.
2. The retrieval model was bound with `tool_choice="any"`, forcing a tool call on every agent response. It could not naturally stop after obtaining sufficient evidence.
3. Qdrant and Tavily tool messages reported only counts, while actual document content was stored in `RAGState.retrieved_docs`. The next agent prompt did not show the evidence it had just collected.
4. Every invocation of the retrieval agent received the accumulated conversation history rather than only the current user turn.
5. Qdrant search had no optional source-title scope, and existing collections cannot be assumed to have a payload index on `metadata.title`.
6. Relevance checking inspected only the first three chunks and only 300 characters from each.
7. Query rewriting cleared the first retrieval cycle's collected documents.
8. Final answer generation used a minimal context-and-question prompt and did not explicitly require evidence citations, precise table values, amendment precedence or missing-input handling.

## 2. Updated question path

The router receives:
- The original user question.
- The list of document titles already loaded in the active chat.

The router is instructed to use:
- `retrieve` for document-specific, paper-specific, company/policy-specific and current-information questions.
- `verify_claim` only for explicit requests to assess whether a research claim has been superseded or challenged.
- `direct_answer` for stable general knowledge clearly independent of the uploaded documents.

The retrieval agent still chooses between the existing Qdrant and Tavily tools. The router does not choose a specific retrieval tool.

## 3. Evidence-aware retrieval agent

### Automatic stopping

The retrieval model now uses `tool_choice="auto"`. This is important because it allows the model to return without another tool call once it has inspected the evidence. The graph still has the existing hard ceiling of three sequential tool calls per retrieval cycle, and only one tool call is retained from each model response.

### Current-turn context

The agent prompt contains the active user turn and its tool exchanges. Earlier user/assistant turns are excluded from the retrieval model input to reduce irrelevant history and prompt growth. The user's original question remains available separately in graph state.

### Tool evidence previews

Qdrant and Tavily results are still stored in `retrieved_docs`. Tool messages now additionally include a bounded preview containing:
- Source/document title.
- Source URL or source name.
- Page number, when present.
- Element type, when present.
- A short content excerpt.

The preview is limited to five documents and 750 characters per document for the agent's tool feedback. This is sufficient for a follow-up tool-selection decision without sending every retrieved chunk back into the agent prompt.

## 4. Source-aware Qdrant search

`vector_store.search()` accepts an optional `source_title`. The tool validates a selected title against the active chat's loaded-document list, then applies an exact match against returned LangChain document metadata.

**Why client-side filtering:** Existing Qdrant collections may not have a payload index on `metadata.title`. The first live test exposed this: a server-side metadata filter returned HTTP 400 because the required keyword payload index was absent. We will not create or migrate payload indexes for this improvement.

When a title is supplied, the code performs one ordinary session-wide similarity search with bounded candidate over-fetch: `min(max(k * 6, 24), 60)`. It then retains only records whose `metadata.title` exactly equals the requested title and returns at most `k` records. This avoids a second API request and does not require a collection update.

When exactly one document is loaded in the chat, that title is automatically used. When multiple documents are loaded, the agent can select an exact title when the question clearly refers to one; otherwise, retrieval remains session-wide.

If a source-scoped candidate search produces no matches, the tool response tells the agent to try one session-wide search without the title. Because this is bounded over-fetch, source-scoped retrieval can return fewer than `k` records when the requested source is not represented in the candidate set. This trade-off should be evaluated in local multi-document tests.

This approach does not change:
- Existing Qdrant collection names.
- Vector dimensions or distance metric.
- Payload schemas or indexes.
- Stored vectors or payloads.
- Deterministic document/point IDs.
- Session isolation.

## 5. Relevance assessment and rewriting

The relevance node:
- Uses the original user question, not the rewritten retrieval phrase.
- Deduplicates chunks while preserving page and element distinctions.
- Inspects up to eight evidence previews, with up to 850 characters per document.
- Asks whether the evidence supports the requested facts, not merely whether it shares the topic.
- Persists the evaluator's reason as `relevance_reason` for graph-state inspection.

The existing one-rewrite limit remains unchanged. The rewrite prompt receives both the original question and previous retrieval phrase. Useful first-pass documents are preserved so that the second retrieval cycle can supplement rather than discard prior evidence.

## 6. Grounded answer generation

For the `retrieve` route, final answer generation:
- Uses `original_query` rather than the internal rewritten retrieval query.
- Deduplicates and formats up to twelve retrieved records.
- Labels each record `[S1]`, `[S2]`, etc., with title, source, page and element type where available.
- Asks Gemini to cite supported factual statements using those source IDs.
- Requires exact numbers, units, table labels and technical terminology to be preserved.
- Instructs the model to resolve dated amendments by effective date, identify absent inputs and avoid inventing unsupported values.
- Tells the model not to replace paper-specific equations or architecture descriptions with generic textbook explanations.

The existing final-answer model call is reused. No extra LLM call or separate reranking service was added.

The direct-answer route remains a direct general-knowledge path. Claim verification still uses the existing Tavily general and ArXiv-targeted searches. The `/btw` side channel is unchanged.

## 7. Latency and complexity choices

The changes are intentionally bounded:
- No new provider or external API.
- No additional LLM call in the successful retrieval path.
- The agent may now stop before three tool calls rather than being forced to call a tool each time.
- Tool evidence previews have explicit document and character limits.
- Relevance inspection is bounded to eight previews and remains one existing Gemini call.
- Final answer context is bounded to twelve records, with 1,800 characters per record.
- Source-title scoping uses one normal Qdrant similarity search with bounded over-fetch (24–60 candidates) and local metadata filtering; no payload index creation, collection update or second Qdrant request is required.

A reranker, hybrid lexical index and a separate question-decomposition model were deliberately deferred. They would add complexity, infrastructure or latency before the current feedback loop has been validated.

## 8. Graph-state diagnostics

The Streamlit graph-state serializer now retains longer previews:
- Tool and assistant message content: up to 1,200 characters.
- Retrieved document content: up to 1,000 characters, together with the original metadata.

The retrieval tool messages contain additional source/page/type details, allowing the owner to compare the actual evidence returned with the final answer.

## 9. Tests

`tests/test_rag_graph.py` covers:
- Router context includes the original question and active document titles.
- Retrieval agent sees current-turn tool evidence but not old chat history.
- Automatic tool choice is configured.
- Evidence previews include metadata and later candidates.
- Relevance assessment considers more than the first three chunks and uses the original question.
- Query rewrite retains first-pass evidence.
- Final answer context uses the original question and source/page labels.
- Source-title scoping performs one Qdrant similarity search and exact client-side metadata filtering without requiring a Qdrant payload index.
- Session-wide retrieval remains unchanged when no title is requested.
- A source-scoped request with no title-matching candidate returns an empty result and instructs the agent to try one unscoped session-wide search.

All new tests use mocks. They do not call live Gemini, Tavily or Qdrant services. The GitHub Actions workflow runs these tests alongside the existing parser and indexing tests.

## 10. Protected architecture and data

The feature branch does not alter or migrate:
- `.env` or API credentials.
- `sessions.json`.
- `checkpoints.db` or LangGraph thread IDs.
- `ingestion_jobs.sqlite3`.
- Existing Qdrant collections, vectors, dimensions or payloads.
- `embedding_cache/`, `document_assets/` or `visual_cache/`.
- The document ingestion and deterministic indexing pipeline.

The branch should be pulled as a normal Git fast-forward where possible, with the local working tree checked first. Do not reset or clean runtime files. Use the same configured Qdrant cluster to preserve access to existing session collections.

## 11. Validation status and remaining limitations

Automated tests and a successful GitHub Actions run establish mocked/code-path correctness only. They do not prove live model routing quality, Tavily result quality, source-title candidate coverage against the owner's existing multi-document collection, citation faithfulness or latency under real usage.

The owner performed local Streamlit validation using existing documents and sessions. A Meridian performance-bonus question returned the expected ₹1,72,800 calculation after replacing the unsupported Qdrant server-side title filter with bounded client-side filtering. A subsequent 15-question mixed test showed generally useful direct answers and ordinary Qdrant document Q&A, but exposed the weaknesses recorded below.

## 12. Post-merge functional findings and next work

- **Direct answers:** The five intended direct-answer questions were routed to direct generation and were generally useful. At least one factual terminology issue remained in the SQL isolation explanation.
- **Qdrant:** Meridian and DKGE questions generally returned relevant passages. The graph trace showed near-duplicate formatted/flattened table chunks and repeat retrieval of the same source/page.
- **Tavily baseline:** The Gemini embedding-model answer mixed official documentation with outdated/experimental entries. The LangGraph SQLite answer relied on third-party material despite an official reference being preferable.
- **Tavily named-entity failure (live trace, 14 December 2026):** Query `Meridian Arcworks policy manual performance bonus update` returned a Facebook post about Meridian Health Services (score 0.4348) and two unrelated 2019 SEC contract exhibits involving a different Meridian (scores 0.4306 and 0.4291). All three shared the generic token `Meridian`; none established that the result was about Meridian Arcworks. The previous tool accepted all three because it checked URL validity, non-empty content and duplicate URLs but not entity identity.
- **Tavily follow-up fix:** The tool now accepts an optional `entity_name`; the retrieval agent is instructed to pass the shortest distinctive exact entity name for named-entity searches. Results that do not match it in title, content or URL are excluded from answer evidence and citation manifests. They remain in Graph State with `excluded_entity_mismatch=true` only for canonical URL deduplication, and are dropped by `_dedupe_docs` before relevance assessment or answer generation. Tool feedback and the turn trace record the entity name, kept/excluded counts, domains and scores.
- **Latest live web-only test (14 December 2026):** Run `c509d4d65ecc` did invoke Tavily three times, with `entity_name="Meridian Arcworks"` on all calls. All nine returned hits failed exact-entity validation and were excluded. However, the mixed retrieval agent also called `retrieve_from_vectorstore` once and retrieved the fictional manual's baseline formula/target. This proved entity rejection was working, but strict source restriction was not enforced by the graph. The manual identifies itself as wholly fictional on page 1; its Chapter 30 circulars (page 34) do not include a performance-bonus amendment.
- **Strict web-only isolation fix (14 December 2026; CI passed):** Explicit web-only wording is detected deterministically before LLM routing. The turn uses a dedicated retrieval model bound only to `web_search` and a separate ToolNode containing only that tool, making Qdrant unavailable on this path. Query rewrites retain web-only mode and do not reset its three-call budget; ordinary turns explicitly clear the flag so it cannot leak into the next user turn. When no relevant web evidence is found, generation suppresses uploaded-document source maps and returns a bounded no-match result that does not claim no announcement exists. The new regression tests are included in successful run #127 (76 passed, 2 warnings).
- **Claim verification:** The bar-exam question found results but used weak secondary sources. DKGE, Transformer and RAG-hallucination questions received generic conclusions without supporting paper lists. Empty results must not be presented as proof that a claim remains valid.
- **Citations/graph state:** The `[S#]` scheme is a prompt convention, not yet an independently validated citation map. The next planned change is a per-turn source manifest and clearer document/page/web URL mapping.
- **Cross-domain scope:** Retrieval is domain-agnostic in principle, but parser support remains PDF/TXT/Markdown/HTML/ArXiv PDF; scanned PDF, OCR, DOCX, PPTX, XLSX, CSV and stand-alone image ingestion are not supported. Gemini Vision is disabled by default and raw image pixels are not Qdrant vectors.

### Updated sequence

1. **Task 1 — citation and graph-state traceability:** merged and documented in `CITATION_GRAPH_STATE_TRACEABILITY.md`.
2. **Task 2 — Qdrant + ordinary Tavily retrieval quality:** active on `feature/task-2-retrieval-quality`; implementation and CI are in progress, followed by owner local validation before merge.
3. **Task 3 — claim-verification redesign:** separate future milestone; do not modify `verify_claim` as part of Task 2.

Task 2 adds only a BM25 full-text payload index to each existing Qdrant session collection. It does not change the dense vector configuration, stored dense vectors, point IDs, collection names, session IDs, SQLite format or document-ingestion pipeline.


---

## 13. Task 2 — Qdrant and ordinary Tavily retrieval improvement

**Branch:** `feature/task-2-retrieval-quality`  
**Status:** Implemented on the feature branch; CI passed; owner local live validation pending. Not merged into `main`.

Task 2 combines the previously identified Qdrant and Tavily retrieval work. It deliberately avoids a separate reranking model or additional LLM call.

### 13.1 Qdrant design

`Dense vector search + native BM25 text search → Qdrant RRF fusion → existing deduplication/relevance/evidence selection`

- Retain the current Gemini dense embedding model, dimensions, task types, cache and cosine vector.
- Enable native BM25 scoring on the existing `page_content` payload using a Qdrant full-text index. No external sparse embedding model is needed.
- Execute dense and BM25 prefetches in one Query API request and fuse with RRF.
- Apply exact `metadata.title` matching as a bounded client-side post-filter after RRF when the agent names a document. Do not send unindexed metadata filters to Qdrant Cloud strict mode or add another persistent payload index.
- Retain the existing downstream deduplication, relevance assessment and evidence selection.
- Do not add ColBERT, a cross-encoder, an LLM reranker or another embedding provider.

The BM25 text index is created lazily once per session collection from existing payload text. No re-upload, dense re-embedding, new collection, point-ID change or ingestion migration is intended. The branch checks the Qdrant server version (1.20.0 or later) and refuses to modify an incompatible payload index. First retrieval on each unindexed collection includes one-time index-build latency and additional index storage; subsequent calls reuse the index.

### 13.2 Tavily design

- Keep Tavily Basic search, existing result limits and the three-tool-call ceiling.
- Improve the retrieval-agent instructions for precise entity, product, paper and version queries; prefer official/primary sources where appropriate, without speculative domain restrictions.
- Preserve Tavily's original result ordering and relevance score. The score is a hint, not proof of trustworthiness.
- Preserve exact original citation URLs and separately store canonical URLs.
- Deduplicate tracking-parameter URL variants within one result set and across follow-up searches in the same retrieval turn, including pages that were rejected as entity mismatches.
- Expose available domain and publication-date metadata in the bounded evidence preview and citation manifest.
- When `entity_name` is supplied, require the distinctive entity phrase/all terms in one result field or its compact form in the URL. A common partial token is not enough. Mismatched hits are diagnostic-only, never evidence.
- Keep accepted entity-match provenance (`entity_name`, `entity_match`, `entity_match_method`) in retrieved-document metadata and the citation manifest.
- For explicit web-only requests, bypass the mixed-source router and expose only Tavily's `web_search` tool through a dedicated model and ToolNode. Qdrant is unavailable even when files are loaded. Keep the mode and three-call budget across query rewrites.
- When web-only retrieval yields no relevant evidence, do not leak uploaded-document contents into the answer or citation manifest. State that no matching/relevant source was returned by this search and that this does not prove no announcement exists.
- The fixture `tests/fixtures/tavily_entity_mismatch_results.json` reproduces the previous three-result failure. Regression tests assert zero of those hits are passed as evidence, a matching `meridianarcworks.com` result is retained, entity details appear in traces/manifests, and rejected URLs are not reintroduced by tracking-parameter variants on a follow-up query.
- Do not enable Advanced mode by default, fetch every full page, add a new provider or use another model to rerank sources.

### 13.3 Explicit exclusions and safety

- Claim-verification search, queries, source collection and verdict synthesis remain unchanged for Task 3.
- No ColBERT or cross-encoder, no additional LLM reranking, no Tavily Advanced search default, no full-content extraction for every result.
- No changes to `app.py`, streaming/checkpoint/session logic, SQLite state, embedding model/cache, dense vector schema, document parsing/chunking or deterministic ingestion IDs.
- Qdrant does receive an additional BM25 full-text payload index. Verify actual server support and existing index compatibility before allowing it to be created.

### 13.4 Local test and merge protocol

The feature branch adds `tests/test_task2_retrieval.py` for native BM25 index guards/reuse, dense + BM25 prefetch and RRF, payload metadata preservation, bounded client-side source-title filtering and retrieval trace metadata, plus Tavily Basic configuration, URL deduplication, named-entity mismatch rejection, match provenance, rejected-URL deduplication across retries, strict web-only source isolation and the bounded no-evidence response. The evaluation fixture is `tests/fixtures/tavily_entity_mismatch_results.json`.

GitHub Actions run [#127](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49319015721) passed **76 tests** (2 warnings), including Qdrant SDK compatibility, parser-import smoke tests, compilation, and the strict web-only source-isolation regression tests. The owner has live-tested and paused Qdrant retrieval improvements. The exact-entity mismatch gate passed the live Meridian test. The remaining Task 2 acceptance check is one local live Tavily retest of the strict web-only path with the configured API.

After CI, the owner pulls `feature/task-2-retrieval-quality` into the Windows working directory and tests the app against existing Meridian/DKGE sessions and the existing Qdrant cluster. Confirm that page/table metadata survives retrieval, exact named-source behaviour remains sensible, useful evidence is selected, Tavily no longer repeats identical pages, citation URLs remain exact, and existing chat sessions still work. Record first-search index delay and steady-state latency.

Do not merge to `main` until the owner explicitly accepts local behaviour. If an issue occurs, preserve all data, diagnose the first failing layer and fix on this branch. Task 3 starts only after Task 2 is accepted.

The current branch implementation and validation state are documented in `README.md`, `PROJECT_HANDOFF.md` and `NEXT_PHASE_ROADMAP.md`.
