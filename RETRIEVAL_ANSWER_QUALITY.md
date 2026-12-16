# PaPEER — Retrieval and Answer Quality

**Status:** Part 2 is merged into `main` through [PR #4](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/4).  
**Merge commit:** `f7b78e52ff5d5e5cfb10f1ca1141389e11f2dfbe`  
**Current application-code baseline on main:** `e38333e3bb11a117157fbd961cd26a9f950eff2c`  
**Scope:** This document describes the merged retrieval implementation and its observed limitations, not a live-service accuracy guarantee.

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

## 11. Current implementation status and limitations

Task 2 is merged into main through [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9), squash commit 28d7c7006bd1c588cad143c1a75cad101abd98a9. Its Qdrant hybrid retrieval and ordinary Tavily improvements are part of the current main baseline.

Task 3 claim verification is a separate, later milestone merged through [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10). It is described in CLAIM_VERIFICATION_DESIGN.md; it must not be confused with ordinary retrieve routing or treated as an unmerged future feature.

The application-code baseline at `e38333e3bb11a117157fbd961cd26a9f950eff2c` passed **150 tests with 2 warnings** in GitHub Actions [run #49538817197](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49538817197). Task 3's original PR and post-merge checks #250 and #251 each passed 138 tests (2 warnings) at that milestone.

Important limitations:
- Dense/BM25/RRF improves lexical and semantic candidate retrieval but does not guarantee that every returned passage is relevant or that the generated answer is factually complete.
- Exact source-title filtering is bounded client-side after RRF; candidate-window size remains a quality/latency trade-off.
- Tavily Basic can return weak, missing or incomplete sources. Entity validation prevents some similarly named mismatches but does not establish source authority or search exhaustiveness.
- Tavily scores are relevance hints, not proof of correctness or source authority.
- Source-ID mapping and a source map do not prove semantic entailment between every citation and its adjacent sentence.
- Live UBE claim-verification acceptance remained Inconclusive because exact original-source passage traceability and accepted quotations for requested studies were incomplete. See CLAIM_VERIFICATION_DESIGN.md.

## 12. Historical observations that motivated Task 2

The dated live observations below explain why the retrieval changes were introduced. They are diagnostic history, not a statement that the old behaviour is still the current implementation.

- Meridian policy questions exposed repeated/overlapping table and page chunks, motivating better candidate fusion and downstream deduplication.
- Tavily previously returned unrelated records sharing the generic token "Meridian", including a post about a different organization and unrelated SEC exhibits. The named-entity gate was added to keep these mismatches out of answer evidence and citation manifests.
- Explicit web-only testing showed that the mixed retrieval agent could call Qdrant even when the user requested only live web evidence. This led to a separate Tavily-only model/ToolNode path.
- The web-only no-evidence response was constrained to describe only returned search results; absence of a matching result is not proof that an update does not exist.

These were single-case functional observations, not statistically representative accuracy benchmarks.

## 13. Task 2 — Qdrant and ordinary Tavily improvements (merged)

**PR:** [#9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9)  
**Merge commit:** 28d7c7006bd1c588cad143c1a75cad101abd98a9  
**Status:** Merged into main.

### 13.1 Qdrant hybrid search

Dense vector prefetch + native BM25 text prefetch → Qdrant RRF fusion → existing deduplication/relevance/evidence selection

- Retains Gemini gemini-embedding-001, 3,072 dimensions, retrieval task types, embedding cache and the existing dense vector.
- Adds Qdrant-native BM25 scoring over the existing page_content payload; no external sparse embedding model is used.
- Runs dense and BM25 prefetches in one Query API request and fuses with Reciprocal Rank Fusion.
- Keeps the existing final k response limit. Session-wide candidate pools are bounded to 12–40; named-document candidate pools to 24–60.
- Applies exact document-title matching as bounded client-side filtering after RRF. It does not add an unindexed metadata.title server-side filter.
- Leaves document deduplication, relevance assessment, evidence previews and one query rewrite downstream of retrieval.

### 13.2 BM25 index compatibility and data safety

- The BM25 text index is checked/created lazily once per session collection on first retrieval.
- Existing page_content payload text is indexed in place. Do not recreate collections, reupload papers, regenerate dense vectors or change point IDs.
- The connected Qdrant server must support the required Query API/native BM25 behaviour; the implementation checks a minimum server version of 1.20.0.
- Existing text-index tokenizer/settings are preserved where they can be read safely. If the existing index is incompatible or cannot be safely extended, the code raises a compatibility error instead of deleting/rebuilding it with guessed settings.
- The first retrieval on an unindexed collection includes the one-time index operation and additional text-index storage. Subsequent calls reuse the index.

### 13.3 Ordinary Tavily retrieval

- Keeps Tavily Basic, the existing result limits and the three-tool-call ceiling.
- Retrieval-agent instructions encourage specific entity, product, paper and version queries and primary/official sources where appropriate.
- Preserves provider result order, relevance score, original citation URL and available publication date/domain metadata.
- Uses a normalized canonical URL separately for deduplication, including tracking-parameter variants.
- Deduplicates within one result and across follow-up searches in the same user turn.
- When entity_name is supplied, a result must match the distinctive entity in title/content/URL; generic partial-token overlap is insufficient.
- Entity-mismatched results are removed from answer evidence, relevance evaluation and citation manifests. Diagnostic trace data is retained for rejected-URL deduplication.
- Explicit web-only requests use a dedicated model bound only to Tavily and a ToolNode containing only the Tavily tool. Qdrant cannot be called on this path, including after query rewriting.
- If no relevant web-only evidence survives, the answer says the returned search results did not establish the requested update and does not claim that no update exists.

### 13.4 Validation and exclusions

Task 2 added coverage in tests/test_task2_retrieval.py for BM25 index guards/reuse, dense + BM25 prefetch, RRF fusion, metadata reconstruction, source-title filtering, retrieval trace data, Tavily Basic settings, URL deduplication, entity mismatch rejection and strict web-only source isolation. The mismatch fixture is tests/fixtures/tavily_entity_mismatch_results.json.

Feature CI run [#127](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49319015721) passed 76 tests (2 warnings); post-merge main CI run #130 succeeded. The current full suite has since expanded through later milestones and the owner reports 138 local tests passing.

Task 2 deliberately did not add ColBERT, a cross-encoder, a second LLM reranker, Tavily Advanced as the default, another embedding provider or full-page extraction for every Tavily hit. Those options were excluded to avoid unnecessary latency, cost and complexity.

## 14. Relationship to the current Task 3 baseline

Task 3 claim verification is separate from ordinary retrieval and has its own evidence gates. It uses active-session read-only Qdrant lookup, four focused Tavily searches, exact same-source quotation validation, requested-study coverage, metric-alignment checks and secondary-news-source exclusion.

The GPT-4 UBE live acceptance result remained Inconclusive because exact original-source passage traceability and requested Katz/Martínez quotation assessments were incomplete. This live result does not invalidate the merge or automated tests, but it defines an important limitation for a future claim-verification improvement.
