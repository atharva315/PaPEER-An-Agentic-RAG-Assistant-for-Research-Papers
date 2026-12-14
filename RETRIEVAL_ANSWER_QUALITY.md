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
- **Tavily:** The Gemini embedding-model answer mixed official documentation with outdated/experimental entries. The LangGraph SQLite answer relied on third-party material despite an official reference being preferable.
- **Claim verification:** The bar-exam question found results but used weak secondary sources. DKGE, Transformer and RAG-hallucination questions received generic conclusions without supporting paper lists. Empty results must not be presented as proof that a claim remains valid.
- **Citations/graph state:** The `[S#]` scheme is a prompt convention, not yet an independently validated citation map. The next planned change is a per-turn source manifest and clearer document/page/web URL mapping.
- **Cross-domain scope:** Retrieval is domain-agnostic in principle, but parser support remains PDF/TXT/Markdown/HTML/ArXiv PDF; scanned PDF, OCR, DOCX, PPTX, XLSX, CSV and stand-alone image ingestion are not supported. Gemini Vision is disabled by default and raw image pixels are not Qdrant vectors.

### Agreed next sequence

1. Citation and graph-state traceability, validated with 4–5 genuine questions.
2. Qdrant/Tavily retrieval quality and efficiency, evaluating hybrid retrieval or reranking only when supported by trace evidence and acceptable latency.
3. Claim-verification redesign after the first two phases are accepted.

No embedding model/dimension, Qdrant collection schema, stored point, session ID, SQLite format or ingestion pipeline change is part of the next planned citation milestone.


---

## 13. Follow-on roadmap after Task 1 (planned, not implemented)

Part 2 remains the merged retrieval baseline described in this document. Its current design is not being replaced wholesale. The latest Task 1 live retest showed two separate follow-on retrieval problems:

- **Task 2A — Qdrant document-retrieval precision:** repeated/overlapping same-source/page passages, candidate relevance and source-title post-filter coverage need to be measured against existing Meridian/DKGE sessions. Task 1 source-manifest deduplication fixes duplicate citation locations; it does not guarantee the underlying Qdrant candidate ranking is optimal.
- **Task 2B — Tavily web-retrieval quality and efficiency:** the LangGraph SQLite answer still used weak/tertiary sources despite an official-docs-targeted query; the Gemini embedding-model answer previously mixed current official documentation with outdated/experimental names. Improve authority, freshness, URL/result deduplication and stopping of superficial repeated searches.

Before either subtask, the normal main chat needs streaming output. The current app uses graph.invoke() and renders the completed answer once; the separate /btw side channel already streams and is not the main chat. Streaming must preserve final citations, deterministic source maps, turn_audit, SQLite checkpoint state and session history. See [NEXT_PHASE_ROADMAP.md](NEXT_PHASE_ROADMAP.md) for acceptance criteria and the new-chat prompt.

**Task 3 — claim-verification redesign** follows only after streaming and Task 2A/2B are accepted. Task 1 provides source mapping/traceability for the current claim-verification prototype; Task 2B improves ordinary Tavily retrieval, but neither makes the existing verification verdict methodology reliable. Task 3 must improve original-claim extraction, original-paper inspection, relevant later-study discovery, evidence comparison and calibrated/inconclusive outcomes. No absence-of-search-results conclusion may be represented as proof that a claim remains valid.

No changes in this roadmap have been implemented by the Part 2 feature. Treat all items above as planned future work.