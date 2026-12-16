# Retrieval and answer-generation architecture

This document describes the ordinary question-answering workflow implemented in **backend/rag_graph.py** and **backend/vector_store.py**.

## 1. Question routing

The LangGraph entry point is **router_node**. It receives the original user question and the list of documents loaded in the active chat. Gemini returns a structured route decision.

| Route | Use |
|---|---|
| **retrieve** | Questions about uploaded research papers, policies, manuals, contracts, webpages, tables, figures or other document-specific facts; current and supplementary evidence can also be retrieved |
| **verify_claim** | Requests to verify, test, assess or challenge a specific research proposition or empirical result |
| **direct_answer** | Stable general-knowledge questions independent of uploaded documents and current information |

Explicit live-web-only language is detected before the general router. This sets **web_only_mode** and routes through the retrieval graph with a separate model/tool configuration that exposes Tavily only.

## 2. Ordinary retrieval agent

The retrieval agent is configured with automatic tool choice. It can select:

- **retrieve_from_vectorstore** for the active chat's Qdrant collection.
- **web_search** for Tavily Basic web search.

One tool call is executed per agent response. The agent can make up to three tool calls before the relevance node runs. Tool feedback contains bounded source previews with titles, source identifiers, page/element metadata and content excerpts. The agent sees the current user turn and its tool exchanges, rather than the entire earlier chat history.

For document questions, the retrieval prompt directs the agent to search the active chat's documents first. Tavily is used for current facts, later work, independent comparisons or specific external gaps. An explicitly named document can be passed as an exact **source_title**, validated against the active chat's document list.

## 3. Qdrant hybrid retrieval

**vector_store.search()** performs dense and lexical retrieval in a single Qdrant Query API request.

### Dense retrieval

The query is embedded with Gemini using the **RETRIEVAL_QUERY** task type. Existing document vectors were created using **RETRIEVAL_DOCUMENT**.

### Native BM25

Qdrant's native text query searches the existing **page_content** payload field. No separate sparse embedding model is used. The implementation checks that the Qdrant server supports the required native BM25 capability and lazily ensures the text index exists for the active session collection.

When an existing text index is present, readable tokenizer and index settings are retained while enabling BM25 scoring. Incompatible or unreadable index settings are not replaced automatically.

### Reciprocal Rank Fusion

Dense and BM25 prefetch results are combined with Qdrant's RRF fusion. The ordinary result limit is controlled by **k**.

The candidate limit is bounded:

- Session-wide retrieval: **min(max(k * 4, 12), 40)**.
- Exact document-title scope: **min(max(k * 6, 24), 60)**.

For a named document, candidate results are filtered client-side after fusion using an exact metadata-title match. This avoids introducing a server-side metadata-title index requirement. Returned records include a **_papeer_retrieval** trace with strategy, fusion, index, candidate limit, requested result count, source filter and query information.

## 4. Tavily web retrieval

The ordinary web tool uses Tavily Basic. It retains returned title, URL, domain, publication date and search score where supplied. The original URL is retained for citations; a canonicalized URL is used to deduplicate tracking-parameter variants and repeated hits across follow-up searches in the same turn.

When the retrieval agent supplies **entity_name**, the returned title, content or URL must contain the distinctive requested entity according to the entity matcher. Mismatched results are retained only as diagnostic trace records and are excluded from answer evidence and citation manifests.

Explicit live-web-only requests use a dedicated model binding and ToolNode containing **web_search** only. The Qdrant tool is not available on that route.

## 5. Deduplication and relevance assessment

Before relevance assessment, **_dedupe_docs()** removes empty records, duplicate text chunks and repeated structured table/figure locations. Table records at the same structured location are compared for representation quality so that the preferred structured table representation is retained.

The relevance node:

- Uses the original question rather than the rewritten retrieval query.
- Reviews up to eight evidence previews.
- Includes up to 850 characters per preview.
- Checks for concrete factual support rather than topic overlap.
- Records **is_relevant** and **relevance_reason** in graph state.

The relevance decision can identify partial coverage in its reason. The graph uses relevance as a retrieval-stage decision, not as a separate deterministic validation of every requested question component.

## 6. Query rewriting

When the relevance node marks the retrieved evidence as not relevant, the graph permits one query rewrite. The rewrite prompt preserves the original question's material constraints, including named entities, source restrictions, paper identifiers, versions, datasets, methods, metrics, comparators, values, units and dates.

The rewritten query is used as a retrieval hint. The original question remains authoritative for relevance assessment and answer generation. Existing retrieved documents are preserved while the new retrieval cycle gathers additional evidence.

The ordinary retrieval agent's three-call ceiling applies to each retrieval cycle.

## 7. Answer-context construction

**_prepare_answer_context()** first deduplicates the retrieved records and selects up to 12 records in their current order. Each selected record contributes up to 1,800 characters to the model context.

Every record is labelled with a source ID and includes available metadata such as document title, source, section, page, chunk number and content type. The selected records are grouped into a deterministic citation manifest by source and location. The context and manifest are built from the same selected record set.

## 8. Grounded answer generation

The grounded-answer system prompt instructs Gemini to:

- Use the supplied evidence for document-specific facts.
- Address the material parts of the original question.
- State when required evidence or inputs are absent.
- Preserve exact numbers, names, values, units, labels and formulas.
- Keep table row/column relationships intact.
- Distinguish printed visual values from interpretation.
- Explain source conflicts with attention to dates and scope.
- Keep source statements separate from bounded interpretation.
- Cite factual claims using only the supplied source IDs.

The final answer is streamed from one Gemini generation call. Deterministic fallback answers are used when the retrieval route has no usable evidence or the relevance/rewrite path has not found relevant material.

## 9. Citation processing and audit

After generation, PaPEER validates citation IDs against the manifest. A conditional citation-only repair is attempted when inline IDs are absent or invalid. The repair is accepted only when the original answer text is unchanged apart from citation markers and whitespace and all inserted IDs map to the manifest.

A deterministic source map is appended to evidence-backed answers. The current turn's graph audit records route, original question, retrieval queries, tool calls, bounded tool-result previews, retrieval traces, relevance state, citation manifest and citation-repair metadata.

See **CITATION_GRAPH_STATE_TRACEABILITY.md** for the manifest and audit data model.

## 10. Streaming and graph control flow

The main UI receives only custom **status** and **answer_delta** events. Internal model messages, reasoning, tool arguments and ordinary graph updates are not sent to the user-facing stream. At completion, **backend/streaming.py** reads the final answer from the same LangGraph checkpoint and returns that saved answer to Streamlit.

The graph transitions are:

~~~text
router
  ├── retrieve -> retrieval agent -> Qdrant/Tavily tool -> retrieval agent
  │                               -> relevance review
  │                               -> one query rewrite (when needed)
  │                               -> answer generation
  ├── verify_claim -> claim-verification workflow -> formatted result
  └── direct_answer -> Gemini generation
~~~
