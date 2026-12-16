# Citation and Graph State traceability

This document describes how PaPEER maps generated citations to retrieved records and records per-turn retrieval activity in LangGraph state.

## 1. Citation manifest

For evidence-backed answer routes, the application builds a manifest from the exact records selected for the answer context.

- Document records use source IDs such as **[S1]**.
- External records used by claim verification use IDs such as **[W1]**.
- Each manifest entry records the available source title, filename or URL, page, section, element type and structured table/figure location.
- Source IDs are local to an answer turn. An ID in a later answer represents a new mapping.

Document chunks are grouped by canonical source and precise location. HTML/ArXiv records from the same source can share a source identity while retaining contributing chunk indexes. Separate PDF pages, sections, tables and figures retain their respective location metadata.

## 2. Answer context and source map

The context builder and manifest use the same selected evidence records. The model context places a source label next to each record and provides its available location metadata.

After answer generation, the application appends a deterministic source map. It lists the source/location represented by each citation ID. If the model emits no inline citation IDs, the map identifies the records that were provided as answer evidence without implying that every record supports every statement.

A source ID mapping establishes record identity and location. It does not, by itself, prove semantic entailment between the passage and every sentence that cites it.

## 3. Citation validation and repair

The citation parser recognizes individual and comma-separated source IDs, including groups such as **[S1, S2]**.

The application validates every inline ID against the current answer's manifest. When inline IDs are absent or unknown, it can make one conditional Gemini citation-only repair call.

The repair prompt is restricted to inserting or removing supplied citation labels. The candidate is accepted only when:

1. The answer body remains unchanged after citation markers and whitespace are normalized.
2. Every inserted citation ID exists in the current manifest.
3. No unknown citation ID remains.

If these conditions are not met, the original answer text is retained.

## 4. Graph State audit

The **turn_audit** state channel stores a bounded history of the latest 25 completed turns. The audit record includes:

- Turn ID and UTC timestamp.
- Original question and selected route.
- Retrieval queries and current-turn tool calls.
- Whitelisted tool arguments and bounded tool-result previews.
- Claim-verification queries and trace metadata.
- Claim scope, subclaim outcomes and a bounded evidence matrix when the verification route is used.
- Retrieval attempt and rewrite counts.
- Relevance decision and explanation.
- Document retrieval trace, including dense/BM25/RRF settings when supplied.
- Citation manifest and inline citation IDs.
- Unmapped citation IDs and citation-repair status.
- A bounded answer preview.

The latest turn's manifest and verification fields are also available directly in graph state. Streamlit exposes the serialized state through the Latest Graph State expander.

## 5. Persistence

The audit is part of the existing LangGraph checkpoint state stored through the configured SQLite checkpoint saver. It does not require a separate audit database or a change to the Qdrant collection schema.

The checkpoint database is keyed by the same session thread ID used by the chat. Preserve **checkpoints.db** together with any SQLite WAL/SHM files to retain session checkpoints and their audit state.

## 6. Source metadata

The manifest reports metadata that exists on each retrieved record.

PDF text records can include page and section information. Table records include page/table/part/row locators. Figure records include page, figure index and caption. Markdown, HTML and TXT records may not have page numbers; the application does not synthesize missing locations.

Tool arguments stored in the audit are restricted to retrieval parameters. API credentials are not included.
