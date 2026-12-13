# PaPEER — Citation and Graph-State Traceability

**Working branch:** `feature/citation-graph-state-traceability`  
**Base commit:** `710e557ccdd208b71f7a27adc131c1f4b8113f9e`  
**Status:** Implementation is on the feature branch. GitHub Actions passed 38 tests in run [49154931569](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49154931569), including parser import smoke tests and Python compilation. Local Streamlit validation with 4–5 genuine questions is pending. The feature is not merged into main.  
**Scope:** Task 1 — source-ID mapping in user-facing answers and per-turn LangGraph evidence/audit records.

## 1. Goals

This change makes source references inspectable and repeatable:

- Each generated `[S#]` reference maps to an actual retrieved Qdrant or Tavily document record.
- Each `[W#]` reference in claim-verification output maps to an actual Tavily search result URL.
- Document source maps include document title, source filename/URL, section and page when those values exist in metadata; table/figure locators are included when available.
- Web source maps include result title, exact URL and published date when Tavily supplies it.
- The existing Latest Graph State panel exposes a per-turn record of routing, search/tool activity, relevance decision, source manifest and citation checks.
- No new LLM call is made to build or validate the source map. The source map is generated deterministically from metadata already returned by the existing tools.

## 2. Answer citation flow

### Document and retrieval route

1. Deduplicate the retrieved LangChain `Document` records using the existing helper.
2. Select the same bounded set (up to 12 records) that will be placed in the final Gemini context.
3. Build a deterministic, per-answer manifest in that order:
   - `S1`, `S2`, ... for document or web records returned by the retrieval tools.
   - Store title, source/URL, section, page, element type and available table/figure/chunk metadata.
4. Render each evidence passage with the corresponding `[S#]` label.
5. Ask Gemini to cite supported factual claims using only those labels. The prompt explicitly forbids inventing source metadata.
6. Append a deterministic **Retrieved source map** after Gemini's answer. Each label resolves to the actual document title and available location metadata.
7. Record whether the answer body contained valid inline labels, whether it used an unknown label, and which retrieved records were supplied.

The source map intentionally describes the records supplied to the model, not a claim that every retrieved record supports every sentence. The model should cite the subset it used inline. If it emits no inline IDs, the response says so while still showing which evidence was supplied.

### Web results in the retrieval route

Tavily's existing result title, URL, publication date (if supplied), score (if supplied) and search query are retained in the LangChain document metadata used for answer generation. These fields are carried into the source manifest. No second Tavily request is made.

### Claim-verification route

The existing general-web and ArXiv-targeted search workflow is not redesigned in this task. Its returned results are now retained in state as a bounded, URL-deduplicated list with title, URL, snippet, publication date, score and the search type(s) that returned each result.

When the structured verdict names a paper whose URL exactly matches a returned result, PaPEER appends the corresponding `[W#]` label and adds a Web search source map. A paper URL that cannot be matched to a returned result is explicitly marked as having no search-result mapping; it is not assigned an invented ID.

The claim-verification algorithm, verdict categories and query formulation remain future work in the agreed roadmap.

### Direct-answer route

Direct answers do not use external evidence and therefore do not receive document/web citations. They still create a per-turn audit record showing that the route was `direct_answer` and that no retrieved source manifest was used.

The separate `/btw` side channel remains outside the LangGraph chat flow and is not covered by this audit record.

## 3. Graph-state audit record

A new LangGraph state channel, `turn_audit`, is appended by a reducer and bounded to the latest 25 completed turns per session. This is additive to the existing checkpoint state; it does not introduce a SQLite schema or checkpoint-table migration.

Each completed turn records:
- Turn identifier and UTC timestamp.
- Original user question and selected route.
- Retrieval tool calls, safe arguments and bounded tool-result previews for the active turn.
- Retrieval queries and claim-verification search queries.
- Retrieval-attempt count and query-rewrite count.
- Relevance result and explanation.
- Citation manifest supplied to answer generation.
- Inline citation IDs, unmapped citation IDs and a missing-inline-citation flag.
- A bounded answer preview.

The normal state fields `citation_manifest`, `verification_results` and `verification_queries` expose the latest turn directly. The `turn_audit` list provides the recent turn history. The app serializer exposes these fields through the existing Latest Graph State expander.

Old checkpoint records remain readable. Older turns are not retroactively assigned manifests because their original retrieved documents/tool results may not be available in the old checkpoint snapshot. Audit records begin with turns executed after this branch is deployed.

## 4. Metadata and honest limitations

- PDF text records currently provide page and, when available, a section title. Table records provide page/table/row metadata. Figure records provide page/caption/figure metadata.
- Markdown/HTML/TXT records may not provide page numbers or section metadata. PaPEER reports only metadata that exists; it does not invent page numbers.
- ArXiv records use the loaded paper title and its ArXiv abstract URL where present in the document metadata.
- Source IDs are local to one answer/turn. `[S1]` in a later answer is a different mapping from `[S1]` in an earlier answer; the per-turn manifest makes that explicit.
- A valid mapping proves that the label points to a retrieved record. It does not independently prove that the record entails the associated sentence. Semantic citation/entailment validation is not introduced here.
- The source map is bounded to the same maximum of 12 document records passed to final answer generation and up to 10 Tavily records for claim verification. It does not add a retrieval call or an LLM call.
- Tool arguments are whitelisted to ordinary query and search parameters. API keys and credentials are not added to the audit.

## 5. Persistence and compatibility

The change does not modify:
- Session UUIDs or `thread_id` values.
- `sessions.json`.
- The SQLite checkpoint database schema/tables or `SqliteSaver` configuration.
- The ingestion-job SQLite schema.
- Qdrant collections, payload schema, indexes, points or vector dimensions.
- Embedding model, cache namespace, stored vectors or document IDs.
- Uploaded documents, local document assets, embedding cache or visual cache.

The `turn_audit` value is a new channel stored inside ordinary LangGraph checkpoint state. It uses the existing checkpoint persistence mechanism and retains at most 25 audit entries in that state channel.

## 6. Automated coverage

The retrieval graph test module covers:
- Document source manifest fields (title, filename, section, page, element/table metadata).
- Web source manifest fields (title, URL and publication date).
- Correct mapping of valid source IDs and reporting of unknown IDs.
- Explicit fallback when Gemini omits inline citations.
- Bounded retention of recent turn audits.
- Capture of current-turn tool-call arguments and tool-result previews.
- Claim-verification paper-to-Tavily-URL mapping.
- Final answer inclusion of a deterministic source map.

These are mocked/unit tests. They do not call live Gemini, Tavily or Qdrant. The combined repository suite passed 38 tests in run [49154931569](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49154931569).

## 7. Validation plan

After CI passes (completed), validate the feature locally with 4–5 genuine questions in the existing session (do not re-upload already indexed documents). For each answer, compare:
1. Inline `[S#]` labels with the source map appended to the answer.
2. Source map title, page, section and element type with the actual loaded document.
3. The graph's `citation_manifest` with the source map shown to the user.
4. The newest `turn_audit` entry with the actual route, tool calls, queries and result previews.
5. Response latency against the existing Part 2 baseline.

Do not merge this feature until the source labels and graph audit match the actual retrieved records in those local tests.
