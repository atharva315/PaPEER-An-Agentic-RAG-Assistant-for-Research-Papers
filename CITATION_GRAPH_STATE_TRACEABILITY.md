# PaPEER — Citation and Graph-State Traceability

**Implementation branch (merged):** `feature/citation-graph-state-traceability`
**Base commit:** `710e557ccdd208b71f7a27adc131c1f4b8113f9e`  
**Status:** Task 1 was merged into `main` through [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7), merge commit `fb69afb49ca3265beaa8d8e077e0f3e89dfa1c2e`. The final PR CI run [49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661) passed 48 tests, parser smoke checks and Python compilation. The five-question mixed live retest covered retrieval, claim verification and direct answer; grouped citation IDs are parsed in source maps and per-turn audit. The later retrieval and claim-verification milestones are summarized in Section 9.
**Scope:** Task 1 — source-ID mapping in user-facing answers and per-turn LangGraph evidence/audit records.

## 1. Goals

This change makes source references inspectable and repeatable:

- Each generated `[S#]` reference maps to an actual retrieved Qdrant or Tavily document record.
- Each `[W#]` reference in claim-verification output maps to an actual Tavily search result URL.
- Document source maps include document title, source filename/URL, section and page when those values exist in metadata; table/figure locators are included when available.
- Web source maps include result title, exact URL and published date when Tavily supplies it.
- The existing Latest Graph State panel exposes a per-turn record of routing, search/tool activity, relevance decision, source manifest and citation checks.
- Source grouping and source maps are generated deterministically from metadata already returned by the tools. If an answer contains no valid inline source IDs or contains unknown IDs, one conditional Gemini citation-only repair call is attempted. The repaired answer is accepted only if every ID maps to the manifest and the original wording is unchanged apart from citation markers/whitespace. Answers that already have valid citations incur no extra call.

## 2. Answer citation flow

### Document and retrieval route

1. Deduplicate exact chunks and duplicate table/figure renderings. Identical source/page/table/part/row metadata identifies one table location; when representations differ, retain the best-structured Markdown rendering.
2. Select the same bounded set (up to 12 retrieved chunks) that will be placed in the final Gemini context.
3. Group the selected chunks by canonical source and precise location:
   - Chunks from one HTML/ArXiv URL without page/section metadata share one source ID while retaining their contributing chunk indexes.
   - Text on different PDF pages or sections remains separately citable.
   - Tables and figures preserve page, table/figure, part and row locators.
4. Build the deterministic source manifest from those groups and use the matching `[S#]` beside every evidence chunk in the model context.
5. Ask Gemini to cite supported factual claims using only those labels. The prompt forbids invented metadata and instructs the model to explain each distinct idea once without redundant restatement.
6. Append a deterministic **Retrieved source map** after Gemini's answer. Each label resolves to the source/location group and its available metadata.
7. If inline labels are absent or invalid, attempt one citation-only repair. Accept it only when all labels are valid and the original answer text is otherwise unchanged; otherwise preserve the original answer and leave the audit flags set.
8. Record valid/unmapped IDs, repair attempted/succeeded status and the grouped source manifest in the per-turn audit. Parse both single labels (`[S1]`) and comma-separated groups (`[S1, S2]`) into individual IDs consistently across repair, source-map output and audit extraction.

The source map describes the distinct source locations represented by the evidence supplied to the model; it does not claim that every retrieved chunk supports every sentence. Several chunks may share one source ID when they refer to the same underlying source/location. If citation repair cannot safely add valid inline labels, the original answer is retained and the map explicitly indicates that inline IDs were not emitted.

### Web results in the retrieval route

Tavily's existing result title, URL, publication date (if supplied), score (if supplied) and search query are retained in the LangChain document metadata used for answer generation. These fields are carried into the source manifest. No second Tavily request is made.

### Claim-verification route

The general-web and ArXiv-targeted Tavily search workflow remains unchanged in its query strategy, but its evidence traceability is strengthened:

- Results are grouped by canonical paper identity. arXiv abstract, HTML, PDF and Ar5iv URL forms for the same arXiv ID share one `[W#]` source ID.
- Every exact returned URL is retained in `source_urls` and displayed as an alternate URL in the source map; search types, snippets, publication date and score are retained.
- Superseding-paper URL matching uses canonical source identity rather than exact URL string equality.
- When no superseding papers are identified, the answer still cites the returned search-result records in a clearly labelled section. It explicitly describes the outcome as limited to the returned search set, not proof that the original claim remains correct.
- The guarded citation validation/repair step runs after both `retrieve` and `verify_claim` answer generation. It accepts a repair only when all IDs map and the original wording remains unchanged apart from citation markers/whitespace.
- `verification_trace` records each Tavily query, search type, raw result count and unique-source count. The same trace is included in the per-turn audit and Latest Graph State serializer.

The claim-verification search/query strategy, source-authority ranking, verdict taxonomy and broader research-evaluation method remain future work; this task improves citation mapping and execution traceability, not the scientific reliability of the verdict.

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
- Per-search verification trace: provider, search type, query, raw result count and unique-source counts.
- Retrieval-attempt count and query-rewrite count.
- Relevance result and explanation.
- Citation manifest supplied to answer generation.
- Every inline citation ID, including each member of comma-separated groups such as `[S1, S2]`, unmapped citation IDs, a missing-inline-citation flag and citation-repair attempted/succeeded flags.
- A bounded answer preview.

The normal state fields `citation_manifest`, `verification_results`, `verification_queries` and `verification_trace` expose the latest turn directly. The `turn_audit` list provides the recent turn history. The app serializer exposes these fields through the existing Latest Graph State expander.

Old checkpoint records remain readable. Older turns are not retroactively assigned manifests because their original retrieved documents/tool results may not be available in the old checkpoint snapshot. Audit records begin with turns executed after this branch is deployed.

## 4. Metadata and honest limitations

- PDF text records currently provide page and, when available, a section title. Table records provide page/table/row metadata. Figure records provide page/caption/figure metadata.
- Markdown/HTML/TXT records may not provide page numbers or section metadata. PaPEER reports only metadata that exists; it does not invent page numbers.
- ArXiv records use the loaded paper title and its ArXiv abstract URL where present in the document metadata.
- Source IDs are local to one answer/turn. `[S1]` in a later answer is a different mapping from `[S1]` in an earlier answer; the per-turn manifest makes that explicit.
- A valid mapping proves that the label points to a retrieved record. It does not independently prove that the record entails the associated sentence. Semantic citation/entailment validation is not introduced here.
- The answer context is bounded to 12 retrieved chunks and the source manifest to 12 source-location groups; claim verification retains up to 10 Tavily records. Conditional citation repair can add one Gemini call only when inline IDs are absent/invalid. Properly cited answers incur no repair call.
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
- Collapsing formatted/flattened renderings of the same table location while retaining the best-structured extraction.
- Grouping multiple HTML/ArXiv chunks under one source ID while retaining chunk indexes, and preserving distinct PDF pages/sections.
- Conditional citation repair for missing/unknown inline IDs, with strict no-rewrite acceptance checks.
- Anti-redundancy guidance in the grounded-answer prompt.
- Bounded retention of recent turn audits.
- Capture of current-turn tool-call arguments and tool-result previews.
- Claim-verification paper-to-Tavily-URL mapping.
- Final answer inclusion of a deterministic source map.

These are mocked/unit tests; they do not call live Gemini, Tavily or Qdrant. The final Task 1 implementation passed 48 tests in the PR check [49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661), and the post-merge main check [49236072242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49236072242) also passed 48 tests, parser smoke imports and Python compilation. The owner then completed the final five-question mixed live retest documented in Section 9.

## 7. Validation outcome

The merge gate is complete. The owner validated the feature locally using the existing session and documents (no re-upload was needed). For each answer, the review compared:
1. Inline `[S#]` labels with the source map appended to the answer.
2. Source map title, page, section and element type with the actual loaded document.
3. The graph's `citation_manifest` with the source map shown to the user.
4. The newest `turn_audit` entry with the actual route, tool calls, queries and result previews.
5. Response latency against the existing Part 2 baseline.

The source labels and graph audit were accepted for the tested cases, and Task 1 was merged through PR #7. Semantic entailment between each citation and its sentence remains outside this milestone.

## 8. Initial five-question live review and resulting fixes

The owner tested five genuine questions in the existing Streamlit session and attached the answer outputs plus full Graph State snapshots.

- **Policy bonus calculation:** The answer and ₹1,72,800 calculation were correct. The source map duplicated the page-6 bonus table as two IDs (formatted and flattened versions with identical table metadata). The merged implementation deduplicates that exact table location and keeps the better structured representation.
- **Exactly ₹50 lakh procurement threshold:** The interpretation was correct, including the fact that the policy did not define “at or above”, but the answer omitted inline citation IDs. A guarded citation-only repair is now attempted for missing/unknown IDs. Three overlapping Qdrant retrieval calls were observed and are deferred to the retrieval-efficiency milestone.
- **DKGE entity/relation contexts:** The main explanation was broadly correct but repeated its relation-path discussion. The source map listed seven entries for the same ArXiv HTML URL. Those chunks now share one source ID while retaining their chunk indexes, and the grounded prompt explicitly discourages repeating explanations under multiple headings.
- **GPT-4 visual inputs:** Source IDs mapped to the technical report's actual pages/sections. The answer correctly stated that the retrieved report did not provide specific visual-only reasoning limitations; this absence must not be filled with invention.
- **LangGraph SQLite persistence:** All citation IDs mapped to the actual Tavily result titles and URLs, but the returned results were third-party blogs/Q&A rather than official LangGraph documentation. Source authority/ranking is a Tavily retrieval-quality issue deferred to the next milestone.

Task 1 is merged into main. The final PR and post-merge main CI runs each passed 48 tests. The first five-question review above is historical test evidence; the final mixed retest and current remaining limitations are recorded in Section 9.


## 9. Final status and current main baseline (16 December 2026)

Task 1 is complete and merged through [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7). It added deterministic source maps, guarded citation repair and a bounded per-turn Graph State audit, including correct parsing of grouped citation IDs such as [S1, S3].

Subsequent milestones extended the same graph without removing Task 1's traceability:
- Milestone S main-chat streaming merged through [PR #8](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8).
- Task 2 Qdrant Dense + native BM25 + RRF and ordinary Tavily improvements merged through [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9).
- Task 3 evidence-led claim verification merged through [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10).
- Prompt-quality improvements merged through [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13).

**Current application-code baseline on main:** `e38333e3bb11a117157fbd961cd26a9f950eff2c`. GitHub Actions [run #49538817197](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49538817197) passed 150 tests with 2 warnings on this baseline.

The source-map/audit behaviour provides traceability, not semantic entailment verification. Citation labels prove that a label points to a retrieved record; they do not prove that the evidence supports every adjacent sentence.

The current live claim-verification boundary is the UBE result described in CLAIM_VERIFICATION_DESIGN.md: it remained Inconclusive because exact original-passage traceability and requested-study quotation assessment were incomplete. Do not treat source-map completeness or quote provenance as proof of scientific correctness.

Continue future improvements from the current `main` on a focused feature branch after the owner selects a scope. Preserve existing sessions, checkpoints, caches, extracted assets and all Qdrant data.