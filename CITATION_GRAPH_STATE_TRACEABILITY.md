# PaPEER — Citation and Graph-State Traceability

**Implementation branch (merged):** `feature/citation-graph-state-traceability`
**Base commit:** `710e557ccdd208b71f7a27adc131c1f4b8113f9e`  
**Status:** Task 1 was merged into `main` through [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7), merge commit `fb69afb49ca3265beaa8d8e077e0f3e89dfa1c2e`. The final PR CI run [49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661) passed 48 tests, parser smoke checks and Python compilation. The five-question mixed live retest covered retrieval, claim verification and direct answer; grouped citation IDs are now parsed in source maps and per-turn audit. Retrieval quality and claim-verification methodology remain separate future work.
**Scope:** Task 1 — source-ID mapping in user-facing answers and per-turn LangGraph evidence/audit records.

> **Current implementation note (PR #15):** Task 1's original guarded citation-only repair remains part of the historical traceability design and is still used by the claim-verification/report formatting path where required. Ordinary grounded `retrieve` answers now use a stricter path: the structured grounding verifier selects the evidence ID and supplies an exact same-source quotation; deterministic checks validate the claim and quote; only then does Python attach that verifier-selected ID to the draft. A source-map entry alone never authorizes an inline citation. See [HALLUCINATION_CONTROL.md](HALLUCINATION_CONTROL.md) for the current full contract and live acceptance status. PR #15 code merge commit: `465579160a862d892c38acb0cb54e9520cecd161`; post-merge CI #49568406577 passed 181 tests (2 warnings). Subsequent documentation-only commits were added directly to remote `main`.

## 1. Goals

This change makes source references inspectable and repeatable:

- Each generated `[S#]` reference maps to an actual retrieved Qdrant or Tavily document record.
- Each `[W#]` reference in claim-verification output maps to an actual Tavily search result URL.
- Document source maps include document title, source filename/URL, section and page when those values exist in metadata; table/figure locators are included when available.
- Web source maps include result title, exact URL and published date when Tavily supplies it.
- The existing Latest Graph State panel exposes a per-turn record of routing, search/tool activity, relevance decision, source manifest and citation checks.
- Source grouping and source maps are generated deterministically from metadata already returned by the tools. For current grounded retrieval answers, missing inline IDs are assigned only from the structured grounding verifier's evidence ID after an exact same-source quotation and deterministic claim/value checks pass. This assignment is local/deterministic and does not make another citation-repair LLM call. The guarded Gemini citation-only repair remains for the claim-verification/report formatting path where required.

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
7. For the current grounded retrieval path, the answer-grounding verifier assesses each factual claim and returns an evidence ID plus an exact quotation from that same source. After the deterministic quote, claim-coverage and value checks pass, Python attaches that verifier-selected source ID to the uniquely located draft claim. It never assigns a citation solely because a source appears in the manifest/map. If a claim cannot be located uniquely or any check fails, the draft is withheld. The claim-verification/report formatting path retains its guarded citation-only repair where needed.
8. Record valid/unmapped IDs, citation-assignment or repair attempted/succeeded status and the grouped source manifest in the per-turn audit. Parse both single labels (`[S1]`) and comma-separated groups (`[S1, S2]`) into individual IDs consistently across citation assignment, repair, source-map output and audit extraction.

The source map describes the distinct source locations represented by the evidence supplied to the model; it does not claim that every retrieved chunk supports every sentence. Several chunks may share one source ID when they refer to the same underlying source/location. If evidence verification cannot safely establish a citation for a factual claim, the grounded draft is withheld; a source map is still shown only as a record of what was retrieved, not as proof that each record supports the answer.

### Web results in the retrieval route

Tavily's existing result title, URL, publication date (if supplied), score (if supplied) and search query are retained in the LangChain document metadata used for answer generation. These fields are carried into the source manifest. No second Tavily request is made.

### Claim-verification route

The general-web and ArXiv-targeted Tavily search workflow remains unchanged in its query strategy, but its evidence traceability is strengthened:

- Results are grouped by canonical paper identity. arXiv abstract, HTML, PDF and Ar5iv URL forms for the same arXiv ID share one `[W#]` source ID.
- Every exact returned URL is retained in `source_urls` and displayed as an alternate URL in the source map; search types, snippets, publication date and score are retained.
- Superseding-paper URL matching uses canonical source identity rather than exact URL string equality.
- When no superseding papers are identified, the answer still cites the returned search-result records in a clearly labelled section. It explicitly describes the outcome as limited to the returned search set, not proof that the original claim remains correct.
- The guarded citation validation/repair step remains on the claim-verification/report formatting path where required. Ordinary grounded `retrieve` answers use the verifier-selected ID and deterministic post-validation assignment described above; they do not rely on the citation-only repair model call.
- `verification_trace` records each Tavily query, search type, raw result count and unique-source count. The same trace is included in the per-turn audit and Latest Graph State serializer.

The claim-verification search/query strategy, source-authority ranking, verdict taxonomy and broader research-evaluation method remain future work; this task improves citation mapping and execution traceability, not the scientific reliability of the verdict.

### Direct-answer route

The current `direct_answer` route is limited to bounded user-text transformations and explicitly fictional/creative output; those outputs do not assert retrieved facts and do not receive document/web citations. General factual questions are routed to the web-grounded retrieval path. The audit still records `direct_answer` when a bounded non-factual task uses that route.

The separate `/btw` side channel remains outside the LangGraph chat flow and is not covered by this turn-audit record. Since PR #15, factual BTW answers must use extracted source-page text and pass the shared grounding validator before display; see HALLUCINATION_CONTROL.md.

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
- Historical conditional citation repair for missing/unknown inline IDs, with strict no-rewrite acceptance checks.
- Current grounded-retrieval integration test where the draft omits inline IDs and the verifier-selected citation is attached only after exact-source quote/value validation.
- Per-source verification for multi-citation claims, so an unchecked extra source ID cannot be legitimized by one valid quote.
- Anti-redundancy guidance in the grounded-answer prompt.
- Bounded retention of recent turn audits.
- Capture of current-turn tool-call arguments and tool-result previews.
- Claim-verification paper-to-Tavily-URL mapping.
- Final answer inclusion of a deterministic source map.

These are mocked/unit tests; they do not call live Gemini, Tavily or Qdrant. The final Task 1 implementation passed 48 tests in the PR check [49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661), and the post-merge main check [49236072242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49236072242) also passed 48 tests, parser smoke imports and Python compilation. The owner then completed the final five-question mixed live retest documented in Section 9.

## 7. Validation outcome

The original Task 1 merge gate was completed and merged through PR #7. The current main additionally includes PR #15's post-merge CI run #49568406577 (181 passed, 2 warnings). The owner later observed four false refusals on live document questions because drafts omitted inline IDs; the citation-assignment fix has merged, but those four questions still require a live rerun. Do not treat the old Task 1 live acceptance as acceptance of the new PR #15 grounding behaviour.

For any live citation review, compare:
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


## 9. Final status and current main baseline (15 December 2026)

Task 1 is complete and merged through [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7). It added deterministic source maps, guarded citation repair and a bounded per-turn Graph State audit, including correct parsing of grouped citation IDs such as [S1, S3].

Subsequent milestones extended the same graph without removing Task 1's traceability:
- Milestone S main-chat streaming merged through [PR #8](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8).
- Task 2 Qdrant Dense + native BM25 + RRF and ordinary Tavily improvements merged through [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9).
- Task 3 evidence-led claim verification merged through [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10).

Task 3 reconciled PR CI #250 and post-merge main CI #251 passed 138 tests (2 warnings); the owner also confirmed 138 local tests passing on synchronized main. The source-map/audit behaviour remains a traceability feature, not semantic entailment verification. Citation labels prove that a result maps to retrieved evidence; they do not prove that the evidence supports every adjacent sentence.

The current live claim-verification boundary remains the UBE result described in CLAIM_VERIFICATION_DESIGN.md: it was Inconclusive because original-passage traceability and requested-study quotation assessment were incomplete. Do not treat source-map completeness or quote provenance as proof of scientific correctness.

Continue future improvements from the latest main on a focused feature branch. No next improvement scope is preselected; the owner will specify it. Preserve existing sessions, checkpoints, caches, extracted assets and all Qdrant data.
