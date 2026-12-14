# PaPEER — Next-Phase Roadmap and New-Chat Handoff

**Last updated:** 14 December 2026  
**Repository:** https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers  
**Local project folder:** C:\\PaPEER\\rag-papeer-project-main  
**Verified local/remote baseline before this documentation-only update:** `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`  
**Status:** Planning document. The work listed below is not yet implemented. Read this together with PROJECT_HANDOFF.md and the linked milestone documents before changing code.

## 1. Purpose and execution order

This document transfers the complete current position of PaPEER into a fresh development chat. It records what has already been merged and live-tested, what the latest graph/answer review showed, and the exact order for the next improvements.

The next work must follow this order:

1. **Main-chat streaming output** — implement and validate progressive output for the normal chat workflow. This is the prerequisite and should be completed on its own feature branch.
2. **Task 2A — Qdrant document-retrieval precision** — diagnose and improve document candidate quality, ranking, redundancy and evidence coverage.
3. **Task 2B — Tavily web-retrieval quality and efficiency** — improve authority, freshness, result selection and repeated-search behaviour for ordinary web retrieval.
4. **Task 3 — claim-verification redesign** — redesign the evidence-gathering and verdict process only after retrieval improvements are tested and accepted.

Do not combine all of these into one large feature branch. Complete, test, document and merge each focused milestone before starting the next. Task 2A and 2B are separate logical workstreams; keep their changes attributable and measurable. Task 3 must not begin before both Task 2 workstreams are accepted.

This ordering is intentional: streaming improves the user-facing interaction without changing the retrieval methodology; retrieval then improves the evidence foundation; claim verification depends on that evidence foundation.

## 2. Current project and repository baseline

PaPEER is a personal-use, single-user research-paper assistant built with Streamlit, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily and SQLite. The canonical repository is the URL at the top of this document.

The implementation baseline already includes:

- **Part 1 — document ingestion and resumable indexing:** page-aware PDF extraction, Markdown/HTML/TXT ingestion, table and figure records, optional cached Gemini Vision descriptions, batched Qdrant indexing, deterministic point IDs, retry/backoff and resumable jobs.
- **Part 2 — document-aware routing and retrieval feedback:** router context includes uploaded document titles, automatic retrieval-tool choice, active-turn tool context, bounded Qdrant/Tavily evidence previews, optional exact document-title scoping using bounded client-side filtering, relevance assessment, one evidence-preserving query rewrite and grounded answer prompts.
- **Task 1 — citation and graph-state traceability:** merged through PR #7. It adds deterministic per-turn source manifests, source/location grouping, duplicate table-location collapse, canonical arXiv source grouping while retaining exact alternate URLs, guarded citation-only repair, verification search traces and a bounded 25-turn audit history.

### Task 1 merge and CI

- PR: [#7 — Add citation and graph-state traceability](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7)
- Merge commit: `fb69afb49ca3265beaa8d8e077e0f3e89dfa1c2e`
- Final feature head merged by PR: `b07258aa87230baafbe500fce1376476bad5eaf5`
- PR CI: [run 49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661) — 48 tests passed, including parser smoke checks and Python compilation.
- Post-merge main CI: [run 49236072242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49236072242) — 48 tests passed, parser smoke imports and compilation.

The final Task 1 implementation also fixed a subtle audit bug: citations written as comma-separated groups, for example [S1, S3], are now expanded into individual IDs by the parser. The same helper is used for source-map validation, guarded repair and turn-audit extraction. Tests cover extraction, ordering, deduplication and grouped-ID validation.

### Local Git synchronization already confirmed by the owner

On 14 December 2026, the owner switched the local checkout to main, fast-forwarded it from origin/main, and verified:

- Local branch: main.
- Local HEAD: `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`.
- origin/main: `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`.
- git status --short --branch: clean, shown as main...origin/main.
- The local branch had been 33 commits behind and was successfully fast-forwarded; no reset or clean operation was used.

This verification applied to the main branch immediately before this documentation-only update. Because the following documentation changes are being committed to GitHub main, the next chat must run a normal safe fetch + fast-forward-only pull and verify local HEAD equals origin/main again before creating a feature branch.

## 3. Latest Task 1 live retest — five mixed questions

The owner reviewed the generated answers together with the full LangGraph state and audit output. The five latest test cases covered Qdrant document retrieval, Tavily web retrieval, claim verification and direct answering.

| Test | Route and observed result | Interpretation / remaining follow-up |
|---|---|---|
| Meridian performance bonus | Qdrant retrieval. The final result was correct: ₹1,72,800. The source manifest no longer emitted duplicate source entries for the same page-6 bonus table location. | Task 1 source grouping worked. Continue watching candidate-level duplicate/redundant retrieval in Task 2A; source-manifest deduplication does not itself guarantee optimal Qdrant ranking. |
| DKGE entity/relation contexts and paths | Qdrant retrieval. One source ID, [S1], represented the same ArXiv HTML paper with seven contributing chunk indexes. | Source grouping and chunk-index traceability worked. Some explanatory repetition remained in the answer; answer concision and retrieval evidence selection can be reviewed in Task 2A, without treating this as a Task 1 blocker. |
| LangGraph SQLite persistence/checkpointer/thread_id | Tavily retrieval. The audit captured two searches, including a targeted official-documentation query, and the answer/source records mapped. The answer still included weak/tertiary material and a questionable constructor claim. | Traceability is working, but the answer demonstrates Task 2B work: prefer authoritative/official sources, distinguish supported API statements from uncertain claims, and avoid weak sources dominating the synthesis. |
| Verify the DKGE paper claim about longer relation paths | verify_claim. Four unique web/paper source records were retained, the original arXiv paper identity was canonicalized across URL variants, and all emitted source IDs mapped. The verdict was inconclusive rather than claiming the original finding was proved. | Task 1 traceability worked. The search coverage, primary-paper inspection and evidence-comparison method remain Task 3. |
| Explain softmax | direct_answer. No retrieval calls or citation manifest were used; the answer and numerical example were appropriate. | The direct-answer path remains a no-retrieval path. Main-chat streaming is still absent and is the next prerequisite. |

This is a qualitative, five-question functional retest, not a statistically representative accuracy benchmark. It establishes that the tested paths ran and that the trace records were useful; it does not certify general factual accuracy.

## 4. Current implementation boundaries that must be understood

### 4.1 Main-chat output is not streaming yet

The current normal-chat path in app.py calls graph.invoke(input_state, config), obtains the completed graph result, extracts the answer field and renders the result once. The final answer node in backend/rag_graph.py uses llm.invoke() for the retrieve and direct_answer routes. The verify_claim route currently assembles its formatted final answer from the structured verification result and the retained source manifest.

The separate /btw side channel already iterates over handle_btw(query) chunks and updates a Streamlit placeholder. It is not the normal LangGraph chat path, is not saved in the regular chat history and does not use the active chat's Qdrant/checkpoint flow. Do not mistake this existing /btw behaviour for main-chat streaming.

### 4.2 Retrieval baseline

The current retrieval path is already more capable than the original baseline:
- The top-level router selects retrieve, verify_claim or direct_answer.
- For retrieve, the agent chooses between Qdrant and Tavily; the router itself does not choose the specific tool.
- The retrieval agent uses automatic tool choice and may stop when evidence is sufficient.
- At most three sequential tool calls are allowed in a retrieval cycle.
- One query rewrite is allowed when relevance checking judges the evidence insufficient/off-topic; useful first-pass evidence is retained.
- Qdrant title scoping uses bounded client-side filtering over one ordinary similarity search because existing collections cannot be assumed to have a payload index.
- Evidence is deduplicated and bounded before the final answer, with source labels and a deterministic source map.

Part 2 is implemented and merged. Task 2A/2B are follow-on quality improvements; do not rewrite the entire Part 2 architecture without identifying a concrete failure in the trace.

### 4.3 Task 1 traceability boundaries

The citation manifest maps a displayed source ID to a retrieved Qdrant or Tavily record/location. Grouping identical HTML/ArXiv source identities and table locations reduces duplicate source labels. The per-turn audit retains route, relevant tool/search traces, manifest, citation IDs, repair flags and answer preview.

This proves source-ID-to-record mapping, not semantic entailment. It does not independently prove that a cited record supports the particular sentence beside it. Semantic citation-entailment validation is not part of Task 1 and should not be silently claimed as implemented.

## 5. Milestone S — main-chat streaming output (do this first)

**Suggested branch:** `feature/main-chat-streaming`  
**Status:** Not started. `/btw` streaming exists, but main-chat streaming does not.

### Goal

Display the normal assistant answer progressively while the LangGraph turn runs, rather than waiting for graph.invoke() to finish and then displaying the completed answer in one operation.

The goal is a responsive user-facing answer, not exposure of internal model reasoning or raw tool activity.

### Required coverage

The new implementation must be designed for all three main-chat routes:

- **direct_answer:** stream the generated general-knowledge answer.
- **retrieve:** allow the grounded answer text to appear progressively; once generation completes, append the final deterministic source map and finalize citation/audit state.
- **verify_claim:** progressively present the user-facing verification result. Inspect the current structured-result generation and graph APIs first; choose a design that does not expose internal reasoning or fabricate token-generation semantics.

The implementation may show a small user-facing progress/status indicator for routing, document search or web search, but must not display hidden chain-of-thought, private reasoning, or raw internal agent messages as if they were the final answer.

### Acceptance requirements

1. Main chat visibly updates during answer generation instead of displaying only after the complete graph invocation.
2. Final displayed text is exactly consistent with the completed graph answer, including citation appendix/source map where applicable.
3. Inline citation repair, source maps, citation manifest, turn_audit and the final assistant message in the LangGraph checkpoint remain correct.
4. The completed assistant text saved in st.session_state.chats is identical to the final answer shown in the UI; no duplicate, truncated or out-of-order assistant messages.
5. Existing session UUIDs and configurable thread_id remain unchanged. Switching chats must not mix stream output between sessions.
6. Errors, empty responses and interrupted/failed generation have explicit behaviour. A partial display must not silently be committed as a successful final answer or leave checkpoint/history inconsistent.
7. Do not emit router prompts, retrieval-agent reasoning, raw tool arguments or internal graph messages to the user. Only final answer content and safe progress labels may be displayed.
8. Preserve the current /btw behaviour; it is already a separate streaming side channel and is not the target of this task.
9. Avoid adding a second model generation or duplicate API call solely to obtain streaming. Inspect installed LangGraph/LangChain/Gemini versions and select a compatible streaming approach.
10. Do not change retrieval algorithms, Qdrant schema, embeddings, claim-verification methodology or ingestion while implementing streaming.

### Implementation investigation before coding

Read app.py around chat rendering/input and graph.invoke; read generate_answer_node and the route graph in backend/rag_graph.py; inspect model construction in backend/config.py/rag_graph.py and the exact installed versions in pyproject.toml and uv.lock. Then determine how the chosen LangGraph stream mode and ChatGoogleGenerativeAI streaming interface interact with node output, final state, citation post-processing and the SQLite checkpointer.

Do not assume that concatenating every messages-mode event is correct. Tool/agent/model messages may be emitted for internal nodes. Filter events so that the UI only renders the intended final-answer stream. Confirm how the final source map and audit are emitted after streamed text is complete.

### Validation

- Add mocked tests for streamed chunk ordering, final answer assembly, empty output, provider/stream exceptions, all three routes, citation/source-map finalization and audit/checkpoint consistency.
- Ensure the existing complete test suite remains green.
- Locally test at least one existing Qdrant question, one Tavily question, one claim-verification question and one direct-answer question. Use existing session documents/collections; do not re-upload already indexed papers.
- Compare the answer shown while streaming with the final answer saved in chat history and graph state.
- Measure response-to-first-token and total response time, and confirm no unnecessary extra model/API call was introduced.
- Update README, PROJECT_HANDOFF and this roadmap only after the implementation and tests are verified. Merge only after owner acceptance.

## 6. Task 2A — Qdrant document-retrieval precision

**Suggested branch:** `feature/qdrant-retrieval-precision`  
**Status:** Planned; do not start until main-chat streaming is accepted and merged.

### Observed reason for this work

Meridian and DKGE questions generally retrieved useful document-specific evidence. The traces nevertheless showed repeat/overlapping retrieval of the same source/page and, in earlier tests, formatted and flattened versions of the same table. Task 1 now collapses identical table locations in the citation manifest, but that does not guarantee the Qdrant candidate set itself is free from redundant or poorly ranked passages.

Part 2's source-title filter is a bounded client-side post-filter. It can return fewer than k results if the requested title is not represented in its over-fetched candidate set. The relevance check is LLM-based and bounded; its judgement and evidence coverage need live measurement.

### Scope to investigate

1. Inspect Qdrant candidate traces for the same questions, including score, source, title, page, section, element type, chunk index and duplicate/overlap characteristics.
2. Determine whether the main problem is embedding similarity, chunk granularity, candidate over-fetch, source-title filtering, duplicate passages, document diversity or relevance assessment. Do not assume a reranker is the answer.
3. Improve evidence coverage for multi-part questions while reducing repeated chunks from the same page/table/location.
4. Assess whether exact source selection behaves correctly in a chat containing several papers/documents, including cases where one named source has no candidate within the bounded over-fetch.
5. Compare options only after establishing a baseline: current dense search, metadata-aware post-processing, diversified candidate selection, query variants, lightweight reranking or hybrid lexical+dense retrieval. Add complexity only when measured gains justify latency, cost and operational burden.
6. Check whether the relevance evaluator is too lenient, too strict or missing one sub-question. Preserve the original question and current audit evidence.
7. Keep source citation mappings consistent with the exact records selected for answer generation.

### Guardrails

- Do not change gemini-embedding-001, its 3,072 dimension, task types or embedding cache namespace as part of an unplanned experiment.
- Do not change existing Qdrant collection names, vector dimensions, distance metric, payload schema/indexes, point IDs or stored vectors without an explicit migration plan.
- Preserve session isolation and all existing documents.
- Do not modify document ingestion/chunking in the same change unless the trace proves ingestion is the cause and the owner explicitly approves the scope.
- Keep the retrieval call ceiling and added LLM/API calls bounded; report latency and cost trade-offs.
- Do not add a reranker, new external provider or hybrid index solely because it is fashionable.

### Evaluation

Use the existing Meridian policy and DKGE paper sessions plus a multi-document session if available. Include precise lookup, table/numeric, multi-part conceptual and cross-document/source-specific questions. Review actual candidate traces and graph audits, not only polished final answers.

Report at minimum: relevant evidence coverage, precision of the top-k candidates, duplicate/redundancy rate, source/page coverage for multi-part questions, citation-to-selected-record mapping, retrieval calls and end-to-end latency. Define practical acceptance criteria with the owner before implementation.

## 7. Task 2B — Tavily web-retrieval quality and efficiency

**Suggested branch:** `feature/tavily-retrieval-quality`  
**Status:** Planned; start after Task 2A is accepted, unless the owner explicitly changes the sequence.

### Observed reason for this work

The LangGraph SQLite persistence answer used third-party blogs/Q&A where official LangGraph documentation should have been preferred. The Gemini embedding-model answer mixed official documentation with outdated or experimental model names. In the latest SQLite retest, the audit showed two Tavily searches, including a targeted official-documentation search, but weak sources and a questionable constructor assertion still appeared in the final answer.

This is an ordinary Tavily retrieval-path problem. It is separate from the claim-verification algorithm, which remains Task 3.

### Scope to investigate

1. Inspect raw Tavily results and queries in the per-turn audit, including title, exact URL, snippet, published date, score and search intent.
2. Improve query formulation so it targets the relevant official documentation, primary source or original publication where appropriate.
3. Evaluate authority and source class: official documentation/vendor references, primary research papers, standards/government sources, credible secondary analysis and low-quality/tertiary sources.
4. Evaluate freshness: distinguish publication/update dates from event dates, current APIs from archived/experimental versions, and sources that are relevant but stale.
5. Deduplicate repeated/near-identical results and canonicalize URL variants without discarding the exact source URLs needed for attribution.
6. Reduce superficial query rewrites and repeated searches for the same information. Use evidence sufficiency and targeted missing-information searches to stop early.
7. Improve the answer's source selection and uncertainty language; an authoritative source should support the exact API/version claim, not merely share the topic.

### Guardrails and evaluation

- Keep Task 2B focused on the ordinary retrieve route and its web_search tool. Do not redesign verify_claim query strategy or verdict methodology here.
- Do not claim a source is official or current without inspecting its domain and content/date.
- Do not treat Tavily relevance scores alone as proof of authority or truth.
- Keep calls, retries, added model steps and latency bounded. No new provider without owner approval.
- Test the LangGraph SQLite/checkpointer question and current Gemini embedding API/model questions, plus additional current-information queries selected with the owner.
- Report source-authority mix, freshness/date coverage, relevant-primary-source hit rate, duplicate result rate, number of searches/tool calls, answer-source alignment and total latency.

## 8. Task 3 — claim-verification redesign

**Suggested branch:** `feature/claim-verification-redesign`  
**Status:** Planned; do not begin until Task 2A and Task 2B are validated and accepted.

### Existing prototype and observed limitations

The current verify_claim route performs a general Tavily search and an arXiv-targeted search. The current query patterns are broad, and Gemini synthesizes a structured ClaimVerificationResult from returned search records. Task 1 now preserves search traces and maps returned source IDs, including multiple URL forms of one arXiv paper, to canonical source identities.

Task 1 improved traceability, not scientific verification quality. The recent mixed tests showed both an improved, properly inconclusive DKGE result and older cases with generic conclusions, weak secondary sources or no meaningful paper list. A lack of returned papers is not proof that the original claim remains correct. The current flow also does not first inspect the claim's original passage in the active Qdrant corpus.

### Design goals for the redesign

1. Extract the exact claim being checked and preserve its scope, conditions, dataset, model/version, metric and comparison baseline. Do not broaden a narrow claim into a different proposition.
2. Identify the original paper/source and its exact supporting passage or reported result when available. Decide how to use the active Qdrant corpus before or alongside external discovery.
3. Break compound claims into testable subclaims where needed; preserve relationships between them.
4. Search for relevant later work that supports, contradicts, qualifies, reproduces, fails to reproduce or supersedes the original finding. Search coverage should not be limited to arXiv if stronger sources exist elsewhere.
5. Inspect source identity, publication date, version, publication venue/source type and exact supporting passage where available. Distinguish a preprint from a peer-reviewed version and avoid counting URL mirrors as independent papers.
6. Build an evidence matrix that distinguishes supporting, contradictory, qualifying and unrelated evidence, with title, year/date, source URL, study type and a concise evidence summary.
7. Define calibrated verdict semantics with the owner before coding. Candidate states may include supported, contradicted, partially supported/qualified and inconclusive/insufficient evidence; this list is a design proposal, not an already-approved implementation contract.
8. Explain search coverage and limitations. Never infer "still valid" from an empty search result or lack of a directly superseding paper.
9. Ensure every named paper and factual claim maps to the exact evidence record; retain uncertainty where the available source snippets or full text are insufficient.
10. Use live test claims with known supporting, contradictory, qualifying and inconclusive evidence, and inspect the source papers rather than judging only the prose.

### Separation from Task 1 and Task 2

Task 1 supplies traceable source records and audit trails. Task 2A improves Qdrant evidence retrieval; Task 2B improves ordinary Tavily web retrieval. Task 3 redesigns how those sources are discovered, compared and translated into a calibrated claim-verification outcome. Do not retroactively describe the current prototype as satisfying these goals.

## 9. Protected data and non-destructive Git rules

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

## 10. Handoff checklist for the next chat

1. Read README.md, PROJECT_HANDOFF.md, this document, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, DOCUMENT_INGESTION.md and DOCKER_GUIDE.md.
2. Inspect the current implementation before changing it: app.py; backend/config.py, models.py, rag_graph.py, vector_store.py, paper_loader.py, pdf_processor.py, vision_processor.py, llm_utils.py and btw_handler.py; tests; pyproject.toml, uv.lock, requirements files; Docker files and GitHub Actions workflows.
3. Run the safe local Git synchronization check. At the time of writing, the confirmed pre-documentation baseline was `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`; the documentation commits may have advanced origin/main. Pull only with --ff-only and verify local HEAD equals origin/main.
4. Confirm the working tree is clean and main is the current branch before creating `feature/main-chat-streaming`.
5. Work only on main-chat streaming first. Do not start Task 2A, Task 2B or Task 3 in the streaming branch.
6. Before coding, explain the streaming design and how it preserves graph state, final citations/source map, session history and error handling. Then implement the focused change, add tests, run full CI and conduct local live route coverage.
7. After the streaming milestone is accepted and merged, move to Task 2A, then Task 2B, and finally Task 3. Re-read the relevant sections and agree the measurable acceptance criteria before each milestone.
8. Keep documentation synchronized with verified code; never claim a planned item is implemented.

## 11. New-chat starter prompt

Use the following prompt in the new chat:

> You are continuing my PaPEER project. First read the GitHub documentation in this repository: README.md, PROJECT_HANDOFF.md, NEXT_PHASE_ROADMAP.md, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, DOCUMENT_INGESTION.md and DOCKER_GUIDE.md. Do not start coding until you understand the full architecture, the completed Part 1/Part 2/Task 1 milestones, the latest five-question live retest, the open problems and the exact roadmap order.
>
> My local project is C:\\PaPEER\\rag-papeer-project-main. Preserve my existing .env, API keys, sessions.json, checkpoints.db and WAL/SHM files, ingestion_jobs.sqlite3 and WAL/SHM files, embedding_cache, document_assets, visual_cache, all existing session IDs, and all Qdrant Cloud collections/data. Never use git clean or git reset --hard. Do not re-upload existing indexed documents for tests.
>
> First verify local Git status, fetch origin, switch to main safely and fast-forward only. The local main was confirmed clean and equal to origin/main at c82726f1c3b1e5c6c13711db33d0cd9066ba7f82 immediately before the docs-only commits, so pull and verify the new current main SHA rather than assuming that old SHA remains HEAD. Only after confirming a clean synchronized main, create a fresh branch named feature/main-chat-streaming.
>
> The first task is ONLY main-chat streaming. The existing main chat uses graph.invoke and displays the completed answer once; the separate /btw side channel already streams and must remain unchanged. Inspect app.py, backend/rag_graph.py, config/model setup and installed LangGraph/LangChain/Gemini versions. Propose an implementation that progressively displays only user-facing final answer text for direct_answer, retrieve and verify_claim, while preserving citation repair, source maps, citation_manifest, turn_audit, final graph answer, checkpoint persistence, session history and error handling. Do not expose internal model reasoning or raw tool messages, do not introduce duplicate model calls, and do not modify retrieval/claim-verification logic in this branch. Add mocked tests and run the complete suite, then validate the four routes locally against existing sessions and compare streamed display with the final saved answer.
>
> After streaming is accepted and merged, proceed in order: Task 2A Qdrant retrieval precision; Task 2B Tavily web-retrieval authority/freshness and repeated-search efficiency; then Task 3 claim-verification redesign. Treat these as separate milestones/branches, use graph traces and measurable evidence before changing algorithms, and ask for my direction before broad architectural changes. Do not start any later task before the prior one is accepted. Update documentation after verified changes and keep GitHub main synchronized.

---

**End of roadmap.** The planned milestones above are not implementation claims. The live repository code and tests remain the source of truth.
