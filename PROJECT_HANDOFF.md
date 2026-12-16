# PaPEER Project Handoff

> Current technical handoff for continuing PaPEER. Read this together with README.md and the specialized ingestion, retrieval, citation and claim-verification guides. Repository code and tests are authoritative if prose differs.

**Project:** PaPEER — Personalised Multi-session Agentic RAG for Research Papers  
**Repository:** https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers  
**Local project path:** C:\PaPEER\rag-papeer-project-main  
**Usage model:** Personal-use, single-user workflow; not a public multi-user service  
**Runtime:** Python 3.12+, Streamlit, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily, SQLite, uv  
**Documentation checkpoint:** 16 December 2026  
**Hallucination-control code merge commit:** 465579160a862d892c38acb0cb54e9520cecd161 (PR #15).  
**Post-merge CI:** run #49568406577 — 181 passed, 2 warnings.  
**Owner-confirmed local Git state at code merge:** C:\PaPEER\rag-papeer-project-main was on `main`, clean and synchronized with `origin/main` at that SHA. Documentation-only commits have subsequently advanced remote `main`; local `main` now needs a safe fast-forward pull to obtain the documentation updates. A local full-suite run at the code merge SHA was not reported.

**Current continuation point:** `main` remains the merged hallucination-control baseline at `1220bdd992997fdf33c8638ae670266748279fd8`. Final RAG reliability work is isolated on `feature/final-rag-reliability` in draft [PR #17](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/17). It addresses grounded-answer false refusals, ordinary Tavily raw-page context, bounded Qdrant title-scoped candidate expansion, deterministic direct-transformation routing and active-document intent protection. It is not merged. GitHub Actions run #49641539138 passed 196 tests with 2 warnings on the current PR head; local full-suite validation and live acceptance remain mandatory. See `FINAL_RELIABILITY_FIX.md` for exact implementation and acceptance criteria.

## 1. Current project status

All implementation milestones through the hallucination-control improvement are merged into main:

| Workstream | Status | Reference |
|---|---|---|
| Part 1 — high-accuracy document ingestion and resumable indexing | Merged | DOCUMENT_INGESTION.md |
| Part 2 — document-aware routing/retrieval foundations | Merged | README.md |
| Task 1 — citation and Graph State traceability | Merged | [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7) |
| Milestone S — safe main-chat streaming | Merged | [PR #8](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8) |
| Task 2 — Qdrant Dense + BM25 + RRF and ordinary Tavily quality | Merged | [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9) |
| Task 3 — evidence-led claim-verification redesign | Merged | [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10) |
| Prompt quality — retrieval, relevance, rewriting, grounded/direct answers, claim assessment and `/btw` prompts | Merged | [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13) |
| Hallucination controls — factual routing, coverage, buffered answer validation, claim semantic audit, BTW grounding and verified citation assignment | Merged | [PR #15](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/15) |

Task 3 was squash-merged as 0f47ceab97cdf75952b336cba38e5bb7f3fe97b1. Its reconciled PR and post-merge checks (#250 and #251) each passed 138 tests with 2 warnings. Prompt-quality improvements were merged through PR #13. Hallucination-control PR #15 was subsequently squash-merged as `465579160a862d892c38acb0cb54e9520cecd161`. Post-merge main CI [run #49568406577](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49568406577) passed 181 tests with 2 warnings. The owner confirmed that local `main` is clean and synchronized at the same SHA.

The live GPT-4 Uniform Bar Examination (UBE) acceptance result remained **Inconclusive**. The merged safeguards prevented a scaled-score quotation from proving a percentile claim and excluded institutional news/press pages from primary-study verdict evidence. However, the requested Katz/Martínez quotation assessments and exact original-passage verification were incomplete in that live result. Treat this as an evidence-eligibility and conservative-verdict improvement, not a conclusive research comparison.

**Current immediate task:** continue PR #17 on `feature/final-rag-reliability`; do not change `main` or merge yet. First ensure the full GitHub Actions suite is green, then sync the feature branch locally with a clean-tree, fast-forward-only workflow. Run the full local suite and test the live acceptance matrix in `FINAL_RELIABILITY_FIX.md` using existing sessions/Qdrant records: general factual Tavily retrieval (including the Japan-capital false-refusal case), Qdrant document and multi-document source scoping, mixed Qdrant+Tavily retrieval, claim verification, direct-answer transformations and a creative task. Inspect Latest Graph State, citation/source maps, tool traces, repair frequency and latency. The earlier four PR #15 hallucination cases remain useful regression prompts; do not claim broad acceptance until the requested routes have been exercised.

## 2. Repository map

~~~text
.
├── app.py
├── backend/
│   ├── btw_handler.py              # Separate /btw side-channel logic
│   ├── claim_verification.py       # Source-grounded claim discovery and assessment
│   ├── config.py                   # Environment and service configuration
│   ├── llm_utils.py                # Gemini content conversion/error helpers
│   ├── models.py                   # Structured Pydantic schemas
│   ├── paper_loader.py             # PDF/TXT/Markdown/web/ArXiv loader dispatch
│   ├── pdf_processor.py            # Page-aware PDF, table and figure extraction
│   ├── rag_graph.py                # Router, tools, nodes, citations, audit, graph
│   ├── streaming.py                # Safe custom-event stream bridge
│   ├── vector_store.py             # Embeddings, cache, Qdrant and indexing jobs
│   └── vision_processor.py         # Optional Gemini Vision and visual cache
├── scripts/
│   └── diagnose_pdf_ingestion.py
├── tests/
│   ├── test_claim_verification.py
│   ├── test_document_ingestion.py
│   ├── test_main_chat_streaming.py
│   ├── test_rag_graph.py
│   ├── test_prompt_quality.py
│   ├── test_task2_retrieval.py
│   └── test_vector_store_indexing.py
├── documents/
├── .env.example
├── DOCUMENT_INGESTION.md
├── RETRIEVAL_ANSWER_QUALITY.md
├── CITATION_GRAPH_STATE_TRACEABILITY.md
├── CLAIM_VERIFICATION_DESIGN.md
├── PROMPT_QUALITY.md
├── HALLUCINATION_CONTROL.md
├── FINAL_RELIABILITY_FIX.md
├── NEXT_PHASE_ROADMAP.md
├── DOCKER_GUIDE.md
├── requirements-ingestion.txt
├── pyproject.toml
├── uv.lock
└── Dockerfile
~~~

The repository also retains the existing evaluate.py and goldens.json utilities. Runtime-created files are intentionally excluded from Git.

## 3. Application architecture

### 3.1 UI and session entry point

app.py owns the Streamlit UI, upload handling, session navigation, chat rendering and graph invocation.

- A new chat receives a UUID session ID.
- Session metadata (ID, display name, timestamps and naming state) is stored in root-level sessions.json.
- The LangGraph checkpoint thread_id is the same session UUID.
- The graph is compiled with a SQLite checkpointer using checkpoints.db.
- Each session uses a Qdrant collection named papeer_<session_id_with_underscores>.
- Loaded document titles are read from the active session's own collection.
- The sidebar shows indexing status from the local ingestion-job ledger.
- The Latest Graph State expander exposes the current checkpoint/audit information for the active chat.

Separate thread IDs and Qdrant collections isolate normal chats from one another. This is not user authentication, per-user authorization or a multi-user security boundary.

### 3.2 Main LangGraph routing

The router produces one of three graph route values: `retrieve`, `verify_claim` or `direct_answer`. A factual-general request that would otherwise enter `direct_answer` is promoted to web-grounded retrieval; `direct_answer` is reserved for bounded text transformation and explicitly creative/fictional output.

~~~text
User message
    |
    v
router_node
    |
    +-- direct_answer (bounded writing/fiction only) --+
    |                                                   |
    +-- verify_claim --> verify_claim_node --------------+--> generate_answer_node --> END
    |                         |
    |                         +-- active-session Qdrant lookup (read-only)
    |                         +-- claim/scope extraction
    |                         +-- four focused Tavily Basic searches
    |                         +-- quote validation/evidence matrix
    |
    +-- retrieve --> agent_node
                        |
                        +-- retrieve_from_vectorstore (Qdrant hybrid)
                        +-- web_search (Tavily Basic)
                        |
                        v
                   relevancy_check_node
                        |
                        +-- relevant ------------------> generate_answer_node
                        |
                        +-- not relevant, rewrite unused
                        |          |
                        |          v
                        |     query_rewrite_node --> agent_node
                        |
                        +-- not relevant after one rewrite --> answer/abstain
~~~

**Route normalization:** if the router proposes `direct_answer` for a factual knowledge question, `router_node` promotes it to `retrieve` with `web_grounding_mode=true`. The agent then uses the Tavily-only retrieval surface and the same buffered grounded-answer validator; unrelated active-session Qdrant documents are not consulted. Only bounded user-text transformations and explicitly creative/fictional tasks remain on `direct_answer`.

For ordinary retrieval, the agent selects Qdrant or Tavily; the router does not select the specific tool. The agent gathers evidence only. One tool call is executed per agent response, sequentially, with a maximum of three tool calls per retrieval cycle. Retrieved documents are deduplicated, relevance is assessed using bounded previews, and one query rewrite is allowed.

**Explicit web-only mode:** deterministic detection selects a structurally isolated Tavily-only model/tool path. The ToolNode for that path does not contain the Qdrant tool. The web-only constraint and three-call budget survive a query rewrite. If no relevant web evidence remains, uploaded-document content and source maps are suppressed; the answer says the returned search results did not establish an update and does not claim that no update exists.

### 3.3 Direct-answer and /btw paths

- `direct_answer` is now restricted to bounded transformations of user-provided text and explicitly fictional/creative output. It must not answer factual knowledge questions.
- A general factual question independent of active-chat documents is promoted to the web-grounded retrieval mode. That mode uses the Tavily-only retrieval agent and the common grounded-answer validator, avoiding unrelated active-session Qdrant documents.
- `/btw` is a separate side-channel implemented in `backend/btw_handler.py`; factual BTW questions use extracted live source-page text plus the shared grounded-answer validator. Missing page text or failed verification causes abstention. BTW remains outside normal chat history/audit.

### 3.4 Prompt-quality and hallucination-control baselines

Prompt-quality work was merged through PR #13; see PROMPT_QUALITY.md for its historical prompt inventory. PR #15 subsequently extended factual route enforcement, structured evidence coverage, buffered grounded-answer validation, deterministic citation/value checks, claim-verification semantic auditing and BTW factual grounding. The full current implementation and live acceptance status are in HALLUCINATION_CONTROL.md.

## 4. Session state and protected data

| Data | Location | Role |
|---|---|---|
| Secrets and local configuration | .env | Gemini, Tavily and Qdrant credentials/configuration |
| Session metadata | sessions.json | Chat UUIDs, names and timestamps |
| Conversation/checkpoint state | checkpoints.db and SQLite WAL/SHM | LangGraph checkpoints keyed by thread_id |
| Ingestion job metadata/progress | ingestion_jobs.sqlite3 and SQLite WAL/SHM | Session/source/fingerprint and indexing progress |
| Searchable text, embeddings, payload metadata | Qdrant Cloud | One collection per chat session |
| Embedding cache | embedding_cache/ | Cached document/query embeddings |
| Extracted figure/table assets | document_assets/ | Local images referenced from Qdrant payload metadata |
| Vision descriptions/cache | visual_cache/ | Cached Gemini Vision outputs |

The original uploaded file is temporarily written for parsing and removed after processing. Qdrant stores extracted text records, vectors and metadata, not original PDF bytes. Extracted visual files remain local. Qdrant payloads may contain local asset paths; do not delete referenced assets while relying on those records.

**Non-destructive rule:** preserve .env, sessions.json, checkpoints.db and its WAL/SHM, ingestion_jobs.sqlite3 and its WAL/SHM, all caches/assets, session UUIDs, LangGraph thread IDs, and every Qdrant collection/point/vector/payload/ID. Git operations do not modify remote Qdrant Cloud, but code changes or manual cleanup can.

Never use git clean, git reset --hard, destructive folder deletion, force-pushes or manual Qdrant collection recreation as synchronization shortcuts. Do not re-upload already-indexed papers merely to test retrieval.

## 5. Document ingestion and indexing

The supported loader dispatch is in backend/paper_loader.py:

| Input | Implementation |
|---|---|
| PDF and downloaded ArXiv PDF | backend/pdf_processor.py via PyMuPDF/PyMuPDF4LLM |
| Markdown | Unstructured lightweight Markdown partitioner and title-aware chunking |
| Webpage | HTTP fetch, BeautifulSoup cleanup and Unstructured HTML partitioner |
| TXT | LangChain TextLoader and recursive character splitting |

### PDF and visual extraction

- A selectable text layer is checked before full extraction; scanned/image-only PDFs are rejected.
- PyMuPDF4LLM extracts page-aware Markdown, multi-column reading order, tables, raster images and vector-graphic regions. OCR is deliberately disabled (use_ocr=False); no Tesseract/Poppler OCR fallback is part of this pipeline.
- PyMuPDF table-cell extraction runs separately. Aligned multiline cells can be reconstructed into rows; large tables are split at row boundaries with repeated headers.
- Table crops are retained for visual checking. Machine-extracted cell text remains the indexed table content.
- Figures/charts/diagrams are stored as local assets with caption/context records.
- Optional Gemini Vision descriptions and table-crop checks are cached. Vision is disabled by default.
- Page coverage indicates an extracted/searchable representation, not perfect recovery of every glyph, formula, cell or plotted value.

### Resumable, quota-aware indexing

backend.vector_store.add_paper() controls embedding and Qdrant insertion after parsing.

- Default batch size: 16 parsed records (PAPEER_INDEX_BATCH_SIZE).
- Deterministic point UUIDs are derived from session, source, parsed-document fingerprint and record position.
- Existing IDs are checked in Qdrant before embedding/upsert; already stored records are skipped.
- Job progress is persisted after successful batches in ingestion_jobs.sqlite3.
- Re-upload the same unchanged source in the same chat to resume. The source file must be provided again; the job database does not store the uploaded file or parsed document bodies.
- Transient errors use bounded retries with exponential backoff, jitter and provider retry hints. Daily embedding-quota exhaustion fails fast.
- Only four statuses are valid: PENDING, IN_PROGRESS, COMPLETED, FAILED. There is no PARTIAL status.

The full parser, table, visual, configuration and diagnostic detail is in DOCUMENT_INGESTION.md.

## 6. Embeddings and ordinary retrieval

### Embeddings and vector store

- Model default: gemini-embedding-001.
- Default dimension: 3,072.
- Document/query task types: RETRIEVAL_DOCUMENT and RETRIEVAL_QUERY.
- LangChain embedding caching uses a local LocalFileStore cache.
- Session collection names are derived from the session UUID.
- Do not change the embedding model/dimension without a Qdrant schema and reindex/migration plan.

### Qdrant hybrid retrieval

Merged Task 2 implements:

Dense vector prefetch + native BM25 prefetch → Qdrant RRF fusion → existing deduplication/relevance/evidence selection

- Native BM25 reads the existing page_content payload; no separate sparse embedding model is introduced.
- The BM25 full-text index is checked/created lazily per existing session collection.
- The implementation requires Qdrant server API version 1.20.0 or newer and refuses unsafe modification of incompatible existing index settings.
- Named-document matching is a bounded client-side exact-title filter after RRF; it does not rely on an unindexed Qdrant metadata filter.
- The retriever tool schema allows a final k from 1–10 (default 4). Candidate pools are bounded (12–40 session-wide; 24–60 for named-document queries).
- Existing deduplication, relevance checks and evidence selection remain downstream of fusion.

Do not recreate a collection or re-embed documents to enable this feature. The index is built over already stored payload text.

### Ordinary Tavily retrieval

- Uses Tavily Basic; the agent may search current web information when appropriate.
- Keeps exact original result URLs for citation while normalizing URLs for deduplication.
- Preserves available title, domain, publication date and score metadata; score is a hint, not proof of authority/truth.
- A distinctive entity_name gate rejects similarly named but unrelated result records from answer evidence/manifests.
- Excluded entity-mismatch URLs remain diagnostic-only for deduplication across retries.
- Explicit web-only mode is enforced structurally as described in Section 3.2.

More detailed rationale and validation notes are in RETRIEVAL_ANSWER_QUALITY.md.

## 7. Evidence-led claim verification

The implementation is in backend/claim_verification.py, with schemas in backend/models.py and route integration in backend/rag_graph.py.

1. Checks the active session's existing Qdrant collection before searching. Missing collections are skipped; this route does not create one. The lookup is read-only with respect to stored points.
2. Extracts a testable claim, paper identity and relevant scope fields (for example dataset, method/version, metric, comparator, conditions and time scope), with conservative source-grounded fallback.
3. Builds up to six testable subclaims for compound claims where appropriate.
4. Runs four focused Tavily Basic searches: original paper/exact claim, independent reproduction, contradictory/qualifying evidence, and subsequent work.
5. Consolidates source identities by DOI, arXiv ID and normalized URL; records query provenance and requested-study coverage.
6. Builds a source-by-subclaim evidence matrix. A verdict-influencing assessment must use a known evidence ID, a valid subclaim ID and an exact contiguous 8–35-word quotation present in that same source's extracted page text. Search snippets alone are not enough.
7. Distinguishes original-source material, independent studies, secondary summaries, discovery-only records and verdict-eligible evidence.
8. Adds deterministic named-scope, numeric, measurement-unit, polarity and comparison-direction checks to the source/subclaim evidence validation.
9. Runs a second structured semantic audit over each unique source/subclaim pair eligible to influence the verdict. An incomplete, unavailable, rejected or uncertain audit excludes that pair from verdict calculation; audit status and confirmed/excluded counts are surfaced.
10. Produces deterministic subclaim and overall verdicts: supported, contradicted, partially_supported or inconclusive.

Additional safeguards include:
- Metric alignment: a scaled score alone cannot establish a percentile/rank claim such as top X%.
- Institutional news/press-release URLs are classified as secondary summaries, not primary research evidence for a primary-study verdict.
- Missing results, failed searches, missing raw text, missing named-study assessments or failed extraction cannot be treated as proof that the claim remains true.
- Requested named-study coverage is shown separately from general source discovery. Missing assessment of a requested study can keep the result Inconclusive.

**Important limitation:** exact quotation checks prove that text appears in the source content returned to PaPEER. They do not prove semantic entailment, methodological equivalence, independent replication quality or completeness of the research search. The second semantic pass reuses the existing Gemini family at a different reasoning setting; it is not an independent model or independent source. The live UBE acceptance run remained Inconclusive because exact original-passage traceability and requested-study quotations were incomplete. See CLAIM_VERIFICATION_DESIGN.md for detailed eligibility rules and dated diagnostics.

## 8. Citations, turn audit and streaming

### Citation/source map

- [S#] labels map to retrieved document/source-location groups.
- [W#] labels map to returned web/claim-verification source records.
- The deterministic source manifest is built from evidence passed to generation.
- In the current `retrieve` grounded-answer path, inline IDs may be omitted by the draft model. The structured grounding verifier must select a mapped evidence ID and provide an exact quotation from that same source; after all claim, quote, citation and value checks pass, PaPEER attaches the verifier-selected ID deterministically to the uniquely located claim. It does not infer IDs from the source map alone and does not make a second citation-repair LLM call on this path.
- A guarded citation-only repair remains for the claim-verification/report formatting path where it is still used; it is not the current missing-ID repair mechanism for ordinary grounded retrieval.
- Grouped labels such as [S1, S2] are parsed into individual IDs.
- A per-turn turn_audit records route, tool traces, query/rewrite information, relevance, citation manifest and citation validation flags; it is bounded to the latest 25 completed turns.

The source map is record traceability, not semantic citation entailment. Older checkpoints are not retroactively assigned audit records when the original tool results are unavailable.

### Main-chat streaming

backend.streaming.stream_graph_response() consumes only custom events of type status and answer_delta. It does not forward raw model/agent messages or tool arguments. It runs the graph once, then reads the final answer from the same thread_id checkpoint. Streamlit replaces transient partial output with this persisted answer. On interruption, partial text is not saved as a completed assistant turn.

Direct/retrieval answers use one Gemini streaming call. Claim verification preserves its structured extraction/assessment call and streams safe progress plus the already-computed formatted result. This distinction matters: the verification assessment is not token-streamed.

## 9. Environment and commands

Core credentials/configuration live in .env (see .env.example):

| Variable | Use | Default |
|---|---|---|
| GOOGLE_API_KEY or GEMINI_API_KEY | Gemini authentication | Required |
| QDRANT_URL, QDRANT_API_KEY | Qdrant Cloud | Required |
| TAVILY_API_KEY | Tavily search | Required |
| GEMINI_CHAT_MODEL | Chat model | gemini-3.5-flash-lite |
| GEMINI_EMBEDDING_MODEL | Embedding model | gemini-embedding-001 |
| GEMINI_EMBEDDING_DIM | Embedding dimensions | 3072 |
| GEMINI_MAX_RETRIES | Chat model retries | 1 |
| GEMINI_TIMEOUT | Chat model timeout (seconds) | 60 |
| GEMINI_VISION_MODEL | Vision model | Same as chat model |
| PAPEER_ENABLE_VISION | Enable optional Vision | false |
| PAPEER_PDF_DPI | PDF visual render DPI | 240 |
| PAPEER_VISION_CACHE_DIR | Vision cache | visual_cache |
| PAPEER_INDEX_BATCH_SIZE | Index batch size | 16 |
| PAPEER_INDEX_MAX_ATTEMPTS | Total indexing attempts | 4 |
| PAPEER_INDEX_RETRY_BASE_SECONDS | Retry base | 2 |
| PAPEER_INDEX_RETRY_MAX_SECONDS | Retry ceiling | 60 |

Windows PowerShell from the project root:

~~~powershell
uv sync --locked
uv pip install --python .venv\Scripts\python.exe -r requirements-ingestion.txt
uv run --no-sync pytest -q tests/
uv run streamlit run app.py
~~~

Post-merge main CI run #49568406577 passed 181 tests with 2 warnings on commit `465579160a862d892c38acb0cb54e9520cecd161`. The owner confirmed Git synchronization to that SHA; a local full-suite run on the same SHA has not yet been reported. Re-run tests after code changes; documentation-only updates should also retain green CI.

## 10. Validation and known limitations

### Automated validation

- Prompt-quality PR #13 and its then-current main CI passed 150 tests (historical milestone).
- Hallucination-control PR #15 CI #49567872879: 181 passed, 2 warnings.
- Post-merge main CI #49568406577 on `465579160a862d892c38acb0cb54e9520cecd161`: 181 passed, 2 warnings.
- The owner supplied terminal output confirming local `main` is clean and synchronized at the merge SHA; a local pytest run at that exact SHA is still unreported.
- Earlier Task 3 CI runs #250 and #251 each passed 138 tests with 2 warnings; those counts are historical for that milestone.
- Test coverage is distributed across claim verification, ingestion parsing, main-chat streaming, graph routing/retrieval, Task 2 retrieval and vector-store indexing.

Automated tests validate code contracts with mocks/fakes where appropriate. They do not establish end-to-end accuracy across all research domains or guarantee external provider result quality.

### Known limitations

- UBE live claim-verification output remained Inconclusive; exact original source passage and requested Katz/Martínez quote assessments were not established in that result.
- Four live hallucination-check questions were run before the PR #15 citation-assignment fix; all four were withheld because the draft omitted inline IDs while retrieved source maps existed. The fix has merged, but those same questions still require live retesting. PR #17 adds a one-time evidence-only repair followed by the same complete validation; it remains unmerged and requires live acceptance.
- Quote provenance is not semantic entailment. Study design/population/metric comparability and publication status need manual source inspection for consequential claims.
- Search is not exhaustive; missing results must remain uncertainty.
- PDF/table/plot extraction has edge cases; scanned PDFs are rejected and OCR is not implemented.
- Raw image pixels are not embedded in Qdrant and image-semantic retrieval is not implemented.
- Docker/hosted deployment has not been validated. The current Docker guide explicitly warns that SQLite checkpoint/session and ingestion-job state need a persistent writable mount before relying on container replacement.
- There is no authentication or per-user authorization.

## 11. Current final reliability branch and safe continuation

- Feature branch: `feature/final-rag-reliability`.
- Draft PR: [#17 — Final RAG reliability fixes before evaluation](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/17).
- Base remains `main` at `1220bdd992997fdf33c8638ae670266748279fd8`; main has not been changed by the current reliability work.
- The live Japan-capital false refusal was traced to PR #15's exact-substring requirement between Gemini's structured `claim` and the draft sentence. PR #17 now supports only unique, role-aware equivalent sentence structures while preserving subject/object roles, negation, exact same-source quote checks, citation integrity, assertion coverage and numeric/date/unit safeguards. The previous answer-repair attempt reused the brittle validator and therefore did not resolve this underlying bug.
- The feature head [`4d01886`](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/commit/4d0188650576842b0b78211b557e24dec88cd706) passed GitHub Actions run [#49726867771](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49726867771): **202 passed, 2 warnings**. This includes a graph-node regression test for the reordered capital-of-Japan claim. Local full-suite execution and live Gemini/Tavily acceptance remain pending; passing mocked tests is not live acceptance.
- Read `FINAL_RELIABILITY_FIX.md` for root-cause details, implementation boundaries, regression coverage and the live acceptance matrix. General factual questions remain Tavily-grounded; Qdrant retrieval, claim-verification orchestration and bounded direct-answer transformations are preserved.

Safe local continuation:
1. Stop Streamlit and inspect `git status --short --branch`; protect any local changes before switching.
2. Fetch origin and switch to `feature/final-rag-reliability` only when the working tree is clean. Use `git pull --ff-only origin feature/final-rag-reliability`; never reset or clean the folder.
3. Verify `git branch --show-current`, `git rev-parse HEAD`, `git rev-parse origin/feature/final-rag-reliability` and `git status --short --branch`.
4. Run `uv run --no-sync pytest -q tests/` locally.
5. Complete the live route acceptance matrix in `FINAL_RELIABILITY_FIX.md` with existing sessions, documents and Qdrant records. Start with "What is the capital of Japan?" and inspect `answer_grounding_check.claim_match_modes`, exact quote/source mapping and citation assignment. Then test Qdrant retrieval/source scoping, mixed retrieval, claim verification and direct-answer transformations/creative tasks.
6. Record actual local and live results in the PR/documentation. Merge only after the owner accepts all required routes; PR #17 remains draft and unmerged.

Never delete .env, session/checkpoint SQLite files or WAL/SHM, ingestion-job SQLite files or WAL/SHM, caches, extracted assets, session/thread IDs or Qdrant data. Do not use `git clean`, `git reset --hard` or manual Qdrant collection recreation.

## 12. New-chat reading order

1. README.md — product status and user-facing overview.
2. PROJECT_HANDOFF.md — architecture, persistence and development handoff.
3. FINAL_RELIABILITY_FIX.md — active PR #17 scope, failure diagnosis and required live acceptance.
4. NEXT_PHASE_ROADMAP.md — merged baseline and next-task process.
5. HALLUCINATION_CONTROL.md — factual routing, grounded/citation validation and claim-verification audit.
6. PROMPT_QUALITY.md — PR #13 prompt ownership and regression coverage.
7. DOCUMENT_INGESTION.md — extraction, indexing and resume details.
8. RETRIEVAL_ANSWER_QUALITY.md — Qdrant/Tavily retrieval.
9. CITATION_GRAPH_STATE_TRACEABILITY.md — sources, citations and audit.
10. CLAIM_VERIFICATION_DESIGN.md — claim evidence/eligibility rules.
11. DOCKER_GUIDE.md — deployment notes (not yet validated end-to-end).

Then inspect the current code and tests on the actual branch before making changes.
