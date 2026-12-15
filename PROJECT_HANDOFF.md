# PaPEER Project Handoff

> GitHub-first technical handoff for continuing PaPEER in a new chat. Read this file, README.md and DOCUMENT_INGESTION.md before changing the implementation. If a prose description differs from the code, the repository code is the source of truth.

**Project:** PaPEER — Personalised Multi-session Agentic RAG for Research Papers  
**Owner / usage model:** Personal-use project, currently single-user and local-first  
**Primary stack:** Streamlit, Python 3.12+, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily, SQLite, uv  
**Handoff date:** 14 December 2026  
**Current milestone:** Part 1, Part 2, Task 1, Milestone S, Task 2 retrieval quality and Task 3 claim-verification redesign are merged into `main`. Task 2 was squash-merged through PR #9 at `28d7c7006bd1c588cad143c1a75cad101abd98a9`. Task 3 was squash-merged through PR #10 at `0f47ceab97cdf75952b336cba38e5bb7f3fe97b1`; reconciled-merge GitHub Actions run #250 passed 138 tests (2 warnings). The owner passed 137 local tests on the prior feature head; the full merged-main 138-test suite must be rerun after local synchronization. The live UBE acceptance result remained Inconclusive because Martínez/Katz quote assessment and exact original-passage traceability were incomplete. These limitations are recorded for the next improvement cycle; do not describe the live comparison as conclusive. See `CLAIM_VERIFICATION_DESIGN.md` and `NEXT_PHASE_ROADMAP.md`.

---

## 1. Executive summary

PaPEER is a multi-session research-paper assistant. A user can upload PDFs, text files or Markdown; load webpages and arXiv papers; query the active session's indexed documents; verify research claims against recent web/arXiv search results; and use Tavily for current or supplementary web research.

Recent work focused on reliable, structure-aware document ingestion:

- Page-aware PDF extraction using PyMuPDF and PyMuPDF4LLM.
- Selectable-text validation; scanned/image-only pages are rejected.
- Explicitly disabled automatic OCR with use_ocr=False.
- Text, table and figure records with page-aware metadata.
- Table-row reconstruction for aligned multiline PDF table cells.
- Row-boundary table chunking with repeated headers.
- Optional Gemini Vision descriptions with a local cache; disabled by default.
- Task-aware Gemini document/query embeddings and the existing local embedding cache.
- Bounded embedding/indexing batches.
- Transient rate-limit retries with bounded exponential backoff, jitter and provider retry hints.
- Daily embedding-quota detection that fails fast instead of sleeping for hours.
- Deterministic Qdrant point IDs and re-upload/resume support.
- Durable ingestion job state in local SQLite, using only four statuses: PENDING, IN_PROGRESS, COMPLETED, FAILED.
- Streamlit progress and status display.
- Automated tests for PDF parsing and indexing recovery.

The original ingestion release passed 17 tests. The later Part 2 feature branch added mocked routing/retrieval regression coverage; its final GitHub Actions run (run 49119799279) passed 30 tests. The owner also performed local Streamlit testing against existing Meridian and DKGE session data. Main-chat streaming is now merged through PR #8; its PR and feature-branch CI each passed 55 tests, parser smoke checks and compilation (runs [49244988080](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49244988080) and [49244166106](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49244166106)). The owner confirmed visible local streaming for a mixed Meridian Qdrant+Tavily question. The owner reported completing the previous local `main` synchronization before the planned break. These checks establish tested paths, not universal cross-domain accuracy or live claim-verification reliability.

## 2. Repository and Git state

**Canonical repository:**  
https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

**Current GitHub state after Task 1 merge (14 December 2026):**
- Default branch: `main`.
- `main` merge commit for Task 1: `fb69afb49ca3265beaa8d8e077e0f3e89dfa1c2e` (PR #7).
- Main-chat streaming merge commit: `196e19e6f083fb535d05f6f2f138a36248751f45` (PR #8), with feature head `d1b19c2c20ddd86fb70e239cd4a3b9ab116a064a`.
- At the time `feature/main-chat-streaming` was created, the actual live `origin/main` HEAD was `c4c90d4b14c2eb8839cd4325d7da5fe1121740b0`; that exact commit was used as the feature branch base.
- Part 2 was merged through [PR #4](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/4); the merge commit is `f7b78e52ff5d5e5cfb10f1ca1141389e11f2dfbe`, and later documentation PRs #5 and #6 brought main to `710e557`.
- Part 2 feature head: `84857a10bf89db1205abc6518ce64b47cddbdb94`; its final feature-head CI run [49119799279](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49119799279) passed 30 tests.
- Original agreed rollback baseline remains in Git history: `ed8e8fe1633acc6b9aee6e5b15ba417eb1f0b62c`.
- Task 1 working branch: `feature/citation-graph-state-traceability`, created from `main` at `710e557ccdd208b71f7a27adc131c1f4b8113f9e`.
- Initial Task 1 commit: `dbdc1f197aa0fe88f35048414d475cdf21002ffd` (38 tests).
- Final Task 1 feature head merged by PR #7: `b07258aa87230baafbe500fce1376476bad5eaf5`. The PR check [49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661) passed 48 tests, parser smoke checks and Python compilation.
- Task 1 merged through PR #7 into `main`; the PR merge commit is recorded above. The feature branch is retained as historical implementation context, not as the base for the next task.
- Task 1, Milestone S and Task 2 are merged into `main`. PR #8 merged main-chat streaming; PR #9 merged Task 2 retrieval quality. The current development branch is `feature/claim-verification-redesign`, based on the accepted Task 2 merge commit.

**Local synchronization checkpoint:**
- Local project folder: `C:\PaPEER\rag-papeer-project-main`.
- On 14 December 2026, the owner previously verified local `HEAD` and `origin/main` at `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82`; this is historical only.
- After Task 2 PR #9, GitHub `main` was verified at `28d7c7006bd1c588cad143c1a75cad101abd98a9`. The owner confirmed local `main` synchronization and passing local tests. This chat cannot inspect the current Windows working tree directly.
- Next action: inspect `git status --short --branch`, fetch origin, and fast-forward-only pull `feature/claim-verification-redesign`. Run the full suite and live acceptance cases before deciding whether to merge. Do not merge to `main` until the owner explicitly accepts the results.
- The previous recovery copies (branch `backup/local-main-before-sync-20261213` and folder `C:\PaPEER\papeer-local-state-backup-20261213`) are historical safety copies; do not merge them into the project without explicit inspection.

Git fetch/switch/fast-forward changes tracked repository files only. The local `.env`, `sessions.json`, SQLite databases and WAL/SHM files, embedding cache, extracted assets and visual cache are ignored runtime data and must remain in place. Qdrant Cloud collections are remote and are not modified by Git operations. Continue using the same Qdrant URL/API key and session IDs.

### Git workflow for continued development

The owner prefers incremental work: inspect one focused feature, implement it on a dedicated branch, run automated checks and local functional tests, update documentation, then merge via PR only after the results are accepted. Verify `git status --short --branch`, `git rev-parse HEAD` and `git rev-parse origin/main` before switching branches. Never use `git clean`, `git reset --hard` or destructive cleanup commands as a synchronization shortcut. Do not merge backup branches without inspecting their commits and file changes.

## 3. Repository map

~~~text
PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/
├── app.py                         # Streamlit UI, sessions, uploads, graph invocation
├── backend/
│   ├── streaming.py                # Safe custom-event stream bridge and final checkpoint read
│   ├── config.py                  # Environment variables and model/service config
│   ├── models.py                  # Pydantic structured-output models
│   ├── rag_graph.py                # LangGraph routing, tools, retrieval, verification, answer
│   ├── vector_store.py             # Gemini embeddings/cache, Qdrant, indexing jobs
│   ├── paper_loader.py             # PDF/TXT/Markdown/web/arXiv dispatch
│   ├── pdf_processor.py            # Page-aware PDF extraction, tables, figures, chunking
│   ├── vision_processor.py         # Optional Gemini Vision analysis and cache
│   ├── btw_handler.py              # Separate /btw side-channel
│   └── llm_utils.py                # Gemini content conversion/error handling
├── scripts/
│   └── diagnose_pdf_ingestion.py   # Standalone parser diagnostic
├── tests/
│   ├── conftest.py
│   ├── test_document_ingestion.py  # 11 parser/ingestion tests
│   ├── test_vector_store_indexing.py # 6 mocked indexing/recovery tests
│   ├── test_rag_graph.py             # Mocked routing/retrieval/answer-path tests
│   ├── test_main_chat_streaming.py    # Stream transport, route generation, and SQLite checkpoint tests
│   └── test_task2_retrieval.py         # Native Qdrant BM25/RRF and Tavily retrieval tests
├── documents/                      # Repository placeholder for local source documents
├── requirements.txt               # Core dependency declarations
├── requirements-ingestion.txt     # Pinned PDF + Markdown/HTML ingestion dependencies
├── pyproject.toml
├── uv.lock
├── .env.example                    # Safe config template; no live credentials
├── Dockerfile
├── DOCKER_GUIDE.md
├── DOCUMENT_INGESTION.md
├── PROJECT_HANDOFF.md
├── README.md
├── evaluate.py
└── goldens.json
~~~

Runtime files/directories are created locally and should not be committed:

- .env: secret API keys and environment-specific values.
- sessions.json: session names/IDs/timestamps.
- checkpoints.db: LangGraph SQLite checkpoints.
- ingestion_jobs.sqlite3 and its SQLite WAL/SHM files: indexing job metadata/progress.
- embedding_cache/: cached Gemini embeddings.
- document_assets/: extracted page visuals, figure images and table crops.
- visual_cache/: Gemini Vision descriptions/cache entries.
- Python virtual environment and test caches.

The current .gitignore excludes these local runtime artifacts. Never commit API keys, actual user papers, local checkpoint DBs or caches.

The repository also retains `evaluate.py` and `goldens.json` as optional utilities from the original project codebase.

The automated `tests/` directory is tracked by Git. The current `.gitignore` no longer ignores the entire `tests/` directory, so new or updated test files can be committed normally.

## 4. High-level architecture

### 4.1 Streamlit and multi-session state

app.py is the UI entry point.

- The sidebar creates and selects chat sessions.
- Every session gets a UUID.
- Session metadata is stored in root-level sessions.json.
- LangGraph checkpoint thread_id is the active session UUID.
- The main graph is compiled once through Streamlit st.cache_resource.
- Each session has a Qdrant collection named papeer_<session_id_with_underscores>.
- The app displays loaded document titles from the active session's Qdrant collection.
- The Latest Graph State expander shows serialized state for the active chat, including tool calls and retrieved document previews.
- The main chat calls `graph.stream(..., stream_mode="custom", version="v2")` through `backend.streaming.stream_graph_response()`; this is merged into `main` through PR #8.
- The UI forwards only explicitly authored `status` and `answer_delta` events. It ignores LangGraph message/update events, retrieval-agent messages and raw tool arguments.
- After graph completion, the helper reads the final `answer` from the checkpoint for the same session `thread_id`. The UI replaces transient output with that exact text and appends the same string to normal chat history. On an interrupted/error run, partial text is not stored as a completed answer.
- /btw remains a separate streaming side-channel, is not written to normal chat history, and is unchanged by this feature.

Session isolation is implemented by separate LangGraph thread IDs and Qdrant collections. This is not user authentication or a multi-user authorization boundary.

### 4.2 LangGraph main-chat flow

The router in backend/rag_graph.py chooses one route:

1. retrieve
2. verify_claim
3. direct_answer

The router does not itself choose Qdrant versus Tavily. For the retrieve route, the retrieval agent chooses a tool.

~~~text
User message
   |
   v
router_node (Gemini structured output)
   |
   +-- direct_answer --------------------------> generate_answer_node --> END
   |
   +-- verify_claim --> verify_claim_node ------> generate_answer_node --> END
   |
   +-- retrieve --> agent_node
                      |
                      +-- retrieve_from_vectorstore (Qdrant)
                      |
                      +-- web_search (Tavily)
                      |
                      v
                  relevancy_check_node
                      |
                      +-- relevant ----------------> generate_answer_node
                      |
                      +-- not relevant, rewrite unused
                      |       |
                      |       v
                      |   query_rewrite_node --> agent_node
                      |
                      +-- not relevant after one rewrite --> answer/abstain
~~~

Implementation details:

- RouterDecision is a Pydantic structured output with the three route names.
- Retrieval agent has two tools: retrieve_from_vectorstore and web_search.
- The retrieval agent must collect context only; it must not write the final answer.
- The graph executes at most one tool call per agent response and executes tool calls sequentially.
- Retrieval attempts are bounded to three tool calls per retrieval cycle.
- The agent selects k for Qdrant (1–10; schema default 4) and result count for Tavily (1–10; schema default 3).
- Retrieved documents are deduplicated before relevance evaluation.
- Current relevance evaluation reviews up to eight deduplicated evidence previews, each bounded to 850 characters, and records the decision and reason.
- One query rewrite is permitted if retrieved context is assessed as off-topic.
- `generate_answer_node` is the only node that creates the final main-chat response.
- On `feature/main-chat-streaming`, direct-answer and retrieval answer text is generated with one `llm.stream()` call. The accumulated text then goes through the existing citation repair, deterministic source-map creation and turn-audit recording before being persisted as `answer` and `assistant_final`.
- The verify-claim route keeps the existing structured `verification_llm.invoke()` methodology. It emits safe search/assessment progress updates, then progressively displays the already-computed formatted verification result; this is not presented as streamed verifier tokens.
- The graph stream uses custom events rather than concatenating all messages-mode events, so internal router/agent/tool messages are not shown as the final assistant answer.
- The separate `/btw` model streaming path is unchanged.
- The verify-claim route uses Tavily general-web search and a separate arXiv-targeted search. It does not currently compare the claim against the active session's Qdrant corpus first.

### 4.3 Claim verification and web search

Claim verification is a separate route. It searches:
- General web results for recent research challenging or superseding a claim.
- arXiv-targeted web results.

Gemini produces a structured ClaimVerificationResult with a verdict summary and up to three paper records. The prompt requires titles and URLs to appear in the provided search results. A plausible verdict should not be treated as fully verified evidence without checking the supporting sources.

For ordinary current-information or supplementary research questions, the retrieval agent can choose Tavily's web-search tool. These results are represented as documents with URL/title metadata before answer generation.

### 4.4 Persistence and data boundaries

| Data | Current store | Scope |
|---|---|---|
| Session names/IDs | sessions.json | Local app instance |
| Conversation/graph state | checkpoints.db via LangGraph SqliteSaver | Thread/session ID |
| Searchable chunks, vectors, metadata | Qdrant Cloud | One collection per session |
| Document/query embeddings | Local embedding_cache/ | Shared local cache |
| Figure/table image assets | document_assets/ | Session/source subdirectories |
| Gemini Vision outputs | visual_cache/ | Local content/model/prompt/context cache |
| Indexing job state | ingestion_jobs.sqlite3 | Local DB; session/source/fingerprint and progress |

Uploads are written to a temporary file for parsing and deleted after the file has been processed. Qdrant stores extracted text and metadata; it does not store original PDF bytes. Extracted visual assets remain in document_assets/, with paths in searchable-record metadata.

The local embedding and asset directories are not automatically cloud-persisted. Docker/hosted persistence needs separate validation. Current DOCKER_GUIDE.md does not yet provide a tested persistent mount for all SQLite runtime state.

## 5. Document loading and extraction

### 5.1 Supported inputs

| Input | Loader |
|---|---|
| PDF | backend/pdf_processor.py via paper_loader.load_pdf |
| ArXiv ID/title | Download a PDF, then the same PDF parser |
| Markdown | Unstructured Markdown partitioner + title-aware chunks |
| Webpage | HTTP fetch + BeautifulSoup cleanup + Unstructured HTML partitioner |
| TXT | LangChain TextLoader + RecursiveCharacterTextSplitter |

build_asset_dir(session_id, source_key) creates a stable, traversal-safe directory scoped by session and source hash.

### 5.2 PDF extraction design

- PyMuPDF checks for a selectable text layer.
- Fully scanned/image-only PDFs and PDFs containing full-page scanned pages with insufficient selectable text are rejected.
- PyMuPDF4LLM is called with page chunks, image writing, multi-column reading-order handling, Markdown table extraction, configured DPI, and use_ocr=False.
- Page-level Markdown is retained as a source for text extraction and metadata.
- Markdown headings are split structurally before recursive character splitting.
- PyMuPDF find_tables is also run independently on pages to recover table cells.
- A table detector result with one body row containing aligned newline-separated cell values is reconstructed into multiple rows only when multiple columns support the same line count. This specifically addresses the IAVP comparison-table layout.
- Large tables are chunked at row boundaries; each chunk repeats the original header. They are not split at arbitrary character positions.
- Raster images and rendered vector graphics are associated with captions/local page context, saved as local files and represented as separate searchable records.
- Table crops are retained to allow visual checking; visual descriptions do not overwrite exact extracted table cells.
- When Gemini Vision is explicitly enabled, figure/chart/diagram descriptions and table-crop checks are performed and cached. Vision is disabled by default.
- Page coverage is logged. Coverage means a searchable representation exists for a page; it does not guarantee every character, cell, formula or graph value was recovered.

### 5.3 Chunking settings

These are character limits, not token counts:

| Content | Strategy | Size | Overlap |
|---|---|---:|---:|
| PDF text | Markdown heading split, then recursive character split | 1,200 chars | 180 chars |
| PDF tables | Row-boundary chunks, repeated headers | Target 1,200 chars | No standard overlap |
| TXT | Recursive character splitting | 1,000 chars | 200 chars |
| Markdown / HTML | Unstructured chunk_by_title, tables isolated and headers repeated | 1,000 max; start new chunk after 800 chars | 200 chars |

For Markdown/HTML, current Unstructured configuration also combines small elements under 200 characters and retains original elements in chunk metadata.

### 5.4 Visual limitations

- Raw image pixels are not embedded into Qdrant.
- Extracted figure images are saved locally; text descriptions are indexed as searchable records only when Gemini Vision is enabled.
- Image-semantic retrieval is not implemented.
- Complex borderless/nested tables, mathematical layouts, unusual reading order, low-resolution plots and vector-heavy diagrams still require further parser and integration validation.
- The parser explicitly rejects scanned content instead of running OCR.

## 6. Embeddings, cache, Qdrant and resumable indexing

### 6.1 Embedding configuration

The current adapter in backend/vector_store.py uses:

- Model: gemini-embedding-001
- Output dimensions: 3,072 by default
- Document task: RETRIEVAL_DOCUMENT
- Query task: RETRIEVAL_QUERY
- Cache: LangChain CacheBackedEmbeddings with LocalFileStore, keyed under a model/dimension namespace; document and query caching are enabled.

Do not change model or vector dimension without checking the existing Qdrant collection schema and reindex/migration implications. A different embedding model/dimension is not compatible with existing vectors by default.

### 6.2 Session Qdrant collections

Collection names use papeer_<session_uuid_with_underscores>. Collections are created with vector size matching the embedding dimension and cosine distance. Qdrant stores records, vector embeddings and payload metadata. list_papers() scrolls the active session collection and reads titles from payload metadata.

### 6.3 Batched indexing

add_paper(docs, session_id, source_name=..., progress_callback=...) is the public indexing API.

Defaults:

| Environment variable | Default | Meaning |
|---|---:|---|
| PAPEER_INDEX_BATCH_SIZE | 16 | Parsed records per embedding/upsert batch |
| PAPEER_INDEX_MAX_ATTEMPTS | 4 | Total attempts including initial request |
| PAPEER_INDEX_RETRY_BASE_SECONDS | 2 | Exponential-backoff base |
| PAPEER_INDEX_RETRY_MAX_SECONDS | 60 | Maximum automatic wait |

Batch size controls how many already parsed LangChain Document records are embedded and upserted together. It is not the text chunk size.

### 6.4 Retry policy

- Transient request/service failures are considered for retries (HTTP 408, 429, 500, 502, 503, 504 and recognized temporary timeout/connection conditions).
- Retry delays use exponential backoff, jitter and a parsed provider retry hint.
- If the requested wait exceeds the automatic retry ceiling, the job stops and can be resumed later.
- Daily quota exhaustion is detected using provider message markers such as daily/per-day quota and embed_content_free_tier_requests.
- Daily quota exhaustion is converted to a user-facing EmbeddingQuotaExceededError; the application does not sleep for hours waiting for quota reset.

### 6.5 Deterministic IDs and resume

A fingerprint is calculated from the ordered parsed records, including each page_content and sorted metadata. The job identity includes session ID, source name and fingerprint. Every record gets a deterministic UUIDv5 based on job ID and record position.

On every upload/index attempt:

1. Register/update the durable job as PENDING.
2. Create/access the active session's Qdrant collection.
3. Ask Qdrant which deterministic record IDs already exist.
4. Mark the job IN_PROGRESS.
5. Skip IDs already present.
6. Embed/upsert the missing records in bounded batches.
7. Persist progress after each successful batch.
8. Mark COMPLETED only after every expected ID is accounted for.
9. On an exception, persist FAILED and preserve confirmed counts.

If the application crashes after a Qdrant upsert but before the SQLite progress update, the next run reconciles from Qdrant IDs. Re-upload the same unchanged file, in the same chat, with the same filename/source after the quota reset. The file is parsed again; matching IDs already in Qdrant are skipped, and missing IDs are processed. Changing the file contents, source name, metadata/parser output or session creates a different fingerprint/job.

The SQLite job database stores job metadata and counters, not the original uploaded file or serialized parsed Document bodies. The user must re-supply the source file to resume.

### 6.6 Only four indexing statuses

The application and SQLite schema support exactly:

- PENDING
- IN_PROGRESS
- COMPLETED
- FAILED

There is no PARTIAL status. The counters describe progress while the status remains one of the four above.

The sidebar shows status and confirmed records. The current Loaded Documents list is based on any matching title in Qdrant; a document can therefore appear there even when a job is FAILED after partial insertion. The Indexing Status section is authoritative for completion.

## 7. Configuration and local setup

### 7.1 Required credentials

The root .env must contain the real user's own values for:

- GOOGLE_API_KEY (or GEMINI_API_KEY)
- QDRANT_URL
- QDRANT_API_KEY
- TAVILY_API_KEY

The .env.example has placeholders only. Never paste API keys into chat or commit the real .env.

### 7.2 Model and indexing settings

See .env.example. Current defaults include:

- GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
- GEMINI_EMBEDDING_MODEL=gemini-embedding-001
- GEMINI_EMBEDDING_DIM=3072
- GEMINI_MAX_RETRIES=1
- GEMINI_TIMEOUT=60
- GEMINI_VISION_MODEL=gemini-3.5-flash-lite
- PAPEER_ENABLE_VISION=false
- PAPEER_PDF_DPI=240
- Index defaults shown in Section 6.3.

### 7.3 Windows setup and test commands

Python 3.12 is the tested local runtime in the recent session. The project declares Python >=3.12. From Windows PowerShell in the repository root:

~~~powershell
uv sync --locked
uv pip install --python .venv\Scripts\python.exe -r requirements-ingestion.txt
uv pip install --python .venv\Scripts\python.exe pytest

# Run ingestion, indexing and retrieval/answer-quality tests
.\.venv\Scripts\python.exe -m pytest tests\test_document_ingestion.py tests\test_vector_store_indexing.py tests\test_rag_graph.py -v

# Run the local parser diagnostic (does not call Gemini embeddings or Qdrant)
.\.venv\Scripts\python.exe scripts\diagnose_pdf_ingestion.py .\IAVP_Paper1.pdf --no-vision

# Start the UI
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Use the explicit .venv interpreter. Earlier the system C:\Python313\python.exe was used by mistake and did not have langchain_google_genai installed. The project virtual environment was then used successfully.

### 7.4 Optional vision usage

Vision is disabled by default. Set PAPEER_ENABLE_VISION=true only when visual descriptions or table-crop checks are specifically required and Gemini quota/billing implications are understood.

## 8. Validation performed to date

### 8.1 Automated tests

At the release point, the local PowerShell run reported:

~~~text
collected 17 items
17 passed in 13.37s
~~~

Breakdown:
- 11 tests in tests/test_document_ingestion.py.
- 6 tests in tests/test_vector_store_indexing.py.

The final PR-head GitHub Actions run 49096850383 on commit ce1a2775ce7efa40a2f6c36a7da6d06dbf0e3dc0 completed successfully. Its log reported 17 passed, 1 warning. CI installs vector-store dependencies, smoke-tests parser imports, compiles the app/tests/scripts, and runs both suites.

The Part 2 feature branch's final GitHub Actions run [49119799279](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49119799279), on commit `84857a10bf89db1205abc6518ce64b47cddbdb94`, completed successfully with 30 tests passed. This includes the original 17 ingestion/indexing tests and added mocked RAG-graph tests. It passed compilation and parser import smoke tests as well.

The tests mock indexing/Qdrant/embedding and graph interactions; they do not call live Gemini embeddings, Tavily or Qdrant. The owner separately confirmed that a local Meridian bonus question succeeded after the Qdrant filter compatibility fix. This is a narrow live functional check, not full service integration certification.

### 8.2 IAVP_Paper1.pdf

Standalone parser diagnostic after OCR disablement reported:
- PDF pages: 7
- Searchable records: 74
- Text records: 55
- Figure records: 17
- Table records: 2
- Pages represented: 1–7
- Missing pages: none
- Vision: disabled
- Gemini text embeddings and Qdrant: not called by the standalone diagnostic
- No Tesseract/OCR activity was shown in this corrected diagnostic run.

The document was also uploaded through Streamlit as an application ingestion smoke test. The standalone diagnostic and the live upload are distinct checks: the diagnostic itself did not call Gemini embeddings or Qdrant.

### 8.3 Meridian_Arcworks_Policy_Manual.pdf

The 37-page Meridian_Arcworks_Policy_Manual.pdf ingestion test document parsed to 242 records. The first upload hit Gemini's daily embedding quota after 64 of 242 records were confirmed in Qdrant. The UI correctly showed FAILED (64/242) and provided a re-upload/resume message. After the quota window reset, the same document was re-uploaded in the same chat and the UI reached COMPLETED (242/242).

This exercised the live quota-failure/re-upload workflow and confirmed the final COMPLETED state. Detailed live skipped-versus-new counters were not captured, so do not claim exact live skip counts.

## 9. Current limitations

### Retrieval and answer-generation limitations

- Retrieval still uses dense Qdrant similarity search only; no hybrid/keyword retrieval or reranker is configured. Exact document-title scoping is a bounded client-side post-filter over one Qdrant candidate search, so it can return fewer than k records if the requested document is not represented in the candidate set.
- Relevance checking evaluates up to eight bounded evidence previews against the original question. It remains an LLM judgement and should be checked against real examples; the returned reason is retained in graph state.
- The retrieval agent is bounded to three sequential tool calls; whether this is enough for wide multi-hop questions needs measurement.
- There is one query rewrite; no iterative multi-query retrieval or explicit section/table expansion is implemented.
- Final answer generation supplies bounded, source-labelled evidence and requests inline source IDs, exact values, amendment precedence and missing-input handling. Task 1 now maps citation IDs to returned source records and audits unmapped/missing IDs; it does not independently validate semantic entailment, so cited claims still require factual review.
- Claim verification currently searches external web/arXiv results; it does not first retrieve the source claim's paragraph from Qdrant or compare it to uploaded paper text.

### Ingestion/data durability

- The local ingestion_jobs.sqlite3 DB is needed for status history and durable progress metadata. It is excluded from Git. It resides at the project root by default.
- The current Docker guide does not yet mount a persistent volume for this SQLite file, checkpoints.db or sessions.json. Container replacement may lose local SQLite/session runtime state unless persistence is added and tested.
- Re-upload resume requires the same source/file, same filename/source name, same chat/session and same parsed content/fingerprint.
- A document can appear in Loaded Documents after partial Qdrant insertion; inspect Indexing Status for COMPLETED.
- No user authentication or per-user authorization exists.
- No full Docker/EC2/Streamlit-hosted persistence validation has been completed.

### PDF coverage limitations

- Scanned PDFs are rejected; OCR is not supported by design.
- Images are stored as assets and their textual descriptions are indexed only when Vision is enabled; raw images are not Qdrant vectors.
- Page coverage is not proof of complete fidelity for every table, equation or figure.
- Complex real-world PDFs need continued integration tests.

## 10. Working convention for continued pipeline improvements

The owner wants to discuss and improve PaPEER incrementally. For each agreed change, inspect the current code path and its dependencies first, implement one focused improvement, run the relevant automated checks and an application-level check where appropriate, then update this handoff and the relevant technical documentation to reflect only verified changes. Keep the GitHub main branch current after the owner accepts the change.

## 11. Operational rules for future work

- Work from GitHub's latest main and create a focused feature branch.
- Read this handoff and relevant source files before coding.
- Never overwrite the user's existing .env.
- Do not put API keys or private documents in commits.
- Use the project interpreter, not system Python.
- Do not spend Gemini embedding quota for mocked unit tests.
- Keep Vision disabled unless a test specifically requires it.
- Do not claim live Qdrant or Gemini tests passed based only on mocked tests.
- Do not claim a document is fully indexed because it appears in Loaded Documents; verify COMPLETED and total counts.
- Keep the four indexing statuses unchanged unless the owner explicitly changes the requirement.
- Preserve existing Qdrant collection dimensions/model compatibility. An embedding-model/dimension change requires a planned reindex/migration.
- Update README.md, DOCUMENT_INGESTION.md and PROJECT_HANDOFF.md whenever architecture, verified behavior, known limitations or next actions change.


---

## 12. Retrieval and answer-quality implementation (merged into main)

**Merged through:** [PR #4](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/4)  
**Feature branch:** `feature/retrieval-answer-quality` (merged)  
**Base / rollback checkpoint:** `ed8e8fe1633acc6b9aee6e5b15ba417eb1f0b62c`  
**Scope:** Part 2 — routing, retrieval-agent feedback, relevance assessment, source-aware search, evidence-grounded answer generation and graph-state diagnostics.

### Implemented before the PR #4 merge

- The router receives the active session's uploaded document titles and the original user question. Its instructions explicitly distinguish document-specific questions, explicit claim verification, and stable general-knowledge questions.
- Retrieval tool binding uses automatic tool choice rather than forcing a tool call on every response. The existing maximum of three tool calls per retrieval cycle remains in place.
- The agent is given only the current user turn and its tool exchanges, not the complete prior conversation history.
- Qdrant and Tavily tool responses include bounded evidence previews with source/title/page/type metadata. The agent can inspect these previews before choosing another tool.
- Qdrant retrieval supports optional exact document-title scoping without a server-side payload filter. It performs one normal similarity search with a bounded 24–60 candidate over-fetch and filters returned LangChain metadata locally. If no matching candidates are found, the tool instructs the agent to try one session-wide search. No Qdrant payload index or collection change is required.
- The relevance check reviews up to eight bounded evidence previews, uses the original question, and records its reason in graph state.
- A single query rewrite preserves evidence from the first retrieval cycle rather than clearing it.
- Final answer generation uses the original user question, up to twelve deduplicated source-labelled evidence records, inline source IDs, and explicit instructions to preserve exact values, handle dated amendments, identify missing inputs and avoid substituting generic knowledge for paper-specific details.
- The Streamlit graph-state inspector exposes longer message and retrieved-document previews for diagnosis.

### Deliberately unchanged

- Gemini chat and embedding model configuration.
- Embedding model, dimensions, task types and cache namespace.
- Qdrant collection names, vector size, distance metric and existing payloads.
- Session UUIDs, `sessions.json`, LangGraph `thread_id`, `checkpoints.db` and `ingestion_jobs.sqlite3` formats.
- Deterministic indexing IDs and the document-ingestion pipeline.
- Claim-verification and `/btw` workflows.
- No new provider, reranker model, API dependency or additional LLM call was introduced for retrieval feedback.

Source-title scoping is performed after one bounded, unfiltered Qdrant similarity search. It does not add payload indexes or change existing Qdrant collections. Searches without a selected title keep the existing session-wide behaviour.

### Tests and validation

`tests/test_rag_graph.py` adds mocked tests for document-aware routing inputs, current-turn agent context, automatic tool choice, evidence previews, wider relevance inspection, evidence-preserving rewrite, source-labelled answer context and bounded client-side source-title filtering without a Qdrant payload index. These tests do not call live Gemini, Tavily or Qdrant services.

GitHub Actions ran the full suite on the final feature-branch head and passed 30 tests (run 49119799279). The owner then ran local Streamlit testing against existing session data; the Meridian performance-bonus test returned the expected ₹1,72,800 calculation after the Qdrant filter compatibility fix. The owner subsequently completed a 15-question mixed capability test. Results and remaining weaknesses are recorded in Section 13. CI is mocked/unit validation; the local test is one successful live retrieval/answer example, not full end-to-end certification.

### Safe local test procedure

1. Keep the current local `.env`, `sessions.json`, `checkpoints.db`, `ingestion_jobs.sqlite3`, `embedding_cache/`, `document_assets/` and `visual_cache/` intact.
2. Fetch the feature branch and inspect the working tree before switching branches.
3. Use a fast-forward-only update where possible; do not use `git reset --hard`, `git clean`, or delete runtime files.
4. Start Streamlit with the same existing environment and Qdrant cluster.
5. Test document Q&A, multi-document source selection, web retrieval, direct answers and claim verification. Do not re-upload documents merely to test retrieval if their session collections are already populated.
6. Compare latest graph-state evidence previews with the final cited answer. Report live service failures separately from retrieval/answer-quality failures.

For detailed behaviour and known limitations, see [RETRIEVAL_ANSWER_QUALITY.md](RETRIEVAL_ANSWER_QUALITY.md).

---

## 13. Current quality assessment and next development plan (14 December 2026)

### 13.1 Latest owner-run mixed retests

The earlier five-question test covered Qdrant retrieval, Tavily retrieval, claim verification and direct answering with answer output and full Graph State/audit exports. After Milestone S merged, the owner additionally confirmed visible progressive output for a mixed Meridian Qdrant+Tavily request and supplied the completed answer (details in Section 15).

| Test | Observed outcome | What it establishes / what remains |
|---|---|---|
| Meridian performance bonus | Qdrant answer returned the correct ₹1,72,800 result; duplicate source-map entry for the page-6 bonus table was collapsed. | Task 1 source/location mapping worked. Candidate-level redundancy remains in scope for Task 2. |
| DKGE entity/relation contexts and paths | One [S1] source ID mapped the ArXiv HTML paper, retaining seven contributing chunk indexes. The core explanation was useful but repeated some content. | One-paper grouping and chunk traceability work; answer redundancy remains a quality issue. |
| LangGraph SQLite persistence/checkpointer/thread_id | Two Tavily calls were recorded, including an official-documentation-targeted search. The answer still included weak/tertiary sources and a questionable constructor assertion. | Task 2 must improve source authority, freshness and exact answer/source alignment. |
| DKGE longer relation-path claim | Four unique source records were retained; arXiv URL variants were canonicalized and citation IDs mapped. The answer was appropriately inconclusive. | Task 1 traceability works; verification coverage and evidence methodology remain Task 3. |
| Softmax | Direct-answer route with no retrieval calls or citations; explanation and numerical example were useful. | Direct-answer no-retrieval path works; streaming is covered by mocked tests and compiled-graph/SQLite integration CI. |

This small test set is not a statistically representative benchmark or proof of production accuracy.

### 13.2 Previously demonstrated strengths

- Part 1's page-aware ingestion and resumable indexing were exercised locally, including a live embedding-quota failure followed by successful same-source re-upload/resume.
- Part 2's document-aware routing, automatic retrieval tool choice, bounded tool evidence previews, source-title-scoped Qdrant search, relevance check and evidence-preserving query rewrite are merged and covered by mocked tests.
- Meridian and DKGE Qdrant retrieval, Tavily current-information retrieval, combined Qdrant+Tavily retrieval, direct answers and claim-verification routes have all been exercised in local Streamlit sessions.
- Task 1 source manifests, source/location grouping, canonical arXiv grouping, exact alternate URLs, conditional citation repair, verification search traces and bounded turn audit are merged and passed final CI.

### 13.3 Remaining weaknesses and boundaries

- **Main-chat UX:** main-chat streaming is merged through PR #8. Custom events progressively render direct/retrieval answer text and safe progress for claim verification; the final display is read from the same session checkpoint. PR CI run #68 passed 55 tests, compile and parser smoke checks. The owner reported visible streaming for a mixed Meridian Qdrant+Tavily test. `/btw` is unchanged.
- **Qdrant:** candidate sets can contain overlapping/repeated chunks from the same source/page. Task 1 collapses duplicate table locations in the source manifest; it does not fully optimize candidate ranking or evidence diversity. The bounded client-side title filter can return fewer than k items. Task 2's branch adds dense + native BM25 + RRF while retaining this bounded title filter.
- **Tavily:** ordinary web retrieval may prefer weak/tertiary results when official documentation or primary sources should dominate. Task 2's branch adds primary-source/query guidance, source metadata visibility and URL deduplication while retaining Basic search.
- **Answer quality:** some outputs remain repetitive or make an API/technical assertion not adequately supported by the selected evidence.
- **Claim verification:** search coverage and evidence synthesis are not yet reliable. Empty or unsuccessful searches must remain inconclusive, never evidence that a claim remains true.
- **Citation boundary:** IDs now resolve to real retrieved records and turn audits, but semantic citation/entailment validation is not implemented.
- **Deployment:** Docker/hosted persistence, production monitoring and multi-user access control remain unvalidated/not implemented.
- **Ingestion format limits:** scanned PDFs, OCR, DOCX, PPTX, XLSX, CSV and standalone image ingestion are not supported. Gemini Vision is disabled by default and raw image pixels are not Qdrant vectors.

### 13.4 Current development state and next action

Task 2 retrieval quality is complete and merged into \`main\` through PR #9 (squash commit \`28d7c7006bd1c588cad143c1a75cad101abd98a9\`). Its feature CI and post-merge \`main\` CI passed. The owner accepted the live Qdrant Meridian retest and strict web-only Tavily scenario, then confirmed local \`main\` synchronization and passing tests.

Task 3 is the active milestone on \`feature/claim-verification-redesign\`. The implementation and regression suite passed GitHub Actions run #153 (97 passed, 2 warnings). The owner must pull this branch locally, run the complete test suite and inspect live source evidence for known supporting, contradictory, qualifying and inconclusive claims. Keep \`main\` unchanged until those checks are accepted.

## 14. Task 1 — Citation and Graph State Traceability (merged and complete)

**Working branch:** `feature/citation-graph-state-traceability`  
**Base / rollback checkpoint for this task:** `710e557ccdd208b71f7a27adc131c1f4b8113f9e`  
**Status:** Merged into `main` through [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7), merge commit `fb69afb49ca3265beaa8d8e077e0f3e89dfa1c2e`. Final feature head: `b07258aa87230baafbe500fce1376476bad5eaf5`. PR CI and post-merge main CI each passed 48 tests (runs [49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661) and [49236072242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49236072242)). The owner completed the final five-question mixed live retest. Task 1 is closed; retrieval precision and claim-verification methodology remain later work.

### 14.1 Implemented in the current branch working tree

- The final-answer context is bounded to 12 retrieved chunks; its source manifest groups those chunks by canonical source and precise location. Chunks from the same HTML/ArXiv URL without page/section metadata share one source ID while retaining chunk indexes. Distinct PDF pages/sections and table/figure parts or row ranges remain separately citable.
- Duplicate table renderings with identical source/page/table/part/row metadata collapse to one record; when formatted and flattened representations differ, the more structured Markdown table is preferred.
- Document source mappings include actual document title, source filename or URL, section/page metadata when available, element type and table/figure locator metadata when available.
- Tavily retrieval records retain title, URL, search query and publication date/score when supplied.
- Claim-verification searches retain up to 10 URL-deduplicated Tavily result records with title, URL, snippet, published date, score and the search type(s) that returned each result. If a structured superseding-paper URL exactly matches a search result, the answer labels it with the corresponding `[W#]`.
- PaPEER appends a deterministic source map to the answer after generation. It does not ask Gemini to invent source titles, page numbers, section names or URLs.
- If inline citations are absent or contain unknown IDs, PaPEER attempts one conditional citation-only repair. The repair is accepted only when all IDs resolve to the manifest and the answer text is otherwise unchanged after citation markers and whitespace are normalized. If repair fails, the original answer is preserved and the audit continues to flag missing/unmapped citations. Answers that already have valid citations do not incur this extra model call.
- The new `citation_manifest` state field exposes the current turn's exact source mapping.
- The new `turn_audit` state channel uses a reducer to retain at most the most recent 25 completed turn audit records per session. Each audit includes timestamp/turn ID, route, original question, tool calls and safe arguments, bounded tool-result previews, retrieval/verification queries, retrieval attempts, rewrites, relevance decision/reason, grouped source manifest, answer citation IDs, unmapped/missing citation flags and citation-repair attempted/succeeded flags.
- The existing Streamlit Latest Graph State serializer exposes `citation_manifest`, `verification_results`, `verification_queries` and the recent `turn_audit` list.

### 14.2 Persistence and compatibility constraints

This change adds fields inside the ordinary LangGraph checkpoint state; it does not alter the SQLite schema or tables. The existing `SqliteSaver`, checkpoint database path, thread IDs and session IDs remain unchanged. Existing checkpoints remain readable; old turns are not retroactively assigned citation manifests. Audit records begin with turns executed after this version is deployed.

No Qdrant collection, payload, index, point, vector dimension, embedding model, deterministic indexing ID, ingestion pipeline, uploaded document, local asset or cache is changed. `/btw` remains outside the LangGraph chat flow and is not covered by this audit.

### 14.3 Code and test files

- `backend/rag_graph.py`: deterministic source manifests for document/web/claim sources, appended source maps, tool traces and the bounded turn-audit reducer.
- `app.py`: includes and displays the new graph-state fields.
- `tests/test_rag_graph.py`: 26 RAG graph tests cover document/web manifests, source-location grouping, duplicate table-render collapse, preservation of distinct pages, valid/unknown/missing inline citation handling, guarded citation repair, bounded audit retention, active-turn tool traces, claim URL-to-source mapping and final answer source maps.
- `CITATION_GRAPH_STATE_TRACEABILITY.md`: detailed design, metadata mapping, boundaries and validation plan.

### 14.4 Honest limitations

- A mapping proves that a citation ID resolves to a returned record/location; it does not independently prove that the record entails the sentence. Semantic citation/entailment validation is not included.
- Citation repair is conditional and bounded to one extra Gemini call only when inline IDs are absent or invalid. It is accepted only when answer wording remains unchanged apart from citation markers/whitespace; if it fails, the original answer remains and the audit flags remain visible.
- Page/section data is shown only when present in stored metadata. Markdown/HTML/TXT records may have no page number; PaPEER reports unavailable metadata instead of inventing a location.
- Source IDs are local to one answer/turn. The same `[S1]` in a later answer has a different per-turn mapping.
- The manifest is bounded to the same 12 document records supplied to answer generation and up to 10 claim-verification search results.
- Direct answers have no retrieved sources and therefore no citation appendix, but still receive a route/answer audit entry.
- The claim-verification algorithm itself is not redesigned in Task 1; only source retention and traceability are added.

### 14.5 Final validation and merge outcome

1. **CI completed:** the final Task 1 PR check [49235452661](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49235452661) passed 48 tests; the post-merge main check [49236072242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49236072242) also passed 48 tests, parser smoke imports and Python compilation.
2. **Grouped citation-parser correction included:** citation labels inside comma-separated groups, for example [S1, S3], are expanded into separate IDs for source-map validation, guarded repair and per-turn audit. Dedicated regression tests cover this behaviour.
3. **Owner local sync completed:** the owner switched to main, fast-forwarded the 33 missing commits, and verified local HEAD = origin/main = `c82726f1c3b1e5c6c13711db33d0cd9066ba7f82` with a clean working tree before the present documentation-only update.
4. **Final mixed live retest completed:** the five-question results are recorded in Section 13.1 and below. Existing documents and sessions were used; no new upload was required.
5. **Merge completed:** PR #7 is merged. The former feature branch is historical context only; the next implementation must branch from the latest synchronized main.
6. **Scope boundary:** tests and local examples validate the tested code paths, not universal answer accuracy. A valid source-ID mapping does not prove semantic entailment. Task 2 and Task 3 were not yet implemented at the time of the Task 1 merge.

### 14.6 Findings from the first five live questions (14 December 2026)

The owner tested five genuine questions in the existing Streamlit session and attached both the answer outputs and complete Graph State snapshots. The results below motivated the targeted fixes now committed to this feature branch; those fixes still require local retesting.

| Test | Observed result | Diagnosis and Task 1 response |
|---|---|---|
| 1 — Meridian performance bonus | Correct formula, source values and final result ₹1,72,800. The source map emitted two IDs for the same page-6 table: one formatted and one flattened rendering with the same table/part/row metadata. | The same table location now collapses to one record; the best-structured Markdown table is retained. |
| 2 — Procurement at exactly ₹50 lakh | The threshold conclusion was correct: exactly ₹50 lakh is not strictly above ₹50,00,000, and the policy did not define “at or above”. The answer omitted inline source IDs; the audit correctly flagged this. Three retrieval calls also returned overlapping policy evidence. | One guarded citation-only repair is now attempted when inline IDs are absent/unknown. The repeated retrieval calls are recorded for the later retrieval-efficiency milestone, not changed in this citation task. |
| 3 — DKGE entity/relation contexts | The core explanation was broadly correct but repeated the relation-path mechanism. The source map listed seven entries for the same ArXiv HTML paper URL because the parser supplied chunk indexes without separate page/section metadata. | These chunks now share one source ID while retaining contributing chunk indexes; the grounded prompt instructs the model to explain each concept once instead of repeating it under multiple headings. |
| 4 — GPT-4 visual-input report | Source IDs mapped to the technical report's actual pages/sections. The answer correctly stated that the retrieved report did not provide specific visual-only reasoning limitations. | Citation/page traceability worked as intended. Missing visual-specific evidence must not be filled by invention. |
| 5 — LangGraph SQLite persistence | Citation IDs resolved to the actual three Tavily titles and URLs. However, Tavily returned third-party blogs/Q&A rather than official LangGraph documentation. | Citation mapping worked; source authority and ranking are Tavily retrieval-quality issues deferred to the next milestone. |

The fixes directly address duplicate table source IDs, repeated one-paper source-map entries, missing inline citation labels and answer redundancy. Task 1 is merged and the latest five-question mixed retest is recorded in Section 13.1. Residual answer repetition is a future quality issue, not a Task 1 merge blocker.


### 14.7 Latest five-question mixed retest after the final fixes

- **Meridian bonus:** Qdrant returned the correct ₹1,72,800 result; the page-6 table location was no longer duplicated in the source manifest.
- **DKGE contexts/paths:** one [S1] source ID covered the same ArXiv HTML paper and retained seven contributing chunk indexes; answer repetition remained.
- **LangGraph SQLite:** two Tavily searches were audited, including an official-docs-targeted query; weak/tertiary sources and a questionable constructor claim remained for Task 2.
- **DKGE relation-path claim:** four unique sources were recorded with canonical arXiv grouping and mapped citation IDs; the answer appropriately remained inconclusive. Search coverage and methodology are deferred to Task 3.
- **Softmax:** direct_answer ran without retrieval; the explanation and example were useful.

For the future work order and detailed acceptance criteria, see [NEXT_PHASE_ROADMAP.md](NEXT_PHASE_ROADMAP.md).


## 15. Milestone S — Main-chat streaming (merged)

**PR:** [#8 — Implement progressive main-chat streaming](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8)  
**Feature branch:** `feature/main-chat-streaming`  
**Feature head:** `d1b19c2c20ddd86fb70e239cd4a3b9ab116a064a`  
**Merge commit / current main at merge:** `196e19e6f083fb535d05f6f2f138a36248751f45`  
**Status:** Merged. Owner reported visible progressive output in local Streamlit for a mixed Meridian Qdrant+Tavily question.

### Implemented behaviour

- Main chat runs LangGraph with `stream_mode="custom"`, `version="v2"`; only explicit `status` and `answer_delta` events are forwarded to the Streamlit UI.
- `direct_answer` and `retrieve` generate answer text with one Gemini `llm.stream()` call. Citation repair, deterministic source map, citation manifest, turn audit and the final assistant message are completed after model text generation.
- `verify_claim` keeps the pre-existing structured verifier methodology; safe search/assessment status is displayed and the already-computed formatted result is progressively rendered. This is not described as verifier-token streaming.
- The streaming helper reads `answer` from the completed checkpoint using the same existing session `thread_id`. Streamlit replaces transient output with that checkpoint answer and appends the same answer to chat history.
- Interrupted/failed generation is not appended as a successful completed assistant turn. The UI reports first visible answer-chunk and total time.
- Existing session UUIDs/thread IDs and the separate `/btw` side channel are retained.
- No changes were made to retrieval algorithms, Qdrant schema/data, embeddings, ingestion or claim-verification methodology.

### Automated validation

- GitHub Actions feature-branch push run #65: 55 tests passed, parser smoke imports and Python compilation passed.
- GitHub Actions pull-request run #68: 55 tests passed, parser smoke imports and Python compilation passed.
- New tests cover safe custom-event filtering, stream assembly, exceptions/empty checkpoint, one generation for direct/retrieve, citation and audit finalization, structured verify-claim formatting, and a real compiled LangGraph with temporary SQLite checkpoint persistence.

### Owner local result and remaining verification boundary

The owner confirmed that progressive output appeared in the local app and supplied the final answer from this mixed request: calculate the L3 performance bonus using the uploaded Meridian Arcworks Policy Manual and search for official live-web updates.

Observed final-answer details:
- The uploaded manual records the payout formula `bonus target × individual multiplier × company multiplier`.
- The retrieved L3 target was 10% of CTC; the individual multiplier depends on the employee rating, and the company multiplier is announced separately.
- The answer did not produce a numeric payout. No concrete CTC, actual employee rating-to-multiplier mapping, or announced company multiplier value was present in the returned answer.
- Three manual source records were mapped to the formula/section and two tables (page 6 and page 14).
- Three Tavily records were mapped, but the described items were a Facebook post about Meridian Health Services and SEC exhibits for unrelated agreements. They did not establish a Meridian Arcworks policy update.

This user test confirms visible streaming for a mixed Qdrant+Tavily retrieval turn. It is not a broad accuracy benchmark. The returned evidence is a useful combined Task 2 baseline: inspect Qdrant policy/table evidence coverage, numeric input completeness, and Tavily's selection of unrelated results and source relevance. Do not infer from the empty/irrelevant result set that no policy update exists.

### Local synchronization and current branch

GitHub `main` was verified at `196e19e6f083fb535d05f6f2f138a36248751f45`. The owner subsequently reported completing the local `main` synchronization before the break. The current development branch is `feature/task-2-retrieval-quality`; this chat cannot execute commands inside the Windows checkout. Fetch this feature branch only after checking `git status --short --branch`, and do not merge it into `main` before local validation. Preserve all local runtime files and Qdrant collections.



## 16. Task 2 — Qdrant + ordinary Tavily retrieval improvements (merged into main)

**PR:** [#9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9)  
**Merge commit:** `28d7c7006bd1c588cad143c1a75cad101abd98a9`  
**Status:** Complete. Owner local `main` synchronization and tests were confirmed; post-merge CI run #130 succeeded.

### 16.1 Qdrant hybrid search

The branch replaces dense-only retrieval in `backend/vector_store.search()` with:

`Gemini dense-vector prefetch + Qdrant native BM25 text prefetch → Qdrant RRF fusion → exact source-title filter → existing downstream deduplication/relevance/evidence selection`

- Dense embeddings are unchanged: `gemini-embedding-001`, 3,072 dimensions, task-aware document/query embedding and existing cache.
- BM25 uses Qdrant's full-text index on the existing `page_content` payload field. It does not use a second embedding model or FastEmbed sparse vectors.
- Dense and BM25 prefetches are fused via `models.Fusion.RRF` in one `query_points` request.
- Candidate pool: bounded to 12–40 per retriever for session-wide requests and 24–60 for named-document requests. Exact title filtering is applied locally after RRF; the tool returns at most requested `k` (default 4, max 10).
- When `source_title` is supplied, retain bounded client-side exact `metadata.title` filtering after RRF. This avoids Qdrant Cloud strict-mode rejection of unindexed metadata filters and avoids creating another persistent payload index.
- Existing page content, metadata, point IDs, dense vectors, collection names and deterministic ingestion IDs are retained.

### 16.2 BM25 index creation and compatibility

- The first retrieval in each existing session collection lazily creates a BM25-enabled text index on `page_content`; later searches reuse it.
- Qdrant indexes the already stored payload text. No document re-upload, dense re-embedding, collection recreation or ingestion-pipeline change is required.
- Before creating the index, the branch reads the connected Qdrant server version and requires 1.20.0 or newer for the native text-query/BM25 Query API.
- An older server or incompatible pre-existing index causes a clear compatibility error; the branch does not delete or replace an incompatible index.
- If an existing text index on `page_content` is present without BM25 scoring, the branch preserves its tokenizer, lowercase, phrase-matching and other existing index settings while enabling BM25 scoring. If the settings cannot be read safely, it stops rather than rebuilding with guessed defaults.
- The one-time index build adds work on the first search of a collection and extra index storage. It does not add a second Gemini embedding call or external reranker.
- The owner's live Meridian rerun verified the current cluster as Qdrant 1.20.3, with Dense + native BM25, RRF fusion, BM25 index reuse, a 24-candidate named-source pool and bounded client-side source filtering. Relevant results included Section 10.3, the L3 target table and the rating multiplier table. The source map still contains a small amount of unrelated retrieval noise, but the answer cites only the supporting records; no further Qdrant tuning is planned at this stage.
- Each returned chunk carries internal retrieval metadata; the tool preview and turn audit record Dense + native BM25, RRF fusion, server version, index-created/reused status, candidate limit, source-filter mode and RRF scores.

### 16.3 Ordinary Tavily retrieval improvements

- Uses explicit `search_depth="basic"`; retains the existing result limit and three-tool-call ceiling.
- Retrieval-agent prompt now guides entity/version-specific queries and primary/official-source preference where appropriate, without adding an LLM call.
- Keeps Tavily's result order and numeric relevance score; the score is passed as a hint and is not treated as source authority.
- Preserves exact original URLs for citation references and stores canonical URLs separately.
- Removes tracking-only URL differences for deduplication and suppresses repeated Tavily pages across follow-up searches in the same user turn.
- Stores/displays domain, publication date and relevance score when supplied.
- Adds optional `entity_name` to the Tavily tool schema. For an explicitly named organization/company/product/person/project/paper, the agent supplies the shortest distinctive exact name (e.g. `Meridian Arcworks`).
- A result must match the named entity in its title, content or URL (including a compact domain form) before it can enter answer evidence. A shared generic token such as `Meridian` alone does not qualify when the requested entity is `Meridian Arcworks`.
- Entity-mismatched pages are reported in the tool result and retained in Graph State with `excluded_entity_mismatch=true` for follow-up URL deduplication. `_dedupe_docs` removes them before relevance assessment, answer-context construction and citation-manifest creation.
- Matched result previews and citation manifests carry entity-match provenance; tool-call audit records `entity_name` and the rejected-hit summary.
- **Strict web-only source isolation (14 December 2026):** An explicit user instruction such as “search the live web only” bypasses the general router and sets `web_only_mode`. That mode uses a dedicated retrieval model bound only to `web_search` and a separate `ToolNode([web_search])`; Qdrant is not available on this execution path, even when uploaded documents are present. The mode survives query rewriting, and the existing three-call ceiling is preserved across the rewrite. If no relevant entity-matched web result is found, the final answer reports the limited search outcome without exposing uploaded-document sources or claiming that no announcement exists.
- Does not enable Advanced search by default, fetch all raw page content, replace Tavily, or add a second reranking model.

### 16.4 Scope exclusions

- Task 2 deliberately did not change claim verification. That work is isolated in Task 3 on the separate `feature/claim-verification-redesign` branch.
- No changes to `app.py`, streaming/checkpoint logic, session IDs, SQLite format, document parsing/chunking, embedding model/dimension/cache, or Qdrant ingestion point IDs.
- No ColBERT, cross-encoder, separate LLM reranker, new web provider or Advanced Tavily default.

### 16.5 Validation and merge outcome

The Task 2 feature CI runs #127 and #128 passed 76 tests with 2 warnings. The Qdrant portion was live-tested against the owner's Qdrant Cloud collection and accepted. The exact-entity Tavily gate and strict web-only isolation were tested through the owner's live Meridian scenario; the result used web search only, excluded unrelated entity results and did not expose the fictional uploaded manual as evidence.

PR #9 was squash-merged into \`main\` as \`28d7c7006bd1c588cad143c1a75cad101abd98a9\`. Post-merge \`main\` CI run #130 succeeded. The owner then confirmed local \`main\` synchronization and a passing local test suite. Task 2 is closed for its agreed scope. Do not merge this branch again; reopen only if a new defect is identified.

## 17. Task 3 — evidence-led claim-verification redesign

**Active branch:** `feature/claim-verification-redesign`  
**Base at branch creation:** Task 2 merge commit `28d7c7006bd1c588cad143c1a75cad101abd98a9`  
**Current feature HEAD:** `5ab540c7b1cbaca506ff689e014fead54385e830` (documentation-only commit)  
**Latest code/test HEAD:** `33b8af5f40ecd96386c22ea03589188bc40cc83c`  
**Automated validation:** GitHub Actions run [#238](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49481833357) completed successfully: **135 tests passed, 2 warnings**. The workflow compiles the application/tests and runs `pytest -q tests/`.  
**Status:** The bounded implementation and deterministic regression suite for this iteration are complete. Owner local/live validation with the existing Gemini, Tavily and Qdrant configuration remains mandatory. This branch is not merged.

### Diagnosis and implementation

The old `verify_claim_node` made two broad searches and used one structured Gemini synthesis. It did not reliably retrieve the original claim passage from the active session's Qdrant collection, could assess thin snippets, lacked explicit evidence relationships and compound subclaims, and could over-interpret empty search results.

The replacement `backend/claim_verification.py` orchestrates claim extraction, active-session source retrieval, external discovery, evidence validation, source/subclaim matrix construction, requested-study coverage and deterministic verdict calculation.

The current implementation includes:

- Active-session Qdrant retrieval only. It checks whether the existing session collection exists before searching and does not create a missing collection or write/modify Qdrant points.
- Structured claim scope covering paper identity, dataset, model/method/version, metric, baseline/comparator, conditions and time scope where grounded. Generic instructions are not accepted as testable propositions; paraphrases must preserve numerical anchors and sufficient textual anchors from the original source passage.
- Four focused Tavily Basic searches, interleaved source allocation, raw page-content requests, DOI/arXiv/source identity handling and duplicate-source consolidation.
- Source-specific evidence assessments with known evidence IDs, valid subclaim IDs, directness/study-design checks and exact contiguous 8–35-word quotations from the corresponding source's extracted page text. Search snippets alone cannot determine a verdict.
- Original-source passages are distinguished from independent later evidence. Secondary-source copies are not silently promoted to the original paper.
- Per-source/per-subclaim rows, duplicate/conflict handling, deterministic subclaim outcomes and conservative `supported`, `contradicted`, `partially_supported` or `inconclusive` verdicts.
- Named-study discovery/assessment coverage. An explicitly requested study that is not assessed with quote-verified, verdict-eligible evidence for the asserted metric forces an inconclusive comparison.
- Claim-metric alignment. In particular, a scaled score or point total cannot support a percentile/rank subclaim unless the quoted evidence explicitly states a compatible percentile/rank or equivalent top/bottom proportion. A different numeric percentile cannot be accepted as supporting the asserted percentile.
- Source-verified population and methodology excerpts, plus grouped answer formatting so one source is displayed once with its separate subclaim assessments.
- Core-metric verdict aggregation. Ancillary facts cannot lift an inconclusive central metric claim, while explicit baseline/comparator components are retained in the core comparison.

See `CLAIM_VERIFICATION_DESIGN.md` for the detailed data flow, eligibility rules, known limitations and acceptance criteria.

### Latest regression coverage and automated validation

The regression suite includes the GPT-4 Uniform Bar Examination case:

- A 297-point scaled-score quotation is quote-verified but is not verdict-eligible for the 90th-percentile subclaim.
- A separate exam-participation fact does not make the percentile claim appear supported.
- An explicit compatible percentile or top-decile quotation can pass the metric-alignment gate; a different percentile cannot be accepted as supporting evidence.
- Katz evidence that is quote-verified but metric-ineligible, together with Martínez page text that has no accepted quote assessment, leaves the explicitly requested comparison inconclusive.
- Requested-study coverage reports the difference between not found, catalogue/search-only, page text without an accepted quotation, quote-verified but ineligible, and assessed/eligible evidence.
- Grouped source output retains distinct subclaim relationships without presenting one study as multiple independent sources.
- Overall verdict aggregation filters to core metric-bearing subclaims while preserving explicit baseline/comparator components.

Run #238 is mocked/automated validation. It does not test the owner's live Gemini/Tavily credentials, guarantee that live search will return every named paper, establish that the retrieved sources are comparable, or prove that a model-proposed semantic relationship is correct.

### Required owner live acceptance before merge

1. Inspect the Windows working tree with `git status --short --branch`; stop and inspect any local changes before switching or pulling.
2. Fetch and check out `feature/claim-verification-redesign` without force-resetting, deleting files, or overwriting local work.
3. Run `uv run --no-sync pytest -q tests/` locally.
4. Start the app using the existing credentials, sessions and Qdrant data. Do not re-upload already indexed documents.
5. Repeat the exact GPT-4 / Uniform Bar Examination question used in the regression case.
6. Confirm Katz's scaled-score quotation is not counted for the 90th-percentile subclaim.
7. Confirm Martínez is either assessed from an exact source-page quotation or explicitly shown as retrieved-but-not-assessed / not verdict-eligible.
8. Confirm the overall comparison remains Inconclusive if either explicitly requested named study lacks eligible evidence for the asserted metric.
9. Inspect `claim_scope`, `claim_evidence_matrix`, `claim_subclaim_outcomes`, `claim_coverage`, `verification_trace`, `citation_manifest` and `turn_audit`. Verify source IDs, URLs, quotations and each study's subclaim decisions.
10. Open the actual source pages and manually compare the quoted population, test administration, scoring methodology, publication/version status and study design. Quote provenance alone does not prove semantic entailment or comparability.
11. Check latency, session isolation and preservation of existing SQLite and Qdrant data.

### Branch safety and merge gate

At the time of this handoff update, GitHub reports the feature branch as **124 commits ahead and 17 commits behind** the current `main` comparison point. The feature branch has not been merged and there is no Task 3 pull request. Do not merge, rebase, force-push, or reset based only on those ahead/behind counts. First inspect the commit graph and reconcile the branch with the current main history without losing Task 3 changes. Keep `main` unchanged until the owner accepts local/live results and the branch history has been safely reconciled.

No Task 3 work changes the ingestion pipeline, ordinary retrieval, Qdrant collections/vectors/point IDs, SQLite session/checkpoint data, existing user credentials or stored session documents.

### Known limitation

Exact quotation validation proves provenance, not semantic entailment. Gemini still proposes whether a passage supports, contradicts or qualifies a subclaim. Study comparability, population, methods, publication status and interpretation require manual source inspection for high-impact claims. Tavily discovery is not exhaustive; missing records or metadata must remain visible as uncertainty.

Do not create a PR or merge to `main` until the owner accepts local and live results.


## 18. Live UBE acceptance and fallback metric correction (15 December 2026)

The owner ran the first live GPT-4 / Uniform Bar Examination acceptance question after local validation of the prior feature head. The output was **not fully correct**: the structured claim extractor failed with `GoogleAPIError`, and the local source-sentence fallback retained the original wording "top 10% of test takers" without a structured metric. Because the previous metric-family detector only recognized the literal term "percentile", a Katz et al. quotation reporting approximately 297 scaled points was incorrectly marked as verdict-eligible for C1. The overall verdict was Inconclusive only because the explicitly requested Martínez source had not received an accepted quote-verified assessment. The overall gate worked; the C1 evidence classification did not.

The feature implementation has now been corrected:
- Percentile/rank detection recognizes `top X%`, `top X percent`, `top decile`, `top tenth` and `top quintile` directly from the subclaim, even when structured claim extraction leaves the metric field empty or calls it a broader "score".
- The existing evidence alignment gate rejects Katz's scaled-score quotation for a top-10% claim because the quotation does not state a percentile/rank. Equivalent explicit percentile evidence remains eligible when its value aligns.
- The new regression suite covers both direct wording/metric alignment and the exact live structured-extraction-fallback path.

**Latest code/test head:** `2619d92dd3f7a73adb650fc0a08bdfd930b02907`  
**Latest automated validation:** GitHub Actions [run #242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49484736460) passed **137 tests, 2 warnings**. Compile, parser and Qdrant SDK smoke checks also passed.  
**Local validation boundary:** The owner reported 135 local tests passing on the previous synchronized head `ad39731400283bb22b576ab62b0a2b278f0780ee`. The two new regression tests and their implementation fix have not yet been run in the owner's Windows environment. Pull the current feature branch, then rerun the full local suite before repeating the live UBE question.

### Required next acceptance

1. Inspect `git status --short --branch` and confirm the working tree is clean before fast-forwarding the feature branch.
2. Pull with `git pull --ff-only origin feature/claim-verification-redesign`; do not switch to or merge into `main`.
3. Run `uv run --no-sync pytest -q tests/` and confirm all 137 tests pass locally.
4. Repeat the same GPT-4 / UBE question in the existing chat that already has the GPT-4 Technical Report indexed. Do not create a new session or re-upload the paper.
5. Confirm Katz's 297-point quotation is source-quote-verified but **not verdict-eligible** for the top-10%/percentile subclaim; C1 must not be Supported from that quotation.
6. Confirm Martínez is assessed from a verbatim quote found in its actual extracted page text, or explicitly remains retrieved-but-not-assessed / not verdict-eligible. If the explicitly requested Martínez study remains incomplete, the overall verdict must remain Inconclusive with a visible limitation.
7. Inspect the same Graph State/audit fields listed in Task 3, and manually review actual source URLs, cohort definitions, grading methods and comparability.

This remains a feature-only correction. `main`, existing Qdrant collections/vectors/point IDs, SQLite sessions/checkpoints, credentials, ingestion and ordinary retrieval have not been modified. The feature branch has not been merged; keep it separate until local and live acceptance is complete and its divergence from `main` is reconciled safely. See `CLAIM_VERIFICATION_DESIGN.md` section 17 for the root-cause details and regression criteria.


## 19. Institutional news-source safeguard and latest live UBE findings (15 December 2026)

The latest live GPT-4 / UBE retest showed that the 297-point scaled-score mismatch was no longer counted as percentile evidence. However, PaPEER marked C1 Supported using the Illinois Institute of Technology page `https://www.iit.edu/news/gpt-4-passes-bar-exam`. The page is a university news announcement reporting a finding attributed to Katz's paper, not the underlying empirical research paper. Its quotation explicitly stated a 90th-percentile result, so metric alignment and quotation provenance alone did not catch the source-type problem.

The source was incorrectly classified as an institutional repository record because its host is `.edu`; the secondary-source detector only identified reviews/surveys and did not recognize newsroom pages. This has been corrected:
- `_publication_source_type` identifies news/press URL path segments before the generic university/repository host rule.
- `_detect_secondary_source` now accepts the URL and marks university news/press releases as `secondary_summary`, overriding a model-proposed `experimental` study design.
- Such records remain visible for traceability and context, and exact quotations may remain quote-verified, but they cannot determine the verdict as primary-study evidence.
- A regression uses the actual W6 IIT URL, title, top-90th-percentile quotation and a deliberately incorrect model `experimental` label.

**Latest automated validation:** GitHub Actions [run #247](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49487191487) passed **138 tests, 2 warnings** at code/test head `586d7c098b4d3e37d17de1e0106601c2e6fbf888`.

The owner's latest live result still had unresolved acceptance gaps: Martínez page text was retrieved but no exact quotation was accepted, so the named-study gate correctly kept the overall verdict Inconclusive; additionally, the exact original claim passage in the uploaded GPT-4 report was not verified in that turn. The W6 fix must be pulled and validated in a new live run. Keep the project on the feature branch; do not merge into `main` until local tests and repeat live acceptance confirm all source classifications and evidence mappings.

See `CLAIM_VERIFICATION_DESIGN.md` section 18. No changes were made to `main`, ingestion, ordinary retrieval, Qdrant points/collections/vectors, SQLite session/checkpoint data or credentials.


## 20. Task 3 merge and current main baseline (15 December 2026)

### Merge outcome

- Task 3 PR [#10 — Improve claim verification with evidence-led assessment](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10) was squash-merged into `main`.
- Main merge commit: `0f47ceab97cdf75952b336cba38e5bb7f3fe97b1`.
- The feature branch was reconciled with the latest main documentation baseline through two-parent merge commit `41b80cffa43692175397f746b83a8155fe5cdae5`; the main `NEXT_PHASE_ROADMAP.md` was retained during conflict resolution, while the newer Task 3 README and handoff were retained.
- Reconciled PR CI [run #250](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49490091117) passed **138 tests, 2 warnings**, including compilation, parser smoke and Qdrant SDK checks.
- The local Windows checkout has not yet been confirmed at the merged main commit. The owner previously reported 137 tests passing on the prior feature head; rerun the full 138-test suite after syncing main.

### Merged Task 3 capability

The current main branch includes:
- Active-session, read-only Qdrant retrieval for original-source claim passages.
- Four focused Tavily Basic search categories and source-identity deduplication.
- Structured claim scope and subclaim extraction, with a conservative source-sentence fallback.
- Exact same-source 8–35-word quotation provenance checks and valid source/subclaim ID checks.
- Per-source/per-subclaim evidence matrix and deterministic supported, contradicted, partially supported and inconclusive verdict calculation.
- Requested-study discovery/assessment coverage and an explicit inconclusive gate for incomplete named-study comparisons.
- Metric alignment that recognizes top-X-percent/percentile expressions even on structured-extraction fallback, preventing a scaled-score-only quotation from being accepted as percentile evidence.
- Institutional news/press URL classification as secondary summary evidence, preventing a university news article from determining a primary-study verdict even when the model labels its design as experimental.
- Source maps, verification traces and turn-audit integration.

### Live acceptance boundary retained honestly

The latest live GPT-4 / Uniform Bar Examination comparison remained **Inconclusive**. The Katz and Martínez sources were found, but the live verifier did not accept exact source-page quotations for the named-study assessments; the exact original claim passage was also not verified in the active Qdrant result set. The live run demonstrated improved safeguards against the two observed false-positive modes (scaled-score/percentile confusion and institutional-news-as-primary evidence), not a completed or conclusive research comparison.

Treat this as the merged Task 3 baseline for the next improvement cycle. Do not re-open or reapply the completed feature branch just because those live coverage gaps remain; address the remaining limitations in a new focused improvement branch/phase. Preserve all existing Qdrant collections/points, SQLite sessions/checkpoints, credentials, caches, session/thread IDs and indexed documents.
