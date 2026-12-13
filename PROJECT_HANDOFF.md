# PaPEER Project Handoff

> GitHub-first technical handoff for continuing PaPEER in a new chat. Read this file, README.md and DOCUMENT_INGESTION.md before changing the implementation. If a prose description differs from the code, the repository code is the source of truth.

**Project:** PaPEER — Personalised Multi-session Agentic RAG for Research Papers  
**Owner / usage model:** Personal-use project, currently single-user and local-first  
**Primary stack:** Streamlit, Python 3.12+, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily, SQLite, uv  
**Handoff date:** 13 December 2026  
**Milestone:** High-accuracy document ingestion and resumable Qdrant indexing are implemented. The next development phase can focus on improving retrieval and answer generation.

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

The implementation passed 17 automated tests locally and in GitHub Actions. Actual application uploads have also been exercised with two documents. PDF-to-Qdrant ingestion has been exercised end-to-end. Dense retrieval and answer generation remain areas for further improvement.

## 2. Repository and Git state

**Canonical repository:**  
https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

**Ingestion/indexing release:** feature/high-accuracy-document-ingestion was merged through [PR #3](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/3) on 13 December 2026.

- Merge commit: `f803f91176a75a6587189c739ba1a467e3a96d67`.
- Exact PR head: `ce1a2775ce7efa40a2f6c36a7da6d06dbf0e3dc0`.
- Final PR-head GitHub Actions run: [49096850383](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49096850383) — successful; 17 tests passed, 1 warning.
- Test breakdown: 11 document-ingestion tests and 6 vector-store indexing/recovery tests.
- The PR includes page-aware/no-OCR parsing, table reconstruction, optional Vision, quota-aware batched indexing, deterministic IDs and resumable Qdrant upserts.

**Current GitHub state (verified 13 December 2026):**

- Default branch: `main`.
- At the initial local-sync checkpoint, GitHub `main` was at `59dc1181fae2fc5429e4e4e469168c2d110db4bc`.
- The later handoff/README/`.gitignore` maintenance commits changed documentation and ignore rules only; no application, backend or automated-test source files were changed.
- Use the latest `origin/main` as source of truth; do not assume the initial sync SHA remains the current head after these documentation updates.

**Local synchronization (verified from the owner's PowerShell output at the checkpoint):**

- Local project folder: `C:\PaPEER\rag-papeer-project-main`.
- Local branch: `main`.
- Local `HEAD` and `origin/main` both equaled `59dc1181fae2fc5429e4e4e469168c2d110db4bc` immediately after the user ran the safe sync commands.
- `git status --short --branch` showed `## main...origin/main` and one untracked local file: `IAVP_Paper1.pdf`.
- The handoff/README/`.gitignore` maintenance commits were pushed after that screenshot. The local folder therefore needs a normal fast-forward pull of those docs-only updates before the next code edit: `git fetch origin` followed by `git pull --ff-only origin main`.
- The local app was not yet confirmed relaunched after the sync checkpoint.

**Local recovery copies created before synchronization:**

- Git backup branch: `backup/local-main-before-sync-20261213`.
- Runtime/document backup folder: `C:\PaPEER\papeer-local-state-backup-20261213`.
- The PowerShell backup copied the local `.env`, `sessions.json`, `checkpoints.db`, `ingestion_jobs.sqlite3`, embedding/asset/cache folders, `documents\`, root-level PDFs and SQLite WAL/SHM files where present. Keep this backup; do not delete it during routine development.

The Git sync did not reset or recreate Qdrant. Qdrant Cloud collections are remote and are named per session. Git operations do not delete them. Local session restoration still depends on the files above remaining in the project folder and the same configured Qdrant account/cluster being used.

### Git workflow for continued development

Before editing, verify `git status --short --branch`, `git rev-parse HEAD` and `git rev-parse origin/main`. The owner's preference is to improve the pipeline incrementally: discuss one focused improvement, inspect the exact implementation, make only that change, run relevant checks, update the documentation to match verified behavior, and keep GitHub current after the change is accepted. Do not merge the preserved backup branch into main without first inspecting its commits and file changes.

If local runtime data or user files are untracked, leave them in place. Never use `git clean`, `git reset --hard` or destructive cleanup commands as a synchronization shortcut.

## 3. Repository map

~~~text
PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/
├── app.py                         # Streamlit UI, sessions, uploads, graph invocation
├── backend/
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
│   └── test_vector_store_indexing.py # 6 mocked indexing/recovery tests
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
- The main chat invokes the graph synchronously and renders the completed answer once; token-by-token streaming is not implemented for the main chat.
- /btw is a separate streaming side-channel. It is not written to normal chat history and does not query the active Qdrant collection.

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
- Current relevance evaluation sends the first three chunks (each truncated to 300 characters) to Gemini and is intentionally lenient.
- One query rewrite is permitted if retrieved context is assessed as off-topic.
- generate_answer_node is the only node that creates the final main-chat response.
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

# Run both automated suites with the project interpreter
.\.venv\Scripts\python.exe -m pytest tests\test_document_ingestion.py tests\test_vector_store_indexing.py -v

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

The tests mock indexing/Qdrant/embedding operations; they do not call live Gemini embeddings or a live Qdrant cluster.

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
- Final answer generation supplies bounded, source-labelled evidence and requests inline source IDs, exact values, amendment precedence and missing-input handling. There is still no independent citation validator, so citations and factual claims require manual review.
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

## 12. Retrieval and answer-quality implementation (feature branch)

**Feature branch:** `feature/retrieval-answer-quality`  
**Base / rollback checkpoint:** `ed8e8fe1633acc6b9aee6e5b15ba417eb1f0b62c`  
**Scope:** Part 2 — routing, retrieval-agent feedback, relevance assessment, source-aware search, evidence-grounded answer generation and graph-state diagnostics.

### Implemented on the feature branch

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

GitHub Actions was updated to run the new tests on this feature branch. A green workflow is evidence for the mocked/unit suite only. The owner must still test the application locally against their configured services and existing session/Qdrant data before merging.

### Safe local test procedure

1. Keep the current local `.env`, `sessions.json`, `checkpoints.db`, `ingestion_jobs.sqlite3`, `embedding_cache/`, `document_assets/` and `visual_cache/` intact.
2. Fetch the feature branch and inspect the working tree before switching branches.
3. Use a fast-forward-only update where possible; do not use `git reset --hard`, `git clean`, or delete runtime files.
4. Start Streamlit with the same existing environment and Qdrant cluster.
5. Test document Q&A, multi-document source selection, web retrieval, direct answers and claim verification. Do not re-upload documents merely to test retrieval if their session collections are already populated.
6. Compare latest graph-state evidence previews with the final cited answer. Report live service failures separately from retrieval/answer-quality failures.

For detailed behaviour and known limitations, see [RETRIEVAL_ANSWER_QUALITY.md](RETRIEVAL_ANSWER_QUALITY.md).
