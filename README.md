# PaPEER: An Agentic RAG Assistant for Research Papers

PaPEER is a document-aware research assistant built with Streamlit, LangGraph, Gemini, Qdrant Cloud and Tavily. It supports separate chat sessions, document ingestion, hybrid retrieval, evidence-grounded answers, claim verification, citation traceability and progressive chat output.

## Technology stack

| Layer | Technology | Role |
|---|---|---|
| User interface | Streamlit | Multi-session chat, uploads, document list, progress and Graph State display |
| Agent orchestration | LangGraph | Question routing, retrieval tools, relevance review, rewriting, verification and answer generation |
| LLM framework | LangChain | Chat models, document objects, prompts, loaders and embeddings integration |
| Chat and structured reasoning | Google Gemini | Routing, retrieval-agent decisions, relevance assessment, answer generation and claim assessment |
| Text embeddings | Gemini Embedding | Document and query embeddings |
| Vector database | Qdrant Cloud | Session-specific document storage and hybrid retrieval |
| Web retrieval | Tavily Basic | Current and supplementary web evidence |
| PDF processing | PyMuPDF and PyMuPDF4LLM | Page-aware text, table, image and vector-graphic extraction |
| Markdown and HTML processing | Unstructured and BeautifulSoup | Structured Markdown/HTML partitioning and table normalization |
| Persistence | SQLite and JSON | LangGraph checkpoints, session metadata and ingestion-job state |
| Environment and dependencies | python-dotenv and uv | Configuration and reproducible Python dependencies |

Default model configuration is set in **backend/config.py**: Gemini chat uses **gemini-3.5-flash-lite**; embeddings use **gemini-embedding-001** with 3,072 dimensions. These values can be overridden through environment variables.

## System architecture

A normal chat request moves through the following stages:

1. Streamlit creates a turn input containing the active session ID, uploaded-document list and original question.
2. LangGraph routes the question to document/web retrieval, claim verification or a direct answer.
3. For ordinary retrieval, the retrieval agent chooses the available Qdrant and Tavily tools as needed.
4. Retrieved records are stored in graph state and reviewed for factual relevance to the original question.
5. The graph can perform one targeted query rewrite when the collected evidence is not relevant.
6. The answer node builds a bounded, source-labelled context and generates the response.
7. Citation validation, source-map construction and the per-turn audit are applied before the answer is saved to the session checkpoint.

### Graph routes

| Route | Purpose | Evidence source |
|---|---|---|
| **retrieve** | Answer questions about uploaded documents and gather supplementary or current evidence | Active-session Qdrant and/or Tavily |
| **verify_claim** | Assess a research proposition against the original uploaded source and later evidence | Active-session Qdrant and focused Tavily searches |
| **direct_answer** | Answer stable general-knowledge questions independent of uploaded documents | Gemini |

An explicit live-web-only request is detected before general routing. That request uses a separate retrieval model and tool node that expose Tavily only; the Qdrant tool is not available on that path.

## Sessions and persistence

Each chat session has its own UUID and LangGraph thread ID. Document collections are isolated by session.

| Data | Location | Purpose |
|---|---|---|
| Session metadata | **sessions.json** | Session IDs, names and creation times |
| Chat and graph checkpoints | **checkpoints.db** | LangGraph state keyed by the session thread ID |
| Document chunks, vectors and payloads | Qdrant Cloud | Searchable document content and metadata; one collection per chat |
| Ingestion job ledger | **ingestion_jobs.sqlite3** | Durable indexing progress and resumable job metadata |
| Embedding cache | **embedding_cache/** | Reuse document and query embeddings |
| Extracted visuals | **document_assets/** | Local PDF images, graphics and table crops |
| Vision cache | **visual_cache/** | Cached visual descriptions |

SQLite databases may also have WAL/SHM companion files. Preserve these files together with their databases. Preserve the local assets and caches used by Qdrant payload metadata. Qdrant is the persistent store for searchable document points; the original uploaded PDF is parsed during ingestion and is not stored as a PDF object in the collection.

On Streamlit Community Cloud, local filesystem files are not guaranteed to survive a restart or redeployment. Qdrant Cloud retains indexed chunks and vectors separately, but the local session UUID/checkpoint files may be lost, which can make an old Qdrant collection undiscoverable from the app. See [STREAMLIT_DEPLOYMENT.md](STREAMLIT_DEPLOYMENT.md) before relying on hosted session history.

The application is designed as a personal-use, single-operator workflow and does not implement in-app login or per-user authorization. For the Streamlit Community Cloud demo, restrict access using the platform setting **Only specific people can view this app**. Everyone admitted to the app uses the same session workspace; this is not a multi-user deployment.

## Document ingestion

The application accepts PDF, TXT, Markdown and webpage URLs. ArXiv papers can be loaded by paper ID or title.

### PDF and ArXiv PDF

- A text-layer preflight checks the PDF before layout extraction. Scanned/image-only PDFs are rejected; OCR is disabled.
- PyMuPDF4LLM extracts page-aware Markdown with layout handling, page chunks and rendered image/graphic assets.
- PyMuPDF independently extracts tables and their cell values.
- Table records preserve headers and row boundaries when chunked. Table metadata records page, table, part and row locations.
- Figure and graphic records retain captions, nearby text and local asset paths.
- Optional Gemini Vision analysis describes figures and charts and can check table crops. It is disabled by default and uses a local cache.

### TXT, Markdown and webpages

- TXT documents use the LangChain text loader and recursive character splitting.
- Markdown and HTML use Unstructured's lightweight partitioners with title-aware chunking.
- Webpage loading retrieves HTML, removes script/style content, partitions the remaining page and retains source URL metadata.

The ingestion implementation and its settings are documented in [DOCUMENT_INGESTION.md](DOCUMENT_INGESTION.md).

## Embedding and indexing

Document records are embedded with Gemini's retrieval-document task type. Search queries use the retrieval-query task type. The embedding cache is namespaced by model and embedding dimension.

Indexing uses bounded batches. The default batch size is 16 records. Ingestion jobs track **PENDING**, **IN_PROGRESS**, **COMPLETED** and **FAILED** states. Deterministic job and point IDs allow the application to detect already-indexed records and resume an unchanged upload in the same session without duplicating points.

Detailed extraction, batching, retry and resume behaviour is described in [DOCUMENT_INGESTION.md](DOCUMENT_INGESTION.md).

## Retrieval architecture

### Qdrant hybrid retrieval

Ordinary document retrieval combines:

- Dense vector search using Gemini query embeddings.
- Qdrant-native BM25 text search over the existing **page_content** payload.
- Qdrant Reciprocal Rank Fusion (RRF) to combine the two rankings.

The native BM25 text index is checked and created lazily on an existing session collection. The implementation checks the Qdrant server version and preserves readable existing text-index settings. Exact document-title scope is applied as a bounded client-side filter after RRF, avoiding a new metadata index requirement.

### Tavily retrieval

Tavily Basic is used for current or supplementary web evidence. Result records retain their URLs, titles, available publication dates and search metadata. Canonical URL deduplication prevents the same page from being added repeatedly during one retrieval turn. When a distinctive entity is supplied, records that do not match that entity are excluded from answer evidence.

### Agent workflow and context

The retrieval agent sees the original user turn and bounded previews of tool results. It can call one tool per response and is limited to three tool calls per retrieval cycle. The graph then evaluates relevance using the original question. If the evidence is not relevant, it can rewrite the search query once and run another retrieval cycle.

Before answer generation, duplicate records are removed and up to 12 records are selected. Each record contributes up to 1,800 characters to the answer context. The source manifest groups the selected records into source/location IDs.

The complete retrieval design is documented in [RETRIEVAL_ARCHITECTURE.md](RETRIEVAL_ARCHITECTURE.md).

## Evidence-grounded answers and citations

The grounded-answer prompt directs Gemini to:

- Answer from supplied evidence for document-specific claims.
- Address the material parts of the original question.
- Preserve exact names, values, units, formulas, table labels and conditions.
- Keep table row/column relationships intact.
- Distinguish explicit source statements from bounded interpretation.
- Cite evidence-derived statements using supplied source IDs.
- Identify missing inputs and source conflicts rather than inventing details.

The application creates a deterministic source manifest from the selected evidence. Document references use **[S#]**; external verification records use **[W#]**. A conditional citation-only repair may be attempted when IDs are missing or invalid. The repair is accepted only when it preserves the original answer wording and uses valid manifest IDs.

The source map identifies retrieved source records and their available locations. It is a traceability mechanism, not a separate semantic proof of every cited assertion. The citation manifest and recent turn audit are stored in LangGraph state. See [CITATION_GRAPH_STATE_TRACEABILITY.md](CITATION_GRAPH_STATE_TRACEABILITY.md).

## Claim verification

The **verify_claim** route is separate from ordinary document Q&A.

The implementation:

1. Looks up the original proposition in the active chat's existing Qdrant collection without creating a missing collection.
2. Extracts a structured claim scope, including paper identity, method, metric, comparator, conditions and time scope.
3. Splits compound propositions into testable subclaims.
4. Runs four focused Tavily Basic searches for the original work, independent reproduction, contradictory or qualifying evidence, and subsequent work.
5. Consolidates source identities and separates original-source copies from later sources.
6. Uses a structured source-by-source assessment.
7. Validates source IDs, subclaim IDs and exact quotations against the same source record.
8. Calculates a conservative overall verdict from the validated evidence relationships.

The evidence relationships include support, contradiction, qualification, reproduction, failure to reproduce, original source and unrelated material. The final result distinguishes original-source passages from later evidence. The detailed data model and processing rules are documented in [CLAIM_VERIFICATION_DESIGN.md](CLAIM_VERIFICATION_DESIGN.md).

## Initial document-QA evaluation

PaPEER's initial fixed-dataset diagnostic compares DeepEval 4.3.7 and Ragas 0.4.4 on 10 previously saved answers over five research papers. The captured answers and generation contexts were evaluated without rerunning PaPEER retrieval or answer generation. Both frameworks completed all **56 applicable metric calculations** (Q1 has two answer metrics only; Q2–Q10 have six metrics each).

| Metric | DeepEval mean (n) | Ragas mean (n) |
|---|---:|---:|
| Answer correctness | 0.900 (10) | 0.740 (10) |
| Answer relevance | 0.905 (10) | 0.865 (10) |
| Faithfulness | 1.000 (9) | 0.944 (9) |
| Context precision | 0.757 (9) | 0.819 (9) |
| Context recall | 0.889 (9) | 0.778 (9) |
| Context relevance | 0.586 (9) | 1.000 (9) |

This 10-question, one-session pilot is diagnostic, not a production-quality certification; metric completeness does not imply that every answer or retrieval is correct, and the framework scores are not interchangeable. See [EVALUATION.md](EVALUATION.md) for methodology, per-case results and limitations.

## Captured paper-QA inference experiment

A five-question multi-paper experiment was captured on 17 December 2026. It includes three paper-based Q&As, one ReaderLM-v2 claim-verification run and one direct-answer run. The experiment folder contains the question set, captured answers and inference records, and a simplified presentation of the supplied Graph State.

Watch the [PaPEER inference demonstration on YouTube](https://youtu.be/rUMMEMayJAg), and see [the experiment index](experiments/2026-12-17-multi-paper-inference/README.md) for the five questions, captured answers and simplified Graph State.

## Streaming and side-channel questions

The main chat streams explicitly authored status and answer events. Internal model messages, tool arguments and reasoning are not sent to the UI. When graph execution completes, the UI reads the final answer from the same session checkpoint and displays that saved response.

Claim-verification output is structured first and then delivered through the display-safe event path; it is not token streaming from the verifier.

The **/btw** side channel handles questions outside the normal paper-chat history. It uses a small Gemini route decision to select stable general knowledge or Tavily-assisted current information. It does not use the active session's Qdrant collection or LangGraph chat checkpoint.

## Configuration

Create a private **.env** file from **.env.example**. Do not commit real credentials.

| Variable | Purpose |
|---|---|
| **GOOGLE_API_KEY** | Gemini API credential |
| **GOOGLE_GENAI_USE_VERTEXAI** | Gemini client configuration |
| **GEMINI_CHAT_MODEL** | Chat model name |
| **GEMINI_EMBEDDING_MODEL** | Embedding model name |
| **GEMINI_EMBEDDING_DIM** | Embedding dimension; supported values are 768, 1536 and 3072 |
| **GEMINI_MAX_RETRIES** | Gemini request retry setting |
| **GEMINI_TIMEOUT** | Gemini request timeout |
| **TAVILY_API_KEY** | Tavily search credential |
| **QDRANT_URL** | Qdrant Cloud cluster URL |
| **QDRANT_API_KEY** | Qdrant Cloud credential |
| **GEMINI_VISION_MODEL** | Optional visual-analysis model |
| **PAPEER_ENABLE_VISION** | Enables optional visual analysis; defaults to false |
| **PAPEER_PDF_DPI** | PDF visual-rendering resolution; defaults to 240 |
| **PAPEER_VISION_CACHE_DIR** | Local visual cache directory |
| **PAPEER_INDEX_BATCH_SIZE** | Ingestion batch size; defaults to 16 |
| **PAPEER_INDEX_MAX_ATTEMPTS** | Maximum indexing attempts |
| **PAPEER_INDEX_RETRY_BASE_SECONDS** | Base delay for retry backoff |
| **PAPEER_INDEX_RETRY_MAX_SECONDS** | Maximum automatic retry delay |

## Deployment

The supported hosted demo target is Streamlit Community Cloud. The repository includes the locked Python environment, Python version pin and Linux system dependency required by the app. See [STREAMLIT_DEPLOYMENT.md](STREAMLIT_DEPLOYMENT.md) for deployment, secrets, privacy, persistence limitations and the live acceptance checklist.

## Local setup

Requirements: Python 3.12 or newer, uv, and credentials for Gemini, Qdrant Cloud and Tavily.

### Windows PowerShell

~~~powershell
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

uv sync --locked

Copy-Item .env.example .env
# Edit .env and add your credentials.

uv run streamlit run app.py
~~~

### macOS and Linux

~~~bash
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

uv sync --locked

cp .env.example .env
# Edit .env and add your credentials.

uv run streamlit run app.py
~~~

Open the local Streamlit URL, normally **http://localhost:8501**.

## Tests

The automated test suite is under **tests/**. It includes tests for graph routing, retrieval contracts, citation and Graph State behaviour, claim-verification logic, PDF/document ingestion, indexing and streaming.

Run the suite from the project root:

~~~powershell
uv run --no-sync pytest -q tests/
~~~

## Repository layout

~~~text
.
├── app.py
├── backend/
├── tests/
├── scripts/
├── evaluation/
├── experiments/
│   └── 2026-12-17-multi-paper-inference/
├── .env.example
├── .python-version
├── packages.txt
├── pyproject.toml
├── uv.lock
├── requirements.txt
├── requirements-ingestion.txt
├── README.md
├── STREAMLIT_DEPLOYMENT.md
├── DOCUMENT_INGESTION.md
├── RETRIEVAL_ARCHITECTURE.md
├── CITATION_GRAPH_STATE_TRACEABILITY.md
├── CLAIM_VERIFICATION_DESIGN.md
└── EVALUATION.md
~~~
