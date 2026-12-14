# PaPEER — Research Paper Assistant

**Technical continuation:** See [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) for the architecture/current-state handoff, [DOCUMENT_INGESTION.md](DOCUMENT_INGESTION.md) for ingestion, [RETRIEVAL_ANSWER_QUALITY.md](RETRIEVAL_ANSWER_QUALITY.md) for Part 2, and [CITATION_GRAPH_STATE_TRACEABILITY.md](CITATION_GRAPH_STATE_TRACEABILITY.md) for the current citation/audit milestone.

A personal, multi-session research assistant that lets you upload academic papers, ask questions about them, verify claims against recent literature, and use web search through a conversational interface.

PaPEER is built with **Streamlit, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily, and SQLite**.

> **Project status (14 December 2026):** Part 1 (high-accuracy document ingestion and resumable indexing) and Part 2 (document-aware routing, evidence-aware retrieval feedback, relevance assessment, source-scoped Qdrant search and grounded answer prompting) are merged into `main`. Part 2 was merged through PR #4 at commit `f7b78e52ff5d5e5cfb10f1ca1141389e11f2dfbe`; its feature-branch CI passed 30 tests. Task 1 (citation and graph-state traceability) is implemented on `feature/citation-graph-state-traceability`, pending merge. It now covers source/location grouping for Qdrant evidence, canonical arXiv URL grouping for claim verification, exact alternate URL retention, guarded citation repair on evidence-backed routes, explicit Tavily verification traces and complete parsing of comma-separated citation groups in the source map and turn audit. The owner completed a five-question mixed live retest covering Qdrant retrieval, Tavily retrieval, claim verification and direct answer. That retest confirmed the target behaviours and exposed one audit-parser edge case for grouped citations, which was fixed and given regression coverage. GitHub Actions passed 48 tests on code/test commit `71a243d1a2feba8cecfed21c97dde262cde0645c` (run [49234661986](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers)), including parser imports and Python compilation. The final documentation commit is receiving its CI check. Source-authority/ranking, repeated retrieval efficiency and broader claim-verdict quality remain distinct future improvements. Docker/hosted deployment is not yet validated.

---

## Features currently implemented

| Feature | Current behaviour |
|---|---|
| Paper Q&A | Ask questions about documents uploaded to the active chat. Retrieved passages are supplied to Gemini with source/page labels; answers are instructed to cite evidence and identify missing inputs. |
| Agentic retrieval | A LangGraph retrieval agent chooses between the active session's Qdrant collection and Tavily. Automatic tool choice lets it stop when evidence is sufficient; tool results include bounded previews, and the graph retains a three-call ceiling per retrieval cycle. |
| Claim verification | Implemented as a prototype using general-web and ArXiv-targeted Tavily searches. Search results are grouped by canonical paper identity (including arXiv URL variants), exact returned URLs are retained, and claim-verification searches are recorded in the graph audit. Verdict quality and search coverage still require separate validation. |
| Direct answers | Stable general-knowledge questions are answered using Gemini without a Qdrant or Tavily retrieval step. |
| Multi-session chats | Each chat has a unique session/thread ID, its own LangGraph checkpoint thread, and its own Qdrant collection. |
| Chat naming and restoration | The first user question is used to generate a session title. Session metadata is stored in `sessions.json`; LangGraph conversation state is stored in SQLite. |
| Document ingestion | Uses page-aware PyMuPDF4LLM/PyMuPDF extraction for PDF and ArXiv, Unstructured for Markdown/HTML, and the existing text loader for TXT. Images and table/figure descriptions are retained as searchable records. Qdrant indexing is batched, resumable and duplicate-safe, with persistent per-session job status. |
| Latest Graph State | The feature branch adds a bounded 25-turn audit history, source manifests grouped by source/location, guarded citation repair on retrieval and claim-verification routes, explicit Tavily verification-search traces, and citation/audit flags. Direct answers record their route without adding document/web citations. |
| `/btw` side channel | Answers off-topic questions outside the paper-chat workflow. It uses Gemini and may use Tavily for current information; these exchanges are not stored in the active chat history. |
| Embedding cache | Cached document and query embeddings reduce repeated embedding API calls. |

The application is intended for **personal use** at this stage. It does not implement user authentication or per-user authorization and should not be treated as a secure multi-user service.

---

## Application workflow

### Main chat flow

When a user submits a question, Streamlit sends it to the LangGraph workflow using the active chat's `thread_id`.

```text
User question
     |
     v
Router (Gemini structured output)
     |
     +---- direct_answer ------------------------------+
     |                                                 |
     +---- verify_claim --> Tavily web + ArXiv search  |
     |                                                 |
     +---- retrieve --> Retrieval agent                |
                         |                             |
                         +--> Qdrant tool (chat papers) |
                         |                             |
                         +--> Tavily tool (web search)  |
                         |                             |
                         +--> Relevance check           |
                                  |                     |
                                  +--> Query rewrite ---+
                                  |    (at most once)   |
                                  v
                           Generate final answer
                                  |
                                  v
                      Store checkpoint and display
                      one completed answer in Streamlit
```

### Routing decisions

The router returns exactly one of three routes, defined by `RouterDecision` in `backend/models.py`:

- **`retrieve`** — questions about uploaded papers and questions needing current information. The retrieval agent then selects the appropriate tool: Qdrant for uploaded-paper content or Tavily for current web information.
- **`verify_claim`** — requests to check whether a paper claim remains valid or has been superseded. This path performs a general web search and an ArXiv-targeted search.
- **`direct_answer`** — stable general-knowledge questions that do not need external retrieval.

The router itself does **not** choose between Qdrant and Tavily. That choice belongs to the retrieval agent after the router selects `retrieve`.

### Retrieval agent and tool execution

- The retrieval agent is instructed to gather context only; it must not write the final user-facing answer.
- The agent has two tools: `retrieve_from_vectorstore` and `web_search`.
- One tool call is retained and executed per agent response. If the model returns multiple tool calls, the graph keeps one before passing the message to LangGraph's `ToolNode`.
- Tool calls are executed sequentially across agent/tool cycles, not concurrently for the same response.
- The graph permits up to **three sequential tool calls per retrieval cycle**.
- Retrieved chunks are deduplicated before relevance evaluation.
- Tool results provide the agent with bounded previews containing document title, source, page, element type and content, so it can inspect evidence before deciding whether another search is needed. The agent receives only the active user turn rather than the entire prior chat history.
- The retriever can scope results to one exact uploaded document title using bounded client-side filtering over one normal session-wide Qdrant similarity search. It over-fetches a bounded candidate set (24–60 records) only when a title is requested; it does not require a Qdrant payload index or modify the collection. With multiple documents, the agent can request an exact title or search across the active session.
- The relevance check reviews up to eight evidence previews and records its reason. If evidence is not relevant, the graph may rewrite the query once while preserving useful evidence from the first retrieval cycle.
- Final answer generation uses the original user question, a bounded set of source-labelled passages, and explicit instructions to cite sources, preserve exact values, resolve dated amendments, and identify missing inputs instead of guessing.
- `generate_answer_node()` is the only node that produces the final answer for the main chat flow.

The number of chunks retrieved is selected by the agent through the retriever tool schema (default `k=4`, maximum `k=10`).

### Response rendering and graph inspection

The main chat currently calls `graph.invoke()`, reads the final `answer` field once, and renders it once. The main answer is therefore displayed after graph execution completes; **token-by-token streaming is not currently implemented for the main chat**.

The `Latest Graph State` expander displays the active chat's latest checkpoint snapshot. It includes message types, message content previews, tool-call names/arguments where present, retrieved document previews, and the other state fields. LangGraph may retain multiple internal checkpoints during a turn; the UI intentionally shows one latest snapshot rather than a separate panel for every internal message.

The `/btw` side channel is separate and streams its generated response. It does not read or write the chat's Qdrant collection or LangGraph checkpoint history.

---

## High-accuracy document ingestion

The merged high-accuracy ingestion implementation uses:
- PyMuPDF4LLM for page-aware Markdown extraction, multi-column reading order, tables, embedded images and vector-graphic regions.
- PyMuPDF table-cell extraction with aligned multiline-row reconstruction and page crops retained for visual verification.
- Gemini Vision for cached descriptions of figures, charts and diagrams, plus visual checks of extracted table crops.
- Unstructured lightweight Markdown and HTML partitioners for Markdown and webpages. Its heavyweight PDF inference extra is not installed.
- The existing Gemini text embeddings, embedding cache, Qdrant session collections and LangGraph retrieval remain unchanged.

Install the optional dependencies from requirements-ingestion.txt after uv sync. Gemini Vision is disabled by default to prevent unexpected API usage; set PAPEER_ENABLE_VISION=true to analyze uncached figures and verify table crops. These additional multimodal requests consume quota and may incur charges depending on the account's current quota and billing configuration. See DOCUMENT_INGESTION.md for configuration and validation.

### Resumable and quota-aware indexing

- Parsed records are sent to Qdrant in bounded batches. The default is 16 records per batch and can be changed with \`PAPEER_INDEX_BATCH_SIZE\`.
- Each record gets a deterministic UUID derived from the session, source, parsed-document fingerprint and record position. Re-uploading the same source to the same chat therefore uses the same Qdrant IDs.
- Before embedding each upload, PaPEER checks which deterministic IDs already exist in Qdrant. Confirmed records are skipped; only missing records are embedded and upserted.
- Indexing progress is persisted in the local \`ingestion_jobs.sqlite3\` database. The only job statuses are \`PENDING\`, \`IN_PROGRESS\`, \`COMPLETED\` and \`FAILED\`.
- On failure, re-upload the unchanged file in the same chat. Previously stored records are discovered and skipped, so indexing resumes from the remaining records. The uploaded source must be available again; extracted content is not serialized into the job database.
- Temporary rate limits and transient service errors use bounded exponential backoff with jitter and server retry hints. A daily quota-exhaustion response is detected and fails fast instead of sleeping until the quota resets.
- The local job database is runtime state and is excluded from Git. Qdrant remains the source of truth for which deterministic record IDs have actually been stored.

Defaults: \`PAPEER_INDEX_BATCH_SIZE=16\`, \`PAPEER_INDEX_MAX_ATTEMPTS=4\` (including the first attempt), \`PAPEER_INDEX_RETRY_BASE_SECONDS=2\`, and \`PAPEER_INDEX_RETRY_MAX_SECONDS=60\`.

## Technology stack

| Layer | Technology | Purpose |
|---|---|---|
| UI | Streamlit | Chat interface, multi-session navigation, uploads, and graph-state inspector |
| LLM | Google Gemini via `langchain-google-genai` | Routing, retrieval-agent tool selection, relevance decisions, query rewriting, claim-verification synthesis, and final answers |
| Embeddings | `gemini-embedding-001` | Task-aware document and query embeddings |
| Vector database | Qdrant Cloud | Session-scoped document chunks and vector search |
| RAG orchestration | LangGraph | State graph, conditional routing, tool execution, and checkpointing |
| LLM framework | LangChain | Chat models, tools, prompts, documents, loaders, and embeddings |
| Web search | Tavily | Current web information and claim-verification searches |
| Checkpoint storage | SQLite with LangGraph `SqliteSaver` | Persisted chat state, keyed by session/thread ID |
| Session metadata | JSON (`sessions.json`) | Session IDs, names, creation timestamps, and naming state |
| Local embedding cache | LangChain `CacheBackedEmbeddings` + `LocalFileStore` | Reuse previously generated embeddings |
| Dependency management | uv | Python environment and dependency lockfile |

### Gemini configuration

The application loads settings from the project-root `.env` file through `backend/config.py`.

| Environment variable | Purpose | Default / expected value |
|---|---|---|
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | Gemini authentication | Required |
| `GEMINI_CHAT_MODEL` | Gemini chat model | `gemini-3.5-flash-lite` |
| `GEMINI_MAX_RETRIES` | Model retry count | `1` |
| `GEMINI_TIMEOUT` | Model request timeout in seconds | `60` |
| `GEMINI_EMBEDDING_MODEL` | Embedding model | `gemini-embedding-001` |
| `GEMINI_EMBEDDING_DIM` | Embedding dimension | `3072` |
| `TAVILY_API_KEY` | Tavily web search | Required |
| `QDRANT_URL` | Qdrant Cloud cluster URL | Required |
| `QDRANT_API_KEY` | Qdrant Cloud authentication | Required |

Example `.env` file:

```env
GOOGLE_API_KEY=your-google-api-key
GOOGLE_GENAI_USE_VERTEXAI=false

GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_MAX_RETRIES=1
GEMINI_TIMEOUT=60

GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIM=3072

TAVILY_API_KEY=your-tavily-api-key
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key
```

Never commit the real `.env` file or expose API keys. The repository includes `.env.example` as a template.

---

## Repository layout

```text
PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/
|
|-- app.py                    # Streamlit application, sessions, uploads, chat UI
|-- backend/
|   |-- __init__.py
|   |-- config.py             # Environment configuration and Gemini settings
|   |-- models.py             # Pydantic models for structured LLM outputs
|   |-- rag_graph.py          # LangGraph router, agent, tools, checks and answer node
|   |-- vector_store.py       # Gemini embeddings, cache and Qdrant operations
|   |-- paper_loader.py       # PDF, TXT, Markdown, web and ArXiv loaders
|   |-- btw_handler.py        # Separate /btw side-channel flow
|   |-- llm_utils.py          # Gemini content conversion and safe error helpers
|
|-- documents/                # Local source documents
|-- evaluate.py               # Existing optional DeepEval utility
|-- goldens.json              # Input cases for the existing DeepEval utility
|-- pyproject.toml            # Project dependencies and metadata
|-- uv.lock                   # Locked dependency resolution
|-- Dockerfile                # Container build definition (deployment validation pending)
|-- DOCKER_GUIDE.md           # Docker guidance
|-- sessions.json             # Runtime-created session metadata (not source code)
|-- checkpoints.db            # Runtime-created LangGraph SQLite checkpoints
|-- embedding_cache/          # Runtime embedding cache
|-- .env                      # Local secrets; do not commit
|-- .env.example              # Environment variable template
```

Runtime data files and directories are created when the application is used. Their presence in the tree depends on whether the app has been run locally.

---

## Session and document isolation

Each chat receives a UUID session ID.

| Component | Isolation mechanism |
|---|---|
| Chat history and graph state | LangGraph checkpoint `thread_id` equals the chat's session ID |
| Vector data | Each session uses a Qdrant collection named `papeer_<session_id_with_underscores>` |
| Sidebar session list | `sessions.json` maps session IDs to session names and creation timestamps |
| Loaded documents | Displayed from the Qdrant collection belonging to the active session |

This prevents the normal local chat workflow from retrieving papers belonging to a different session. It is **session isolation, not user authentication**. There is currently no login system, user-level access control, or multi-user security boundary.

### Persistence notes

- `sessions.json` stores session metadata.
- `checkpoints.db` stores the graph's conversation/checkpoint state.
- Qdrant Cloud stores document chunks, embeddings, and payload metadata.
- `embedding_cache/` stores local cached embeddings.
- Uploaded files are written to temporary local files for ingestion and then removed; the vector store contains the processed chunk content and metadata rather than the original uploaded PDF file.

Local SQLite/filesystem persistence is suitable for the current local personal-use workflow. Behaviour on hosted platforms, including what survives restarts or redeployments, has **not yet been fully validated** and is part of the deployment phase.

---

## Local setup

### Requirements

- Python 3.12 or a compatible version supported by the project
- [uv](https://docs.astral.sh/uv/)
- Gemini API key
- Tavily API key
- Qdrant Cloud URL and API key

### Windows PowerShell

```powershell
# Clone the repository
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

# Install project dependencies into the uv-managed environment
uv sync

# Create .env from the template and add your own API keys
Copy-Item .env.example .env

# Start the Streamlit app
uv run streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

uv sync
cp .env.example .env
uv run streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

Using `uv run` automatically executes the command in the project's managed environment; manual virtual-environment activation is optional.

---

## Recent owner testing and current findings (14 December 2026)

The owner ran a mixed 15-question test in one existing session, covering direct-answer prompts, document/web retrieval prompts, and research-claim verification prompts. It supplements the earlier Meridian policy and DKGE paper tests. This is a qualitative functional test set, not a statistically representative accuracy benchmark.

### Observed strengths
- Direct-answer routing was selected for the five intended general-knowledge questions. The explanations were generally useful, although the SQL isolation answer contained a terminology error (it described a dirty read as phantom data).
- Meridian policy retrieval handled office-attendance amendments, security incident classification, and previously tested bonus/travel/retention questions well.
- DKGE document retrieval produced paper-specific context and accurate explanations for entity/relation context construction, attention scoring and gated embedding fusion.
- The owner confirmed that existing sessions/documents remained visible after switching to the Part 2 branch and that a Meridian performance-bonus question returned the expected ₹1,72,800 result after the Qdrant filter compatibility correction.

### Observed weaknesses
- Claim verification sometimes returns broad conclusions such as "no papers directly superseding this claim were found" without presenting searched evidence. Lack of returned papers is not proof that a claim remains valid.
- The bar-exam answer found results but relied on weak secondary sources and did not clearly distinguish the original comparison cohort from later independent re-analysis.
- DKGE and Transformer verification questions returned unsupported "claim remains valid" conclusions without relevant papers, and the RAG-hallucination verification answer supplied no concrete studies.
- Tavily's answer about Gemini embedding models mixed current official documentation with outdated or experimental model names. The LangGraph SQLite answer used third-party material where official documentation should have been preferred.
- The GPT-4 visual-evaluation answer used useful external evidence but mixed model versions and benchmark results without sufficiently clear attribution.
- Qdrant retrieval can return near-duplicate table representations (formatted and flattened versions) and can repeat searches for the same source/page.
- Numerical and conditional answer reasoning is not infallible: the earlier procurement-threshold test showed over-abstention at an exact boundary.
- Generated `[S#]` citations are not yet independently validated against a stable source manifest. The latest Graph State exposes previews but is not yet a complete per-turn evidence audit record.

### Route coverage observed
- Direct-answer route: selected for the five intended general-knowledge questions.
- Qdrant retrieval: selected for Meridian policy and DKGE document questions.
- Web retrieval: selected for Gemini embedding-model and LangGraph API questions.
- Combined Qdrant + web retrieval: used for the GPT-4 visual-evaluation question.
- Claim-verification route: used for the bar-exam, DKGE-update, Transformer and RAG-hallucination questions.

This small test set does not prove universal route accuracy or cross-domain reliability. Claim verification remains the weakest workflow and is intentionally scheduled after citation traceability and retrieval improvements.

### Domain and input-format boundaries
PaPEER's retrieval design is domain-agnostic in principle: it embeds extracted text rather than relying on a fixed business or research taxonomy. It is not a universal file parser. Current supported ingestion paths are text-based PDF, TXT, Markdown, HTML webpages and ArXiv papers (downloaded as PDFs). Scanned/image-only PDFs are rejected; OCR, DOCX, PPTX, XLSX, CSV and standalone image ingestion are not implemented. Gemini Vision is disabled by default, and raw image pixels are not embedded into Qdrant. Cross-domain reliability must be validated with representative documents, layouts, tables and questions.

### Agreed next development sequence
1. **Citation and graph-state traceability:** map every displayed source ID to the exact document title/source, section and page (or web title/URL). Improve per-turn graph diagnostics to retain route, tool calls/queries, retrieved sources and metadata, relevance reason, and final source mapping. Use inline citations or a clear sources list, as appropriate to readability.
2. **Validate citation work with 4–5 genuine questions** before changing retrieval algorithms.
3. **Improve Qdrant and Tavily retrieval:** diagnose duplicate/noisy candidates, source authority and freshness; then evaluate bounded hybrid retrieval and/or a lightweight reranker only where measured gains justify additional latency and complexity.
4. **Improve claim verification last:** once retrieval evidence and citations are auditable, redesign its searches, evidence assessment and verdict states to avoid unsupported "no papers found" conclusions.

Do not change embedding models/dimensions, Qdrant collection schemas, session IDs or SQLite persistence without a separately agreed migration plan.

---

## Current validation status

The original optional DeepEval utility and its input cases remain part of the repository. They are retained as optional utilities from the original project codebase.

### Verified locally by the project owner

- Streamlit application starts locally with the Gemini/Qdrant/Tavily configuration.
- File ingestion and retrieval were exercised in the application.
- Existing multi-session chat selection, prior messages and loaded-document visibility were checked after switching to the Part 2 feature branch.
- The main chat displays one completed answer and one latest Graph State panel.
- A Meridian performance-bonus question successfully retrieved the policy values and returned the expected ₹1,72,800 calculation after the Qdrant source-filter compatibility fix.
- A 15-question mixed test exercised direct-answer, Qdrant retrieval, Tavily retrieval, combined Qdrant+Tavily retrieval and claim-verification routing. The results and limitations are summarised above and in PROJECT_HANDOFF.md.

### Not yet validated

- Citation IDs have not yet been validated against a deterministic source manifest or full per-turn graph-state audit record.
- Claim verification executed for several test prompts, but source coverage and verdict reliability were inadequate; it is not accepted as a reliable capability yet.
- Docker build/runtime, hosted deployment, hosted persistence across restarts and production monitoring have not been validated.
- The 15-question functional set is a small qualitative test, not a cross-domain benchmark or a production accuracy measurement.

---

## Development approach

PaPEER is being improved incrementally. Each agreed pipeline change is made and checked as a focused unit, then the README and technical handoff are updated to match the verified implementation.
