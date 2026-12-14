# PaPEER — Research Paper Assistant

**Technical continuation:** See [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) for the architecture/current-state handoff, [DOCUMENT_INGESTION.md](DOCUMENT_INGESTION.md) for ingestion, [RETRIEVAL_ANSWER_QUALITY.md](RETRIEVAL_ANSWER_QUALITY.md) for the merged Part 2 implementation, [CITATION_GRAPH_STATE_TRACEABILITY.md](CITATION_GRAPH_STATE_TRACEABILITY.md) for Task 1, and [NEXT_PHASE_ROADMAP.md](NEXT_PHASE_ROADMAP.md) for the next-chat handoff and ordered improvement plan.

A personal, multi-session research assistant that lets you upload academic papers, ask questions about them, verify claims against recent literature, and use web search through a conversational interface.

PaPEER is built with **Streamlit, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily, and SQLite**.

> **Project status (14 December 2026):** Part 1 (document ingestion/resumable indexing), Part 2 (document-aware routing/retrieval feedback), Task 1 (citation/graph-state traceability), Milestone S (main-chat streaming), and Task 2 (Qdrant + ordinary Tavily retrieval quality) are merged into `main`. Task 2 was squash-merged through [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9) at `28d7c7006bd1c588cad143c1a75cad101abd98a9`; feature CI passed 76 tests (2 warnings), post-merge main CI run #130 passed, and the owner confirmed local `main` synchronization and passing local tests. **Current work:** Task 3 claim-verification redesign is implemented on [`feature/claim-verification-redesign`](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/tree/feature/claim-verification-redesign). Its latest code/test CI run [#175](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49366780351) passed **111 tests, 2 warnings** at `2a27ec414cd14e844b536c073292b555c7b1dd71`; subsequent feature-branch commits updated only the design documentation. Owner local/live validation remains pending. Integrate the latest `main` documentation follow-ups safely before opening a PR, then rerun the full suite. Do not merge Task 3 until local/live source inspection, session isolation and latency are accepted. See [NEXT_PHASE_ROADMAP.md](NEXT_PHASE_ROADMAP.md) and [CLAIM_VERIFICATION_DESIGN.md](CLAIM_VERIFICATION_DESIGN.md). Docker/hosted deployment remains unvalidated.

---

## Features currently implemented

| Feature | Current behaviour |
|---|---|
| Paper Q&A | Ask questions about documents uploaded to the active chat. Retrieved passages are supplied to Gemini with source/page labels; answers are instructed to cite evidence and identify missing inputs. |
| Agentic retrieval | A LangGraph retrieval agent chooses between the active session's Qdrant collection and Tavily. Automatic tool choice lets it stop when evidence is sufficient; tool results include bounded previews, and the graph retains a three-call ceiling per retrieval cycle. Task 2 is merged into `main` through PR #9: Qdrant dense + native BM25 + RRF, bounded exact source-title filtering, canonical Tavily URL deduplication, named-entity matching, diagnostic-only mismatched hits, and structural Tavily-only isolation for explicit live-web requests. Feature CI passed 76 tests (2 warnings); post-merge main CI passed. |
| Claim verification | Task 3 redesign is implemented on `feature/claim-verification-redesign`, not merged. It retrieves original passages from the active session's existing Qdrant collection, extracts claim scope/subclaims, performs four focused Tavily Basic searches, validates exact source-page quotations and derives calibrated verdicts in Python. Multiple assessments from the same source can map different relationships to different subclaims; identical duplicates are deduplicated and conflicting classifications for the same source/subclaim are marked ambiguous and excluded. CI run #175 passed 111 tests (2 warnings) at code/test commit `2a27ec4`; owner local/live acceptance remains pending. |
| Direct answers | Stable general-knowledge questions are answered using Gemini without a Qdrant or Tavily retrieval step. |
| Main-chat streaming | Merged through PR #8. User-safe progress and answer events stream through LangGraph custom mode. Direct/retrieval prose uses one Gemini streaming call; claim verification keeps its structured verdict method and progressively renders the completed formatted result. Streamlit replaces transient output with the exact final answer read from the same session checkpoint. The owner confirmed visible streaming during local Meridian retrieval testing. |
| Multi-session chats | Each chat has a unique session/thread ID, its own LangGraph checkpoint thread, and its own Qdrant collection. |
| Chat naming and restoration | The first user question is used to generate a session title. Session metadata is stored in `sessions.json`; LangGraph conversation state is stored in SQLite. |
| Document ingestion | Uses page-aware PyMuPDF4LLM/PyMuPDF extraction for PDF and ArXiv, Unstructured for Markdown/HTML, and the existing text loader for TXT. Images and table/figure descriptions are retained as searchable records. Qdrant indexing is batched, resumable and duplicate-safe, with persistent per-session job status. |
| Latest Graph State | Merged in `main`: a bounded 25-turn audit history, source manifests grouped by source/location, guarded citation repair on retrieval and claim-verification routes, explicit Tavily verification-search traces, and citation/audit flags. Direct answers record their route without adding document/web citations. |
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
                     user-safe custom status/answer events
                                  |
                    citation repair + source-map + audit
                                  |
                    persist completed graph checkpoint
                                  |
                 Streamlit displays the exact saved answer
```

### Routing decisions

The router returns exactly one of three routes, defined by `RouterDecision` in `backend/models.py`:

- **`retrieve`** — questions about uploaded papers and questions needing current information. The retrieval agent then selects the appropriate tool: Qdrant for uploaded-paper content or Tavily for current web information.
- **`verify_claim`** — requests to check whether a paper claim remains valid or has been superseded. This path performs a general web search and an ArXiv-targeted search.
- **`direct_answer`** — stable general-knowledge questions that do not need external retrieval.

The router itself does **not** normally choose between Qdrant and Tavily. For ordinary `retrieve` turns, the retrieval agent selects the tool. An explicit instruction such as “live web only” is a hard source constraint: the router sets a web-only mode and the graph exposes a separate Tavily-only ToolNode, so Qdrant cannot be called for that turn.

### Retrieval agent and tool execution

- The retrieval agent is instructed to gather context only; it must not write the final user-facing answer.
- The agent has two tools: `retrieve_from_vectorstore` and `web_search`.
- One tool call is retained and executed per agent response. If the model returns multiple tool calls, the graph keeps one before passing the message to LangGraph's `ToolNode`.
- Tool calls are executed sequentially across agent/tool cycles, not concurrently for the same response.
- The graph permits up to **three sequential tool calls per retrieval cycle**.
- Retrieved chunks are deduplicated before relevance evaluation.
- Tool results provide the agent with bounded previews containing document title, source, page, element type and content, so it can inspect evidence before deciding whether another search is needed. The agent receives only the active user turn rather than the entire prior chat history.
- The retriever can scope results to one exact uploaded document title using bounded client-side filtering after Qdrant RRF fusion. Named-document queries over-fetch 24–60 fused candidates; session-wide queries use 12–40. This avoids an unindexed server-side `metadata.title` filter and does not add a persistent title payload index. With multiple documents, the agent can request an exact title or search across the active session.
- The relevance check reviews up to eight evidence previews and records its reason. If evidence is not relevant, the graph may rewrite the query once while preserving useful evidence from the first retrieval cycle.
- Final answer generation uses the original user question, a bounded set of source-labelled passages, and explicit instructions to cite sources, preserve exact values, resolve dated amendments, and identify missing inputs instead of guessing.
- `generate_answer_node()` is the only node that produces the final answer for the main chat flow.

The number of chunks returned is selected by the agent through the retriever tool schema (default `k=4`, maximum `k=10`). On the Task 2 feature branch, Qdrant uses dense and native BM25 prefetches fused by RRF; the existing `k` remains the final evidence count. The branch lazily creates a BM25 full-text index on the existing `page_content` payload after checking that the Qdrant server supports the required Query API.

### Response rendering and graph inspection

The normal chat uses `graph.stream(..., stream_mode="custom", version="v2")` through `backend.streaming.stream_graph_response()`. The UI consumes only explicitly authored `status` and `answer_delta` events; it does not forward general `messages` or `updates` events, retrieval-agent messages, tool arguments or model reasoning.

For `direct_answer` and `retrieve`, `generate_answer_node()` calls `llm.stream()` once and emits the visible text chunks. It then completes the existing citation validation/repair, deterministic source-map creation and audit recording. For `verify_claim`, the existing structured-output verification call is unchanged: safe progress labels are shown during Tavily and arXiv searches/assessment, then the completed formatted result is emitted in display segments. That route is not misrepresented as token generation. Deterministic fallback answers are also displayed through the custom event channel.

After the graph stream ends, the helper reads `answer` from `graph.get_state(config)` for the same `thread_id`. Streamlit replaces the transient text with that exact checkpointed final answer and appends the same string to `st.session_state.chats`. If streaming fails or the graph does not save a final answer, the partial text is marked interrupted and is not stored as a completed assistant turn. The UI reports time to first visible answer chunk and total request time.

The `Latest Graph State` expander continues to show the active chat's latest checkpoint snapshot. The separate `/btw` side channel keeps its existing streaming implementation and is unchanged by this milestone.

Main-chat streaming was merged into `main` through PR #8. The owner confirmed visible progressive output in the Meridian mixed Qdrant+Tavily test. Exact saved-answer/checkpoint comparison and broader route-specific live checks remain useful regression checks; automated tests cover these contracts.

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

The owner reviewed the latest five mixed questions together with their answer output and full Graph State/audit export. The test covered Qdrant retrieval, Tavily retrieval, claim verification and direct answering. It is a qualitative functional retest, not a statistically representative benchmark.

After Milestone S merged, the owner confirmed visible main-chat streaming and supplied a mixed Meridian question: calculate the L3 bonus from the loaded policy and check the live web for official updates. The final answer mapped three uploaded-policy sources (formula/section and two tables) and three Tavily records. It did not calculate a numeric payout because the answer contained no specific CTC, employee rating-to-multiplier value, or announced company multiplier. The web records were unrelated to Meridian Arcworks: a social post about Meridian Health Services and SEC exhibits for other agreements. This is a useful baseline for Task 2A/2B: inspect policy-chunk/table-row coverage and why unrelated web records entered the candidate set. It is one qualitative query, not a benchmark or proof that an official Meridian Arcworks update exists or does not exist.

| Test | Result | Remaining interpretation |
|---|---|---|
| Meridian performance bonus | Qdrant returned the correct ₹1,72,800 result. The duplicate page-6 bonus table source entry was collapsed in the final manifest. | Task 1 source grouping worked. Candidate-level retrieval redundancy is part of Task 2. |
| DKGE entity/relation contexts and paths | One source ID, [S1], represented the ArXiv HTML paper and retained seven contributing chunk indexes. | Source traceability worked; the answer still had some explanatory repetition. |
| LangGraph SQLite/checkpointer/thread_id | Two Tavily searches were recorded, including a targeted official-documentation query. Source IDs mapped, but weak/tertiary sources and a questionable constructor assertion remained. | Task 2: improve authoritative source selection, freshness and answer-source alignment. |
| DKGE relation-path claim verification | Four unique source records were retained; arXiv URL variants were grouped and all emitted IDs mapped. The verdict was appropriately inconclusive. | Task 3: improve verification research coverage and evidence comparison. |
| Softmax explanation | Direct-answer route; no retrieval calls or source manifest. The explanation and numerical example were appropriate. | Direct-answer path works as a no-retrieval path; direct-answer streaming is covered by mocked and compiled-graph CI. |
| Meridian L3 bonus + official update check (streaming acceptance retest) | The owner confirmed progressive main-chat output. The final response mapped the formula and L3 target/rating/company-multiplier passages from the uploaded manual, then returned one Facebook post about Meridian Health Services and two SEC exhibits for unrelated agreements. | Streaming was visible for the mixed retrieval turn. Task 2A should inspect evidence coverage/table selection and whether more specific input values exist in the source; Task 2B should investigate why unrelated web records entered the candidate set and improve authoritative, on-topic source selection. The result does not establish whether an official Meridian Arcworks update exists. |

### Previously demonstrated strengths

- Meridian policy retrieval and DKGE paper retrieval generally returned useful, document-specific evidence in the broader earlier mixed test.
- Direct-answer, Qdrant, Tavily, combined Qdrant+Tavily and claim-verification routes have all been exercised locally.
- The resumable ingestion path handled a live Gemini daily quota failure, then completed after the unchanged source was re-uploaded in the same session.
- Part 2 already provides current-turn retrieval-agent context, bounded evidence previews, optional exact source-title scoping, a relevance check and one evidence-preserving rewrite.

### Remaining quality issues

- Qdrant candidate selection can still return overlapping/repeated passages from the same source/page. Task 1's manifest deduplication improves traceability but is not a complete retrieval-ranking solution.
- Tavily can surface weak tertiary sources even when official documentation is available. Freshness and exact version/API attribution also need improvement.
- Some generated answers remain repetitive or make a specific technical assertion that is not sufficiently supported by the returned evidence.
- Claim verification still needs a stronger research method; a failed/empty search must never be presented as proof that the original claim remains valid.
- Citation IDs map to returned records, but Task 1 does not independently prove semantic entailment between a cited record and every adjacent sentence.

### Completed retrieval milestones and current Task 3 work

- **Task 2 is complete and merged into `main` through PR #9** at `28d7c7006bd1c588cad143c1a75cad101abd98a9`. It combines Qdrant dense + native BM25 + RRF with bounded client-side source-title filtering, plus Tavily URL deduplication, named-entity validation, and structurally enforced live-web-only routing. Feature CI passed 76 tests (2 warnings); post-merge main CI run #130 succeeded. The owner confirmed local main sync and passing local tests.
- **Task 3 claim-verification redesign is active** on `feature/claim-verification-redesign`. Its latest remote head is `fafd5d4af11bad2d03399bf2d30d6fa891d4cfa2`. Current-head CI #165 passed 108 tests (2 warnings). Seven documentation-only commits have since been added to `main`; integrate them safely and rerun CI on the resulting feature head. Owner local/live validation and source inspection are still pending.

The detailed scope, guardrails, validation requirements and new-chat prompt are in [NEXT_PHASE_ROADMAP.md](NEXT_PHASE_ROADMAP.md). Part 1, Part 2 and Task 1 remain the current merged implementation baseline.

## Task 3 — Claim-verification redesign (feature branch; acceptance pending)

**Branch:** [`feature/claim-verification-redesign`](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/tree/feature/claim-verification-redesign)  
**Base:** Task 2 merge commit `28d7c7006bd1c588cad143c1a75cad101abd98a9`  
**Current remote head:** `88cb5251327c39f3a047febead5dc2f6e0acff8f`  
**Latest code/test validation:** GitHub Actions run [#175](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49366780351) passed **111 tests, 2 warnings** at `2a27ec414cd14e844b536c073292b555c7b1dd71`. The two subsequent feature-branch commits only updated `CLAIM_VERIFICATION_DESIGN.md`; no application or test code changed after the tested commit. Owner local/live acceptance is still pending. `main` has received separate documentation follow-ups since the Task 3 branch point; inspect current Git ancestry after fetching rather than relying on a stored ahead/behind count.

The redesign is implemented in `backend/claim_verification.py`, uses structured contracts in `backend/models.py`, and integrates through `backend/rag_graph.py`. It retrieves original passages from the active session's existing Qdrant collection (without creating a missing collection), extracts claim scope and subclaims, performs four focused Tavily Basic searches, groups DOI/arXiv/URL identities, and constructs a source/subclaim evidence matrix. A source can contribute different relationships to distinct subclaims. Identical duplicate source/subclaim assessments are collapsed; conflicting quote-verified classifications for the same source/subclaim are marked ambiguous and excluded, rather than resolved by model-output order. Every verdict-influencing record must map to known evidence and subclaims and contain an exact 8–35-word quotation in that same source text. Python computes the displayed verdict from the validated evidence; no search result, provider failure, missing raw content or missing original passage is treated as proof that a claim remains true.

The four outcomes are supported, contradicted, partially supported and inconclusive. The output preserves source identity, quote and evidence metadata, query coverage and per-turn audit fields. Exact quote matching establishes lexical provenance, not semantic entailment: model-assessed relationships, directness and study design still require inspection of the source passage and study comparability. This is research assistance, not a domain-expert or medical/legal/financial validator.

**Next gate:** inspect the local working tree in `C:\PaPEER\rag-papeer-project-main`, fetch current `main` and the feature branch, integrate documentation-only `main` follow-ups without discarding local work, then run `uv run --no-sync pytest -q tests/`. Test known supporting, contradictory, qualifying and inconclusive claims using existing sessions; inspect source quotations, paper identity, study design, `claim_evidence_matrix`, subclaim outcomes, citation manifests and Graph State. Do not re-upload documents or alter Qdrant collections. Do not merge until the owner accepts the live evidence, session isolation and latency.

## Development approach

PaPEER is being improved incrementally. Each agreed pipeline change is made and checked as a focused unit, then the README and technical handoff are updated to match the verified implementation.


## Task 2 — Retrieval quality (merged into main through PR #9)

**Branch:** [`feature/task-2-retrieval-quality`](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/tree/feature/task-2-retrieval-quality)

### Qdrant

- Retains Gemini `gemini-embedding-001` dense vectors and the existing cosine collection configuration.
- Adds Qdrant-native BM25 full-text scoring on the existing `page_content` payload field, without a second embedding model or sparse-vector generation.
- Runs dense and BM25 prefetches in one Query API request and combines their rankings with RRF.
- Applies exact source-title matching as a bounded client-side post-filter after RRF. This preserves compatibility with the existing Qdrant Cloud strict-mode configuration without adding a persistent `metadata.title` index.
- Creates the BM25 text index lazily per active session collection. Qdrant builds the index from text already stored in payloads; existing point IDs, dense vectors, collections and document content are not re-created. The retrieval trace records whether the index was created or reused, Qdrant server version, per-retriever candidate limit and returned RRF scores.
- Requires a Qdrant server version that supports the native text-query/BM25 API (the branch checks for 1.20.0 or newer and fails clearly instead of silently reverting to dense-only search). The project and CI pin `qdrant-client==1.20.0`.
- If a text index already exists on `page_content`, its tokenizer and other settings are preserved while BM25 scoring is enabled. If existing settings cannot be inspected safely, PaPEER stops instead of rebuilding with guessed defaults.
- The first retrieval on an unindexed collection has one-time index-build work and additional text-index storage. Later searches reuse the index. Named-document queries use bounded over-fetch (24–60 candidates) before exact client-side title filtering; session-wide queries use 12–40.
- The owner retested the Meridian L3 question locally. The live Graph trace confirmed dense + native BM25 + RRF on Qdrant 1.20.3, BM25 index reuse, exact named-source post-filtering, and retrieval of the formula, L3 target and rating multiplier. Qdrant tuning is paused unless local testing reveals a new defect.

### Tavily

- Keeps Tavily Basic search and the existing result limit/tool-call ceiling.
- Adds agent instructions for precise entity/technical/version queries and primary-source preference where appropriate. For named organizations, the agent supplies an `entity_name` (the shortest distinctive exact name) alongside the optimized query.
- Preserves Tavily's own result order and relevance scores; scores are exposed to the agent as ranking hints, not treated as proof of authority.
- Retains original URLs for citations while canonicalizing tracking-only URL variations for deduplication, including across follow-up searches in the same retrieval turn.
- Surfaces domain and publication date in bounded evidence previews.
- Checks each result against the supplied named entity in its title, content or URL. Mismatches are marked as diagnostic-only, excluded from relevance/answer/citations, but retained in Graph State for same-turn URL deduplication.
- The tool trace records `entity_name`, kept/excluded counts and rejected result details; matched source manifests include domain and entity-match provenance.
- Does not add Advanced search by default, full-page extraction for every result, or another LLM reranking call.

Regression fixture `tests/fixtures/tavily_entity_mismatch_results.json` reproduces the previous Meridian false-positive result set (Meridian Health Services on Facebook and two unrelated SEC exhibits). It asserts that zero of those three results enter answer evidence. Tests also cover accepted entity-matching sources, audit provenance and deduplication of rejected URLs across retries.

Claim-verification search and verdict logic were intentionally unchanged by Task 2 and are now the separate Task 3 milestone. PR #9 merged Task 2 into `main`; the owner confirmed local main synchronization and passing local tests. See [RETRIEVAL_ANSWER_QUALITY.md](RETRIEVAL_ANSWER_QUALITY.md) for the ordinary retrieval implementation details.
