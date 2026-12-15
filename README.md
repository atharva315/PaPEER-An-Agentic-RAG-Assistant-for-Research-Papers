# PaPEER — Research Paper Assistant

**PaPEER** is a personal, multi-session research assistant for uploading papers, asking evidence-grounded questions, exploring current web sources and checking research claims against later evidence.

**Technical documentation:** [Project handoff](PROJECT_HANDOFF.md) · [Hallucination controls and acceptance](HALLUCINATION_CONTROL.md) · [Final RAG reliability pass](FINAL_RELIABILITY_FIX.md) · [Prompt quality and validation](PROMPT_QUALITY.md) · [Document ingestion](DOCUMENT_INGESTION.md) · [Retrieval and answer quality](RETRIEVAL_ANSWER_QUALITY.md) · [Citation and graph-state traceability](CITATION_GRAPH_STATE_TRACEABILITY.md) · [Claim-verification design](CLAIM_VERIFICATION_DESIGN.md) · [Next-phase roadmap](NEXT_PHASE_ROADMAP.md) · [Docker guide](DOCKER_GUIDE.md)

## Current project status — 15 December 2026

All agreed implementation milestones through the hallucination-control improvement are merged into `main`.

**Final reliability pass:** additional fixes are under review on `feature/final-rag-reliability` in [draft PR #17](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/17). These include bounded re-verification after a failed draft, richer bounded Tavily page context, adaptive source-scoped Qdrant candidates, deterministic direct-transformation routing and active-document intent protection. The branch is **not merged**. GitHub Actions run [#49641539138](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49641539138) passed **196 tests with 2 warnings** on the current PR head. Local tests and live acceptance for Qdrant retrieval, Tavily retrieval, claim verification and direct-answer transformations remain required before merge or deployment. See [FINAL_RELIABILITY_FIX.md](FINAL_RELIABILITY_FIX.md).

| Milestone | Status | Merge |
|---|---|---|
| Part 1 — high-accuracy ingestion and resumable indexing | Merged | Earlier main history |
| Part 2 — document-aware routing and retrieval foundations | Merged | Earlier main history |
| Task 1 — citation and Graph State traceability | Merged | [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7) |
| Milestone S — main-chat streaming | Merged | [PR #8](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8) |
| Task 2 — Qdrant hybrid retrieval and ordinary Tavily improvements | Merged | [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9) |
| Task 3 — evidence-led claim verification | Merged | [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10) |
| Prompt quality — retrieval, relevance, rewriting, grounded/direct answers, claim assessment and `/btw` prompts | Merged | [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13) |
| Hallucination controls — factual routing, evidence coverage, claim/quote/value verification, claim-verification semantic audit, BTW grounding and verified citation assignment | Merged | [PR #15](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/15) |

**Hallucination-control code merge:** PR #15 was squash-merged into `main` at `465579160a862d892c38acb0cb54e9520cecd161`. Post-merge main CI [run #49568406577](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49568406577) passed **181 tests with 2 warnings**. At that time, the owner confirmed local `main` matched this commit and was clean. The documentation updates recorded here were committed directly to remote `main` afterward; the local folder therefore needs a safe fast-forward pull to receive these docs. A local full-suite run on the code merge SHA was not reported. Earlier 150/138-test counts are historical milestone results.

The latest live GPT-4 Uniform Bar Examination (UBE) claim-verification acceptance result remained **Inconclusive**. The verifier rejected a scaled-score quotation as proof of a percentile and excluded an institutional news page from primary-study verdict evidence. However, exact original-passage traceability and accepted quotation assessments for the requested Katz/Martínez studies were incomplete. This is an improvement in evidence eligibility and conservative handling, **not a conclusive research comparison**.

Docker and hosted deployment have not been validated end-to-end. The application is intended for personal use and does not provide user authentication or per-user authorization.

---

## Features implemented

| Area | Current implementation |
|---|---|
| Multi-session chat | Each chat has a UUID, a LangGraph checkpoint thread ID and its own Qdrant collection. |
| Document ingestion | PDF/ArXiv PDF, TXT, Markdown and webpages. PDF extraction is page-aware and preserves searchable text, tables and figure/diagram descriptions where available. |
| Resumable indexing | Bounded embedding/upsert batches, deterministic Qdrant point IDs, duplicate-safe re-upload/resume, quota-aware retries and a local SQLite job ledger. |
| Ordinary RAG retrieval | Dense Gemini vectors plus Qdrant-native BM25 over the existing \`page_content\` payload, fused with Reciprocal Rank Fusion (RRF). |
| Tavily retrieval | Basic search, canonical URL deduplication, exact named-entity validation and source metadata in traces/manifests. |
| Web-only requests | Explicit live-web-only requests use a Tavily-only tool path. Qdrant is unavailable for that turn, even when documents are loaded. |
| Evidence citations | Deterministic source manifests/maps; grounded retrieval citations are assigned from the verifier-selected source ID only after exact-quote/value checks pass; per-turn audit records the result.
| Claim verification | Active-session source lookup, claim/subclaim scope, four focused Tavily searches, same-source quote provenance, deterministic scope/value checks and a second semantic audit before evidence can influence the verdict.
| Prompt quality | Refined retrieval, relevance, rewrite, grounded-answer, direct-answer, claim-assessment and `/btw` instructions; existing strong prompts and deterministic safeguards retained. |
| Main-chat streaming | Safe progress and answer events are rendered progressively; the final displayed answer is read back from the same LangGraph checkpoint. |
| Direct answers | Restricted to bounded transformations of user-supplied text and explicitly fictional/creative generation. General factual questions are routed to live evidence retrieval.
| `/btw` side channel | Factual side questions use extracted live source-page text and the grounded-answer validator; missing evidence or failed verification causes abstention. |

## Main application flow

The router in \`backend/rag_graph.py\` selects one of three routes:

1. **\`retrieve\`** — the retrieval agent chooses between the active session's Qdrant collection and Tavily. It gathers evidence; it does not write the final answer. Tool calls are sequential, one per agent response, with a maximum of three calls in a retrieval cycle. Retrieved documents are deduplicated, checked for relevance and may be searched again after one query rewrite.
2. **\`verify_claim\`** — the verifier checks the active session's existing Qdrant collection without creating a missing collection or modifying stored document points. It extracts a claim and scope, runs four focused Tavily Basic searches, validates source/subclaim relationships and exact source-page quotations, and derives conservative verdicts.
3. **`direct_answer`** — bounded text transformations and explicitly fictional/creative tasks only. General factual questions proposed for this route are promoted to a web-grounded retrieval path that does not consult unrelated active-session documents.

An explicit web-only request is structurally isolated to a separate Tavily-only ToolNode. A Qdrant tool is not available on that path.

### Ordinary retrieval details

Qdrant uses a dense vector prefetch and a native BM25 text prefetch on the existing \`page_content\` payload, then fuses the two rankings with RRF. The BM25 index is checked/created lazily on an existing session collection; the implementation checks for Qdrant server support (1.20.0 or newer) and guards incompatible existing index definitions. Named-document scoping is applied as bounded client-side exact-title filtering after fusion, rather than relying on an unindexed server-side metadata filter.

Tavily keeps the original returned citation URL while a normalized URL is used for deduplication. When a distinctive \`entity_name\` is supplied, mismatched results are excluded from answer evidence and citation manifests. Their trace records are retained only for diagnosis and duplicate suppression.

### Claim-verification details

The verifier uses four search purposes: locating the original paper/claim, independent reproduction, contradictory or qualifying evidence, and subsequent work. It groups duplicate source identities (including DOI/arXiv mirrors), distinguishes original-source passages from later evidence, and requires a known evidence ID, valid subclaim mapping and a contiguous 8–35-word quotation found in that same source's extracted page text before evidence can influence a verdict.

The final verdict codes are \`supported\`, \`contradicted\`, \`partially_supported\` and \`inconclusive\`. Missing results, failed searches, missing page text and unverified quotations do not establish that a claim remains true. A verified quotation establishes text provenance, not semantic entailment or study comparability.

## Main-chat streaming, citations and Graph State

The main chat streams only explicitly authored \`status\` and \`answer_delta\` custom events. Internal model messages, reasoning, tool arguments and ordinary graph-update events are not forwarded to the UI.

Grounded retrieval drafts are buffered rather than streamed. The verifier assesses atomic claims and exact source quotations; deterministic checks then validate citation IDs, claim coverage, numeric/date/unit facts and source-backed arithmetic. If the draft omitted inline IDs, PaPEER attaches only the verifier-selected source IDs after the checks pass. Claim verification performs its structured extraction/assessment method and then progressively renders the already-computed formatted result; this is not represented as token streaming from the verifier.

The Latest Graph State panel exposes the current state and a bounded audit of the latest 25 turns. Citation IDs are local to one answer. A valid source-ID mapping means that the label points to a retrieved record; it does not independently prove semantic support for every cited sentence.

## Hallucination controls and current acceptance status

PR #15 adds factual-route enforcement, per-question-part evidence coverage, buffered grounded-answer verification, deterministic quote/citation/value checks, claim-verification semantic cross-checking and equivalent grounding for factual `/btw` questions. The current citation path assigns missing inline IDs only from the grounding verifier's selected, successfully checked evidence; it does not label claims from the source map alone. See [HALLUCINATION_CONTROL.md](HALLUCINATION_CONTROL.md) for the route design, safeguards, regression tests and live acceptance record.

The owner ran four live questions before the citation-assignment fix was merged. All four were withheld because the drafts omitted inline source IDs, even though retrieved source maps contained relevant records. The fix is now merged and covered by a no-inline-ID regression test, but those four live questions still need to be rerun on the fixed main version. Do not claim that live accuracy acceptance is complete or that hallucinations are eliminated. The controls reduce unsupported output and can still create false refusals; Gemini verification is not an independent model.

## Prompt-quality improvements

Prompt-quality improvements are merged through [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13). The work refined retrieval evidence selection, partial-question coverage, meaning-preserving query rewriting, grounded-answer instructions, direct-answer boundaries, claim evidence directness/independence criteria and the `/btw` side-channel prompts. Existing router/source-boundary and claim-scope/citation-repair prompts were retained where their contracts were already strong.

The PR #13 prompt-quality changes added prompt-contract regression coverage without adding a model, provider, agent, reranker, embedding change, Qdrant schema change or extra LLM call. PR #15 is a later, separate reliability milestone and adds structured verification calls; see HALLUCINATION_CONTROL.md for its latency/cost tradeoffs. The four live checks listed here are the historical PR #13 prompt-quality acceptance examples: policy amendment precedence, travel-table values and unchanged per diem, the GPT-4 report's bar-exam result and scaling limitation, and conservative DKGE claim verification. These are distinct from the four later PR #15 hallucination checks, which initially all abstained due to missing inline IDs before the deterministic citation-assignment fix. Those four must be rerun on the fixed code. These selected examples are not a broad statistical accuracy benchmark. See [PROMPT_QUALITY.md](PROMPT_QUALITY.md) for the PR #13 history.

## Document ingestion

- **PDF / ArXiv PDF:** PyMuPDF4LLM provides page-aware Markdown and layout handling; PyMuPDF independently extracts table cells and retains table crops. Raster images and rendered vector graphics are saved as local assets.
- **Scanned PDFs:** Fully scanned/image-only PDFs are rejected. OCR is deliberately disabled; Tesseract and Poppler are not part of this pipeline.
- **Markdown / webpages:** Unstructured lightweight Markdown/HTML partitioners with title-aware chunking.
- **TXT:** LangChain text loader and recursive character splitting.
- **Vision:** Optional Gemini Vision figure/chart/diagram descriptions and table-crop checks. Disabled by default; enable only when API quota/billing is understood.
- **Indexing:** Default 16 records per batch, deterministic record IDs, local job progress in \`ingestion_jobs.sqlite3\`, statuses \`PENDING\`, \`IN_PROGRESS\`, \`COMPLETED\` and \`FAILED\`.

Extraction coverage does not guarantee that every character, formula, table cell or chart value was recovered. Raw image pixels are not embedded as Qdrant vectors; text and optional visual descriptions are searchable. See [DOCUMENT_INGESTION.md](DOCUMENT_INGESTION.md) for the full pipeline, configuration and diagnostic procedure.

## Session isolation and persistence

| Data | Storage | Scope / notes |
|---|---|---|
| Session names, IDs and timestamps | Local \`sessions.json\` | One local app instance |
| Chat and graph checkpoints | Local \`checkpoints.db\` via LangGraph \`SqliteSaver\` | Keyed by session \`thread_id\` |
| Searchable document chunks, vectors and payloads | Qdrant Cloud | One collection per chat session |
| Ingestion job progress | Local \`ingestion_jobs.sqlite3\` | Durable only where the local filesystem is persisted |
| Embedding cache | Local \`embedding_cache/\` | Avoids repeated embedding requests |
| Extracted figure/table assets | Local \`document_assets/\` | Qdrant metadata may refer to these paths |
| Gemini Vision cache | Local \`visual_cache/\` | Reuses descriptions for matching images/configuration |

The original uploaded file is used temporarily for parsing and is not stored as a source PDF in Qdrant. Extracted image assets remain local. Preserve all runtime databases, SQLite WAL/SHM files, cache directories, document assets and Qdrant collections when updating code or switching branches.

Session isolation prevents the normal chat flow from mixing different session collections. It is **not** a multi-user security boundary.

## Technology stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Routing, retrieval orchestration and checkpointed conversation graph | LangGraph |
| LLM and embeddings | Google Gemini (\`gemini-3.5-flash-lite\` and \`gemini-embedding-001\` defaults) |
| LLM/document framework | LangChain |
| Vector database | Qdrant Cloud |
| Hybrid retrieval | Qdrant dense vector + native BM25 + RRF |
| Web search | Tavily Basic |
| Local persistence | SQLite and JSON |
| Environment/dependency management | \`.env\`, uv |

## Local setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), a Gemini API key, a Tavily API key, and a Qdrant Cloud URL/API key.

Create a Qdrant Cloud cluster, then copy its cluster endpoint and an API key from the cluster's access/API-key settings. Put these values in \`QDRANT_URL\` and \`QDRANT_API_KEY\` in your local \`.env\` file. The exact console labels may vary; use the cluster endpoint as the URL, not the Qdrant dashboard page URL.

### Windows PowerShell

\`\`\`powershell
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

uv sync --locked
uv pip install --python .venv\Scripts\python.exe -r requirements-ingestion.txt

Copy-Item .env.example .env
# Edit .env and add your own credentials.

uv run streamlit run app.py
\`\`\`

### macOS / Linux

\`\`\`bash
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

uv sync --locked
uv pip install -r requirements-ingestion.txt

cp .env.example .env
# Edit .env and add your own credentials.

uv run streamlit run app.py
\`\`\`

Open the local URL printed by Streamlit, normally \`http://localhost:8501\`. The real \`.env\` file must remain private; \`.env.example\` contains placeholders only.

### Test suite

\`\`\`powershell
uv run --no-sync pytest -q tests/
\`\`\`

Post-merge GitHub Actions run #49568406577 on current `main` passed **181 tests with 2 warnings**. The owner confirmed local Git synchronization at the same main SHA; a local test run on that SHA has not yet been reported. Automated tests use mocks/fakes for external services where appropriate; this is not a full live-service accuracy benchmark.

## Repository layout

\`\`\`text
.
├── app.py
├── backend/
│   ├── btw_handler.py
│   ├── claim_verification.py
│   ├── config.py
│   ├── llm_utils.py
│   ├── models.py
│   ├── paper_loader.py
│   ├── pdf_processor.py
│   ├── rag_graph.py
│   ├── streaming.py
│   ├── vector_store.py
│   └── vision_processor.py
├── tests/
│   ├── test_claim_verification.py
│   ├── test_document_ingestion.py
│   ├── test_main_chat_streaming.py
│   ├── test_rag_graph.py
│   ├── test_prompt_quality.py
│   ├── test_task2_retrieval.py
│   └── test_vector_store_indexing.py
├── scripts/
│   └── diagnose_pdf_ingestion.py
├── documents/
├── .env.example
├── DOCUMENT_INGESTION.md
├── CLAIM_VERIFICATION_DESIGN.md
├── PROMPT_QUALITY.md
├── HALLUCINATION_CONTROL.md
├── CITATION_GRAPH_STATE_TRACEABILITY.md
├── RETRIEVAL_ANSWER_QUALITY.md
├── PROJECT_HANDOFF.md
├── NEXT_PHASE_ROADMAP.md
├── DOCKER_GUIDE.md
├── requirements-ingestion.txt
├── pyproject.toml
├── uv.lock
└── Dockerfile
\`\`\`

Runtime artifacts such as \`.env\`, \`sessions.json\`, \`checkpoints.db\`, \`ingestion_jobs.sqlite3\`, SQLite WAL/SHM files, caches and extracted assets are created locally and are not part of the tracked source tree.

## Known limitations and safety boundaries

- Live claim verification is conservative but not exhaustive. The UBE acceptance run remained Inconclusive because named-study quotation assessment and exact original-passage traceability were incomplete.
- Exact quote provenance does not establish semantic entailment, independent replication quality, study comparability or publication status.
- Hallucination controls are not a guarantee of zero hallucinations. A second Gemini assessment is not an independent model; fail-closed rules can reject correct answers. The four live questions blocked for missing inline IDs before the citation-assignment fix still require retesting on current main.
- Tavily discovery can miss relevant sources; unsuccessful search is not evidence that no later work exists.
- PDF extraction can miss or misread complex tables, mathematical notation and small/blurred chart labels. Scanned/image-only PDFs are rejected.
- Image-semantic retrieval is not implemented.
- Docker and hosted persistence (especially checkpoint/session and ingestion-job SQLite state) remain unvalidated.
- The app has no authentication or per-user authorization and should not be exposed as a public multi-user service.

## Development workflow

Continue from the latest \`main\` after checking the local working tree. Implement one agreed improvement on a focused feature branch, protect the existing runtime and Qdrant data, run the full suite and relevant live checks, update the technical docs, then merge through a reviewed PR. Do not use \`git clean\`, \`git reset --hard\`, force-pushes or Qdrant collection recreation as synchronization shortcuts.

The next improvement scope has not been selected. Agree on that scope separately and start from the latest verified \`main\` baseline.
