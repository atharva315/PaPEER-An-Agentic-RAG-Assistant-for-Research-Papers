# PaPEER — Current Baseline and Next-Phase Roadmap

**Checkpoint date:** 16 December 2026  
**Repository:** https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers  
**Hallucination-control code merge commit:** 465579160a862d892c38acb0cb54e9520cecd161 (PR #15); subsequent documentation-only commits have advanced remote `main`.  
**Post-merge CI:** 181 passed, 2 warnings (run #49568406577).  
**Owner-confirmed local Git state:** clean local `main` synchronized with `origin/main` at the same SHA; a local full-suite run at that exact SHA has not been reported.

## 1. Purpose

This file is the handoff for the next PaPEER improvement cycle. It records what is already merged, what the system currently does, limitations that remain visible, and the safe procedure for starting the next task. It does not preselect the next feature.

## 2. Current merged baseline

All work through the hallucination-control improvement is merged into main:

| Workstream | Status | Reference |
|---|---|---|
| Part 1 — ingestion and resumable indexing | Complete/merged | DOCUMENT_INGESTION.md |
| Part 2 — document-aware routing/retrieval foundation | Complete/merged | README.md |
| Task 1 — citations and Graph State traceability | Complete/merged | [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7) |
| Milestone S — main-chat streaming | Complete/merged | [PR #8](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8) |
| Task 2 — Qdrant hybrid and Tavily improvements | Complete/merged | [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9) |
| Task 3 — evidence-led claim verification | Complete/merged | [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10) |
| Prompt quality — retrieval, relevance, rewriting, grounded/direct answers, claim assessment and `/btw` | Complete/merged | [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13) |
| Hallucination controls — factual routing, evidence coverage, claim/quote/value validation, claim semantic audit, BTW grounding and verified citation assignment | Complete/merged | [PR #15](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/15) |

Task 3 merge commit: 0f47ceab97cdf75952b336cba38e5bb7f3fe97b1; its PR/post-merge checks each passed 138 tests (2 warnings). Prompt-quality PR #13 was followed by hallucination-control PR #15, squash-merged at `465579160a862d892c38acb0cb54e9520cecd161`. Post-merge main CI [#49568406577](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49568406577) passed 181 tests (2 warnings).

## 2.1 Current final reliability pass (active feature branch)

The next implementation task is already in progress on `feature/final-rag-reliability`, tracked by draft [PR #17](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/17). The branch is based on `main` at `1220bdd992997fdf33c8638ae670266748279fd8`; it is not merged.

The pass addresses:
- A one-time, buffered evidence-only draft correction followed by the same complete validation, to reduce false refusals without displaying unverified answers.
- Ordinary Tavily raw Markdown page extraction, bounded at 12,000 characters per page with a 3,200-character answer context when raw text is available.
- A single bounded expansion of saturated source-scoped Qdrant candidate pools when the exact requested document has too few hits; Dense + BM25 + RRF and stored Qdrant data remain unchanged.
- Direct-transformation classification that separates the task instruction from factual-looking text in the supplied payload and deterministically overrides a router retrieval misclassification. Explicit active-document references are kept on Qdrant-capable retrieval; mixed fact-check requests remain evidence-grounded.
- Consistent bounded raw-page text handling for `/btw`.

See [FINAL_RELIABILITY_FIX.md](FINAL_RELIABILITY_FIX.md) for exact details, tests and required live acceptance. GitHub Actions run [#49641539138](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49641539138) passed 196 tests with 2 warnings on the current PR head; local full-suite and owner-run live acceptance are pending. Do not merge or deploy until they pass.

## 3. Current architecture at a glance

The router chooses `retrieve`, `verify_claim` or `direct_answer`, with a factual-general promotion before generation.

- **Ordinary document retrieval:** an agent selects the active session's Qdrant collection and/or Tavily, one tool call per response, maximum three sequential calls per retrieval cycle. Evidence is deduplicated, coverage/relevance is assessed and one query rewrite is allowed.
- **General factual questions:** a request that the router initially classifies as `direct_answer` is promoted to a Tavily-only web-grounded retrieval mode unless it is a bounded transformation or explicitly creative task. Unrelated active-session Qdrant documents are not consulted for this general factual path.
- **Strict web-only:** explicit web-only requests use the separate model/ToolNode exposing Tavily only; Qdrant is not available on that path.
- **Claim verification:** checks the active session's existing Qdrant collection read-only, extracts claim/scope, runs four focused Tavily Basic searches, validates source/subclaim IDs and same-source quotations, applies deterministic scope/value/unit checks, then performs a second structured semantic audit before candidate evidence can influence the verdict.
- **Bounded direct generation:** `direct_answer` is reserved for user-supplied text transformations and explicitly fictional/creative writing. Factual knowledge questions must use evidence.
- **BTW:** factual side questions use extracted live source-page text and the same grounded-answer validator; they abstain if source text or verification is missing.
- **Streaming:** grounded retrieval drafts are buffered until their evidence/claim/citation/value checks pass. The UI forwards only authored custom status/answer events and reads the final answer from the same session checkpoint.

Qdrant ordinary retrieval uses dense vector and native BM25 prefetches over the existing page_content payload, fused by RRF. Citation manifests and a bounded 25-turn audit retain evidence/source traceability. The grounded-answer validator checks atomic claims, exact quotations, numeric/date/unit facts and source-backed arithmetic. If the answer draft omits inline IDs, the final citation is assigned deterministically from the verifier-selected evidence only after the checks pass; a source map alone is not used to invent citations.

## 4. Important accepted boundaries

### Claim verification is conservative, not exhaustive

The live GPT-4 UBE acceptance comparison remained **Inconclusive**. The final implementation prevented a 297-point scaled-score quotation from establishing a top-10-percentile claim and prevented an institutional news/press page from counting as a primary research study. However, the exact original passage was not verified in the active session's retrieved Qdrant records and requested Katz/Martínez studies did not receive accepted quotation assessments in that live run.

Do not represent this test as a successful or conclusive research comparison. Exact quotation provenance establishes that a quote exists in returned page text; it does not prove semantic entailment, comparable populations/methods or independent replication. Missing results and failed searches do not prove that a claim remains true.

### Ingestion and multimodal boundaries

- Scanned/image-only PDFs are rejected; OCR is not enabled.
- PDF extraction is page-aware and retains tables/figures, but coverage does not guarantee every cell, equation or chart value was recovered.
- Gemini Vision is disabled by default.
- Raw image pixels are not stored as Qdrant vectors; image-semantic retrieval is not implemented.
- Hosted/Docker persistence is not end-to-end validated. Checkpoint/session and ingestion-job SQLite data need durable writable storage before relying on container replacement.

### Security and runtime data

This is a personal-use application without login or per-user access control. Preserve .env, session/checkpoint SQLite state and WAL/SHM, ingestion-job SQLite state and WAL/SHM, embedding/vision caches, extracted document assets, session/thread IDs and all Qdrant data. Never use git clean, git reset --hard, force-pushes or manual Qdrant collection recreation.

## 5. Merged prompt-quality improvement

Prompt-quality improvement is complete and merged into `main` through [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13), included in main commit `3296d2bbef5be6133baa2d0e5edf471c664f4866`.

The merged work refined retrieval evidence selection, partial-coverage relevance assessment, meaning-preserving query rewriting, grounded-answer instructions, a dedicated direct-answer system prompt, claim evidence directness/independence criteria, and the `/btw` prompts. Existing strong router, strict web-only tool boundary, claim-scope extraction, citation-only repair, visual-analysis and session-naming prompts were retained. Structured schemas, retrieval architecture, providers, model count, embedding configuration and Qdrant schema/data were not changed. Full details are in PROMPT_QUALITY.md.

At the PR #13 milestone, the changes added 12 prompt-contract tests. PR CI run #262 and the then-current post-merge main CI run #49534703162 each passed 150 tests with 2 warnings. This is a historical milestone result, superseded by the PR #15 current code validation (181 passed, 2 warnings in post-merge run #49568406577).

Four targeted live checks were run in the owner's existing session: (1) policy gift-limit amendment precedence; (2) travel hotel cap and unchanged meal per diem; (3) the GPT-4 report's bar-exam result and limitation of smaller-model prediction; and (4) conservative verification of the DKGE Figure 9 claim. The first three returned answers consistent with the requested source details. The DKGE verifier remained Inconclusive because no independent later source supplied accepted direct, quote-verified evidence. These checks demonstrate intended behaviour on selected examples; they are not a controlled statistical before/after benchmark and do not establish a general accuracy, latency or token-cost improvement.

PROMPT_QUALITY.md records the historical PR #13 prompt decisions. HALLUCINATION_CONTROL.md records the PR #15 evidence and citation controls. The current PR #17 work addresses a downstream false-refusal symptom and related retrieval/context bottlenecks; it does not move factual questions to ungrounded generation. Its acceptance status and route test matrix are recorded in FINAL_RELIABILITY_FIX.md.

## 6. Current hallucination-control acceptance status

Hallucination-control PR #15 is merged. Full design, implementation responsibilities and constraints are documented in [HALLUCINATION_CONTROL.md](HALLUCINATION_CONTROL.md).

The first four live tests run on the pre-citation-fix build all abstained because answer drafts omitted inline source IDs even though source maps contained relevant retrieved records. PR #15 now selects an evidence ID and exact source quote in the structured verifier, then attaches that ID deterministically only after quote, value and claim-coverage checks pass. No claim is cited solely because its source appears in the map.

The fix has automated coverage and post-merge CI is green (**181 passed, 2 warnings**). However, the four original live questions have not yet been rerun after this fix. The immediate continuation step is to retest those same four questions in the existing Streamlit session, inspect inline citations/source map/Latest Graph State/latency, and record false refusals as well as unsupported answers. Do not re-upload documents or recreate the Qdrant session. Do not describe hallucination reduction as live-accepted until that retest is reviewed.

## 7. Safe continuation for the active reliability branch

1. Keep `main` untouched. Continue work only on `feature/final-rag-reliability` / PR #17 until the owner accepts the route tests.
2. Before switching branches locally, stop Streamlit and inspect `git status --short --branch`. Protect any local changes; do not force a switch.
3. Fetch origin and use `git switch feature/final-rag-reliability` followed by `git pull --ff-only origin feature/final-rag-reliability` only when the working tree is clean.
4. Verify the local HEAD equals `origin/feature/final-rag-reliability`; record the commit and clean status.
5. Run the full suite: `uv run --no-sync pytest -q tests/`.
6. Complete the live acceptance matrix in FINAL_RELIABILITY_FIX.md for Tavily retrieval, Qdrant retrieval/source scoping, mixed retrieval, claim verification and direct-answer transformations/creative tasks.
7. Inspect Latest Graph State, citation/source maps, tool traces, answer-repair frequency, false refusals and latency. Reuse existing sessions and Qdrant data; do not re-upload already indexed documents.
8. Record actual CI and live results in the PR and documentation. Merge only after owner acceptance; do not deploy merely because mocked tests pass.

## 8. Protected local and remote state

Never overwrite/delete these as part of branch synchronization or routine feature work:

- .env and API credentials.
- sessions.json.
- checkpoints.db and its WAL/SHM files.
- ingestion_jobs.sqlite3 and its WAL/SHM files.
- embedding_cache/, document_assets/, visual_cache/.
- All existing session UUIDs and LangGraph thread_id values.
- All Qdrant Cloud collections, points, vectors, payloads and point IDs.

Local runtime artifacts are not Git source files. A clean Git working tree does not mean the local runtime data can be deleted.

## 9. New-chat starter context

> Continue PaPEER from the active final reliability work. First read README.md, PROJECT_HANDOFF.md, NEXT_PHASE_ROADMAP.md, FINAL_RELIABILITY_FIX.md, HALLUCINATION_CONTROL.md, PROMPT_QUALITY.md, DOCUMENT_INGESTION.md, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, CLAIM_VERIFICATION_DESIGN.md and DOCKER_GUIDE.md.
>
> The merged baseline remains `main` at `1220bdd992997fdf33c8638ae670266748279fd8`. The active work is isolated on `feature/final-rag-reliability` in draft PR #17. Do not merge or change main until CI and the owner's live acceptance pass. Before any local switch, stop Streamlit and inspect `git status --short --branch`; preserve any changes and use fetch + fast-forward-only pull for the feature branch.
>
> PR #17 addresses: one buffered evidence-only repair with the same full grounded-answer validation afterward; ordinary Tavily raw Markdown context with strict bounds; adaptive source-scoped Qdrant candidate expansion when the target source is under-retrieved; direct-transformation classifier payload handling; and bounded raw source context in /btw. General factual questions still use Tavily grounded retrieval, not the ungrounded direct_answer route. Claim-verification quote and semantic-audit constraints remain intact.
>
> **Immediate task:** obtain green full CI, sync the feature branch locally, run `uv run --no-sync pytest -q tests/`, then execute the live matrix in FINAL_RELIABILITY_FIX.md using existing sessions and Qdrant records: general factual Tavily, Qdrant single/multi-document retrieval, mixed retrieval, claim verification, direct text transformation and creative direct-answer. Inspect Latest Graph State, source maps, citations, repair diagnostics and latency. Do not re-upload documents or recreate Qdrant.
>
> Preserve .env, sessions.json, checkpoints.db and WAL/SHM, ingestion_jobs.sqlite3 and WAL/SHM, embedding_cache, document_assets, visual_cache, all session/thread IDs and all Qdrant collections/data. Never run `git clean`, `git reset --hard` or destructive cleanup.
>
> Do not claim evaluation/deployment readiness until every required live route has been accepted.

---

The roadmap records the accepted baseline and the process for future changes. The repository code and tests remain the source of truth.
