# PaPEER — Current Baseline and Next-Phase Roadmap

**Checkpoint date:** 16 December 2026  
**Repository:** https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers  
**Current application-code baseline on main:** `e38333e3bb11a117157fbd961cd26a9f950eff2c`  
**Current baseline CI:** 150 tests passed, 2 warnings in [run #49538817197](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49538817197).

## 1. Purpose

This file is the handoff for the next PaPEER improvement cycle. It records what is already merged, what the system currently does, limitations that remain visible, and the safe procedure for starting the next task. It does not preselect the next feature.

## 2. Current merged baseline

All work through the prompt-quality improvement is merged into main:

| Workstream | Status | Reference |
|---|---|---|
| Part 1 — ingestion and resumable indexing | Complete/merged | DOCUMENT_INGESTION.md |
| Part 2 — document-aware routing/retrieval foundation | Complete/merged | README.md |
| Task 1 — citations and Graph State traceability | Complete/merged | [PR #7](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/7) |
| Milestone S — main-chat streaming | Complete/merged | [PR #8](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/8) |
| Task 2 — Qdrant hybrid and Tavily improvements | Complete/merged | [PR #9](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/9) |
| Task 3 — evidence-led claim verification | Complete/merged | [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10) |
| Prompt quality — retrieval, relevance, rewriting, grounded/direct answers, claim assessment and `/btw` | Complete/merged | [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13) |

Task 3 was merged through PR #10 as `0f47ceab97cdf75952b336cba38e5bb7f3fe97b1`. Prompt-quality PR #13 is merged. The current `main` baseline at `e38333e3bb11a117157fbd961cd26a9f950eff2c` passed 150 tests with 2 warnings in GitHub Actions [run #49538817197](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49538817197).

## 3. Current architecture at a glance

The router chooses retrieve, verify_claim or direct_answer.

- **Ordinary retrieval:** an agent selects Qdrant or Tavily, one tool call is executed per agent response, with a maximum of three sequential calls per retrieval cycle. The graph deduplicates evidence, runs a relevance check and permits one query rewrite.
- **Strict web-only:** an explicit web-only request gets a separate model/ToolNode exposing Tavily only; Qdrant is not available on that path.
- **Claim verification:** checks the active session's existing Qdrant collection read-only, extracts the claim/scope, runs four focused Tavily Basic searches, validates source IDs/subclaim IDs/exact same-source 8–35-word quotations, records requested-study coverage and derives conservative verdicts.
- **Direct answer:** Gemini answers stable general questions without Qdrant/Tavily retrieval.
- **Streaming:** the UI forwards only authored custom status/answer events and then replaces transient output with the final answer read from the same session checkpoint.

Qdrant ordinary retrieval uses dense vector and native BM25 prefetches over the existing page_content payload, fused by RRF. Citation manifests and a bounded 25-turn audit retain evidence/source traceability.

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

Prompt-quality improvement is complete and merged into `main` through [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13), merge commit `3296d2bbef5be6133baa2d0e5edf471c664f4866`; it is included in the current main checkpoint `e38333e3bb11a117157fbd961cd26a9f950eff2c`.

The merged work refined retrieval evidence selection, partial-coverage relevance assessment, meaning-preserving query rewriting, grounded-answer instructions, a dedicated direct-answer system prompt, claim evidence directness/independence criteria, and the `/btw` prompts. Existing strong router, strict web-only tool boundary, claim-scope extraction, citation-only repair, visual-analysis and session-naming prompts were retained. Structured schemas, retrieval architecture, providers, model count, embedding configuration and Qdrant schema/data were not changed. Full details are in PROMPT_QUALITY.md.

The changes added 12 prompt-contract tests. Prompt-quality PR CI run #262 and the current baseline CI [#49538817197](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49538817197) each passed 150 tests with 2 warnings. A live sanity check of “What is the capital of Japan?” also returned the expected answer on the current baseline.

Four targeted live checks were run in the owner's existing session: (1) policy gift-limit amendment precedence; (2) travel hotel cap and unchanged meal per diem; (3) the GPT-4 report's bar-exam result and limitation of smaller-model prediction; and (4) conservative verification of the DKGE Figure 9 claim. The first three returned answers consistent with the requested source details. The DKGE verifier remained Inconclusive because no independent later source supplied accepted direct, quote-verified evidence. These checks demonstrate intended behaviour on selected examples; they are not a controlled statistical before/after benchmark and do not establish a general accuracy, latency or token-cost improvement.

PROMPT_QUALITY.md records prompt ownership, changed/retained prompt decisions, tests and acceptance boundaries. No further improvement scope is selected in this roadmap. The owner will define the next component and acceptance criteria when ready; do not infer or begin another feature.

## 6. Safe development sequence

1. Confirm the local main working tree and branch using git status --short --branch.
2. Fetch origin; inspect local and remote refs before switching branches.
3. If the working tree is clean and local main is behind, use git pull --ff-only origin main. Never use a hard reset to synchronize.
4. Record git rev-parse HEAD and git rev-parse origin/main; stop and inspect if a fast-forward is not possible.
5. Create a new branch from the verified main commit only after the task is agreed.
6. Inspect implementation, related tests, logs and Graph State before changing code.
7. Add regression tests for the observed failure. Keep changes scoped and avoid unnecessary models, rerankers, providers or latency/cost increases unless explicitly accepted.
8. Run the full suite: uv run --no-sync pytest -q tests/.
9. Use existing sessions and Qdrant data for live tests. Do not re-upload already-indexed documents just to test retrieval.
10. Update relevant documentation, review the diff, open a PR, wait for CI and merge only after owner acceptance.

## 7. Protected local and remote state

Never overwrite/delete these as part of branch synchronization or routine feature work:

- .env and API credentials.
- sessions.json.
- checkpoints.db and its WAL/SHM files.
- ingestion_jobs.sqlite3 and its WAL/SHM files.
- embedding_cache/, document_assets/, visual_cache/.
- All existing session UUIDs and LangGraph thread_id values.
- All Qdrant Cloud collections, points, vectors, payloads and point IDs.

Local runtime artifacts are not Git source files. A clean Git working tree does not mean the local runtime data can be deleted.

## 8. New-chat starter context

> Continue my PaPEER project from the latest main. First read README.md, PROJECT_HANDOFF.md, NEXT_PHASE_ROADMAP.md, DOCUMENT_INGESTION.md, RETRIEVAL_ANSWER_QUALITY.md, CITATION_GRAPH_STATE_TRACEABILITY.md, CLAIM_VERIFICATION_DESIGN.md and DOCKER_GUIDE.md.
>
> All milestones through the prompt-quality improvement (PR #13) are merged. Do not recreate or reapply old Task 2, Task 3 or prompt-quality feature branches. The current main baseline passed 150 automated tests in GitHub Actions, and a live sanity check of “What is the capital of Japan?” returned the expected answer. The live DKGE claim-verification check remained Inconclusive because no independent later source supplied accepted direct, quote-verified evidence.
>
> Local project: C:\PaPEER\rag-papeer-project-main. Preserve .env, sessions.json, checkpoints.db and WAL/SHM, ingestion_jobs.sqlite3 and WAL/SHM, embedding_cache, document_assets, visual_cache, all session/thread IDs and all Qdrant Cloud collections/data. Never use git clean or git reset --hard; never recreate collections or reupload already-indexed papers merely for testing.
>
> First inspect git status --short --branch and verify the local branch/HEAD against origin/main safely. Do not discard tracked or untracked local work.
>
> I will specify the next improvement scope. Do not infer or begin another feature until I give the target and acceptance criteria. Inspect the relevant code and tests, propose a bounded implementation, preserve latency/cost and existing data, then work on a focused feature branch and validate before merge.

---

The roadmap records the accepted baseline and the process for future changes. The repository code and tests remain the source of truth.
