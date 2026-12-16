# PaPEER — Final RAG Reliability Pass

**Purpose:** Final engineering reliability pass before evaluation and deployment.  
**Branch:** feature/final-rag-reliability  
**Review PR:** [#17 — Final RAG reliability fixes before evaluation](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/17)  
**Baseline:** main at 1220bdd992997fdf33c8638ae670266748279fd8  
**Status:** The current feature head [#886ebfc](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/commit/886ebfc8285d2eab77f82bf93a600f5930d2150d) passed GitHub Actions run [#49723731189](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49723731189), **197 passed, 2 warnings**. The code/test change at [#80d8c1c](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/commit/80d8c1c0f0975ec122fcad7b8c0dd3f70ac429e2) also passed run [#49723673468](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49723673468), **197 passed, 2 warnings**. The separate local full-suite run and live application acceptance remain pending. This work is not merged or deployment-approved.

## 1. Why this work exists

A live general-knowledge question ("What is the capital of Japan?") retrieved three Tavily records but PaPEER withheld its generated draft because the grounded-answer validator did not accept every factual statement. The screenshot proves retrieval ran and the final verification gate rejected the draft. It does **not** expose the exact answer_grounding_check.failure_reasons; that must be read from Latest Graph State during the live retest.

The route itself is intentional: general factual questions must not rely on unverified model memory. The router promotes a factual request proposed as direct_answer into retrieve with web_grounding_mode=true, which exposes Tavily only. The direct-answer branch remains for bounded transformations of user-supplied text and explicitly creative/fictional output.

## 2. Changes in this branch

### 2.1 Grounded-answer false-refusal recovery

A structured grounding-verifier execution exception (for example, a transient provider or structured-response error) now receives **one bounded verifier retry** against the same draft and evidence. This retry occurs only when verification throws; a completed negative evidence assessment is not retried. If the second execution also fails, PaPEER remains fail-closed and does not attempt to generate or display an unverified answer.

When a verifier execution returns a completed assessment but the grounded draft fails its checks, PaPEER makes **one** additional buffered, evidence-only generation attempt using the same original question, evidence, coverage assessment and first-pass failure reasons. The repaired draft passes through the **same complete validator again**: exact same-source quotation provenance, claim coverage, mapped citation assignment, numeric/date/unit checks and citation integrity. The verifier-execution retry remains bounded to one exception retry within this second validation as well; it does not bypass any evidence check.

Latest Graph State records verifier_execution_attempts, verifier_transport_retry_attempted, verifier_transport_retry_completed, verifier_error_types, repair_attempted, repair_succeeded, initial_failure_reasons and repair_failure_reasons. A successful draft correction is marked recovered_after_repair. When verification still fails, the user-facing refusal now includes concise diagnostic failure codes and points to Latest Graph State → answer_grounding_check. Neither unverified draft is progressively exposed.

### 2.2 Ordinary Tavily retrieval receives extracted page content

Ordinary Tavily retrieval retains Basic search but now requests include_raw_content="markdown". The retrieved record contains the search summary plus a bounded extracted page passage where available. Raw page text is capped at 12,000 characters per result; metadata records whether raw text was present and truncated.

The answer/verification context includes up to 3,200 characters for records with extracted raw page text. Other records, including ordinary Qdrant chunks, retain the existing 1,800-character context limit. The limits keep prompts bounded while exposing more source text than a short search snippet.

When Tavily does not return raw page text, ordinary retrieval can still retain the returned result content, but its metadata marks raw page text as unavailable. Claim verification remains stricter: a search snippet alone is not quote-verifiable evidence for a claim verdict.

### 2.3 Source-scoped Qdrant hybrid retrieval recovery

Qdrant continues to use dense vector and native BM25 prefetches fused with RRF. Exact document-title scoping remains client-side after fusion to avoid a new persistent title payload index.

If the initial title-scoped candidate pool is saturated but contains fewer than the requested number of chunks for the exact document title, PaPEER performs one wider bounded query (to 120 candidates). It does not retry when the original pool is not saturated or already contains enough target-document chunks.

The retrieval trace records the initial/effective candidate limits and whether expansion occurred. This changes only read queries; it does not recreate collections, add a payload index, or alter stored points/vectors/payloads.

### 2.4 Direct-answer transformation classification

The non-factual generation classifier now separates the transformation instruction from the text supplied for transformation. A payload containing factual-looking language (for example, "What is softmax?") no longer turns a clear translation/proofreading request into a factual research request merely because those words appear in the payload. An explicit mixed instruction such as "rewrite this and fact-check its claims" remains evidence-grounded.

After the model router returns, an allow-listed transformation/creative request is deterministically set to direct_answer, even when the model router mistakenly proposed retrieve. Explicit web-only user restrictions are handled earlier and still take precedence. A request that names a document in the active session or refers to an uploaded/attached document is instead kept on ordinary retrieve (Qdrant-capable) routing when the model proposes direct_answer. Only general factual requests with no active-document reference are promoted to Tavily-only web-grounded retrieval. This gives the route a deterministic intent boundary without sending document-summary tasks to the web-only path.

The /btw path shares this classifier. Its factual route continues to require extracted Tavily page text, now capped at 12,000 characters with raw-content metadata so it receives the larger bounded source context as well.

### 2.5 Concise simple-fact answers

The grounded-answer prompt now asks for a single concise sentence for a simple single-fact question and discourages unrelated background claims. The same evidence and verification requirements still apply.

## 3. Preserved architecture and boundaries

- General factual questions continue through Tavily evidence retrieval and grounded verification; they are **not** moved to ungrounded direct_answer.
- Ordinary uploaded-document retrieval continues through the active session's Qdrant collection and Dense + BM25 + RRF, with Tavily available for supplementary/current evidence.
- Explicit web-only requests continue using the Tavily-only tool surface.
- Claim verification continues to retrieve the original passage from the active session's existing Qdrant collection when available, run its focused Tavily searches, check exact quotations against same-source raw page text, apply deterministic scope/metric/eligibility checks, and use the second semantic audit.
- Missing claim-verification source text, failed searches and unverified quotations remain inconclusive; this branch does not weaken those conditions.
- /btw factual questions continue to require source-page text and the shared answer validator.
- Main-chat streaming still returns the final answer from the LangGraph checkpoint. Grounded drafts remain buffered until validation passes.
- No dependencies, embedding model, vector dimension, collection naming, Qdrant point schema, session IDs or SQLite schemas were intentionally changed.

## 4. Regression coverage added

Tests added/updated cover:
- A failed overbroad grounded draft being corrected and then re-verified successfully.
- One transient verifier execution exception recovering on a single retry, with the answer still passing the full validator.
- Persistent verifier execution failure remaining fail-closed after the bounded retry, without generating an unverified repair, and surfacing diagnostic error types.
- Continued withholding when the repaired draft still fails numeric or grounding validation.
- Ordinary Tavily raw Markdown request, bounded retention and truncation metadata.
- Larger bounded context for extracted Tavily page text, while preserving the Qdrant chunk context limit.
- Direct text transformations whose payload contains factual-looking language, router misclassification of an allow-listed transformation, uploaded-document requests misclassified as direct answers, exact uploaded-document title routing, web-only priority, and mixed transformation + fact-check instructions.
- Qdrant title-scoped candidate expansion for an absent or insufficient target source, including no unnecessary retry when the first pool is unsaturated or already sufficient.
- /btw raw source text capping and transformation classification.

GitHub Actions run [#49723731189](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49723731189) passed the current feature head's full suite: **197 passed, 2 warnings**. The local full suite and live provider acceptance are still required. Passing mocked tests is not a substitute for live provider acceptance.

## 5. Required live acceptance before merge

Use the existing Streamlit sessions, uploaded documents and Qdrant collections. Do not re-upload/re-index existing files merely to run these tests.

| Route | Live test | Required observation |
|---|---|---|
| Tavily general factual retrieval | "What is the capital of Japan?" | Router shows retrieve + web_grounding_mode=true; Tavily-only tool path; raw page text available where Tavily supplies it; answer says Tokyo with a verified source citation. Record repair status and failure reasons if it is still withheld. |
| Qdrant document retrieval | Ask a precise question whose answer is in an already indexed policy/paper | Correct active-session source, Dense + BM25 + RRF trace, inline citation maps to the supporting document. |
| Document-specific transformation | "Summarize this document" or ask to rewrite a named uploaded policy/paper | Route stays on ordinary retrieve when an active document is available; the active session's Qdrant evidence is used rather than the general web-only path. |
| Qdrant source scoping | Ask about a named document in a session containing several uploaded documents | Exact title retained; trace reports whether candidate pool expansion was needed; no unrelated-document answer. |
| Mixed retrieval | Ask a paper-specific question that also requires current external context | Qdrant supplies the uploaded-paper part and Tavily supplies the external part; citations distinguish their source records. |
| Claim verification | Verify a specific claim from an already uploaded research paper | Existing original passage located from the active session when available; four focused Tavily search purposes traced; exact source-page quotation checks and semantic audit state visible; verdict remains conservative. |
| Direct-answer transformation | "Translate this text into Marathi: What is softmax? Softmax maps logits to probabilities." | Route is direct_answer even if the router initially proposes retrieval; no Qdrant or Tavily call; transformation preserves the supplied content and adds no facts. |
| Direct-answer creative task | Ask for an explicitly fictional short story or greeting | Route is direct_answer; creative content is clearly fictional. |

A general factual question is **not** a direct-answer test: under this design it must use Tavily evidence retrieval. The direct-answer route test is for transformations of user-provided content and explicit creative/fictional tasks.

## 6. Protected state

Preserve .env, sessions.json, checkpoints.db and its WAL/SHM files, ingestion_jobs.sqlite3 and its WAL/SHM files, embedding_cache/, document_assets/, visual_cache/, all existing session UUIDs/thread IDs, and every Qdrant collection, point, vector, payload and ID. Do not use git clean, git reset --hard, destructive folder cleanup, or collection recreation for this work.

## 7. Acceptance decision

Do not merge PR #17 or begin deployment solely because automated tests pass. First require:
1. Green full-suite GitHub Actions CI — completed on the current PR head: run [#49723731189](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49723731189), 197 passed, 2 warnings.
2. Green local full-suite test run on the checked-out feature branch.
3. Owner-reviewed live acceptance for Qdrant retrieval, Tavily retrieval, claim verification and direct-answer transformations using the existing data.
4. Review of failures, latency and repair frequency in Latest Graph State.

Record the actual results in this document after live acceptance; do not describe the system as fully evaluated or hallucination-free.
