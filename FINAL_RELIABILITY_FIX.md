# PaPEER — Final RAG Reliability Pass

**Purpose:** Final engineering reliability pass before evaluation and deployment.  
**Branch:** feature/final-rag-reliability  
**Review PR:** [#17 — Final RAG reliability fixes before evaluation](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/17)  
**Baseline:** main at 1220bdd992997fdf33c8638ae670266748279fd8  
**Status:** Feature head [#4d01886](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/commit/4d0188650576842b0b78211b557e24dec88cd706) passed GitHub Actions run [#49726867771](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49726867771), **202 passed, 2 warnings**. This head includes the final claim-matching validator fix and an end-to-end answer-generation regression. The separate local full-suite run and live provider acceptance remain pending. This work is not merged or deployment-approved.

## 1. Why this work exists

A live general-knowledge question ("What is the capital of Japan?") retrieved three Tavily records but PaPEER withheld its generated draft. The subsequent live Graph State exposed these failures:

- `assessment_claim_not_found_in_draft`
- `answer_statement_not_fully_covered_by_claim_review`
- `answer_contains_citation_without_verified_claim`

The first failure is the root cause; the latter two can follow because an unmatched verifier assessment is not counted as a reviewed draft assertion or a verified source for that sentence. The generic "No inline source IDs were emitted" source-map note is downstream of draft rejection; it is not proof that retrieval omitted sources.

**Regression isolated in PR #15:** `_validate_grounded_answer` originally required Gemini's structured `claim` field to be an exact substring of the generated draft. A semantically equivalent restatement (for example, different subject/object ordering or possessive phrasing) failed this text-identity comparison even when the exact same-source quotation, source ID and factual proposition were valid. The prior feature fix added another answer-generation attempt but reused this validator, so the corrected draft could hit the same failure. This is a claim-to-draft alignment bug, not a Tavily/Qdrant retrieval failure.

The route change itself is intentional: general factual questions do not rely on unverified model memory. The router promotes a factual request proposed as `direct_answer` into `retrieve` with `web_grounding_mode=true`, which exposes Tavily only. `direct_answer` remains for bounded transformations of user-supplied text and explicitly creative/fictional output. This task preserves that safety boundary rather than restoring ungrounded factual generation.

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

### 2.6 Grounded claim-to-draft alignment

The validator now maps each structured verifier claim back to one unique assertion from the original answer draft:

- Exact draft excerpts remain the preferred match.
- When Gemini restates the same claim, a narrow role-aware signature recognises only equivalent constructions such as "Tokyo is the capital of Japan", "The capital of Japan is Tokyo", and "Tokyo is Japan's capital".
- Subject, relationship, object and negation remain distinct. A subject/object reversal, a missing negation, changed entities, changed numbers or other materially different wording cannot pass merely because it uses similar words.
- If the role-aware form does not apply, an identical ordered meaningful-token sequence is required. No fuzzy similarity, synonym matching, subset matching, unordered bag-of-words matching or multi-sentence matching is used.
- Once matched, citation assignment targets the original draft wording. Existing inline IDs are collected from that exact sentence and each must pass the same mapped-source and same-source quotation checks. IDs are never inherited from a different sentence or from the source map alone.
- Short factual prose such as "Tokyo." is included in assertion coverage rather than skipped for being shorter than four content tokens. Table-header filtering remains separate.

The validator still requires a mapped evidence ID, an exact 5–60-word quote from that same source, complete assertion coverage, and the existing deterministic numeric/date/unit/calculation and citation-integrity checks. A failed or ambiguous match remains fail-closed. Latest Graph State records `claim_match_modes` for diagnosis.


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
- Unique role-aware matching for a reordered/possessive verifier claim, with citation assignment to the original draft wording.
- Rejection when subject and object are reversed or when the verifier drops a negation.
- One-word factual answer coverage and verified citation assignment.
- End-to-end answer-node acceptance when the draft and verifier express the same capital-of-Japan proposition using different equivalent sentence structures.
- Continued withholding when a claim match is ambiguous or a repaired draft still fails numeric or grounding validation.
- Ordinary Tavily raw Markdown request, bounded retention and truncation metadata.
- Larger bounded context for extracted Tavily page text, while preserving the Qdrant chunk context limit.
- Direct text transformations whose payload contains factual-looking language, router misclassification of an allow-listed transformation, uploaded-document requests misclassified as direct answers, exact uploaded-document title routing, web-only priority, and mixed transformation + fact-check instructions.
- Qdrant title-scoped candidate expansion for an absent or insufficient target source, including no unnecessary retry when the first pool is unsaturated or already sufficient.
- /btw raw source text capping and transformation classification.

GitHub Actions run [#49726867771](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49726867771) passed the current feature head's full suite: **202 passed, 2 warnings**. The local full suite and live provider acceptance are still required. Passing mocked tests is not a substitute for live provider acceptance.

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
1. Green full-suite GitHub Actions CI — completed on the current PR head: run [#49726867771](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49726867771), 202 passed, 2 warnings.
2. Green local full-suite test run on the checked-out feature branch.
3. Owner-reviewed live acceptance for Qdrant retrieval, Tavily retrieval, claim verification and direct-answer transformations using the existing data.
4. Review of failures, latency and repair frequency in Latest Graph State.

Record the actual results in this document after live acceptance; do not describe the system as fully evaluated or hallucination-free.
