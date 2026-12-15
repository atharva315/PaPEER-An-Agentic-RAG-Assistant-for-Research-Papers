# PaPEER — Hallucination Controls and Acceptance Record

**Status:** Implemented and merged into `main` through [PR #15](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/15).  
**Merge commit:** `465579160a862d892c38acb0cb54e9520cecd161`.  
**Feature branch (historical):** `feature/hallucination-reduction` (merged; do not restart this branch).  
**Checkpoint date:** 15 December 2026.  
**Post-merge CI:** [GitHub Actions run #49568406577](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49568406577) passed **181 tests, 2 warnings** in 3.68 seconds.  
**Local synchronization at code merge:** The owner supplied terminal output showing local `main` at the merge commit above, tracking `origin/main`, with a clean `git status --short --branch`. Documentation-only commits were later added directly to remote `main`; the local folder needs a safe fast-forward pull to receive those docs. A separate local full-suite run on the code merge SHA has not been reported.

This document records the current implementation, its safety boundaries, the observed false-refusal issue and the next live-acceptance step. It does not claim that hallucinations are eliminated.

## 1. Purpose and scope

PR #15 extended hallucination-reduction safeguards across PaPEER's factual-answer routes. Its purpose is to reduce unsupported claims, detect mismatches between a draft and retrieved evidence, preserve traceable citations, and abstain when required evidence or verification is missing.

The implementation covers:

- uploaded-document and ordinary retrieved answers;
- general factual questions that do not rely on the active chat's uploaded documents;
- the separate `verify_claim` route;
- factual questions sent through the `/btw` side channel.

It intentionally leaves bounded writing/text transformations and explicitly fictional creative generation on a non-factual generation path. It does not change the embedding model, Qdrant schema, stored points or vectors, session IDs, SQLite schemas, or dependencies.

## 2. Route behaviour

The router still has the three graph route values: `retrieve`, `verify_claim` and `direct_answer`.

| User request | Current behaviour |
|---|---|
| Question about an uploaded document/paper in the active chat | `retrieve`: active-session Qdrant/Tavily evidence gathering, coverage check, buffered answer and grounded validation. |
| General factual question independent of active-chat documents | Promoted from a proposed `direct_answer` route to a web-grounded retrieval mode. It uses the Tavily-only retrieval agent, not unrelated active-session Qdrant content, then the grounded-answer validator. |
| Explicit live-web-only question | Existing structurally isolated Tavily-only path; Qdrant is unavailable on that turn. |
| Research claim verification | `verify_claim`: original claim/scope extraction, active-session read-only evidence lookup, four focused Tavily searches, source/subclaim assessment, deterministic eligibility and verdict calculation, plus the second semantic audit described below. |
| Rewrite, translation, proofreading, summarisation or bounded message/email drafting from user-provided information | `direct_answer`, with instructions not to add facts that the user did not supply. |
| Explicitly fictional or creative writing | `direct_answer`; invented details must remain clearly fictional. |
| Factual question through `/btw` | Separate side-channel uses extracted live source-page text and the same grounded-answer verification gate. It does not use a general-knowledge fallback when search or verification fails. |

A mixed request that asks for writing plus research, explanation, fact-checking, citations, evidence, comparison, statistics or calculation is not treated as non-factual writing. It is routed to evidence retrieval.

## 3. Retrieval-answer safeguards

### 3.1 Evidence coverage before generation

The existing relevance assessment returns structured coverage for each requested part:

- `supported`
- `partially_supported`
- `missing`
- `conflicting`

The graph records those coverage items and supplies them to answer generation. If every requested part is missing, a positive relevance result is overridden. Partial support is not equivalent to answering the whole question; missing or conflicting parts must remain explicit.

### 3.2 Buffer the draft before showing it

For grounded retrieval answers, model output is buffered. No draft token is sent to the UI until verification completes. If verification fails or throws an error, the generated draft is withheld and the user receives a conservative message and the retrieved source map.

This path intentionally trades some latency for the ability to review the complete draft before displaying it.

### 3.3 Claim-level verification and source provenance

The structured answer verifier reviews atomic factual statements against the exact retrieved passages. For a supported claim it must provide:

- the claim text, locatable in the generated draft;
- an evidence ID from the current answer's citation manifest;
- an exact contiguous quotation copied from that same source passage;
- a supported status;
- a source-only arithmetic expression when the claimed numeric result is derived rather than printed verbatim.

The deterministic validation checks that the claim is in the draft, the source ID maps to the retrieved evidence, the quotation appears in that same source, the quote length is within the 5–60-word range, and numeric values/units are supported. A missing, conflicting, unsupported, uncertain, incomplete or malformed assessment blocks the draft.

### 3.4 Citation assignment when the draft omits inline IDs

A live acceptance run exposed a false-refusal pattern: all four test answers were withheld even though the retrieved source maps contained relevant records. The answer drafts had no inline `[S#]` IDs, and the validator required an inline ID before it could accept the verifier's otherwise source-mapped assessment.

PR #15 was extended to fix that specific path:

1. The grounding verifier chooses an `evidence_id` for each supported atomic claim and supplies an exact quotation from that same source.
2. PaPEER validates the claim, source ID, quotation, numeric values and complete claim coverage.
3. Only after these checks pass, a deterministic helper attaches the verifier-selected source ID to the uniquely located claim in the original draft.
4. The helper does not write or rewrite factual prose, does not infer a citation from the source map alone and does not make a second citation-repair LLM call for this retrieval path.
5. If the claim cannot be located uniquely, the verifier-selected source does not map, the quotation is not exact, or any other check fails, PaPEER still abstains.

Existing inline IDs are retained only when they are mapped and individually supported by the verifier's exact-source review. Every source ID attached to a factual claim must have its own passing source check. The deterministic source map is appended after the final validated answer.

The existing guarded citation-only repair remains part of the broader citation/claim-verification formatting path where it is still used; the new deterministic assignment is the ordinary grounded-retrieval answer path.

## 4. Deterministic factual checks

The answer validator supplements the structured semantic review with programmatic checks for:

- integer and decimal values, including number words handled by the parser;
- currencies and percentages, including percentage-point distinctions;
- common measurement/time/data units;
- date tokens, with ISO and named-month normalization;
- ambiguous numeric dates, which are not silently interpreted as month-first or day-first;
- basic arithmetic expressions whose numeric operands must be present in the cited source passage;
- sentence/table-row claim-review coverage;
- mapped and independently verified inline citation IDs.

Arithmetic expressions are parsed with a restricted AST evaluator. Arbitrary Python, function calls, names, variables, unsupported operators and unstated conversion factors are not accepted. A derived result is accepted only when the expression uses numbers from the same cited evidence passage and reproduces the claimed result.

These checks are intentionally bounded. They are not a complete theorem prover or a universal validator for all semantic, temporal, statistical or domain-specific facts.

## 5. Claim-verification safeguards

The existing claim-verification pipeline remains in `backend/claim_verification.py` and preserves its original-paper identity, scope, metric, directness, primary-study, exact-quotation and deterministic verdict protections.

PR #15 adds further controls:

- deterministic checks for named scope anchors, numeric values, measurement units, polarity and comparison direction;
- a second structured semantic audit of each unique source/subclaim pair that could influence the verdict;
- strict audit completeness: every candidate pair must receive exactly one valid decision;
- a relationship is verdict-eligible only when the second audit confirms it;
- a rejected, uncertain, unavailable or incomplete audit excludes that pair from verdict calculation;
- audit status and counts of confirmed/excluded pairs are exposed in claim-verification coverage and the result.

The second audit reuses the existing Gemini model family at a different configured reasoning level. It is a second assessment pass, **not an independent model or an independent source**. It can reduce single-pass classification errors but cannot prove semantic correctness or study comparability.

## 6. BTW factual side-channel safeguards

`backend/btw_handler.py` is a separate side-channel and does not add those messages to the regular LangGraph chat history.

Since PR #15:

- factual questions always use Tavily live search;
- only extracted source-page `raw_content` is used as evidence; search snippets and titles alone are not proof;
- a concise answer draft is buffered;
- every factual claim, citation and high-risk value is checked with the shared grounded-answer validator;
- a missing source-page passage, provider error or failed validator causes abstention rather than an ungrounded fallback;
- bounded transformations and explicitly fictional writing may remain on the non-factual path.

## 7. Current live-acceptance record

### Observed false-refusal run

After the first PR #15 merge, the owner ran these four questions in the existing Streamlit session:

1. **GPT-4 Technical Report (arXiv:2303.08774):** simulated bar-exam result and the limitation on predicting GPT-4 from smaller models.
2. **DKGE paper (arXiv:1910.06708):** the two entity/relation representations and their combination mechanisms.
3. **Meridian policy manual:** L4–L6 Tier-A hotel cap, unchanged Tier-B cap and domestic meal per diem after Circular 2026-01.
4. **Meridian policy manual:** current Chapter 18 password policy versus the withdrawn Appendix B rule.

All four drafts were withheld. In each output, PaPEER reported that no inline source IDs had been emitted, while displaying a retrieved source map with potentially relevant records. This is a false-refusal symptom and does not establish whether the answer content itself would have been correct.

The citation-assignment fix described in Section 3.4 was then implemented, covered by regression tests and merged. **The four live questions have not yet been rerun against the fixed merged version.** Therefore, do not mark live hallucination acceptance as complete based only on the automated suite.

### Required next live test

Use the same existing Streamlit session and the same loaded documents. Do not re-upload documents or create a new Qdrant collection merely for this test. Re-run the same four questions above, separately, and inspect:

1. the visible answer and whether it answers each requested part;
2. each inline `[S#]` against the source map and exact passage;
3. whether numbers, dates, units, caveats, table row/column relationships and figure statements match the source;
4. Latest Graph State fields `evidence_coverage`, `answer_grounding_check`, `citation_manifest`, `citation_ids_in_answer`, `unmapped_citation_ids`, `citation_repair_attempted` and `citation_repair_succeeded`;
5. response time, including the verification overhead;
6. both false refusals (correct evidence is present but answer is withheld) and missed hallucinations (unsupported content is shown).

Capture each original result before retrying or correcting a question. If a response is withheld, use the graph state's exact `failure_reasons` to diagnose it rather than weakening the checks without a regression test.

## 8. Automated validation and merge record

The final PR #15 head passed [PR CI run #49567872879](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49567872879): **181 passed, 2 warnings**. The merge commit is `465579160a862d892c38acb0cb54e9520cecd161`.

Post-merge main CI [run #49568406577](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49568406577) also passed **181 tests, 2 warnings**. The workflow included Qdrant SDK/BM25 model validation, parser-import smoke tests, Python compilation and the ingestion/retrieval test suite.

The new regression coverage includes:

- factual general-knowledge questions promoted to the evidence path;
- mixed writing/factual requests not escaping into direct generation;
- BTW factual answers requiring extracted web-page text and grounding checks;
- second-pass claim semantic audit completeness and fail-closed handling;
- source-scope, number/unit, date-order, arithmetic and comparison checks;
- a grounded retrieval draft with no inline citation receiving a deterministic citation only after source/quote validation;
- multi-source claims requiring each attached source ID to be independently checked.

The automated suite is primarily unit/contract coverage with mocks/fakes for external providers. It does not call live Gemini, Tavily and Qdrant for every test, and it is not a representative accuracy benchmark.

## 9. Latency, residual risk and limitations

- One structured Gemini grounding call is added to each factual retrieval answer.
- Claim verification may make an additional structured semantic-audit call when candidate evidence could affect the verdict.
- Factual BTW answers use an additional grounding call.
- These calls increase latency and token usage. No controlled before/after latency or cost benchmark has been completed.
- Both drafting and verification use the existing Gemini family; the verifier is not independent.
- Search is not exhaustive; missing search results do not prove that later evidence does not exist.
- Retrieval can omit a relevant chunk. PDF/table/figure extraction can miss or misread values.
- Exact quote provenance is not semantic entailment. Claim verification still requires human inspection for consequential conclusions and study comparability.
- Fail-closed checks can reject correct answers when claim spans, citations or quotes cannot be mapped safely.
- No implementation can guarantee zero hallucinations across arbitrary questions.

## 10. Protected state and safe development

PR #15 does not intentionally modify runtime data. Preserve all existing:

- `.env` and API credentials;
- `sessions.json`;
- `checkpoints.db` and SQLite WAL/SHM files;
- `ingestion_jobs.sqlite3` and SQLite WAL/SHM files;
- `embedding_cache/`, `document_assets/`, `visual_cache/`;
- session UUIDs and LangGraph `thread_id` values;
- Qdrant Cloud collections, points, vectors, payloads and point IDs.

Never use `git clean`, `git reset --hard`, force-pushes, destructive local cleanup or Qdrant collection recreation as a branch-synchronization shortcut.

## 11. Code ownership

| File | Responsibility |
|---|---|
| `backend/rag_graph.py` | Factual routing, evidence coverage, buffered grounded answer, citation assignment, quote/numeric/date validation, Graph State audit and main graph |
| `backend/claim_verification.py` | Claim extraction/scope, source/subclaim evidence matrix, deterministic eligibility/verdict and second semantic audit integration |
| `backend/models.py` | Structured evidence-coverage, answer-claim, claim-assessment and semantic-audit schemas |
| `backend/btw_handler.py` | Independent BTW routing, live source-page extraction and factual-answer verification |
| `app.py` | Per-turn state initialization and Streamlit session UI |
| `tests/test_rag_graph.py` | Router, retrieval-grounding, citation assignment and deterministic validation regression tests |
| `tests/test_main_chat_streaming.py` | Buffered answer and citation behavior through the main chat stream |
| `tests/test_claim_verification.py` | Claim scope, source eligibility, deterministic validation and semantic-audit tests |
| `tests/test_btw_handler.py` | BTW factual evidence and fail-closed behaviour |
| `tests/test_prompt_quality.py` | Prompt contracts and route-boundary expectations |

## 12. New-chat continuation instructions

Read `README.md`, `PROJECT_HANDOFF.md`, `NEXT_PHASE_ROADMAP.md`, `HALLUCINATION_CONTROL.md`, `PROMPT_QUALITY.md`, `CITATION_GRAPH_STATE_TRACEABILITY.md`, `CLAIM_VERIFICATION_DESIGN.md`, `RETRIEVAL_ANSWER_QUALITY.md`, `DOCUMENT_INGESTION.md` and `DOCKER_GUIDE.md`.

The code merge commit is `465579160a862d892c38acb0cb54e9520cecd161`; documentation-only commits have since advanced remote `main`. First fetch and inspect the local tree, then fast-forward a clean local `main` to the latest `origin/main`. The owner previously confirmed the local Windows folder was clean and synchronized at the code merge commit. Post-merge CI passed 181 tests with 2 warnings.

**The immediate unfinished item is not another implementation feature:** rerun the four live acceptance questions in Section 7 against the citation-assignment fix now on main. Examine the full answer, source map, Latest Graph State failure reasons and latency. Do not re-upload existing documents, reset sessions or recreate Qdrant collections. After those results are reviewed, the owner will choose the next improvement scope. Do not independently invent or start a new feature.

Preserve .env, all SQLite state/WAL/SHM, caches, document assets, session/thread IDs and Qdrant data. Never run destructive Git cleanup/reset commands. Treat source code and tests at the checked-out SHA as authoritative if documentation differs.
