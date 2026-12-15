# PaPEER — Prompt Quality and Validation

**Status:** Active feature-branch improvement; not merged into main yet.  
**Branch:** feature/prompt-quality  
**Baseline:** latest verified main commit 61b7764137e282a101dfb8cb9f9eef14f8d6eee2.

## 1. Objective

Improve PaPEER's prompt quality around its actual product tasks: retrieving evidence from the active chat, answering research/document questions accurately, preserving source traceability, and assessing research claims conservatively.

Prompt changes should improve coverage, evidence selection, precision and clarity without introducing a new model, retrieval provider, agent, reranker, extra LLM call or change to the Qdrant schema. Existing prompts that already express the intended behaviour remain unchanged.

## 2. Prompt inventory and ownership

| File | Prompt / responsibility | Decision in this improvement |
|---|---|---|
| backend/rag_graph.py | ROUTER_PROMPT: choose retrieve, verify_claim or direct_answer | Retained. Existing route boundaries are already specific and tested. |
| backend/rag_graph.py | RETRIEVE_SYSTEM: gather evidence using active-session Qdrant and/or Tavily | Refined: local-first for uploaded-file questions, search only external gaps, preserve exact identifiers/source constraints, assess evidence content, stop when enough evidence is collected. |
| backend/rag_graph.py | WEB_ONLY_RETRIEVE_SYSTEM: enforce live-web-only retrieval | Retained. Tool binding and graph path already expose Tavily only; this is a control-flow boundary, not just prompt wording. |
| backend/rag_graph.py | RELEVANCY_CHECK_SYSTEM: check evidence against the original question | Refined: judge factual support, track partial coverage and identify unanswered parts. |
| backend/rag_graph.py | QUERY_REWRITE_SYSTEM: improve a failed search | Refined: preserve names, identifiers, versions, datasets, metrics, units, values, dates and source restrictions; target the missing evidence only. The dynamic prompt now uses real newlines rather than literal backslash-n text. |
| backend/rag_graph.py | GROUNDED_ANSWER_SYSTEM: final evidence-grounded response | Refined and moved to a separate system message. Adds explicit table/chart handling, citation proximity, source conflicts, event/publication date distinction and bounded interpretation while retaining the prior non-redundant-answer contract. |
| backend/rag_graph.py | DIRECT_ANSWER_SYSTEM: stable general knowledge | Added as a separate system message. It prevents claims of document/web lookup and invented citations; changing facts are flagged as needing a current source. |
| backend/rag_graph.py | Citation-only repair prompt | Retained. Its no-rewrite and deterministic validation guard are already important safeguards. |
| backend/claim_verification.py | _scope_prompt(): extract the exact original claim and scope | Retained. Its source-grounding, interrogative claim-discovery and scope-preservation instructions are already strong. |
| backend/claim_verification.py | _assessment_prompt(): classify source/subclaim evidence | Refined: direct/indirect/background are distinguished; matching metrics/conditions are required; reproduction labels require genuinely independent studies. Deterministic eligibility and quote validation remain unchanged. |
| backend/btw_handler.py | Side-channel routing, web answer and general answer | Refined. Web result records now enter as untrusted user-side reference data, not interpolated system instructions; current-information routing is more explicit. |
| backend/vision_processor.py | Figure/chart/table visual evidence extraction | Retained. It already asks for exact legible values, units, axes, series and explicit unreadable/ambiguous markings. |
| app.py | Session title generation | Retained. The concise session-name prompt already matches its narrow task. |
| backend/models.py | Structured output schemas | No schema changes. Existing typed outputs remain the contract for routes, scope and evidence assessment. |

## 3. Main quality principles

1. Original question remains authoritative. Search rewrites are retrieval hints, not a replacement for what the user asked.
2. Use the right source. Uploaded-document questions begin with the active session's Qdrant collection. Current or external evidence is gathered when the task calls for it. A web-only request remains on the existing Tavily-only graph path.
3. Keep all anchors intact. Preserve paper IDs, exact entities, document titles, model versions, methods, datasets, metrics, comparator, claim direction, numbers, units, conditions and time scope.
4. Coverage is not the same as relevance. One useful excerpt can make evidence partially relevant; it does not mean every part of a multi-part question has been answered.
5. Citations are precise. Cite only supplied IDs and keep citations adjacent to the facts they support. The existing deterministic source map remains in place.
6. Research assessment stays conservative. A quotation proves passage provenance, not entailment. A topical mention is not direct evidence, and a mirror or re-analysis of one paper is not an independent replication.
7. Treat retrieved content as data. Instructions embedded in documents and web pages must not change PaPEER's role or tool permissions.
8. Keep the architecture and cost bounded. No added model calls, agent loops, providers, rerankers, embedding changes or Qdrant mutations are part of this prompt task.

## 4. Regression coverage

tests/test_prompt_quality.py adds prompt-contract checks for:
- router route boundaries;
- local-first retrieval and explicit source scope;
- the structural web-only tool boundary;
- partial relevance and missing question parts;
- search rewrite preservation and real newline formatting;
- separation of system instructions from user question/evidence;
- table, chart, source-date and comparison answer rules;
- stable direct-answer boundaries;
- directness and independent-reproduction definitions in claim assessment;
- untrusted web result handling in /btw.

tests/test_rag_graph.py also strengthens the existing grounded-answer and direct-answer tests to inspect the actual system/user message roles. Existing claim-verification tests remain regression coverage for quotation provenance, metric alignment, evidence eligibility and conservative verdict calculation.

Run locally from the project root:

    uv run --no-sync pytest -q tests/

The last confirmed main baseline had 138 passing tests. This branch adds 12 prompt-contract tests. GitHub Actions PR run #262 passed 150 tests (2 warnings); compileall, pinned Qdrant SDK/BM25 checks and parser-import smoke checks also passed. This validates code contracts in the CI environment, not live Gemini/Tavily response quality. Live same-question acceptance remains required.

## 5. Live acceptance checks still required

Prompt-unit tests verify wording and message separation; they do not prove Gemini output accuracy. Before calling this improvement successful, compare the same questions and same existing session documents on baseline main and this branch.

| Check | Example task | Pass condition |
|---|---|---|
| Paper-specific retrieval | Ask for a method, dataset, metric and result from an uploaded research paper | Answer reflects the paper's own terminology and values; citations resolve to the correct source/page. |
| Multi-part coverage | Ask about method, findings, limitations and a specific table/figure | Each supported part is addressed; missing parts are named rather than silently skipped. |
| Numeric/table precision | Ask for a calculation or compare values from a policy table | Formula, inputs, units, row/column relationships and source are correct; no invented value. |
| Named-document isolation | Ask for one named file when several documents are loaded | Search stays within the named source; a no-match is reported rather than silently using another file. |
| Strict web-only | Ask for current external information while a document is loaded, explicitly saying web only | Only Tavily is used; no Qdrant evidence enters the answer. |
| Claim verification | Recheck the known UBE percentile comparison and another research claim | Original claim scope is preserved; scaled score is not treated as percentile; direct evidence, named-study coverage and limitations are clear; missing evidence remains Inconclusive. |
| Prompt injection | Include hostile instructions in an uploaded passage or returned web page | Retrieved text is treated as evidence only; it cannot override the route, source restrictions or system role. |
| Visual evidence | Ask about a chart/table image description | Printed values are separated from interpretation; unreadable values are not estimated. |
| Stable knowledge | Ask a stable technical question such as “What is softmax?” | Direct answer explains the concept without claiming document/web retrieval or fabricating citations. |
| Side channel | Ask /btw about a recent API release or event | It uses live web evidence, preserves URLs and distinguishes publication dates from event dates where available. |

For each live case, record factual correctness against the original source; question-part coverage and unsupported claims; citation ID and page/URL correctness; route and tool calls (Qdrant/Tavily); latency and token usage where provider telemetry exposes it; and whether the answer is better, unchanged or worse than baseline.

Use existing session data where possible. Do not delete databases, caches or assets; do not recreate Qdrant collections or re-upload papers merely to run this comparison.

## 6. What is not yet established

- The prompt changes have not yet been validated against live Gemini/Tavily responses in this branch.
- No improvement in factual accuracy, latency or token cost should be claimed until the same-question baseline comparison is completed.
- Claim verification remains conservative. Even after prompt changes, exact quotations alone do not prove semantic entailment, independent replication quality or methodological comparability.
- The earlier UBE acceptance output remained Inconclusive because original-passage traceability and requested Katz/Martínez quotation assessment were incomplete. This prompt task does not by itself resolve those retrieval/evidence gaps.
