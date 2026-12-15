# PaPEER — Prompt Quality and Validation

**Status:** Completed and merged into `main` through [PR #13](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/13).  
**Merge commit:** `3296d2bbef5be6133baa2d0e5edf471c664f4866`.  
**Development branch:** `feature/prompt-quality` (merged).  
**Baseline before this work:** `61b7764137e282a101dfb8cb9f9eef14f8d6eee2`.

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

The pre-improvement main baseline had 138 passing tests. This work adds 12 prompt-contract tests, bringing the full suite to 150. GitHub Actions PR run #262 passed 150 tests (2 warnings), and post-merge main CI [run #49534703162](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49534703162) also passed 150 tests (2 warnings). Compileall, pinned Qdrant SDK/BM25 checks and parser-import smoke checks passed. The owner confirmed 150 tests passed locally after syncing main. These tests validate code contracts; they do not guarantee live factual accuracy across all questions.

## 5. Live acceptance checks completed

Prompt-unit tests verify wording and message separation; they do not prove Gemini output accuracy. The owner ran the following targeted questions in an existing session on the merged prompt-quality branch. The observations below are limited to these examples and are not a controlled, same-question statistical comparison against the old main baseline.

| Live question | Observed result | Prompt behaviour exercised |
|---|---|---|
| “As of 1 Nov 2026, what is the gift limit, and which rule overrides the older amount?” | Reported Rs. 1,500 and identified Circular 2026-05 effective 1 Nov 2026 as overriding the older Rs. 2,000 rule. | Effective-date precedence, conflicting policy provisions and precise source references. |
| “For L4–L6 travel, what are the Tier A hotel cap and domestic meal per diem after Circular 2026-01?” | Reported Rs. 9,000 per night for Tier A and Rs. 1,600 domestic meal per diem, explicitly stating the per diem was unchanged. | Table row/column relationships, amendment scope and avoiding unintended changes to unaffected values. |
| “What bar-exam result does the report give, and what limitation does it state about predicting GPT-4 using smaller models?” | Reported the simulated bar exam result as around the top 10% and explained that some capabilities, including inverse-scaling behaviours, are difficult to predict from smaller models. | Multi-part coverage, paper-specific result, preserving the report's qualification and avoiding an over-generalized summary. |
| “Has independent later research reproduced or challenged DKGE's online-update efficiency claim?” | Returned Inconclusive; distinguished the original paper's own Figure 9 statement from later evidence and did not treat an unverified later-paper quotation as independent validation. | Conservative claim assessment, original-source versus independent evidence, exact quotation provenance and abstention when eligible evidence is absent. |

These were targeted live acceptance examples in the owner's existing session. They are not a controlled comparison against the old main prompts, a representative benchmark, or evidence of a quantified overall accuracy/latency/token-cost gain. The fourth result demonstrates conservative handling of insufficient evidence; it does not prove that the literature search was exhaustive.

## 6. Scope and remaining limitations

- The prompt-quality milestone is complete and merged. No separate source-only claim-assessment output mode was added; the existing `verify_claim` route continues to produce its full claim-verification report.
- The live examples are behavioural checks on selected questions, not a controlled old-prompt/new-prompt benchmark. Do not claim a quantified general accuracy, latency or token-cost improvement.
- Claim verification remains conservative. Exact quotations establish passage provenance, not semantic entailment, independent replication quality, methodological comparability or search completeness.
- The DKGE live result remained Inconclusive because no independent later source supplied accepted direct, quote-verified evidence. This does not establish that no such research exists.
- Existing architectural limitations remain: provider search is not exhaustive, and extraction/retrieval can still miss or misread relevant source content. The prompt changes do not remove those limitations.
