# Claim-verification architecture

This document describes the evidence-led claim-verification workflow implemented in **backend/claim_verification.py** and integrated through **backend/rag_graph.py**.

## 1. Route and data sources

The LangGraph router selects **verify_claim** when the user asks to verify, test, assess or challenge a specific research proposition, result or empirical conclusion.

The verifier uses:

- The active chat's existing Qdrant collection for original-paper passages.
- Tavily Basic for focused external research discovery.
- Gemini structured output for claim-scope extraction and source-by-source evidence assessment.
- Python validation and aggregation for quotation checks, evidence eligibility and the final verdict.

The verifier uses the active session ID. It checks whether the corresponding Qdrant collection exists and does not create a collection when one is missing. Its Qdrant lookups reuse the existing hybrid retrieval path in read-only mode.

## 2. Claim and scope extraction

The **ClaimScopeExtraction** model represents a testable proposition and its scope.

| Field | Meaning |
|---|---|
| **claim_found** | Whether a testable proposition was extracted |
| **claim_text** | The proposition being assessed |
| **paper_title** and **paper_identifiers** | Original work identity |
| **dataset** | Dataset or benchmark |
| **model_or_method** and **model_version** | System or method identity |
| **metric** | Metric or measured value |
| **baseline_or_comparator** | Comparison target |
| **conditions** | Experimental conditions |
| **time_scope** | Relevant time period |
| **original_source_excerpt** | Passage used to ground the original proposition |
| **subclaims** | Individual propositions for compound claims |

Scope attributes are validated against the user's question and retrieved original-source text. Model-generated subclaim IDs are replaced with sequential application-generated IDs, and duplicate normalized subclaims are removed.

When the requested proposition cannot be grounded in a retrieved original passage, the workflow records the extraction state rather than treating the general instruction as the proposition.

## 3. Original-source retrieval

The verifier performs an initial search of the active session collection using the original question. After claim extraction, it may perform a second focused search using the extracted proposition and validated paper identity when the query is meaningfully different.

Each Qdrant step records its query, status, error type, raw result count and post-deduplication count. A missing collection is recorded without creating a replacement collection.

Original work identity is matched using exact normalized titles and available DOI/arXiv identifiers. Source passages are used to establish what the original work states; they are not treated as independent later validation.

## 4. Focused Tavily searches

The external discovery stage uses four Tavily Basic search purposes:

| Search purpose | Evidence target |
|---|---|
| **original_paper_and_exact_claim** | Original publication and proposition |
| **independent_reproduction** | Independent tests, replications or reproductions |
| **contradictory_or_qualifying_evidence** | Counterexamples, qualifications and boundary conditions |
| **subsequent_work** | Follow-up work, extensions and later evaluations |

Queries preserve the paper title, exact claim terms and relevant scope anchors such as model, method, dataset, metric and comparator.

Search results are consolidated by source identity. DOI and arXiv variants of the same work are grouped where identifiers are available. The source record retains its URL variants, search categories, available publication metadata and extracted content samples.

Tavily raw page content is requested for evidence assessment. A title or short search snippet is a discovery record, not a source-page quotation.

## 5. Evidence assessment model

The structured evidence model classifies a source's relationship to one or more claim subclaims.

| Relationship | Meaning |
|---|---|
| **original_source** | Passage in the work that states the original proposition |
| **supports** | Direct evidence supporting the same proposition |
| **contradicts** | Direct evidence conflicting with the proposition |
| **qualifies** | Evidence adding a boundary condition or limiting generalization |
| **reproduces** | Independent work reproducing the finding |
| **fails_to_reproduce** | Independent test that does not reproduce the finding |
| **unrelated** | Topical overlap without a direct test of the proposition |

Each assessment also records directness (**direct**, **indirect** or **background**), subclaim IDs, an evidence excerpt, explanatory assessment and study-design classification.

One source may be assessed against multiple subclaims. The evidence matrix retains separate source/subclaim relationships rather than treating repeated assessments of the same work as independent sources.

## 6. Programmatic evidence validation

A model-proposed relationship can affect verdict calculation only when the assessment passes application-side checks.

The checks include:

1. Evidence ID matches a record retrieved by the pipeline.
2. The relationship and directness values are in the supported schema.
3. At least one referenced subclaim ID exists.
4. An exact contiguous quotation of 8–35 words is supplied.
5. The quotation occurs in the same source record's extracted text after safe normalization.
6. External evidence has extracted source-page content rather than only a search snippet.
7. A copy of the original paper is identified by paper identity and is not counted as independent later evidence.

Invalid evidence IDs, unknown subclaims and non-verbatim quotations are excluded from verdict calculation. Conflicting assessments for the same source/subclaim pair are marked ambiguous rather than resolved by result order.

Quote validation establishes that the excerpt occurs in the retrieved text. It is a provenance check; it does not independently establish semantic entailment, study quality or comparability.

## 7. Source eligibility and metric alignment

Source type is considered before evidence is made verdict-eligible. Institutional news, newsroom, press, media and press-release pages are treated as secondary summaries for primary-study verdict purposes. Such sources can remain visible for context and traceability.

Metric claims must be assessed using evidence that matches the metric family and stated conditions. For example, a scaled score alone is not treated as proof of a percentile claim. Population, test-taker and methodology context is included only when supported by a quotation from the same source.

When the question names particular studies, the workflow tracks whether each named study was found, whether source-page text was obtained, whether a quotation was verified and whether the evidence is verdict-eligible.

## 8. Verdict aggregation

The application calculates the final verdict from validated evidence relationships rather than copying the model's overall verdict field.

| Verdict | Aggregation meaning |
|---|---|
| **supported** | Direct validated support without direct conflicting or qualifying evidence |
| **contradicted** | Direct validated contradiction without direct supporting or qualifying evidence |
| **partially_supported** | Direct evidence is mixed, qualifying, or compound subclaims have materially different outcomes |
| **inconclusive** | No direct quote-verified evidence mapped to a known subclaim is eligible for verdict calculation |

Original-source passages, unrelated records, snippets without page content, indirect/background relationships and unverified quotations do not independently determine a verdict.

Missing search results, unavailable pages or failed provider calls are not treated as evidence that a proposition is true or false.

## 9. Output and Graph State

The verifier produces a structured result containing:

- Extracted claim and retained scope.
- Original-source passage status.
- Subclaim outcomes.
- Evidence matrix with source ID, relationship, directness, quotation and source metadata.
- Requested-study coverage.
- Qdrant and Tavily search trace.
- Verdict and model-assessment limitations.

The graph stores the claim scope, verdict code, subclaim outcomes, evidence matrix, coverage, document/external manifests and verification trace in the current turn state. The common citation and source-map implementation is used for the final formatted answer.

The verifier's output is computed as structured data and then formatted for the main chat. Its display path uses the existing custom streaming events; the verifier itself does not stream generated answer tokens.
