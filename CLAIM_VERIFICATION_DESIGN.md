# PaPEER — Evidence-Led Claim Verification

**Status:** Implemented in `main` through [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10), merged as `0f47ceab97cdf75952b336cba38e5bb7f3fe97b1`.
**Current application-code baseline on main:** `e38333e3bb11a117157fbd961cd26a9f950eff2c`.
**Current full-suite validation:** GitHub Actions [run #49538817197](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49538817197) passed **150 tests, 2 warnings**.

This guide describes the claim-verification implementation present in the current `main` branch: its data flow, evidence requirements, source-selection safeguards, deterministic verdict rules, audit output and known limitations.

The live GPT-4 / Uniform Bar Examination (UBE) comparison remained **Inconclusive**. The implementation prevents a scaled-score quotation from being treated as percentile evidence and excludes institutional news/press pages from primary-study verdict evidence. The exact original-passage trace and accepted quotation assessments for the requested Katz/Martínez studies were incomplete in that live result. The result is therefore not a conclusive research comparison.

---
## 1. Why the old verifier needed redesign

The old `verify_claim_node` executed two broad Tavily searches (general web and arXiv), passed the result records into a single structured Gemini response and returned a summary framed around whether a later paper superseded the claim.

The problems were methodological, not just phrasing:

1. It did not first retrieve the exact original claim passage from the active session's Qdrant collection.
2. The search patterns were broad and could return topical matches that did not test the same proposition.
3. The model could assess a record from its short search snippet; full source-page text was not requested or required for the verdict.
4. The result schema had no explicit relationships for support, contradiction, qualification, independent reproduction, failed reproduction or unrelated work.
5. It did not represent compound claims as separate testable subclaims or preserve scope fields in the output.
6. Source IDs mapped to returned records but did not prove that the cited record contained the claimed evidence.
7. An empty search result was easy to over-interpret as "not superseded" or "still valid". That conclusion is not justified by missing search results.

Task 1's source traceability remains useful, but source-ID mapping and semantic evidence validation are different responsibilities. Task 3 addresses the second without undoing the first.

## 2. Intended data flow

```mermaid
flowchart TD
    A[User asks to verify a paper claim] --> B[verify_claim route]
    B --> C{Active session has uploaded docs and existing Qdrant collection?}
    C -->|Yes| D[Qdrant retrieval using existing session_id]
    C -->|No| E[Record retrieval as skipped; do not create collection]
    D --> F[Structured claim and scope extraction]
    E --> F
    F --> G{A testable claim was extracted and validated?}
    G -->|No| H[Inconclusive; no Tavily search]
    G -->|Yes| I[Focused Qdrant second search, if same collection exists]
    I --> J[Four focused Tavily Basic searches]
    J --> K[Canonicalize and deduplicate result identities]
    K --> L[Build source-specific evidence records]
    L --> M[Structured source-by-source assessment]
    M --> N[Validate source IDs, source-page quotes and subclaim IDs]
    N --> O[Evidence matrix and subclaim outcomes]
    O --> P[Deterministic calibrated verdict]
    H --> Q[Formatted answer, citations and audit]
    P --> Q
```

The pipeline uses the active chat's `session_id`, which is also the LangGraph `thread_id`. It does not use another chat's documents or create a new Qdrant collection. The query flow is:

- Initial Qdrant search: original user query, `k=8`.
- Claim-focused Qdrant search: extracted claim plus validated paper title, `k=8`, only if the claim was extracted and the same session collection exists and the second query is meaningfully different.
- Tavily: four searches, each Basic depth with at most four results and raw page content requested where the provider can return it.
- Evidence assessment: one structured Gemini call across the retrieved original-document and external evidence records.

The two Gemini stages are intentional: one extracts the proposition and its scope; the second assesses sources against that proposition. The displayed final verdict is recomputed by Python from validated evidence rather than copied from the second model's verdict field.

## 3. Claim extraction and scope preservation

The `ClaimScopeExtraction` schema records:

| Field | Purpose |
|---|---|
| `claim_found`, `claim_text` | A testable proposition, kept faithful to the user's stated claim |
| `paper_title`, `paper_identifiers` | Original work identity where explicitly grounded |
| `dataset` | Dataset or benchmark in the claim |
| `model_or_method`, `model_version` | System/method identity and version |
| `metric` | Metric and reported value |
| `baseline_or_comparator` | Comparison baseline or control |
| `conditions`, `time_scope` | Important experimental or temporal qualifiers |
| `original_source_excerpt` | Short exact passage copied from retrieved Qdrant content |
| `subclaims` | Up to six testable pieces for compound claims |

The extraction prompt instructs Gemini not to invent missing attributes. The Python validator retains scope fields only when they can be found in the user's question or the retrieved document text. A generic instruction such as "check whether the paper's central finding is still valid" cannot become the proposition. If the claim is paraphrased from an original passage rather than stated verbatim in the query, it must retain matching numerical values and at least 70% of its non-stopword content anchors from the quoted passage; numerical changes fail closed. The original-source excerpt itself must appear verbatim (after safe whitespace/case/typographic normalization) in an active-session Qdrant passage.

If structured extraction fails, the pipeline does **not** use the whole instruction (for example, "check whether this paper is still valid") as the claim. It fails closed with `claim_found=false`, records the extraction error type and returns an inconclusive result.

Model-supplied subclaim IDs are not trusted: Python reassigns sequential unique IDs and removes duplicate normalized subclaim text before the evidence model sees them. If Qdrant is unavailable, a user-supplied explicit claim can still be searched on the web, but the answer says that the original passage was not located in the active session.

## 4. Active-session Qdrant handling

The graph passes the active chat's existing `session_id`. Before calling `vs_search`, `_session_collection_exists` checks the collection name already assigned to that session. A missing collection is recorded as `skipped_collection_missing`; the verifier never calls the normal search helper in a way that would create a blank collection.

When the collection exists, the current Task 2 dense + native BM25 + RRF search is reused. Search is read-only with respect to document points, IDs, vectors and payloads. The second lookup only adds candidate passages to the in-memory assessment context; it does not ingest or write points.

Qdrant trace entries distinguish `original_source_retrieval` and `claim_focused_source_retrieval`, with query, status, error type, raw result count and post-dedup result count. A provider error does not stop the external search path.

## 5. Focused external discovery

The four Tavily Basic search types are:

| Search type | Purpose |
|---|---|
| `original_paper_and_exact_claim` | Locate the original publication and exact proposition |
| `independent_reproduction` | Find independent tests, replications or reproductions |
| `contradictory_or_qualifying_evidence` | Find counterexamples, limits, failures or boundary conditions |
| `subsequent_work` | Find follow-up work, extensions, later evaluations and new results |

Queries retain the extracted paper title and exact claim terms when available. Search depth remains Basic; no Tavily Advanced search is used by default. Each call requests extracted raw page content and has a maximum of four results. At most ten unique external sources are passed to assessment after URL/paper deduplication. Results are interleaved by rank across the four search categories before applying this cap, so the first category cannot consume the entire source budget. The model-assessment context also interleaves active-session document records with web records; a large Qdrant result set cannot crowd every later-work source out of the bounded context.

### Source identity and publication metadata

- DOI identity is derived from a DOI in the source URL (including common DOI/publisher URL forms), not from arbitrary text in the page body that could merely mention another paper's DOI.
- arXiv abstract, PDF and HTML mirrors are grouped by the arXiv identifier, with version suffix removed for paper-level grouping.
- Other URLs are normalized by host/path and tracking-parameter removal.
- The retained record preserves all source URLs and which query types returned it.
- A Tavily-reported publication date is shown as reported metadata, not as an independently verified event date.
- arXiv is labelled as a preprint copy with peer-review status unestablished. Publisher/venue-hosted pages are not automatically labelled peer-reviewed; acceptance status must be checked from the source itself.
- Unknown or unverified publication types remain explicitly unknown. Recognized publisher/venue domains are matched on the exact host or a true subdomain boundary, not by arbitrary substring.

Deduplication prevents multiple URLs for the same work from being counted as independent papers where a stable DOI/arXiv identity is available. It cannot infer every cross-domain paper identity when results expose no shared identifier.

## 6. Evidence relationships and source-page quote validation

Each source is given a PaPEER evidence ID:

- `S1`, `S2`, ... for active-session uploaded document evidence.
- `W1`, `W2`, ... for external web records.

The structured evidence relation can be:

| Relation | Meaning |
|---|---|
| `original_source` | Identifies the paper/passage making the original claim; it is not independent validation |
| `supports` | Directly supports the same proposition under materially comparable conditions |
| `contradicts` | Directly conflicts under materially comparable conditions |
| `qualifies` | Narrows the claim, adds boundary conditions or limits generalization |
| `reproduces` | Independent work reproduces the same finding |
| `fails_to_reproduce` | A replication or independent test does not reproduce the finding |
| `unrelated` | Topical overlap without a direct test of the proposition |

Directness is `direct`, `indirect` or `background`. Relevant evidence must map to one or more known subclaim IDs. The same `evidence_id` may appear in multiple assessment records when a source bears on different subclaims. A single record may map to multiple subclaims only when the identical relationship, directness, study design and excerpt apply to all of them. The pipeline expands multi-subclaim records into source/subclaim rows before verdict calculation.

### The programmatic evidence gate

A model-proposed relationship is not enough to influence the final verdict. A record must satisfy all of these:

1. Its evidence ID exactly matches an evidence record returned by the pipeline.
2. Its proposed relation and directness are in the supported schema.
3. It maps to at least one subclaim ID extracted for this claim.
4. It includes a verbatim contiguous quote of 8–35 words.
5. That quote is present in the same record's extracted source-page text after normalization.
6. For external web results, Tavily must have returned raw extracted page content. A search snippet alone is a discovery record, not a verifiable primary passage.
7. If the source is the original paper itself (matched by an exact normalized title or explicit DOI/arXiv identity), it is displayed as `original_source` and cannot count as independent confirmation. An exact quote found in a different uploaded document without a matching paper identity is labelled `original_source_candidate`; it remains visible for manual inspection but is not treated as the original paper and cannot affect the verdict.

An invalid source ID is discarded. An invented/non-verbatim quote is marked `unverified`; the model's proposed supporting/contradicting relationship and its explanatory prose are not accepted. A model result that does not map to a known subclaim cannot influence the verdict. Identical duplicate records for the same source/subclaim are deduplicated. If multiple quote-verified records classify the same source/subclaim differently (or disagree on directness/study design), the pair is marked `ambiguous` and excluded from verdict calculation; response ordering never selects a winner. Different relationships for different subclaims from the same source are retained as separate evidence-matrix rows.

The quote check proves only that the excerpt exists in the returned text. It does not prove that the excerpt semantically entails the model's relationship label. Gemini still proposes the semantic relation; source quality, study comparability and interpretation must be inspected by the owner for high-impact claims. Per-subclaim explanatory summaries are deterministic and do not reuse free-form model prose, but the source-by-source relationship and assessment still require human inspection. This is why the output includes the exact excerpt, source URL and study/source metadata rather than presenting an opaque score.

## 7. Verdict rules

The public verdict codes are:

| Verdict | Deterministic rule |
|---|---|
| `supported` | At least one quote-verified, direct supporting/reproducing relationship and no direct contradiction/qualification |
| `contradicted` | At least one quote-verified, direct contradicting/fails-to-reproduce relationship and no direct support/qualification |
| `partially_supported` | Direct evidence is mixed, or direct evidence qualifies the original claim, or compound subclaims have materially different/incomplete outcomes |
| `inconclusive` | No quote-verified direct evidence mapped to a known subclaim |

Original-source passages, unrelated records, snippets without raw page content, indirect/background sources and unverified quotes do not count as direct evidence.

For compound claims, each subclaim receives a separate outcome; the overall verdict is conservative. A mixture of supported and contradicted/inconclusive subclaims is reported as partially supported, and the component outcomes remain visible so the combined label does not conceal the difference.

**No-result rule:** an empty Tavily result set, missing raw page content, provider error, failed extraction, missing Qdrant collection or lack of a newer paper never establishes that the original finding remains true. The verdict remains inconclusive unless direct quote-verified evidence is available.

## 8. Answer, audit and checkpoint behavior

The final answer is deterministic formatting from the verifier state; it does not invoke a third Gemini generation call. It includes:

1. The extracted claim and retained scope fields.
2. Whether the exact original passage was found in an identity-matched original paper in the active session, or only in an unconfirmed candidate document.
3. Subclaim outcomes.
4. Evidence matrix with source IDs, relationship, directness, source type/date, exact accepted quotation and URL.
5. Search coverage (Qdrant status, Tavily query attempts/successes, result counts and number of records with raw page content).
6. Explicit limits and the fact that the search is not exhaustive.

The existing citation manifest/source-map mechanism is reused. Discovery-only records can still be shown, but are labelled as search records rather than assessed evidence.

The per-turn graph audit adds:

- `claim_verdict_code`
- `claim_scope`
- `claim_subclaim_outcomes`
- bounded `claim_evidence_matrix` metadata and quote fields
- `claim_coverage`
- existing `verification_queries` and `verification_trace`

Full Tavily raw page text and full Qdrant passage text are not persisted in the LangGraph checkpoint. Compact source IDs, metadata, summaries and short verified excerpts are retained for inspection. The application initializes claim-verification fields on every new turn to prevent a previous turn's matrix/verdict from carrying into the next query.

The existing `verify_claim` route still emits progress status events and then the completed formatted answer through the existing custom-event streaming path. No changes are intended to the core streaming transport, checkpoint connection or session/thread IDs.

## 9. Implemented discovery and source-selection safeguards

- **Interrogative claim discovery:** requests to test, verify, challenge or examine a paper's main finding can be treated as claim-discovery requests. The proposition must be grounded in a matching original-paper passage; a generic instruction is not itself used as the claim.
- **Active-session source matching:** an explicit paper title or arXiv identifier is resolved against the active session's available document titles before retrieval. Topic-only requests use document-group relevance and select a source only when one candidate is clearly stronger; ambiguous candidates are not silently resolved by taking the first result.
- **Conservative extraction fallback:** when structured extraction fails or returns an ungrounded proposition, a verbatim result sentence may be selected from a uniquely matched source under the configured topic/result-context checks. The sentence is retained exactly and passed through the same scope validation. No paraphrase or unsupported comparator is invented.
- **Anchor-first external queries:** focused Tavily queries preserve the method/model, metric, dataset, comparator and other anchors from the question, while avoiding loss of critical scope from long propositions.
- **Original-paper mirror exclusion:** records matching the original work by DOI/arXiv identity or exact normalized title are identified as original-source copies and do not consume the later-work evidence budget.
- **Named-study targeting:** quoted study titles and author names are carried into focused search planning. Named targets receive explicit search coverage, and a catalogue hit, search target or title match is never presented as an assessed study.
- **Repository and publisher identity consolidation:** DOI/arXiv identities and exact normalized titles are used to consolidate mirrors and repository aliases. Conflicting explicit identifiers remain separate; fuzzy title matching is not used.
- **Content-bearing citation URL:** when multiple aliases are grouped, the preferred citation link comes from a URL that supplied extracted page text when one is available. All aliases remain traceable.

## 10. Metric alignment and source eligibility

### Percentile and rank claims

- The metric family is identified from the actual claim/subclaim wording, including formulations such as `top X%`, `top X percent`, `top decile`, `top tenth` and `top quintile`.
- A percentile/rank claim requires a quotation that explicitly states a compatible percentile, rank or equivalent proportion. A scaled score, point total or passing-threshold comparison alone cannot establish a percentile.
- A supporting/reproducing quotation must match the asserted percentile. A different explicit percentile may be considered contradictory or qualifying evidence under the relationship rules; it cannot be used as matching support.
- Separate factual components, such as whether a model was evaluated on an exam, are not substituted for the metric-bearing proposition. Overall aggregation focuses on the core metric subclaims and retains relevant baseline/comparator components.

### Requested-study and study-context checks

- Requested-study coverage is evaluated against the core metric-bearing subclaim. If a user explicitly names studies for a comparison and a requested study has no quote-verified, verdict-eligible evidence for that metric, the overall result remains `inconclusive`.
- The output distinguishes not found, catalogue/search record only, page text retrieved without an accepted quotation, quotation verified but not verdict-eligible, and assessed with quote-verified verdict-eligible evidence.
- Population/test-taker and methodology context is displayed only when an exact 8–60-word quotation from that same source supports it. Missing context is left unstated.
- One uploaded paper or external study is represented once in the source matrix, with its source locations and separate subclaim relationships retained. The same source can support one subclaim and contradict or qualify another.

### Institutional news and secondary summaries

- URL paths associated with institutional news, newsroom, press, media and press-release pages are classified as secondary summaries before generic institutional-domain rules.
- These pages may remain visible for traceability and context, and their quotations may be provenance-verified, but they are not eligible as primary research evidence for a primary-study verdict.
- A model-proposed study design cannot override the source-type classification derived from the URL.

## 11. Regression coverage and validation

The claim-verification tests cover:

- Active-session Qdrant source lookup and no collection creation when the session collection is missing.
- Four focused Tavily Basic searches with raw-page content requested.
- Interrogative claim discovery, source ranking and rejection of ambiguous source selection.
- Conservative verbatim fallback when structured extraction fails.
- DOI/arXiv/repository mirror consolidation, original-paper exclusion and content-bearing citation URL preference.
- Requested-study targeting and coverage states.
- Exact source ID, subclaim ID and same-source 8–35-word quotation checks.
- Duplicate/conflicting source/subclaim assessments and conservative evidence-matrix aggregation.
- Percentile/rank alignment, rejection of scaled-score evidence for percentile claims and preservation of distinct non-metric facts.
- Source-verified population/methodology context and single-record grouping for multiple source locations/subclaims.
- Institutional news/press-release classification as secondary evidence.
- Inconclusive outcomes for empty searches, provider failures, missing raw text, unverified quotations and incomplete requested-study evidence.

Existing graph, citation and streaming tests also cover route integration, source maps, per-turn audit state and the unchanged claim-verification display path.

The current complete `main` test suite passed **150 tests with 2 warnings** in [GitHub Actions run #49538817197](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49538817197). Tests use mocks/fakes for external providers where appropriate; they do not guarantee the live availability or completeness of Gemini, Tavily or Qdrant evidence.

## 12. Known limitations and interpretation

- Tavily Basic discovery is not exhaustive. Four focused searches and a bounded source set cannot prove that no relevant publication exists.
- Raw page content may be unavailable, truncated or extracted imperfectly. A snippet or catalogue record alone cannot satisfy the quote-verification gate.
- Exact quotation validation establishes that the excerpt occurs in the retrieved source text; it does not prove that the excerpt semantically entails the proposed relationship.
- Source identity consolidation depends on identifiers and exact normalized titles returned by providers. It cannot safely infer every work identity when records expose conflicting or insufficient metadata.
- Study populations, methods, test conditions and publication status may require manual inspection before consequential research conclusions are drawn.
- The live UBE comparison remained Inconclusive because exact original-passage traceability and the requested Katz/Martínez quotation assessments were incomplete. A missing assessment is reported as a limitation, not treated as support for the original claim.
- An Inconclusive result does not mean that no supporting or contradictory research exists; it means the retrieved evidence did not pass the configured gates.

These limits are intentional: the verifier prefers an explicit uncertainty result over a verdict derived from incomplete, indirect or unverified evidence.
