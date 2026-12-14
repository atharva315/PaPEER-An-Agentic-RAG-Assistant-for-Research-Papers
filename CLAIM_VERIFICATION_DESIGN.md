# PaPEER — Claim Verification Redesign (Task 3)

**Status:** Feature-branch implementation; CI and owner local/live validation are pending.  
**Branch:** \`feature/claim-verification-redesign\`  
**Base:** Task 2 merge commit \`28d7c7006bd1c588cad143c1a75cad101abd98a9\`  
**Scope:** Claim-verification route only. This design does not replace ordinary RAG retrieval, ingestion, main-chat streaming or persistence.

## 1. Why the old verifier needed redesign

The old \`verify_claim_node\` executed two broad Tavily searches (general web and arXiv), passed the result records into a single structured Gemini response and returned a summary framed around whether a later paper superseded the claim.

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

\`\`\`mermaid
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
\`\`\`

The pipeline uses the active chat's \`session_id\`, which is also the LangGraph \`thread_id\`. It does not use another chat's documents or create a new Qdrant collection. The query flow is:

- Initial Qdrant search: original user query, \`k=8\`.
- Claim-focused Qdrant search: extracted claim plus validated paper title, \`k=8\`, only if the claim was extracted and the same session collection exists and the second query is meaningfully different.
- Tavily: four searches, each Basic depth with at most four results and raw page content requested where the provider can return it.
- Evidence assessment: one structured Gemini call across the retrieved original-document and external evidence records.

The two Gemini stages are intentional: one extracts the proposition and its scope; the second assesses sources against that proposition. The displayed final verdict is recomputed by Python from validated evidence rather than copied from the second model's verdict field.

## 3. Claim extraction and scope preservation

The \`ClaimScopeExtraction\` schema records:

| Field | Purpose |
|---|---|
| \`claim_found\`, \`claim_text\` | A testable proposition, kept faithful to the user's stated claim |
| \`paper_title\`, \`paper_identifiers\` | Original work identity where explicitly grounded |
| \`dataset\` | Dataset or benchmark in the claim |
| \`model_or_method\`, \`model_version\` | System/method identity and version |
| \`metric\` | Metric and reported value |
| \`baseline_or_comparator\` | Comparison baseline or control |
| \`conditions\`, \`time_scope\` | Important experimental or temporal qualifiers |
| \`original_source_excerpt\` | Short exact passage copied from retrieved Qdrant content |
| \`subclaims\` | Up to six testable pieces for compound claims |

The extraction prompt instructs Gemini not to invent missing attributes. The Python validator retains scope fields only when they can be found in the user's question or the retrieved document text. The original-source excerpt must appear verbatim (after safe whitespace/case/typographic normalization) in an active-session Qdrant passage.

If structured extraction fails, the pipeline does **not** use the whole instruction (for example, "check whether this paper is still valid") as the claim. It fails closed with \`claim_found=false\`, records the extraction error type and returns an inconclusive result.

If Qdrant is unavailable, a user-supplied explicit claim can still be searched on the web, but the answer says that the original passage was not located in the active session.

## 4. Active-session Qdrant handling

The graph passes the active chat's existing \`session_id\`. Before calling \`vs_search\`, \`_session_collection_exists\` checks the collection name already assigned to that session. A missing collection is recorded as \`skipped_collection_missing\`; the verifier never calls the normal search helper in a way that would create a blank collection.

When the collection exists, the current Task 2 dense + native BM25 + RRF search is reused. Search is read-only with respect to document points, IDs, vectors and payloads. The second lookup only adds candidate passages to the in-memory assessment context; it does not ingest or write points.

Qdrant trace entries distinguish \`original_source_retrieval\` and \`claim_focused_source_retrieval\`, with query, status, error type, raw result count and post-dedup result count. A provider error does not stop the external search path.

## 5. Focused external discovery

The four Tavily Basic search types are:

| Search type | Purpose |
|---|---|
| \`original_paper_and_exact_claim\` | Locate the original publication and exact proposition |
| \`independent_reproduction\` | Find independent tests, replications or reproductions |
| \`contradictory_or_qualifying_evidence\` | Find counterexamples, limits, failures or boundary conditions |
| \`subsequent_work\` | Find follow-up work, extensions, later evaluations and new results |

Queries retain the extracted paper title and exact claim terms when available. Search depth remains Basic; no Tavily Advanced search is used by default. Each call requests extracted raw page content and has a maximum of four results. At most ten unique external sources are passed to assessment after URL/paper deduplication.

### Source identity and publication metadata

- DOI identity is derived from a DOI in the source URL (including common DOI/publisher URL forms), not from arbitrary text in the page body that could merely mention another paper's DOI.
- arXiv abstract, PDF and HTML mirrors are grouped by the arXiv identifier, with version suffix removed for paper-level grouping.
- Other URLs are normalized by host/path and tracking-parameter removal.
- The retained record preserves all source URLs and which query types returned it.
- A Tavily-reported publication date is shown as reported metadata, not as an independently verified event date.
- arXiv is labelled as a preprint copy with peer-review status unestablished. Publisher/venue-hosted pages are not automatically labelled peer-reviewed; acceptance status must be checked from the source itself.
- Unknown or unverified publication types remain explicitly unknown.

Deduplication prevents multiple URLs for the same work from being counted as independent papers where a stable DOI/arXiv identity is available. It cannot infer every cross-domain paper identity when results expose no shared identifier.

## 6. Evidence relationships and source-page quote validation

Each source is given a PaPEER evidence ID:

- \`S1\`, \`S2\`, ... for active-session uploaded document evidence.
- \`W1\`, \`W2\`, ... for external web records.

The structured evidence relation can be:

| Relation | Meaning |
|---|---|
| \`original_source\` | Identifies the paper/passage making the original claim; it is not independent validation |
| \`supports\` | Directly supports the same proposition under materially comparable conditions |
| \`contradicts\` | Directly conflicts under materially comparable conditions |
| \`qualifies\` | Narrows the claim, adds boundary conditions or limits generalization |
| \`reproduces\` | Independent work reproduces the same finding |
| \`fails_to_reproduce\` | A replication or independent test does not reproduce the finding |
| \`unrelated\` | Topical overlap without a direct test of the proposition |

Directness is \`direct\`, \`indirect\` or \`background\`. Relevant evidence must map to one or more known subclaim IDs.

### The programmatic evidence gate

A model-proposed relationship is not enough to influence the final verdict. A record must satisfy all of these:

1. Its evidence ID exactly matches an evidence record returned by the pipeline.
2. Its proposed relation and directness are in the supported schema.
3. It maps to at least one subclaim ID extracted for this claim.
4. It includes a verbatim contiguous quote of 8–35 words.
5. That quote is present in the same record's extracted source-page text after normalization.
6. For external web results, Tavily must have returned raw extracted page content. A search snippet alone is a discovery record, not a verifiable primary passage.
7. If the source is the original paper itself (matched by exact title, explicit DOI/arXiv identifier or original-passage evidence ID), it is displayed as \`original_source\` and cannot count as independent confirmation.

An invalid source ID is discarded. An invented/non-verbatim quote is marked \`unverified\`; the model's proposed supporting/contradicting relationship and its explanatory prose are not accepted. A model result that does not map to a known subclaim cannot influence the verdict.

The quote check proves only that the excerpt exists in the returned text. It does not prove that the excerpt semantically entails the model's relationship label. Gemini still proposes the semantic relation; source quality, study comparability and interpretation must be inspected by the owner for high-impact claims. This is why the output includes the exact excerpt, source URL and study/source metadata rather than presenting an opaque score.

## 7. Verdict rules

The public verdict codes are:

| Verdict | Deterministic rule |
|---|---|
| \`supported\` | At least one quote-verified, direct supporting/reproducing relationship and no direct contradiction/qualification |
| \`contradicted\` | At least one quote-verified, direct contradicting/fails-to-reproduce relationship and no direct support/qualification |
| \`partially_supported\` | Direct evidence is mixed, or direct evidence qualifies the original claim, or compound subclaims have materially different/incomplete outcomes |
| \`inconclusive\` | No quote-verified direct evidence mapped to a known subclaim |

Original-source passages, unrelated records, snippets without raw page content, indirect/background sources and unverified quotes do not count as direct evidence.

For compound claims, each subclaim receives a separate outcome; the overall verdict is conservative. A mixture of supported and contradicted/inconclusive subclaims is reported as partially supported, and the component outcomes remain visible so the combined label does not conceal the difference.

**No-result rule:** an empty Tavily result set, missing raw page content, provider error, failed extraction, missing Qdrant collection or lack of a newer paper never establishes that the original finding remains true. The verdict remains inconclusive unless direct quote-verified evidence is available.

## 8. Answer, audit and checkpoint behavior

The final answer is deterministic formatting from the verifier state; it does not invoke a third Gemini generation call. It includes:

1. The extracted claim and retained scope fields.
2. Whether the exact original passage was found in the active session's uploaded material.
3. Subclaim outcomes.
4. Evidence matrix with source IDs, relationship, directness, source type/date, exact accepted quotation and URL.
5. Search coverage (Qdrant status, Tavily query attempts/successes, result counts and number of records with raw page content).
6. Explicit limits and the fact that the search is not exhaustive.

The existing citation manifest/source-map mechanism is reused. Discovery-only records can still be shown, but are labelled as search records rather than assessed evidence.

The per-turn graph audit adds:

- \`claim_verdict_code\`
- \`claim_scope\`
- \`claim_subclaim_outcomes\`
- bounded \`claim_evidence_matrix\` metadata and quote fields
- \`claim_coverage\`
- existing \`verification_queries\` and \`verification_trace\`

Full Tavily raw page text and full Qdrant passage text are not persisted in the LangGraph checkpoint. Compact source IDs, metadata, summaries and short verified excerpts are retained for inspection. The application initializes claim-verification fields on every new turn to prevent a previous turn's matrix/verdict from carrying into the next query.

The existing \`verify_claim\` route still emits progress status events and then the completed formatted answer through the existing custom-event streaming path. No changes are intended to the core streaming transport, checkpoint connection or session/thread IDs.

## 9. Regression coverage

New \`tests/test_claim_verification.py\` is intended to cover:

- original-source Qdrant lookup scoped to the active session;
- a second focused lookup after claim extraction;
- no Qdrant call or collection creation when the collection is missing;
- four focused Tavily Basic calls and raw-content request parameters;
- DOI/arXiv mirror deduplication without extracting a cited DOI from arbitrary page body text;
- exact scope field retention and subclaim extraction;
- source ID validation, subclaim ID validation and 8–35 word exact quote checks;
- snippets without raw extracted content cannot affect the verdict;
- invalid quotes cannot change the verdict or retain model-proposed explanatory prose;
- support and contradiction produce a partially supported result;
- empty searches, query failures and extraction failure remain inconclusive;
- the original paper cannot count as its own independent confirmation.

Existing \`tests/test_rag_graph.py\` and \`tests/test_main_chat_streaming.py\` also cover the graph wrapper, citations/source-map mapping, graph audit and the unchanged claim-verification display path.

CI compilation and the full test suite are still required. A passing mocked suite does not prove that the live Gemini/Tavily/Qdrant integration returns accurate science.

## 10. Owner local acceptance plan

After the feature branch is ready and its CI passes:

1. Inspect \`git status --short --branch\` in \`C:\PaPEER\rag-papeer-project-main\`. Do not overwrite tracked or untracked local changes.
2. Fetch and check out the feature branch using the safe commands supplied in the handoff. Do not switch away from or delete existing data folders.
3. Run \`uv run --no-sync pytest -q tests/\`.
4. Start the normal Streamlit application with the existing \`.env\`, Qdrant cluster, active session IDs and already indexed documents. Do not re-upload files.
5. Test at least four known claims:
   - a claim with a known independent supporting/reproducing passage;
   - a claim with a known direct contradictory/failure-to-reproduce passage;
   - a claim with a known qualification/boundary condition;
   - a claim for which returned records are unrelated, unavailable or too weak to assess.
6. For each case inspect the actual Graph State fields: \`claim_scope\`, \`claim_evidence_matrix\`, \`claim_subclaim_outcomes\`, \`claim_coverage\`, \`verification_trace\`, \`citation_manifest\` and \`turn_audit\`.
7. Click/open or manually inspect each source URL. Confirm its exact quoted passage, source identity, publication version/status, study type and comparison conditions. Confirm that the original paper is not treated as independent reproduction.
8. Confirm an empty search remains inconclusive; source records are not mixed across chats; prior SQLite/checkpoint/session and Qdrant contents remain intact; response latency is acceptable.

Only after the owner accepts these live results should a PR be merged. Until then keep all changes on \`feature/claim-verification-redesign\` and leave \`main\` untouched.

## 11. Known limitations to keep visible

- Tavily search is not exhaustive. Four focused Basic searches and a bounded ten-source set cannot prove that no relevant publication exists.
- Tavily-reported dates/source metadata may be missing or inaccurate; inspect original publisher/venue records when the publication date or review status matters.
- Raw content may be unavailable, truncated or extracted imperfectly. The system must respond inconclusively rather than treating snippets as direct evidence.
- Exact quote validation is a lexical provenance check, not a complete semantic-entailment proof. A valid quote can still be misinterpreted.
- The original paper may not be indexed in the active Qdrant session or returned by Tavily; in that case original-source identification is incomplete.
- DOI/arXiv/URL normalization catches common mirrors, but distinct URLs without a shared identifier can still represent the same work.
- The verdict rules are intentionally conservative and are not a substitute for domain-expert review, especially where study populations, metrics, protocols or model versions differ.
- This feature is not a medical/legal/financial claim validator and must not be presented as one.
