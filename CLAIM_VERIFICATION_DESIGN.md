# PaPEER — Claim Verification Redesign (Task 3)

**Status:** Merged into main through [PR #10](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/10) on 15 December 2026. Squash merge commit: 0f47ceab97cdf75952b336cba38e5bb7f3fe97b1. Reconciled PR CI [run #250](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49490091117) passed **138 tests, 2 warnings**; post-merge main CI [run #251](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49490305508) also passed **138 tests, 2 warnings**. The owner subsequently confirmed **138 local tests passed** after synchronizing main.

**Development branch (historical):** feature/claim-verification-redesign  
**Base used during development:** Task 2 merge commit 28d7c7006bd1c588cad143c1a75cad101abd98a9  
**Current baseline:** The implementation described below is merged into main. Do not treat the historical feature branch or its earlier acceptance instructions as the active baseline.

The live GPT-4 / Uniform Bar Examination acceptance result remained **Inconclusive**. The merged safeguards blocked a scaled-score/percentile mismatch and excluded institutional news/press pages from primary-study verdict evidence. Exact original-passage traceability and accepted quotation assessments for the requested Katz/Martínez studies were still incomplete. This document preserves the implementation and dated diagnostics; it does not claim the live research comparison was conclusive.

> **Current main extension (PR #15):** The Task 3 implementation below remains the base claim-verification design. PR #15 subsequently added deterministic named-scope, numeric, unit, polarity and comparison-direction checks, plus a second structured semantic audit for every unique source/subclaim pair that could influence the verdict. A pair only remains verdict-eligible when the second pass confirms it; rejected, uncertain, incomplete or unavailable audits are excluded. Audit status and confirmed/excluded counts are included in the result. The second pass uses the existing Gemini model family at a different configured reasoning level; it is not an independent model or independent source. PR #15 code merge commit is `465579160a862d892c38acb0cb54e9520cecd161`; post-merge CI #49568406577 passed 181 tests (2 warnings). Subsequent documentation-only commits were added directly to remote `main`. See [HALLUCINATION_CONTROL.md](HALLUCINATION_CONTROL.md) for details and current live acceptance state.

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

## 9. Regression coverage

New `tests/test_claim_verification.py` is intended to cover:

- original-source Qdrant lookup scoped to the active session;
- a second focused lookup after claim extraction;
- no Qdrant call or collection creation when the collection is missing;
- four focused Tavily Basic calls and raw-content request parameters;
- DOI/arXiv mirror deduplication without extracting a cited DOI from arbitrary page body text;
- exact scope field retention, numerical-anchor checks for claims paraphrased from the original excerpt, generic instruction rejection and duplicate-safe sequential subclaim IDs;
- fair distribution of the ten-source result budget across the four search categories and fair allocation of assessment context between active-session documents and later web evidence;
- original-paper title/DOI/arXiv identity matching, including an unconfirmed-candidate state when a secondary document contains the same quotation;
- source ID validation, subclaim ID validation and 8–35 word exact quote checks;
- one source can support a subclaim and contradict/qualify a different subclaim in the same compound claim;
- identical duplicate source/subclaim assessments are collapsed, while conflicting classifications for the same source/subclaim are marked ambiguous and excluded;
- snippets without raw extracted content cannot affect the verdict;
- invalid quotes cannot change the verdict or retain model-proposed explanatory prose; subclaim summaries are deterministic;
- support and contradiction produce a partially supported result;
- empty searches, query failures and extraction failure remain inconclusive;
- publisher-domain classification uses exact host boundaries, and source mirror counts remain accurate when snippet previews are capped;
- claim-verification router prompt includes direct verify/test/challenge requests, not only the phrase "still valid";
- the original paper cannot count as its own independent confirmation.

Existing `tests/test_rag_graph.py` and `tests/test_main_chat_streaming.py` also cover the graph wrapper, citations/source-map mapping, graph audit and the unchanged claim-verification display path.

GitHub Actions run [#175](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49366780351) passed **111 tests, 2 warnings**, including the three new source/subclaim-assessment regressions, Python compilation, parser import smoke checks and the full mocked suite. This supersedes the earlier 97-test run #153. The test suite does not exercise the owner's live Gemini/Tavily/Qdrant accounts. Owner local and live validation is still required before merge.

## 10. Historical owner local acceptance plan (superseded)

After the feature branch is ready and its CI passes:

1. Inspect `git status --short --branch` in `C:\PaPEER\rag-papeer-project-main`. Do not overwrite tracked or untracked local changes.
2. Fetch and check out the feature branch using the safe commands supplied in the handoff. Do not switch away from or delete existing data folders.
3. Run `uv run --no-sync pytest -q tests/`.
4. Start the normal Streamlit application with the existing `.env`, Qdrant cluster, active session IDs and already indexed documents. Do not re-upload files.
5. Test at least four known claims:
   - a claim with a known independent supporting/reproducing passage;
   - a claim with a known direct contradictory/failure-to-reproduce passage;
   - a claim with a known qualification/boundary condition;
   - a claim for which returned records are unrelated, unavailable or too weak to assess.
6. For each case inspect the actual Graph State fields: `claim_scope`, `claim_evidence_matrix`, `claim_subclaim_outcomes`, `claim_coverage`, `verification_trace`, `citation_manifest` and `turn_audit`.
7. Click/open or manually inspect each source URL. Confirm its exact quoted passage, source identity, publication version/status, study type and comparison conditions. Confirm that the original paper is not treated as independent reproduction.
8. Confirm an empty search remains inconclusive; source records are not mixed across chats; prior SQLite/checkpoint/session and Qdrant contents remain intact; response latency is acceptable.

Only after the owner accepts these live results should a PR be merged. Until then keep all changes on `feature/claim-verification-redesign` and leave `main` untouched.

## 11. Known limitations to keep visible

- Tavily search is not exhaustive. Four focused Basic searches and a bounded ten-source set cannot prove that no relevant publication exists.
- Tavily-reported dates/source metadata may be missing or inaccurate; inspect original publisher/venue records when the publication date or review status matters.
- Raw content may be unavailable, truncated or extracted imperfectly. The system must respond inconclusively rather than treating snippets as direct evidence.
- Exact quote validation is a lexical provenance check, not a complete semantic-entailment proof. A valid quote can still be misinterpreted.
- The original paper may not be indexed in the active Qdrant session or returned by Tavily; in that case original-source identification is incomplete.
- DOI/arXiv/URL normalization catches common mirrors, but distinct URLs without a shared identifier can still represent the same work.
- The verdict rules are intentionally conservative and are not a substitute for domain-expert review, especially where study populations, metrics, protocols or model versions differ.
- This feature is not a medical/legal/financial claim validator and must not be presented as one.


## 12. Output-driven retrieval and claim-discovery refinement (15 December 2026)

### Observed failures in the five owner acceptance outputs

The first and third verification requests returned "No testable claim could be extracted" and performed zero Tavily searches, despite the active session containing the referenced research paper. These were interrogative or paper-level discovery questions: the request asked the verifier to identify the paper proposition that should be tested, rather than restating that proposition as a declarative sentence.

The second request extracted the original DKGE efficiency claim and completed four Tavily Basic calls, but the returned external source set was dominated by copies/records of the same original work (arXiv, publisher and institutional portal records). Those records correctly could not count as independent validation. The one distinct later-work result did not provide eligible, quote-verifiable primary-study evidence.

The fourth request extracted a GPT-4 factuality claim, but its evidence matrix contained multiple uploaded chunks/copies of the same original technical report and external mirrors/secondary commentary. The output correctly remained inconclusive because it found zero eligible direct primary-study evidence, but retrieval did not provide enough distinct independent studies to answer the requested comparison.

The fifth Meridian manual question was answered correctly from the uploaded circular and earlier policy section. The ordinary document-retrieval path was not changed in this iteration.

### Focused changes made on the feature branch

1. **Source-scoped original-paper retrieval.** When the verification question explicitly names an arXiv identifier or exact uploaded paper title, the initial Qdrant pass resolves that identifier to one active-session document title and uses the existing `source_title` exact post-filter. The focused second Qdrant pass also resolves the extracted paper title back to the exact uploaded metadata title. Both passes reuse the existing collection; no collection or point writes are introduced.
2. **Interrogative claim discovery.** The extraction prompt now explicitly treats questions such as independent-reproduction checks, challenges and requests to verify a paper's main findings as valid claim-discovery requests. It must use the matching original-paper passage to formulate a grounded proposition and quote it. For broad "main findings" requests it selects a bounded, central and testable finding relevant to the question, rather than inventing a claim about the entire paper or silently combining unrelated results.
3. **Anchor-first Tavily queries.** The four existing Basic searches now prioritize the method/model, metric, dataset, baseline/comparator and the topic focus from the user's question. The original paper identifier is included in the original-source search. Long claims no longer lose critical scope merely because the builder truncates the first 125 characters.
4. **Original-mirror exclusion before the source cap.** External results that match the original paper by canonical DOI/arXiv identity or exact normalized title are removed before `MAX_CLAIM_SOURCES` is applied. The uploaded original paper remains available in the Qdrant document manifest; its web mirrors no longer consume slots intended for independent later research.

The iteration retains four Tavily Basic calls, the existing Gemini extraction and assessment calls, the exact-quotation gate, primary-study eligibility rules, the programmatic verdict logic, source/subclaim conflict handling, and the inconclusive fallback. It does not change ordinary retrieval, ingestion, streaming, citation repair, SQLite, session/thread isolation or Qdrant persistence.

5. **General source selection when no identifier is supplied.** If a user names an exact paper title or arXiv identifier, resolve it against the active chat's available document titles before Qdrant retrieval and use the existing exact `source_title` post-filter. If the query names a method/topic but not an identifier, rank the returned Qdrant document groups by topical token overlap with the question and select a source only when one candidate is clearly better. If the candidates are ambiguous or have no topical match, do not silently choose the first uploaded document. The selected source is then used for the extraction context and focused second retrieval pass.
6. **Conservative source-grounded extraction fallback.** If Gemini structured claim extraction fails or returns an ungrounded proposition, the verifier may select one verbatim result sentence from the uniquely selected uploaded source. For a topical question, the sentence must match at least one topic anchor and contain an empirical/result signal. For broad paper-level requests without topic anchors, it must come from an abstract/results/conclusion/experiment context and contain a reported value. The exact same sentence is stored as `claim_text` and `original_source_excerpt`, then passed through the existing deterministic scope validator. It never fabricates a paraphrase, invents a comparator or extracts from an ambiguous multi-document set. If no suitable sentence exists, the verifier remains inconclusive. This fallback adds no Gemini call and does not bypass quotation validation.
7. **Original-work mirror recognition.** Exact paper titles are normalized for known publisher/university portal suffixes (including ScienceDirect and institutional research portals) before comparing identities. Matching remains exact after normalization; fuzzy title similarity is not used.
8. **Retrieval trace clarity.** `verification_trace` now distinguishes an explicit title post-filter from query-relevance-based local post-filtering and reports both the applied filter and selected source title. This prevents the graph audit from describing a local post-filter as if Qdrant had received an explicit filter.

### Automated validation

GitHub Actions run [#181](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49378249131) passed **116 tests, 2 warnings**. This includes the original 111-test suite plus five additional focused cases. The workflow is mocked and does not validate the owner's live Gemini, Tavily or Qdrant service behavior.

### Required next check

The owner should pull this branch and repeat the same five acceptance questions. Compare the answers for: (a) whether Tests 1 and 3 now extract a source-grounded proposition and execute Tavily searches; (b) whether the DKGE and GPT-4 evidence sets contain distinct later studies rather than original-paper mirrors; (c) whether exact quotes are present in those sources; and (d) whether the Meridian answer remains correct. Do not weaken the quote or primary-study gates to force a non-inconclusive verdict. If the five live results do not materially improve, stop Task 3 after this iteration and move to the next planned improvement rather than adding another redesign cycle.


## 13. General-source-selection and extraction-resilience validation (15 December 2026)

### Why this was required

The owner's previous live test run was executed from local commit `88cb525`, before the later source-scoped query and extraction changes had been pulled. The local checkout was also in an unresolved merge state for three documentation files. Those results therefore did not test the newer remote feature code.

The same outputs still identified two general failure modes worth addressing:

- A paper-level interrogative request can fail structured extraction even when the original paper is uploaded. Previously this stopped the pipeline before Tavily discovery.
- When multiple papers and manuals are uploaded, an unscoped Qdrant result set can mix unrelated document chunks. Explicit arXiv IDs were handled, but method/topic-only questions needed general source selection too.
- Publisher and university repository records can represent the original paper without sharing its DOI/arXiv URL or exact title string. These mirrors could consume the external evidence budget.

### Additional general safeguards

- Query/topic-based document selection ranks source groups against the user's meaningful topic terms. It selects only a uniquely best candidate and refuses an ambiguous or irrelevant single top-k candidate when several documents are uploaded.
- A conservative local fallback can copy a relevant result sentence from the selected original source if Gemini extraction fails. It is passed through the existing scope validator and does not create a paraphrased or invented claim.
- Generic confirmation/comparison wording (for example, "what do subsequent studies confirm?") is excluded from topical matching so the fallback can still work for broad research questions.
- Publisher and institutional mirror suffixes are normalized before exact title comparison. The comparison remains deterministic and does not use fuzzy title similarity.
- Retrieval audit entries explicitly state whether a title was filtered at Qdrant search time or inferred from returned candidates and post-filtered locally.

### Automated validation

GitHub Actions run [#192](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49384198159) passed **121 tests, 2 warnings**. The latest test cases verify source ranking with several uploaded documents, rejection of ambiguous matches, fallback after a mocked extraction-provider failure, preservation of the verbatim source sentence, broad interrogative fallback, publisher/university mirror removal and retrieval trace semantics.

This remains mocked CI. Live acceptance against the owner's Gemini, Tavily and Qdrant accounts is still required. The local Windows checkout has not yet been safely synchronized because the screenshot showed unresolved merge conflicts in three documentation files. Do not run `git pull`, `git reset` or `git clean` until those conflicts have been backed up and the current merge/rebase state has been identified.

## 14. Named-study discovery and duplicate-source consolidation (15 December 2026)

### Observed problem

The GPT-4 test showed ten separate evidence-matrix rows for different chunks/pages of the same uploaded technical report. These are useful locations, but not ten independent sources. The answer retrieved a Martínez repository record but did not retrieve/assess the explicitly named Katz et al. study. Different URLs for the same Martínez study (MIT DSpace, Institute for Law & AI, SSRN) also risked being counted separately.

### Changes implemented

1. One uploaded paper is now one claim-verification source record. Evidence from its retrieved pages/chunks is consolidated by stable identity (DOI/arXiv, canonical source URL, or file identity). All original citation IDs, page/section locations and chunk indexes are retained in source_locations, source_pages, source_sections and source_citation_ids. The source map displays the paper once while preserving its page provenance.
2. External copies of the same named study are consolidated. Canonical DOI/arXiv identities take priority; otherwise sufficiently distinctive exact normalized titles are used across different URLs. Known repository, publisher and SSRN author-byline suffixes are normalized. This is exact matching, not fuzzy title similarity. Contributing URLs remain attached to the consolidated record.
3. Quoted study titles and preceding author names are extracted from the question and carried into the claim scope, assessment prompt and coverage. The prompt asks the assessment model to consider named works separately, not to treat repository copies as independent studies, and to say when a named work was not retrieved/assessed.
4. The four existing Tavily Basic calls are retained. When several named studies are provided, separate targets are assigned to the independent-reproduction and critical/qualifying searches; the subsequent-work search contains all targets. No additional call or provider is introduced.
5. The final answer distinguishes named studies included in the search plan from studies actually retrieved or assessed. Being named in a query is not evidence that the study was inspected.
6. Source-level deduplication does not collapse distinct source/subclaim relationships. One study may support C1 and contradict C2. Identical duplicate assessments for the same source/subclaim are deduplicated; conflicting classifications for the same pair remain ambiguous and excluded.

### Automated validation

GitHub Actions run [#205](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49471673706) passed **126 tests, 2 warnings** at 0a0b09bd246437f8b2ab67b6a530a5607c01a198. Mocked tests cover named-study extraction, separate search slots, assessment/coverage wiring, cross-URL copies of one study, one source record for multiple uploaded pages, and preservation of page locations in the source map.

CI does not guarantee Tavily will return every named paper in a live run. Live acceptance must confirm whether Katz and Martínez are retrieved, whether their quotations are verifiable against source-page content, and whether each is assessed independently. Never count a search target as a retrieved source.

### Local acceptance boundary

The Windows checkout previously showed an unfinished merge with three documentation files marked UU, and its HEAD was older than the remote feature branch. Back up those files and safely abort the unfinished merge before pulling. Preserve .env, session/checkpoint/ingestion SQLite files and WAL/SHM, caches, assets, session/thread IDs and all Qdrant collections. Do not use git reset --hard or git clean. Run the full local suite and repeat the same GPT-4 bar-exam question. Merge Task 3 only after local behavior and evidence are accepted.
## 15. Final named-evidence discovery and provenance pass (15 December 2026)

### Remaining failure mode

A live GPT-4 bar-exam answer could produce a partially supported verdict from one eligible Martínez assessment while the explicitly named Katz study appeared only as a Google Books catalogue entry. The answer did not clearly distinguish a named search target, a catalogue hit, a page with extracted text, a quote-verified assessment and evidence that actually qualified for the verdict. Copies of one study could also arrive via different URLs or title bylines, and the preferred citation URL could be a short catalogue link even when another alias supplied the page text.

### Final changes

1. **Exact named-study discovery queries.** Quoted study titles and parsed author names are now quoted separately in the relevant query. The existing four Tavily Basic calls are retained. The targeted searches include full-text intent terms such as PDF, author manuscript, working paper, DOI and published article. This improves query precision without adding a search/API call or hardcoding Katz, Martínez or a particular user's documents.
2. **Prioritize requested studies before the source cap.** Results that exactly match a named study title are ranked before unrelated results are truncated to the existing source limit. Within named-study matches, a result with extracted page text is preferred over a catalogue/video/secondary record. A catalogue hit remains visible as a discovery record but cannot become quote-verified evidence without page text.
3. **Consolidate repository and DOI aliases safely.** Repository bylines are normalized for institutional `.edu`, `.ac.uk`, `.edu.au`, SSRN, DSpace and scholarship/repository hosts. Same-title records can be linked across a DOI URL and a repository URL when there is one exact normalized-title match and no conflicting explicit DOI/arXiv identity. If two different explicit DOI/arXiv identifiers conflict, the records remain separate. This avoids both duplicate counting and unsafe fuzzy merges.
4. **Exclude original-paper repository mirrors consistently.** The original-paper identity check now uses the repository-aware title normalizer, so a byline or institutional title suffix cannot cause a copy of the original paper to be counted as later independent research.
5. **Per-named-study coverage.** The verifier records each requested study separately with one of these states: not found; search/catalogue record only without page text; page text retrieved but no quote-verified assessment; quotation verified but not verdict-eligible; or assessed with quote-verified verdict-eligible evidence. The formatted answer displays these states and matched record titles. A study included in a search plan is never described as retrieved or assessed solely because it was named by the user.
6. **Citation URL provenance.** When multiple aliases are consolidated, the preferred link now comes from a URL that actually supplied extracted page text, when available. DOI/arXiv preference is applied within those content-bearing URLs. All returned aliases remain attached to the source record.
7. **Retain evidence safeguards.** The four-call Tavily Basic budget, exact 8–35-word quotation gate, directness check, primary-study eligibility rules, source/subclaim conflict handling and inconclusive fallback are unchanged. Distinct studies with conflicting explicit identifiers are not merged. The verdict is still derived from validated evidence, not search ranking or a named-target match.

### Automated validation

GitHub Actions run [#218](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49475776524) passed **131 tests, 2 warnings** at `a96382c8f3d1a1ca5d7c08e04ca407f71f0324f1`. Regression coverage includes exact author/title query construction, prioritization of named full-text results over catalogue-only records, repository author-byline normalization, DOI/repository alias consolidation, refusal to merge conflicting explicit identifiers, per-named-study coverage states, original-paper mirror exclusion, and citation URL selection from the page that supplied raw text.

### Remaining limitation and acceptance

This is still discovery with Tavily Basic, not a guarantee that every named paper will be returned. If a named work is not found or only a catalogue record is returned, the answer must state that explicitly and must not pretend to have assessed it. Live acceptance must repeat the same GPT-4 question against the current feature head and verify that Katz and Martínez each receive an honest status, that page text and exact quotations are present where claimed, that the same study appears once, and that source-map URLs open the content-bearing version.

No changes were made to ordinary retrieval, document ingestion, main-chat streaming, Qdrant collections/vectors, SQLite sessions/checkpoints, or user credentials. At this point in the dated branch history, the feature had not yet merged. That historical gate was later completed through PR #10; see Section 19.



## 16. Final metric-alignment and named-study safeguards (2026-12-15)

### Root cause reproduced

The GPT-4 Uniform Bar Examination failure showed that exact quotation provenance alone was insufficient. The previous assessment could accept the model's `supports` label when the quoted passage said that GPT-4 scored approximately 297 scaled points, even though the subclaim being assessed was that GPT-4 achieved approximately the 90th percentile. The same source/quotation was also rendered as separate rows for separate subclaims, making one study appear to be multiple evidence records. The result could therefore overstate what the retrieved evidence established.

### Implemented safeguards

1. **Claim-metric alignment before verdict eligibility**
   - The pipeline identifies a known metric family only when the claim/subclaim itself asserts that metric.
   - For percentile/rank subclaims, the exact selected evidence quotation must explicitly state a percentile/rank or an equivalent top/bottom proportion. A scaled score, point total or passing-threshold comparison alone is not percentile evidence.
   - A supporting/reproducing quotation must match the asserted numeric percentile. A different stated percentile cannot be accepted as support. A directly quoted different percentile may still be assessed as contradictory or qualifying evidence under the existing relationship rules.
   - A separate factual subclaim such as whether GPT-4 was evaluated on the UBE is not incorrectly treated as a percentile subclaim.
   - The same rule is included in the assessment prompt; the final deterministic eligibility check remains authoritative.

2. **Requested-study coverage gates the final comparison**
   - Named-study coverage is evaluated against the core metric-bearing subclaim, not against incidental facts elsewhere in the same source.
   - If the user explicitly requests named studies for comparison and any such work is not assessed with quote-verified, verdict-eligible evidence for the asserted metric, the overall result is forced to **Inconclusive** with the affected study named in a verdict-limitation explanation.
   - Search targeting, a title match, a retrieved page, or a catalogue record is not described as an assessed finding.

3. **Population and scoring-method context is source-verified**
   - The assessment schema now supports optional `population_excerpt` and `methodology_excerpt` fields.
   - Each displayed context excerpt must be an exact contiguous 8–60 word passage from that same source's retrieved page text. Missing context remains blank; it is not inferred from a title, snippet or another paper.
   - The answer displays these excerpts as population/test-taker and evaluation/grading context, so differences between studies are visible only when the underlying passage supports them.

4. **Source-level evidence is no longer duplicated in the answer**
   - The answer formatter groups assessments by the actual evidence/source ID and renders a study once, with separate subclaim relationships and eligibility decisions underneath.
   - Repeated identical quotations are shown once per study. Source URLs are shown once per grouped source.
   - Evidence records now preserve whether extracted source-page text was available, separately from whether a specific quotation passed verification.

### Regression coverage

The added tests cover:
- a 297-point scaled-score quotation being ineligible for a 90th-percentile subclaim while remaining available for a distinct exam-participation subclaim;
- an explicit 90th-percentile quotation and the equivalent top-10% formulation;
- rejection of a different percentile as support for the asserted percentile;
- named Katz evidence that is quote-verified but metric-ineligible, alongside a Martínez page that has text but no accepted quote assessment, producing an inconclusive overall result;
- source-verified population/methodology context and one grouped source entry across multiple subclaims.

### Automated validation and acceptance

GitHub Actions run [#235](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49480726495) passed **134 tests, 2 warnings**. The tested code/test head was `98b39ba9079388044b101b889f218ab5dff178d5`.

This CI validates deterministic code paths and mocked integrations; it does **not** validate the user's live Gemini/Tavily keys, live source availability, or active Qdrant session. Live acceptance remains necessary. Re-run the same GPT-4 question on the feature branch and verify that:
- Katz's 297-point quote is not counted as evidence for the 90th-percentile subclaim;
- Martínez is either assessed from an exact source-page quotation or explicitly shown as retrieved-but-not-assessed / not verdict-eligible;
- the overall answer remains Inconclusive if the explicitly requested study comparison is incomplete;
- population and grading-method details appear only as exact source quotations when returned;
- Katz and Martínez each appear once in the evidence matrix, with their subclaim decisions and source URLs traceable.

**Limitations:** The percentile guard intentionally prefers an inconclusive result over deriving a percentile from a scaled score without an explicit rank/proportion statement. It does not estimate a percentile from a score alone. Deriving a percentile from a full score distribution would require a separately validated calculation with a comparable test-taker cohort and compatible grading assumptions.

No changes were made to `main`, the document-ingestion pipeline, ordinary retrieval, Qdrant collections/vectors, SQLite session/checkpoint data, caches, or user credentials. This describes the feature-branch state at the time of this dated section; the work was subsequently merged through PR #10, as recorded in Section 19.


### Final core-metric verdict aggregation refinement

A further regression check found that an overall compound-claim verdict could still be influenced by an ancillary subclaim such as "the model was evaluated on this exam", even when the actual metric-bearing subclaim (for example, the percentile assertion) had no eligible evidence. The aggregate verdict now focuses on subclaims that assert the extracted metric and retains explicit baseline/comparator components that form part of the same metric comparison. Context-only facts cannot lift an inconclusive metric result; comparator evidence is not discarded.

Regression coverage verifies that (a) a supported exam-participation side fact does not turn an inconclusive percentile assertion into a partially supported overall claim, (b) a contradicted core percentile component remains contradicted, and (c) the existing mixed-support/baseline-comparison tests retain their expected partially supported outcome.

Latest GitHub Actions run [#238](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49481833357) passed **135 tests, 2 warnings** at code/test head `33b8af5f40ecd96386c22ea03589188bc40cc83c`. This is the latest full code/test validation. The subsequent documentation-only update does not change the tested code or tests.


## 17. Live UBE acceptance diagnosis and fallback metric correction (15 December 2026)

### Live failure observed

The first live test used the existing GPT-4 Technical Report session and the exact UBE question. The run completed all four Tavily Basic searches and retrieved ten unique web records. However, structured claim extraction failed with `GoogleAPIError`, so the verifier used its conservative source-sentence fallback and extracted the original wording:

> Notably, it passes a simulated version of the Uniform Bar Examination with a score in the top 10% of test takers (Table 1, Figure 4).

The fallback correctly preserved the exact source sentence, but did not supply a structured `metric` field. The earlier `_metric_family` detector also required the literal word `percentile` in the subclaim. It therefore failed to recognize the equivalent rank formulation `top 10% of test takers`. As a result, Katz et al.'s verbatim 297-point scaled-score quotation was accepted as supporting/reproducing evidence for the combined top-10% proposition.

The overall answer was **Inconclusive** because the explicitly requested Martínez study had page text but no accepted quote-verified assessment. That named-study completeness gate worked, but it masked an incorrect **C1 — Supported** subclaim. This live output was not acceptable.

### Correction implemented

- `_metric_family` now detects percentile/rank semantics directly from the subclaim wording, including `top X%`, `top X percent`, `top decile`, `top tenth` and `top quintile`.
- The rank/percentile detector no longer requires a structured metric field when the subclaim itself expresses the metric. It also handles a broader structured label such as `score` when the actual subclaim is explicitly a rank claim.
- The existing metric evidence gate then rejects a scaled-score quotation that contains no percentile/rank statement. The rank subclaim is also retained as a core metric subclaim for deterministic overall-verdict aggregation.
- A compatible explicit percentile quotation can still pass; for example, a top-10% claim can align with an explicit 90th-percentile quotation. The existing numeric percentile mismatch guard remains in place.

### Regression coverage and validation

Two additional tests were added:
1. A focused metric-alignment test verifies top-10% detection when the structured metric is absent or broadly labelled as score, rejects a 297-point quotation, and accepts an equivalent 90th-percentile quotation.
2. An integration regression reproduces the live fallback path: structured extraction fails, the original top-10% sentence is recovered from Qdrant, and a Katz 297-point quotation is offered as support. The expected result is quote provenance verified but **not verdict-eligible**, C1 **Inconclusive**, and zero verdict-eligible Katz evidence for that subclaim.

GitHub Actions run [#242](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49484736460) passed **137 tests, 2 warnings** at code/test head `2619d92dd3f7a73adb650fc0a08bdfd930b02907`. Compile, Qdrant SDK and parser smoke checks also passed.

### Remaining live acceptance

After pulling this corrected feature head, repeat the same UBE question. Confirm:
- The Katz 297-point quotation remains quote-verified for provenance but is not verdict-eligible for the top-10% claim.
- C1 is not labelled Supported on the basis of that quotation.
- Martínez is assessed from an exact quotation in source-page text, or is explicitly reported as retrieved but not assessed / not verdict-eligible.
- If the explicitly requested Martínez study remains unassessed, the overall comparison stays Inconclusive and clearly explains why.
- Population and grading-method comparisons are displayed only when supported by exact source quotations.

This CI run is automated/mocked validation. It does not validate the owner's live Gemini/Tavily credentials or guarantee live source availability. The original semantic-entailment, study-comparability and search-exhaustiveness limitations remain. `main`, Qdrant data, SQLite session/checkpoint data, ingestion, ordinary retrieval and credentials remain unchanged.


## 18. Institutional news/press-release eligibility safeguard (15 December 2026)

### Live defect observed

The follow-up GPT-4 / Uniform Bar Examination live run no longer counted the 297-point Katz quotation for the top-10%/percentile claim. However, it marked C1 Supported using W6, the Illinois Institute of Technology page `https://www.iit.edu/news/gpt-4-passes-bar-exam`. The exact quotation explicitly stated that GPT-4's score was good enough to place in the 90th percentile, so it passed the metric-alignment and exact-quotation checks.

Inspection of the actual URL and page showed that W6 is a dated institutional news announcement that reports a finding attributed to a paper co-authored by Katz; it is not the underlying empirical paper. The existing `_publication_source_type` classified every `.edu` page as an institutional repository record, and `_detect_secondary_source` only recognized review/survey titles and abstracts. Consequently, the model's `experimental` label could leave a news release eligible for a primary-study verdict.

### Correction implemented

- `_publication_source_type` now checks exact URL path segments for `news`, `newsroom`, `press`, `press-release(s)`, `media`, `media-release` and `news-and-events` before the generic institutional-domain rule. Such records are explicitly labelled institutional news/press releases and secondary summaries.
- `_detect_secondary_source` accepts the source URL and independently identifies the same news/press path categories as `secondary_summary`. This overrides an incorrect model-proposed study design such as `experimental`.
- Secondary summaries remain in the evidence matrix for traceability and context, and their quotations can remain provenance-verified, but they cannot be verdict-eligible primary evidence.
- The eligibility explanation now describes secondary material generically rather than referring only to reviews/surveys.

### Regression and validation

A regression uses the exact W6 title and URL, the explicit 90th-percentile quote and a model-proposed `experimental` study design. It verifies the source is classified as `secondary_summary`, the quote remains verified, the record is not verdict-eligible and it cannot create a Supported result.

GitHub Actions run [#247](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49487191487) passed **138 tests, 2 warnings** at code/test head `586d7c098b4d3e37d17de1e0106601c2e6fbf888`.

### Remaining live acceptance findings

In the owner's latest live result:
- The 297-point quotation was no longer counted as percentile evidence.
- The output identified the claim metric as percentile.
- Martínez still had page text but no accepted verbatim quotation assessment; the explicit named-study gate therefore kept the overall verdict Inconclusive.
- The uploaded GPT-4 report was identity-matched in Qdrant, but the latest run did not verify the exact original claim passage in the active-session result set.
- W6 must now be retained as secondary context, not counted as primary evidence, even though its passage explicitly reports the 90th percentile.

After pulling this correction, repeat the same UBE question and check the W6 classification, Katz eligibility, exact original-source passage retrieval and Martínez assessment. Do not mark the comparison complete while Martínez remains unassessed or the original-source passage is not traceable. This automated test run uses mocked source results; it does not validate live Gemini/Tavily source coverage.


## 19. Merge status and current acceptance boundary (15 December 2026)

Task 3 is merged into main through PR #10 at 0f47ceab97cdf75952b336cba38e5bb7f3fe97b1. The detailed implementation in backend/claim_verification.py, schemas in backend/models.py and LangGraph integration in backend/rag_graph.py are now the mainline baseline.

The merged implementation includes:
- Read-only candidate original-source retrieval from the active session's existing Qdrant collection; a missing collection is not created.
- Conservative claim scope and subclaim extraction, with grounded fallback behaviour.
- Four focused Tavily Basic searches covering the original claim, independent reproduction, contradictory/qualifying evidence and subsequent work.
- DOI/arXiv/canonical URL source identity grouping and duplicate-source consolidation.
- Exact contiguous 8–35-word quotation validation against the same source's extracted page text before an assessment can affect a verdict.
- Source/subclaim evidence matrices, requested-study discovery/assessment coverage, and deterministic subclaim/overall verdicts.
- Metric alignment for percentile/rank claims, including top-X-percent wording when structured extraction falls back; a scaled-score quotation alone cannot prove a percentile.
- Institutional news/press-release URL classification as secondary summaries, so those pages can remain visible for context/traceability without deciding a primary-study verdict.
- Citation-manifest and per-turn audit integration.

### Validation record

- Reconciled PR CI [run #250](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49490091117): 138 passed, 2 warnings.
- Post-merge main CI [run #251](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/actions/runs/49490305508): 138 passed, 2 warnings.
- Owner-reported local run after syncing main: 138 passed.

### Live acceptance boundary

The latest live UBE result remained Inconclusive because the exact original passage was not verified in the active session's Qdrant result set and requested Katz/Martínez studies did not receive accepted quote-verified assessments. The fixes addressed two specific false-positive risks; they did not establish that the research comparison was complete.

An exact quote check establishes provenance in the returned source text, not semantic entailment, population/method comparability or independent replication. Tavily discovery is not exhaustive. Missing results, failed searches, missing page text and missing named-study assessments must remain visible as uncertainty, not be interpreted as support for the original claim.

### How to read the earlier sections

Sections 1–18 retain the dated design, diagnosis, regression and live-test history. Any old instruction to pull the feature branch, complete pre-merge acceptance or keep main unchanged describes the historical development gate and is superseded by this merge record. Continue new work from the latest main on a newly agreed, focused branch; do not reapply the old Task 3 branch.


---

## PR #15 supplement — deterministic scope checks and second semantic audit

This section records the later claim-verification hardening merged through [PR #15](https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/pull/15). It supplements, rather than replaces, the original Task 3 design above.

### Deterministic source/subclaim anchors

Before an assessment can enter the verdict-candidate set, PaPEER additionally checks that the exact quoted passage preserves the subclaim's named-scope anchors and measurement units. Supporting relationships must preserve the claimed numeric values, polarity and comparison direction. Contradiction relationships may be supported by an opposite direction/polarity or a different numeric magnitude, but the second semantic audit must still confirm that the source is testing a comparable proposition. These guards are conservative screens, not complete natural-language entailment proofs.

### Second semantic audit

After the first structured assessment and the existing deterministic provenance/quote/metric/scope/directness/primary-study checks, PaPEER builds one audit candidate for each unique `evidence_id::subclaim_id` pair that could influence a verdict.

The second structured pass receives the original subclaim, source title, exact quote, proposed relationship and study-design metadata. It must return exactly one status per expected pair:

- `confirmed`: the quoted passage entails the proposed relationship under the stated scope;
- `rejected`: the quote does not substantiate that relationship;
- `uncertain`: comparability or entailment remains unclear.

The audit is complete only when `all_pairs_reviewed=true`, every expected pair ID is returned once, and no missing, duplicate or unexpected IDs exist. Only confirmed pairs remain eligible. Rejected/uncertain pairs are excluded; unavailable or incomplete audit output fails closed by excluding all affected candidate pairs. Coverage reports the audit status and candidate/confirmed/excluded counts. The final verdict remains deterministically calculated from the evidence rows that survive all gates, not from a model-proposed overall verdict.

### Acceptance and limitations

The automated tests cover numeric/scope mismatches, semantic-audit rejection, missing/incomplete audit output and fail-closed verdict handling. Current post-merge CI run #49568406577 passed 181 tests with 2 warnings.

The second pass reduces reliance on a single semantic classification but uses the same Gemini model family and is not independent corroboration. It can still misclassify a source, and it cannot prove methodological comparability or exhaustive literature discovery. The earlier live UBE result remains Inconclusive and must not be retrospectively described as resolved. High-impact claim decisions still require inspection of the original source passages and study methods.
