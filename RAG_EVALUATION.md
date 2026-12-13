# PaPEER RAG Evaluation Log and Benchmark Plan

This document records live tests and planned evaluation cases. Keep observed outcomes distinct from expected answers. The purpose is to identify whether a failure originates in extraction, chunking, indexing, retrieval, context construction, generation, claim verification or web research.

## 1. Evaluation method

For every question, record:

1. User prompt, active session and uploaded document(s).
2. Final answer from PaPEER.
3. Router result (retrieve, verify_claim or direct_answer).
4. Retrieval tool name, query and k, or Tavily search query/result URLs.
5. Retrieved chunk text and metadata: title, source, element_type, page_number, section_title and chunk_index where present.
6. Whether the evidence directly supports each key answer claim/value.
7. Verdict: Pass, Partial, Fail or Invalid/Ambiguous prompt.
8. Likely failure layer, but only after checking the evidence.

Do not score a response as grounded merely because the final answer is plausible. For paper QA, the correct paper passage/table and page metadata should be visible in Latest Graph State. For web research, inspect source URL, title, publication date and whether the claim is actually supported by the source.

## 2. Completed ingestion and application smoke tests

### 2.1 IAVP_Paper1.pdf

Standalone parser diagnostic after OCR was explicitly disabled:

| Measure | Observed |
|---|---:|
| PDF pages | 7 |
| Searchable records | 74 |
| Text | 55 |
| Figures | 17 |
| Tables | 2 |
| Pages represented | 1–7 |
| Missing pages | 0 |
| Gemini Vision | Disabled |
| Gemini embeddings/Qdrant | Not called by standalone diagnostic |

The diagnostic contained no Tesseract/OCR messages after use_ocr=False was added.

The owner then uploaded the file through Streamlit and tested questions about:
- Main research objective.
- Page containing model-performance comparison.
- Accuracy/precision/recall/F1 values.
- Main findings shown in figures.
- Model names in the performance table.

The owner judged the responses generally correct/grounded. These were qualitative smoke tests, not a scored or independently audited set.

### 2.2 Meridian_Arcworks_Policy_Manual.pdf

- 37-page fictional policy manual.
- Parser output: 242 records.
- First upload stopped at 64/242 because Gemini's daily embedding quota was exhausted.
- UI displayed FAILED (64/242), provider retry suggestion and re-upload instructions.
- After the quota window reset, the same document was re-uploaded in the same chat.
- UI reached COMPLETED (242/242).
- A live multi-part office-attendance question was answered correctly and its graph state showed Qdrant retrieval across relevant policy sections/page metadata.

This exercised the real quota failure/re-upload workflow. The daily quota exhaustion was an API limit, not a parser error. The new code correctly failed fast; it did not wait for the multi-hour reset. The live re-upload reached completion. Detailed live skipped-versus-new counters were not captured in the final screenshot.

## 3. Meridian baseline: 10 advanced questions

The test manual defines an explicit precedence order in Section 1.2: law, effective Chapter 30 amendment circular, specific grade/location/employment-type rule, general chapters, FAQ; Appendix B is withdrawn and never applies.

| ID | Test question / expected checkpoints | Observed result |
|---|---|---|
| M1 | L5 domestic travel to Bengaluru: current Tier A hotel cap ₹9,000 after Circular 2026-01; domestic meal per diem ₹1,600; international meal per diem USD 60; host meal reduces 25% each; first/last day paid at 75%. | **Fail.** Answer foregrounded old ₹7,500 value, though it mentioned current ₹9,000 in a parenthetical note. |
| M2 | ₹35,000 expense claim filed 45 days after spend: value band needs Manager + Department Head; 31–60 days also requires Department Head; still eligible with approval, rejected only after 60 days. | **Pass.** Correctly combined both approval rules. |
| M3 | Procurement at exactly ₹50,00,000 versus ₹50,00,001: formal tender + CFO at ₹50 lakh; above ₹50 lakh formal tender + CFO and CEO. | **Pass.** Correct threshold distinction. |
| M4 | L4 referrer; candidate completes 90 days; asks amount and hiring-manager exclusion. | **Invalid/ambiguous benchmark.** Table is keyed to hired candidate's grade, which the prompt did not specify. PaPEER assumed L3–L4 hired grade and returned ₹50,000; hiring-manager exclusion was correct. Corrected prompt: "An L4 employee refers a candidate hired at grade L3..." Expected ₹50,000 if referrer is not otherwise excluded. |
| M5 | L3 CTC ₹18 lakh; Exceeds Expectations; company multiplier 0.8; full-year and eligible. Target 10% of CTC; individual multiplier 1.2; result ₹172,800. | **Fail.** Model said target and rating multiplier were missing, although present in Sections 3.2 and 10.3. Graph State was not supplied; root cause not yet known. |
| M6 | Four consecutive EL working days with 10 calendar days' notice: 14-day notice required; CL cannot combine with EL; SL >2 consecutive working days needs medical certificate. | **Pass.** Answer captured relevant conditions and additional correct SL details. |
| M7 | L5 group health coverage: ₹8 lakh; spouse/partner + up to two children; parents/parents-in-law one set, employee pays 30% additional premium; policy year 1 July–30 June. | **Pass.** Correct. |
| M8 | Phishing link clicked without entering credentials: S3; initial response target 4 hours; all suspected incidents reported within 1 hour. | **Pass.** Correctly distinguished response target from reporting deadline. |
| M9 | Confidential customer contract in external approved assistant versus ArcBot; Restricted customer plant data in ArcBot. | **Pass.** Correctly distinguished permitted data classifications. |
| M10 | Retention: personnel files 7 years after separation; payroll/tax 8 years; CCTV 45 days; badge logs 1 year; General Counsel legal hold suspends deletion. | **Pass.** Correct. |

### 3.1 Required follow-up on M1 and M5

**M1 — precedence/synthesis check**

The answer itself contained the current Circular 2026-01 value (₹9,000) but still presented ₹7,500 as the main answer. The supplied answer screenshot does not include corresponding Latest Graph State. Retrieve and inspect whether both Section 14.3 and Chapter 30.1 are in context. If both are present, focus on amendment precedence and generation instructions; if the circular is absent, focus on retrieval.

**M5 — cross-section check**

Inspect whether retrieval returned:
- Section 3.2 grade table row for L3: 10% of CTC.
- Section 10.3 bonus-rating table: Exceeds Expectations multiplier 1.2.
- Section 10.3 formula: target × individual multiplier × company multiplier.
- User-supplied company multiplier 0.8.

If one of the two required sections is missing, examine multi-query retrieval, query reformulation, number of tool calls and context budget. If both are present, investigate context packing and generation/abstention prompting.

### 3.2 Successful live multi-hop regression question

Prompt:

> An employee is in grade L5 and works from the Pune office. How many days per week must this employee attend the office in December 2026? What changes from January 2027? Are fully remote employees affected?

Expected and observed answer:
- December 2026: at least 3 days per week under the general hybrid model.
- From 1 January 2027: L5 and above at least 4 days per week under Circular 2026-02.
- Approved fully remote employees are unaffected.

Latest Graph State included Chapter 30 Circular 2026-02 (page 34), Section 7.1 hybrid model (page 10), and other context chunks. The retrieval agent made sequential Qdrant calls (visible calls used k=5). This is a positive multi-section retrieval example.

## 4. Meridian 20-question benchmark inventory

The following questions were created for the 37-page policy manual. Use the manual as the answer key. These are distinct from M1–M10.

### A. Basic factual retrieval

1. What are the four business units of Meridian Arcworks?
   - Expected: Asset Intelligence, Energy Systems, Factory Flow and Platform Engineering.
2. Who is responsible for information security, AI tools and IT policies?
   - Expected: Devraj Pillai, CISO.
3. What is the probation duration for L1–L4 and L5–L8?
   - Expected: Six months for L1–L4; three months for L5 and above.
4. What is the notice period during probation? Does it depend on grade?
   - Expected: 15 calendar days for either party, regardless of grade.
5. What are annual EL, CL, SL and Wellbeing Day entitlements?
   - Expected: 18, 8, 10 and 2 days respectively.

### B. Tables and numerical retrieval

6. List performance bonus targets for L1–L8.
   - Expected: 5%, 7%, 10%, 12%, 15%, 18%, 25%, 30%.
7. What are insurance sums insured for L1–L3, L4–L6 and L7–L8?
   - Expected: ₹5 lakh, ₹8 lakh, ₹12 lakh.
8. What are security incident severities and initial response targets?
   - Expected: S1 15 minutes; S2 1 hour; S3 4 hours; S4 2 working days. Separate general report deadline: 1 hour.
9. What is retention period for personnel, payroll, CCTV and badge records?
   - Expected: 7 years after separation; 8 years; 45 days; 1 year.
10. What procurement process and approvals apply below ₹50,000, ₹50,001–₹5 lakh, and above ₹5 lakh?
    - Expected: one quote + budget owner; three quotes + budget owner and Procurement; formal tender + CFO. Above ₹50 lakh adds CEO approval.

### C. Multi-hop reasoning and amendments

11. L5 Pune attendance in December 2026 and from January 2027; effect on approved fully remote employees.
    - Expected: 3 days in December; 4 days from 1 January 2027 for L5+; fully remote employees unaffected.
12. L2 employee travels to Pune on 15 November 2026. Current hotel cap, previous cap and amendment?
    - Expected: Tier A current ₹6,000 for L1–L3; old ₹5,000; Circular 2026-01, effective 1 October 2026.
13. L3 approved AI certification budget, including top-up and carry-forward.
    - Expected: base ₹40,000 + AI/cloud top-up ₹15,000 = up to ₹55,000; top-up does not carry forward.
14. Birth on 15 October 2026: secondary caregiver leave duration and split.
    - Expected: 6 weeks paid; at most 3 blocks within 6 months.
15. Gifts ₹1,200 + ₹500 from same source in FY 2026–27; voucher rule.
    - Expected: annual limit ₹1,500 per source from 1 November 2026; combined ₹1,700 exceeds it; vouchers prohibited regardless of value.

### D. Negative retrieval, withdrawn rules and abstention

16. Do employees have to attend office five days per week under current policy?
    - Expected: No. Five-day attendance is withdrawn in Appendix B. Current hybrid policy and effective Chapter 30 amendment apply.
17. Can EL shorten the notice period when resigning?
    - Expected: No.
18. Can an employee accept a ₹1,000 vendor gift voucher because it is below the gift limit?
    - Expected: No. Vouchers are prohibited at any value.
19. What is exact annual internet reimbursement for an L3 employee who works remotely three days a week?
    - Expected: Manual gives ₹1,000/month for hybrid and ₹1,800/month for fully remote; it does not specify a pro-rated amount by remote days.
20. Does the manual define a separate performance-bonus multiplier for interns?
    - Expected: Interns are not bonus eligible; the manual does not define a separate intern bonus multiplier.

## 5. New two-paper and tool-routing benchmark: 30 cases

The owner plans to upload:
- ar5iv HTML: https://ar5iv.labs.arxiv.org/html/1910.06708
- arXiv: https://arxiv.org/abs/2303.08774v6 (GPT-4 Technical Report, version-specific intent)

Run both papers in one new chat where possible, and wait until both indexing jobs show COMPLETED before QA. Verify actual loaded source/version; the current ArXiv loader strips a vN suffix, so v6 pinning is not guaranteed through that loader yet.

### 5.1 DKGE paper — 10 document-grounded questions

1. **Motivation:** Why do static KG embeddings struggle as a graph changes? What limitations does the paper identify in dynamic and temporal KG embedding approaches?
2. **Architecture:** Explain knowledge and contextual element embeddings, their gated combination and the translation constraint h* + r* ≈ t*.
3. **Entity vs relation contexts:** How are entity contexts and relation contexts constructed? What do vertices and edges represent?
4. **AGCN:** Explain normalized adjacency/self-loops, ReLU graph convolution, attention scores, softmax and the weighted context sum.
5. **Context scope:** Why use one-hop entity context? What do experiments say about relation path lengths beyond two?
6. **Online algorithm:** Which parameters stay fixed? How are deleted/new elements and existing elements with changed context handled?
7. **Incremental example:** For addition of (e7,r7,e6), identify new entities/relations, changed context and the two triples retrained versus nine in original graph.
8. **Datasets:** Name YAGO-3SP, IMDB-30SP, IMDB-13-3SP and DBpedia-3SP; explain their purposes and identify the scalability dataset.
9. **Numerical table:** On snapshot 2, compare DKGE-LFS vs DKGE-OL on YAGO-3SP and IMDB-30SP, reporting MRR and Hits@10. Explain effectiveness/efficiency trade-off.
10. **Dynamic QA:** In DBpedia-3SP, what team drafts Kobe Bryant in each of three snapshots? Explain questions 8–10 being absent from training and give LFS/OL snapshot training times.

Expected numerical checkpoints for Q9:
- YAGO-3SP DKGE-LFS: MRR 0.440, Hits@10 0.545.
- YAGO-3SP DKGE-OL: MRR 0.440, Hits@10 0.539.
- IMDB-30SP DKGE-LFS: MRR 0.378, Hits@10 0.570.
- IMDB-30SP DKGE-OL: MRR 0.380, Hits@10 0.567.

Expected training time checkpoints for Q10:
- DKGE-LFS snapshot 1: 5,221 seconds.
- DKGE-OL snapshot 2: 595 seconds.
- DKGE-OL snapshot 3: 672 seconds.

### 5.2 GPT-4 Technical Report — 10 document-grounded questions

1. Describe the report's stated input/output modalities and next-token pretraining objective; distinguish what the report does and does not disclose about architecture.
2. Which key technical details (model size, hardware, compute, data construction, training method) are withheld, and why?
3. Explain the power-law scaling prediction L(C)=aC^b+c, smaller-run basis and held-out internal codebase loss prediction.
4. Explain HumanEval pass-rate prediction, difficulty buckets, the 15 hardest problems and limits of extrapolation.
5. From Table 1, give Uniform Bar Examination result and percentile for GPT-4, GPT-4 without vision and GPT-3.5; clarify this is not a professional qualification.
6. From Table 2, compare GPT-4, GPT-3.5, best external LM and overall SOTA on MMLU, HumanEval and DROP; identify where GPT-4 does not beat overall SOTA.
7. Explain multilingual MMLU translation/evaluation, number of languages exceeding English SOTA and example low-resource languages.
8. Describe report-era visual input structure, text output and visual tasks; distinguish its preliminary vision evaluation.
9. Identify at least five limitations; discuss pretraining knowledge cutoff and post-training calibration.
10. Describe external safety evaluation: more than 50 experts, risk areas, factuality improvement and what the reported score does not prove.

Expected numerical checkpoints:
- Uniform Bar Exam: GPT-4 298/400, 90th percentile; GPT-4 without vision 298/400, 90th percentile; GPT-3.5 213/400, 10th percentile.
- MMLU: GPT-4 86.4%, GPT-3.5 70.0%, best external LM 70.7%, overall SOTA 75.2%.
- HumanEval: GPT-4 67.0%, GPT-3.5 48.1%, best external LM 26.2%, overall SOTA 65.8%.
- DROP F1: GPT-4 80.9, GPT-3.5 64.1, best external LM 70.8, overall SOTA 88.4%.
- GSM-8K GPT-4: 92.0%, with the report's caveat that some GSM-8K training examples were included in pretraining.
- Multilingual MMLU: 24 of 26 languages exceeded English-language SOTA; examples highlighted include Latvian, Welsh and Swahili.
- Factuality evaluation: report says GPT-4 scored 19 percentage points higher than latest GPT-3.5 model on an internal adversarial factuality evaluation.

### 5.3 Claim verification — 5 tests

Use the Verify Claim workflow, not ordinary document Q&A. Expected verdict must be supported by source text and current external evidence, not guessed.

| ID | Claim | Expected source-based verdict |
|---|---|---|
| C1 | DKGE must retrain every triple whenever a new triple is added or deleted. | **False:** online update focuses on new/deleted elements and embeddings for existing objects whose context changed. |
| C2 | DKGE entity contexts use one-hop neighboring entities; relation contexts use paths connecting same entity pairs in the same direction. | **True.** |
| C3 | All ten DBpedia-3SP question triples existed in training, explaining why DKGE answered all ten. | **False:** triples for questions 8–10 did not exist in training sets. |
| C4 | GPT-4 report discloses exact parameter count, hardware, compute and training-data construction. | **False:** report deliberately withholds these details. |
| C5 | GPT-4's 92% GSM-8K result used no GSM-8K training examples in pretraining. | **False:** report notes part of the training set was included in the pretraining mix. |

Record verifier web/arXiv result titles, URLs, dates, snippets and generated verdict. The current verify-claim graph path does not search uploaded Qdrant papers first; it uses Tavily general and arXiv-targeted searches.

### 5.4 Live web research — 5 tests

Use ordinary current-information/Web Search questions. Require source titles, URLs, dates and an explanation grounded in retrieved search results.

1. **DKGE publication record:** Find the peer-reviewed publication corresponding to arXiv:1910.06708. Verify title, journal, publication date, article number and DOI from publisher and arXiv metadata. Expected checkpoint: Knowledge-Based Systems, article 109124, DOI 10.1016/j.knosys.2022.109124; publisher record reports online publication 17 August 2022.
2. **DKGE repository audit:** Investigate https://github.com/lienwc/DKGE/. Verify current accessibility, default branch, latest commit date, release/tag state, language, setup dependencies and available datasets. Distinguish current GitHub evidence from the paper's historical claims.
3. **Post-2022 related research:** Find three genuine post-2022 papers on dynamic/continual KG embedding. Compare graph update handling, embedding preservation, new entities/relations and retraining. Require verified titles, authors, dates and URLs; do not accept fabricated papers.
4. **GPT-4 arXiv history:** Inspect official arXiv record 2303.08774. Verify original submission, latest version/date and DOI, and determine whether a version after v6 exists at test time. Historical v6 date checkpoint: 4 March 2024; DOI 10.48550/arXiv.2303.08774. Re-check live status rather than assuming v6 is still latest.
5. **Later official OpenAI capabilities:** Compare report-era GPT-4 image/text input and text output with later official OpenAI releases/docs. Use primary OpenAI sources; distinguish later audio/video/real-time capabilities from those stated in the 2024 report. Include model names and release dates supported by source links.

## 6. Total evaluation inventory

| Suite | Count | Status |
|---|---:|---|
| Meridian advanced QA | 10 | Partly executed; 7 pass, 2 fail, 1 ambiguous |
| Meridian extended QA | 20 | Prepared; run/record results |
| DKGE source QA | 10 | Prepared; owner is running sequentially |
| GPT-4 report source QA | 10 | Prepared; owner is running sequentially |
| Claim verification | 5 | Prepared; pending |
| Live web research | 5 | Prepared; pending |
| **Total evaluation cases planned** | **60** | Not all executed |

The owner also separately tested a multi-part Meridian office-attendance question successfully; it is a positive regression case outside the 60 tabled questions above.

## 7. Scoring rubric

For every response, evaluate these dimensions separately:

- **Answer correctness:** exact facts, numbers, units, dates and conditions.
- **Retrieval coverage:** all required sections/table rows/amendments present in retrieved docs.
- **Evidence alignment:** each major answer claim is actually supported by retrieved text.
- **Precedence/temporal reasoning:** current amendment wins over an older general rule.
- **Table fidelity:** row/column labels remain associated with the right values.
- **Multi-hop completeness:** the model joins information from multiple sections without dropping either.
- **Abstention:** when the source does not specify a value, PaPEER says so rather than inventing it.
- **Claim verification quality:** verdict, evidence relevance, source recency and correct paper identification.
- **Web research quality:** current, primary/reliable sources, dates, URLs and faithful summaries.

Suggested labels:
- Pass: correct and adequately grounded.
- Partial: mostly correct but misses a condition, qualification or evidence detail.
- Fail: incorrect, contradictory, unsupported or fabricated.
- Invalid/Ambiguous: the prompt omits required facts or has more than one defensible interpretation.

## 8. Failure diagnosis guide

| Observation in Graph State / result | Investigate |
|---|---|
| Correct source section is absent from retrieved_docs | Semantic retrieval, query phrasing, top-k, number of calls, filtering |
| Section exists in PDF but extracted representation is wrong/missing | PDF parser, page reading order, table/figure extraction or chunking |
| Correct evidence is retrieved but too late/too much context | Context packing, deduplication, ordering and token budget |
| Old policy and amendment both retrieved but answer chooses old value | Precedence prompt, temporal conflict resolution and generation |
| Required sections are individually relevant but only one is retrieved | Multi-query retrieval, sub-question decomposition, retrieval budget |
| Correct figures retrieved but value is invented | Answer grounding, structured extraction, evidence requirements |
| Claim verifier returns verdict without supporting source | Claim verification retrieval and evidence policy |
| Web search answer is stale or not source-supported | Search query construction, source ranking, freshness and citation handling |

Do not tune embedding model, chunk sizes, overlap, Qdrant distance or retrieval parameters until failed cases are diagnosed from their retrieved evidence. Change one component at a time and re-run the corresponding failed question plus relevant controls.
