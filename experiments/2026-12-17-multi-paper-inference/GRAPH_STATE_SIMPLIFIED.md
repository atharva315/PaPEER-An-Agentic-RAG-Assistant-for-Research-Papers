# Simplified Graph State — Five-Question Experiment

This is a reader-friendly display of values present in the supplied Graph State export. It is not a new graph design and does not add inferred node names. Route labels, counts, source IDs and status fields are kept as recorded.

## At-a-glance state

| Turn | Route | Retrieval attempts | Relevance | Claim verdict | Citation IDs |
|---|---|---:|---|---|---|
| Q1 | direct_answer | 0 | Not set | — | None |
| Q2 | retrieve | 3 | true | — | S1 |
| Q3 | retrieve | 3 | true | — | S1, S3, S5 |
| Q4 | verify_claim | 0 in the ordinary retrieval-attempt field; verification trace recorded separately | Not set | inconclusive | S1, W1, W2, W3, W4 |
| Q5 | direct_answer | 0 | Not set | — | None |

## Simplified turn flows

### Q1 — Positional encodings

**User question** → **route: direct_answer** → **Final answer**

Recorded fields: no retrieval queries, no tool calls, zero retrieval attempts, no citation IDs.

### Q2 — Draft-Refine-Critique

**User question** → **route: retrieve** → **Qdrant hybrid retrieval** → **Relevance: true** → **Answer + source map**

Recorded retrieval details:

- Qdrant server: 1.20.3
- Dense vector + native BM25
- Fusion: RRF
- BM25 field: page_content
- Candidate limit: 30 per retriever
- Requested results: 5 per call
- Exact document-title filter: ReaderLM-v2 (client-side exact post-filter)
- Three retrieval calls; returned chunk counts: 5, 2, 3
- Answer citation ID: [S1]

### Q3 — Vision Transformer image patches

**User question** → **route: retrieve** → **Qdrant hybrid retrieval** → **Relevance: true** → **Answer + source map**

Recorded retrieval details:

- Qdrant server: 1.20.3
- Dense vector + native BM25
- Fusion: RRF
- BM25 field: page_content
- Candidate limit: 24 per retriever
- Requested results: 4 per call
- Exact document-title filter: Vision Transformer paper (client-side exact post-filter)
- Three retrieval calls; returned chunk counts: 3, 2, 2
- Answer citation IDs: [S1], [S3], [S5]

### Q4 — ReaderLM-v2 claim verification

**Claim question** → **route: verify_claim** → **Qdrant source retrieval** → **Tavily searches** → **Claim assessment fields** → **Final verdict: inconclusive**

Recorded verification trace:

- Qdrant original-source retrieval: success; 8 raw results; 8 usable unique sources.
- Qdrant claim-focused retrieval: success; 8 raw results; 8 usable unique sources.
- Tavily searches: 4 attempts; all 4 succeeded; 16 raw results in total.
- Unique web sources: 4.
- Original source passage found: true.
- Verdict-eligible evidence count: 0.
- Claim coverage assessment status: failed.
- Assessment error type: GoogleAPIError.
- Final response verdict: inconclusive.

The ordinary retrieval_attempts field for this turn is 0; the separate verification_trace contains the Qdrant and Tavily verification operations listed above.

### Q5 — Capital of Japan

**User question** → **route: direct_answer** → **Final answer: Tokyo**

Recorded fields: no retrieval queries, no tool calls, zero retrieval attempts, no citation IDs. First answer chunk: 1.06s; total: 1.13s.

## Recorded session-level document list

The state export lists these documents as available in the active session:

1. Attention is all you need
2. ReaderLM-v2: Small Language Model for HTML to Markdown and JSON
3. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

## Source IDs shown in the captured answers

| ID | Document/source | Location or note recorded |
|---|---|---|
| S1 | ReaderLM-v2 paper | HTML page; 10 retrieved chunks in the source map for Q2 |
| S1 | Vision Transformer paper | Section 3.1, page 3, text record for Q3 |
| S3 | Vision Transformer paper | Figure record associated with Figure 1, page 3 |
| S5 | Vision Transformer paper | Section 4.5, page 8, text record |
| W1 | HyperAI Japanese ReaderLM-v2 listing | Search result; no validated direct quote assessment recorded |
| W2 | HyperAI English ReaderLM-v2 listing | Search result; no validated direct quote assessment recorded |
| W3 | arXiv HTML ReaderLM-v2 page | Search result; no validated direct quote assessment recorded |
| W4 | jina-reranker-m0 model page | Search result; no validated direct quote assessment recorded |

---

*Simplification boundary:* The supplied export provides per-turn route values, retrieval/verification traces, citation manifests and answer previews. This file displays those values in a compact form; it does not invent an internal node-by-node execution sequence beyond the fields recorded in that export.
