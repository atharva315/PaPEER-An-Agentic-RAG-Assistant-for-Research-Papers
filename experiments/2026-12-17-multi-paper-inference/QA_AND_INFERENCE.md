# Questions, Answers and Inference Record

This document consolidates the five questions and the answers captured from the PaPEER session. Wording is cleaned for Markdown readability; the claim-verification verdict and recorded limitations are preserved as returned by the application.

---

## Q1 — Attention Is All You Need

**Question**  
Why does the Transformer use positional encodings, and how are they added to token embeddings?

**Answer captured from the experiment**

### Why positional encodings are needed

Unlike recurrent neural networks (RNNs) or convolutional neural networks (CNNs), the Transformer architecture is based on self-attention and position-wise feed-forward networks.

Self-attention by itself does not provide the model with the order of tokens in a sequence. Word order is important in language: “The cat chased the mouse” has a different meaning from “The mouse chased the cat”. The Transformer therefore injects information about the relative or absolute position of tokens by using positional encodings.

### How they are added to token embeddings

Positional encodings have the same dimensionality as token embeddings, allowing them to be combined by element-wise addition.

Let:

- N be the sequence length (number of tokens).
- d_model be the hidden dimension.
- X be the token embedding matrix with shape (N, d_model).
- PE be the positional encoding matrix with shape (N, d_model).

The Transformer input is:

Z = X + PE

For token i at position i:

z_i = x_i + p_i

The original Transformer uses sine and cosine functions at different frequencies to generate positional encodings.

### Simplified numerical example from the answer

For a sequence of two tokens and a hidden dimension of four:

| Token | Token embedding | Positional encoding | Combined vector |
|---|---|---|---|
| Hello | [0.1, 0.3, -0.2, 0.5] | [0.0, 1.0, 0.0, 0.3] | [0.1, 1.3, -0.2, 0.8] |
| world | [-0.4, 0.2, 0.8, 0.1] | [0.84, 0.54, 0.01, 0.99] | [0.44, 0.74, 0.81, 1.09] |

The resulting vectors contain both token information and positional information before entering the Transformer layers.

**Recorded inference / Graph State fields**

- Route: direct_answer
- Ordinary retrieval attempts: 0
- Retrieval queries: none
- Tool calls: none
- Citation IDs in answer: none

**Source document**  
Uploaded *Attention Is All You Need*, arXiv:1706.03762. The experiment's supplied Graph State records no retrieval or citation manifest for this turn.

---

## Q2 — ReaderLM-v2

**Question**  
Describe the Draft-Refine-Critique process and explain how it is used to create synthetic training data for HTML-to-Markdown and HTML-to-JSON extraction.

**Answer captured from the experiment**

The **Draft-Refine-Critique** process is a three-step data synthesis pipeline used to generate supervised tuning datasets and preference data for HTML-to-Markdown and schema-guided HTML-to-JSON extraction in ReaderLM-v2. It starts with raw HTML from the WebMarkdown-1M dataset.

1. **Draft:** Generates synthetic Markdown or JSON output from instructions. These initial samples provide broad training examples but may contain noise, redundancy or inconsistencies.
2. **Refine:** Improves the drafted output by removing redundancy, enforcing structural consistency and following format-specific conventions. An LLM-based review evaluates accuracy, correctness and real-world alignment.
3. **Critique:** Uses prompt-based evaluation to assess the refined data against the requested requirements. It identifies discrepancies and inconsistencies, returning a binary quality judgment with an explanation.

The answer identifies the following generated datasets:

- **WebData-SFT-Filtered:** Refined examples that passed the Critique review; the answer reports 250,000 instruction pairs for HTML-to-Markdown and schema-guided JSON extraction.
- **WebData-SFT-Critique:** 100,000 examples pairing the original HTML and refined conversion with the critique assessment and explanation. The answer reports a 1:2 negative-to-positive critique ratio.
- **WebData-DPO-Preference:** A preference dataset derived from the pipeline for subsequent direct preference optimization.

**Recorded inference / Graph State fields**

- Route: retrieve
- Retrieval attempts: 3
- Retrieval method: dense vector search + Qdrant-native BM25, fused with RRF
- Qdrant server version: 1.20.3
- BM25 payload field: page_content
- Candidate limit per retriever: 30
- Requested result count per call: 5
- Exact source-title filter: ReaderLM-v2: Small Language Model for HTML to Markdown and JSON (client-side exact post-filter)
- Returned chunk counts recorded across the three calls: 5, 2 and 3
- Relevance result: true
- Citation ID in answer: [S1]

**Retrieval queries recorded**

1. Draft Refine Critique process synthetic training data HTML to Markdown JSON ReaderLM-v2
2. Draft Refine Critique steps details WebMarkdown-1M ReaderLM-v2
3. Draft step web pages Markdown JSON ReaderLM-v2

**Source map**

- [S1] *ReaderLM-v2: Small Language Model for HTML to Markdown and JSON* — https://arxiv.org/html/2503.01151v1; 10 retrieved chunks were grouped under this source in the answer's source map.

---

## Q3 — Vision Transformer

**Question**  
How does the Vision Transformer convert an image into a sequence of inputs for the Transformer encoder?

**Answer captured from the experiment**

The Vision Transformer (ViT) converts a 2D image into a sequence for the Transformer encoder through these steps:

1. **Patch extraction and reshaping:** An image with shape H × W × C is divided into patches of size P × P. Each patch is flattened. The number of patches is N = HW / P², producing a patch matrix with shape N × (P² · C).
2. **Linear projection:** A trainable linear projection maps each flattened patch to the latent dimension D, creating patch embeddings.
3. **Position embeddings:** Learnable one-dimensional position embeddings are added to the patch embeddings to retain patch order.
4. **Class token:** A learnable class embedding is prepended to the sequence of embedded patches.

**Recorded inference / Graph State fields**

- Route: retrieve
- Retrieval attempts: 3
- Retrieval method: dense vector search + Qdrant-native BM25, fused with RRF
- Qdrant server version: 1.20.3
- BM25 payload field: page_content
- Candidate limit per retriever: 24
- Requested result count per call: 4
- Exact source-title filter: An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (client-side exact post-filter)
- Returned chunk counts recorded across the three calls: 3, 2 and 2
- Relevance result: true
- Citation IDs used in answer: [S1], [S3], [S5]

**Retrieval queries recorded**

1. convert image into sequence of inputs patches linear projection
2. trainable linear projection position embeddings learnable embedding
3. Equation 1 position embeddings patch embedding projection E

**Source map**

- [S1] Section 3.1, “Vision Transformer (ViT)”, page 3 — text record.
- [S3] Figure record associated with Figure 1, page 3.
- [S5] Section 4.5, “Inspecting Vision Transformer”, page 8 — text record.
- Source URL: https://arxiv.org/abs/2010.11929

---

## Q4 — Claim verification on ReaderLM-v2

**Question / claim**  
“ReaderLM-v2 outperforms GPT-4o-2024-08-06 and other larger models by 15-20% on the paper's curated benchmarks, particularly for documents longer than 100K tokens.”

Classify the claim as supported, contradicted or not established, and provide evidence from the paper.

**Answer captured from the experiment**

**Verdict returned by PaPEER: Inconclusive.**

The response states that the available results did not provide sufficient direct, quote-verified evidence to determine whether the claim holds. The original ReaderLM-v2 paper contains the reported claim, but the paper's own statement is not independent validation of that statement.

The Graph State divided the claim into two subclaims:

- **C1:** ReaderLM-v2 outperforms GPT-4o-2024-08-06 and other larger models by 15-20% on the curated benchmarks — inconclusive.
- **C2:** ReaderLM-v2 particularly excels on documents exceeding 100K tokens — inconclusive.

No direct, quote-verified primary-study evidence eligible for the verdict was recorded for either subclaim.

**Recorded verification / Graph State fields**

- Route: verify_claim
- Claim extraction status: success
- Original source passage found: true
- Qdrant verification status: success
- Verification trace: 2 Qdrant operations (original-source retrieval and claim-focused retrieval), plus 4 Tavily search attempts
- Tavily query attempts: 4; successful: 4
- Tavily raw results: 16
- Unique web sources: 4
- Sources with raw content: 4
- Verdict-eligible evidence count: 0
- Final answer verdict: inconclusive
- Claim coverage assessment status: failed
- Assessment error type recorded in Graph State: GoogleAPIError
- Citation IDs in answer: [S1], [W1], [W2], [W3], [W4]

**Claim scope retained by the Graph State**

| Field | Recorded value |
|---|---|
| Original paper | ReaderLM-v2: Small Language Model for HTML to Markdown and JSON |
| Dataset | Carefully curated benchmarks |
| Model | ReaderLM-v2 |
| Comparator | GPT-4o-2024-08-06 and other larger models |
| Condition | Documents exceeding 100K tokens |

**Verification source map**

- [S1] Original ReaderLM-v2 paper — https://arxiv.org/html/2503.01151v1. The retrieved passage records the paper's own claim; Graph State marks it as not verdict-eligible for independent validation.
- [W1] HyperAI Japanese listing — https://hyper.ai/ja/papers/2503.01151; no validated direct quote assessment recorded.
- [W2] HyperAI English listing — https://hyper.ai/en/papers/2503.01151; no validated direct quote assessment recorded.
- [W3] arXiv HTML page — https://arxiv.org/html/2503.01151; no validated direct quote assessment recorded.
- [W4] jina-reranker-m0 model page — https://modelscope.cn/models/jina-reranker-m0; no validated direct quote assessment recorded.

**Recorded limitation**  
The Graph State shows assessment_status=failed with assessment_error_type=GoogleAPIError, alongside the final Inconclusive response. The experiment record preserves both fields exactly as shown; it does not replace the displayed verdict with a new conclusion.

---

## Q5 — Direct answer

**Question**  
What is the capital of Japan?

**Answer captured from the experiment**  
The capital of Japan is **Tokyo**.

**Recorded inference / Graph State fields**

- Route: direct_answer
- Ordinary retrieval attempts: 0
- Retrieval queries: none
- Tool calls: none
- Citation IDs in answer: none
- First answer chunk: 1.06s
- Total answer time: 1.13s

---

## Consolidated experiment summary

| Q | Question type | Recorded route | Retrieval / verification | Captured result |
|---|---|---|---|---|
| Q1 | Paper Q&A | direct_answer | No retrieval recorded | Positional encodings explain token order and are added to embeddings. |
| Q2 | Paper Q&A | retrieve | 3 Qdrant hybrid retrieval calls | Draft-Refine-Critique and the synthetic datasets described. |
| Q3 | Paper Q&A | retrieve | 3 Qdrant hybrid retrieval calls | Image patches are projected, position-encoded and preceded by a class token. |
| Q4 | Claim verification | verify_claim | 2 Qdrant verification traces + 4 Tavily searches | Inconclusive; assessment status recorded as failed (GoogleAPIError). |
| Q5 | Direct answer | direct_answer | No retrieval recorded | Tokyo. |

## Sources

- Uploaded *Attention Is All You Need* — https://arxiv.org/abs/1706.03762
- *ReaderLM-v2: Small Language Model for HTML to Markdown and JSON* — https://arxiv.org/html/2503.01151v1
- *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* — https://arxiv.org/abs/2010.11929

The route, retrieval and verification values above are transcribed from the supplied Graph State export and accompanying answer text. See [GRAPH_STATE_SIMPLIFIED.md](GRAPH_STATE_SIMPLIFIED.md) for the same captured state arranged as a compact flow-oriented reference.
