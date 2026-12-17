# PaPEER Multi-Paper QA and Inference Experiment

**Experiment date:** 17 December 2026  
**Application:** PaPEER — An Agentic RAG Assistant for Research Papers  
**Scope:** Three paper-based questions, one claim-verification question, and one direct-answer question.

## Inference video

[Watch the PaPEER inference demonstration on YouTube](https://youtu.be/rUMMEMayJAg).

The recording is hosted on YouTube; the repository stores the link rather than a duplicate video file.

## Experiment inputs

| ID | Document | Ingestion source |
|---|---|---|
| D1 | *Attention Is All You Need* — arXiv:1706.03762 | Uploaded PDF |
| D2 | *ReaderLM-v2: Small Language Model for HTML to Markdown and JSON* — arXiv:2503.01151v1 | Web-page URL: https://arxiv.org/html/2503.01151v1 |
| D3 | *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* — arXiv:2010.11929 | arXiv paper |

## Contents

- [QUESTIONS.md](QUESTIONS.md) — the five-question test set.
- [QA_AND_INFERENCE.md](QA_AND_INFERENCE.md) — captured questions, answers, source maps, and per-question inference notes.
- [GRAPH_STATE_SIMPLIFIED.md](GRAPH_STATE_SIMPLIFIED.md) — a simplified presentation of the recorded Graph State fields and traces. It reports the captured values without adding a separate interpretation of the graph.
- [media/README.md](media/README.md) — inference video link and media notes.

The standalone question PDF is included in the downloadable experiment bundle; the repository's editable question file is QUESTIONS.md.

## Question distribution

| Question | Type | Document/source |
|---|---|---|
| Q1 | Document Q&A | D1 — Attention Is All You Need |
| Q2 | Document Q&A | D2 — ReaderLM-v2 |
| Q3 | Document Q&A | D3 — Vision Transformer |
| Q4 | Claim verification | D2 — ReaderLM-v2 |
| Q5 | Direct answer | General knowledge — capital of Japan |

## Capture notes

The Graph State export contains five turn-audit entries. Its recorded turn timestamps are between 08:05:38 and 08:07:24 UTC on 17 December 2026. The per-question report preserves the final answers and captured route/retrieval/verification metadata supplied with the experiment.

