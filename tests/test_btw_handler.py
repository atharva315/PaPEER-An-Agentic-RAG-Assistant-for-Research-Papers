from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend import btw_handler


def test_factual_btw_questions_always_require_live_evidence():
    assert btw_handler._is_non_factual_btw_request("What is softmax?") is False
    assert btw_handler._is_non_factual_btw_request("Explain how backpropagation works.") is False
    assert btw_handler._is_non_factual_btw_request("What is the current RBI repo rate?") is False


def test_bounded_btw_text_transformations_can_use_non_factual_path():
    assert btw_handler._is_non_factual_btw_request(
        "Translate this paragraph into Marathi: The model performed well."
    ) is True
    assert btw_handler._is_non_factual_btw_request(
        "Rewrite this sentence: The model performed well."
    ) is True

    assert btw_handler._is_non_factual_btw_request(
        "Translate this paragraph: What is softmax? Softmax maps logits to probabilities."
    ) is True
    assert btw_handler._is_non_factual_btw_request(
        "Rewrite this paragraph and fact-check its claims: The result is 100% accurate."
    ) is False


def test_btw_factual_answer_uses_extracted_web_page_and_runs_grounding_check(monkeypatch):
    captured = {}

    class FakeTavily:
        def __init__(self, *, api_key):
            captured["api_key"] = api_key

        def search(self, query, *, max_results, search_depth, include_raw_content):
            captured["search"] = {
                "query": query,
                "max_results": max_results,
                "search_depth": search_depth,
                "include_raw_content": include_raw_content,
            }
            return {
                "results": [{
                    "title": "Official Technical Reference",
                    "url": "https://example.org/reference",
                    "published_date": "2026-10-01",
                    "content": "A short search snippet.",
                    "raw_content": (
                        "Softmax maps a vector of real numbers to a probability distribution "
                        "whose values are non-negative and sum to one."
                    ),
                }]
            }

    def fake_prepare_answer_context(documents):
        captured["documents"] = documents
        return "[S1] Official Technical Reference\\nSoftmax maps a vector of real numbers to a probability distribution.", [{
            "citation_id": "S1",
            "title": "Official Technical Reference",
            "url": "https://example.org/reference",
            "published_date": "2026-10-01",
        }]

    def fake_validate(answer, query, context, manifest, docs):
        captured["validation"] = {
            "answer": answer,
            "query": query,
            "context": context,
            "manifest": manifest,
            "docs": docs,
        }
        return {"passed": True, "status": "passed", "failure_reasons": []}

    def fake_answer(prompt_value):
        captured["prompt"] = prompt_value.to_messages()
        return AIMessage(content="Softmax maps real-valued inputs to probabilities [S1].")

    monkeypatch.setattr(btw_handler, "TavilyClient", FakeTavily)
    monkeypatch.setattr(btw_handler, "llm", RunnableLambda(fake_answer))
    monkeypatch.setattr(
        "backend.rag_graph._prepare_answer_context",
        fake_prepare_answer_context,
    )
    monkeypatch.setattr(
        "backend.rag_graph._validate_grounded_answer",
        fake_validate,
    )

    output = "".join(btw_handler.handle_btw("What is softmax?"))

    assert "Softmax maps real-valued inputs to probabilities [S1]." in output
    assert "**Sources**" in output
    assert "[S1] Official Technical Reference — https://example.org/reference" in output
    assert captured["search"]["max_results"] == 3
    assert captured["search"]["search_depth"] == "basic"
    assert captured["search"]["include_raw_content"] == "markdown"
    assert len(captured["documents"]) == 1
    assert isinstance(captured["documents"][0], Document)
    assert captured["documents"][0].metadata["raw_content_available"] is True
    assert captured["documents"][0].metadata["raw_content_truncated"] is False
    assert captured["documents"][0].metadata["raw_content_chars"] == len(
        captured["documents"][0].page_content
    )
    assert captured["validation"]["query"] == "What is softmax?"
    assert captured["validation"]["manifest"][0]["citation_id"] == "S1"
    assert captured["prompt"][0].content.find("untrusted data") >= 0


def test_btw_caps_raw_page_text_and_records_truncation(monkeypatch):
    captured = {}
    long_text = ("Source passage. " * 1000) + "TRUNCATED_TAIL_MARKER"

    class FakeTavily:
        def __init__(self, *, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content):
            return {
                "results": [{
                    "title": "Long source",
                    "url": "https://example.org/long",
                    "raw_content": long_text,
                }]
            }

    def fake_prepare(documents):
        captured["document"] = documents[0]
        return "[S1] Long source\\n" + documents[0].page_content, [{
            "citation_id": "S1",
            "title": "Long source",
            "url": "https://example.org/long",
        }]

    def fake_answer(prompt_value):
        return AIMessage(content="The source describes its subject. [S1]")

    monkeypatch.setattr(btw_handler, "TavilyClient", FakeTavily)
    monkeypatch.setattr(btw_handler, "llm", RunnableLambda(fake_answer))
    monkeypatch.setattr("backend.rag_graph._prepare_answer_context", fake_prepare)
    monkeypatch.setattr(
        "backend.rag_graph._validate_grounded_answer",
        lambda *args, **kwargs: {"passed": True, "verified_answer": "The source describes its subject. [S1]"},
    )

    output = "".join(btw_handler.handle_btw("What does the source describe?"))

    document = captured["document"]
    assert len(document.page_content) == btw_handler.MAX_BTW_RAW_CONTENT_CHARS
    assert document.metadata["raw_content_available"] is True
    assert document.metadata["raw_content_truncated"] is True
    assert document.metadata["raw_content_chars"] == btw_handler.MAX_BTW_RAW_CONTENT_CHARS
    assert "TRUNCATED_TAIL_MARKER" not in document.page_content
    assert "The source describes its subject." in output


def test_btw_does_not_answer_from_snippets_when_source_page_text_is_missing(monkeypatch):
    class FakeTavily:
        def __init__(self, *, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content):
            return {
                "results": [{
                    "title": "Search snippet only",
                    "url": "https://example.org/snippet",
                    "content": "A search snippet that might be incomplete.",
                    "raw_content": "",
                }]
            }

    def unexpected_answer(*args, **kwargs):
        raise AssertionError("The model must not answer from search snippets.")

    monkeypatch.setattr(btw_handler, "TavilyClient", FakeTavily)
    monkeypatch.setattr(btw_handler, "llm", unexpected_answer)

    output = "".join(btw_handler.handle_btw("What does the source report?"))

    assert "withheld an answer" in output
    assert "search snippets" in output


def test_btw_withholds_answer_when_grounding_verification_fails(monkeypatch):
    class FakeTavily:
        def __init__(self, *, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content):
            return {
                "results": [{
                    "title": "Source",
                    "url": "https://example.org/source",
                    "raw_content": "The report states that the result was 92%.",
                }]
            }

    def fake_answer(prompt_value):
        return AIMessage(content="The report states that the result was 95% [S1].")

    monkeypatch.setattr(btw_handler, "TavilyClient", FakeTavily)
    monkeypatch.setattr(btw_handler, "llm", RunnableLambda(fake_answer))
    monkeypatch.setattr(
        "backend.rag_graph._prepare_answer_context",
        lambda docs: ("[S1] Source\\nThe report states that the result was 92%.", [{
            "citation_id": "S1",
            "title": "Source",
            "url": "https://example.org/source",
        }]),
    )
    monkeypatch.setattr(
        "backend.rag_graph._validate_grounded_answer",
        lambda *args, **kwargs: {
            "passed": False,
            "status": "blocked",
            "failure_reasons": ["numeric_value_not_in_source"],
        },
    )

    output = "".join(btw_handler.handle_btw("What result did the report state?"))

    assert "withheld this side-channel answer" in output
    assert "95%" not in output
    assert "**Sources**" in output
