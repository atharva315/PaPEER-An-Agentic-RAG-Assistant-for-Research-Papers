from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from qdrant_client.http import models

from backend import rag_graph, vector_store


def _reset_bm25_state(monkeypatch):
    monkeypatch.setattr(vector_store, "_QDRANT_SERVER_VERSION", None)
    monkeypatch.setattr(vector_store, "_BM25_INDEXED_COLLECTIONS", set())


def test_native_bm25_index_is_built_from_existing_payload_without_reembedding(monkeypatch):
    captured = {"index_calls": []}

    class FakeQdrant:
        def info(self):
            return SimpleNamespace(version="1.20.0")

        def get_collection(self, collection_name):
            captured["collection_name"] = collection_name
            return SimpleNamespace(payload_schema={})

        def create_payload_index(self, **kwargs):
            captured["index_calls"].append(kwargs)

    _reset_bm25_state(monkeypatch)
    monkeypatch.setattr(vector_store, "qdrant_client", FakeQdrant())

    first_created = vector_store.ensure_bm25_index("papeer_existing_session")
    second_created = vector_store.ensure_bm25_index("papeer_existing_session")

    assert first_created is True
    assert second_created is False
    assert captured["collection_name"] == "papeer_existing_session"
    assert len(captured["index_calls"]) == 1
    call = captured["index_calls"][0]
    assert call["field_name"] == "page_content"
    assert call["field_schema"].type == models.TextIndexType.TEXT
    assert call["field_schema"].scoring is True
    assert call["wait"] is True


def test_native_bm25_index_rejects_qdrant_servers_older_than_120(monkeypatch):
    class FakeQdrant:
        def info(self):
            return SimpleNamespace(version="1.19.3")

    _reset_bm25_state(monkeypatch)
    monkeypatch.setattr(vector_store, "qdrant_client", FakeQdrant())

    with pytest.raises(
        vector_store.QdrantBM25CompatibilityError,
        match="1.20.0 or newer",
    ):
        vector_store.ensure_bm25_index("papeer_old_server")


def test_native_bm25_index_reuses_an_existing_compatible_index(monkeypatch):
    compatible_index = SimpleNamespace(
        data_type=models.PayloadSchemaType.TEXT,
        params=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            scoring=True,
        ),
    )
    captured = {"index_calls": 0}

    class FakeQdrant:
        def info(self):
            return SimpleNamespace(version="1.20.0")

        def get_collection(self, collection_name):
            return SimpleNamespace(
                payload_schema={"page_content": compatible_index}
            )

        def create_payload_index(self, **kwargs):
            captured["index_calls"] += 1

    _reset_bm25_state(monkeypatch)
    monkeypatch.setattr(vector_store, "qdrant_client", FakeQdrant())

    created = vector_store.ensure_bm25_index("papeer_indexed")

    assert created is False
    assert captured["index_calls"] == 0
    assert "papeer_indexed" in vector_store._BM25_INDEXED_COLLECTIONS


def test_native_bm25_upgrade_preserves_existing_text_index_settings(monkeypatch):
    existing_params = models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.MULTILINGUAL,
        lowercase=False,
        phrase_matching=True,
        scoring=False,
    )
    captured = {}

    class FakeQdrant:
        def info(self):
            return SimpleNamespace(version="1.20.0")

        def get_collection(self, collection_name):
            return SimpleNamespace(
                payload_schema={
                    "page_content": SimpleNamespace(
                        data_type=models.PayloadSchemaType.TEXT,
                        params=existing_params,
                    )
                }
            )

        def create_payload_index(self, **kwargs):
            captured.update(kwargs)

    _reset_bm25_state(monkeypatch)
    monkeypatch.setattr(vector_store, "qdrant_client", FakeQdrant())

    created = vector_store.ensure_bm25_index("papeer_existing_text_index")

    assert created is True
    upgraded = captured["field_schema"]
    assert upgraded.tokenizer == models.TokenizerType.MULTILINGUAL
    assert upgraded.lowercase is False
    assert upgraded.phrase_matching is True
    assert upgraded.scoring is True


def test_hybrid_search_uses_dense_bm25_rrf_and_preserves_payload_metadata(monkeypatch):
    captured = {}

    class FakeEmbeddings:
        def embed_query(self, query):
            captured["embedded_query"] = query
            return [0.1, 0.2, 0.3]

    class FakeQdrant:
        def query_points(self, **kwargs):
            captured["query"] = kwargs
            return SimpleNamespace(points=[
                SimpleNamespace(
                    payload={
                        "page_content": "L3 performance bonus target: 10% of CTC.",
                        "metadata": {
                            "title": "Policy Manual",
                            "page_number": 6,
                            "element_type": "Table",
                        },
                    },
                    score=0.08,
                ),
                SimpleNamespace(
                    payload={
                        "page_content": "Research paper evidence.",
                        "metadata": {
                            "title": "Research Paper",
                            "page_number": 9,
                        },
                    },
                    score=0.06,
                ),
                SimpleNamespace(
                    payload={
                        "page_content": "L3 individual multiplier table.",
                        "metadata": {
                            "title": "Policy Manual",
                            "page_number": 14,
                            "element_type": "Table",
                        },
                    },
                    score=0.05,
                ),
            ])

    monkeypatch.setattr(vector_store, "get_vectorstore", lambda session_id: object())
    monkeypatch.setattr(vector_store, "ensure_bm25_index", lambda name: True)
    monkeypatch.setattr(vector_store, "_QDRANT_SERVER_VERSION", (1, 20, 3))
    monkeypatch.setattr(vector_store, "embeddings", FakeEmbeddings())
    monkeypatch.setattr(vector_store, "qdrant_client", FakeQdrant())

    result = vector_store.search(
        "L3 bonus multiplier",
        session_id="session-123",
        k=2,
        source_title="Policy Manual",
    )

    assert captured["embedded_query"] == "L3 bonus multiplier"
    request = captured["query"]
    assert request["collection_name"] == "papeer_session_123"
    assert request["limit"] == 24
    assert request["with_payload"] is True
    assert request["with_vectors"] is False
    assert request.get("filter") is None
    assert len(request["prefetch"]) == 2

    dense_prefetch, bm25_prefetch = request["prefetch"]
    assert dense_prefetch.query == [0.1, 0.2, 0.3]
    assert dense_prefetch.limit == 24
    assert dense_prefetch.filter is None
    assert isinstance(bm25_prefetch.query, models.TextQuery)
    assert bm25_prefetch.query.text == "L3 bonus multiplier"
    assert bm25_prefetch.using == "page_content"
    assert bm25_prefetch.limit == 24
    assert bm25_prefetch.filter is None
    assert isinstance(request["query"], models.FusionQuery)
    assert request["query"].fusion == models.Fusion.RRF

    assert len(result) == 2
    assert [doc.metadata["page_number"] for doc in result] == [6, 14]
    assert all(doc.metadata["title"] == "Policy Manual" for doc in result)
    assert result[0].page_content.startswith("L3 performance bonus target")
    trace = result[0].metadata["_papeer_retrieval"]
    assert trace["strategy"] == "dense_vector+native_bm25"
    assert trace["fusion"] == "rrf"
    assert trace["qdrant_server_version"] == "1.20.3"
    assert trace["bm25_payload_field"] == "page_content"
    assert trace["bm25_index_created"] is True
    assert trace["candidate_limit_per_retriever"] == 24
    assert trace["source_title_filter"] == "Policy Manual"
    assert trace["source_filter_mode"] == "client_side_exact_post_filter"
    assert trace["rrf_score"] == pytest.approx(0.08)


def test_hybrid_search_can_skip_missing_collection_creation_for_claim_verification(monkeypatch):
    class MissingCollectionQdrant:
        def collection_exists(self, collection_name):
            return False

    monkeypatch.setattr(vector_store, "qdrant_client", MissingCollectionQdrant())
    monkeypatch.setattr(
        vector_store,
        "get_vectorstore",
        lambda session_id: pytest.fail("Read-only claim verification must not create a collection."),
    )

    assert vector_store.search(
        "find the original claim",
        session_id="session-missing",
        create_collection_if_missing=False,
    ) == []


def test_hybrid_search_returns_no_results_for_blank_query(monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "get_vectorstore",
        lambda session_id: pytest.fail("Blank queries must not contact Qdrant."),
    )

    assert vector_store.search("   ", session_id="session-empty") == []


def test_tavily_basic_search_deduplicates_tracking_variants_and_exposes_source_metadata(monkeypatch):
    captured = {}

    class FakeTavily:
        def __init__(self, api_key):
            captured["api_key"] = api_key

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            captured["query"] = query
            captured["max_results"] = max_results
            captured["search_depth"] = search_depth
            captured["include_raw_content"] = include_raw_content
            return {
                "results": [
                    {
                        "title": "Official policy update",
                        "url": "https://www.example.org/policy/update?utm_source=newsletter",
                        "content": "The official policy was updated on 12 December.",
                        "raw_content": "Official source page: The policy takes effect on 12 December 2026. The effective date is confirmed in the published circular.",
                        "published_date": "2026-12-12",
                        "score": 0.94,
                    },
                    {
                        "title": "Duplicate policy update",
                        "url": "https://example.org/policy/update#section",
                        "content": "A duplicate result for the same page.",
                        "published_date": "2026-12-12",
                        "score": 0.90,
                    },
                    {
                        "title": "Empty result",
                        "url": "https://example.net/empty",
                        "content": "",
                        "score": 0.70,
                    },
                    {
                        "title": "Second useful source",
                        "url": "https://example.net/research",
                        "snippet": "A separate source with relevant research details.",
                        "published_date": "2026-11-30",
                        "score": 0.82,
                    },
                ]
            }

    monkeypatch.setattr(rag_graph, "TavilyClient", FakeTavily)

    result = rag_graph.web_search.func(
        optimized_query="official policy update",
        max_results=3,
        current_docs=[],
        tool_call_id="call-web",
    )

    assert captured["query"] == "official policy update"
    assert captured["max_results"] == 3
    assert captured["search_depth"] == "basic"
    assert captured["include_raw_content"] == "markdown"
    assert isinstance(result[0], ToolMessage)
    docs = result[1].update["retrieved_docs"]
    assert len(docs) == 2
    assert docs[0].metadata["url"] == (
        "https://www.example.org/policy/update?utm_source=newsletter"
    )
    assert docs[0].metadata["canonical_url"] == "https://example.org/policy/update"
    assert docs[0].metadata["domain"] == "example.org"
    assert docs[0].metadata["published_date"] == "2026-12-12"
    assert docs[0].metadata["search_score"] == pytest.approx(0.94)
    assert docs[0].metadata["raw_content_available"] is True
    assert docs[0].metadata["raw_content_truncated"] is False
    assert docs[1].metadata["raw_content_available"] is False
    assert docs[1].metadata["raw_content_truncated"] is False
    assert "The effective date is confirmed in the published circular." in docs[0].page_content
    assert "published=2026-12-12" in result[0].content
    assert "tavily_score=0.940" in result[0].content



def test_tavily_raw_page_content_is_bounded_and_truncation_is_traced(monkeypatch):
    raw_content = ("Extracted source text. " * 700) + "TRUNCATED_TAIL_MARKER"

    class FakeTavily:
        def __init__(self, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            assert include_raw_content == "markdown"
            return {
                "results": [{
                    "title": "Long source page",
                    "url": "https://example.org/long-source",
                    "content": "Short search result summary.",
                    "raw_content": raw_content,
                }]
            }

    monkeypatch.setattr(rag_graph, "TavilyClient", FakeTavily)
    result = rag_graph.web_search.func(
        optimized_query="long source",
        max_results=1,
        current_docs=[],
        tool_call_id="call-long-source",
    )

    document = result[1].update["retrieved_docs"][0]
    assert document.metadata["raw_content_available"] is True
    assert document.metadata["raw_content_truncated"] is True
    assert document.metadata["raw_content_chars"] == rag_graph.MAX_TAVILY_RAW_CONTENT_CHARS
    assert len(document.page_content) < rag_graph.MAX_TAVILY_RAW_CONTENT_CHARS + 100
    assert "TRUNCATED_TAIL_MARKER" not in document.page_content


def test_tavily_rejects_previous_meridian_entity_mismatch_results(monkeypatch):
    fixture_path = Path(__file__).parent / "fixtures" / "tavily_entity_mismatch_results.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    class FakeTavily:
        def __init__(self, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            assert query == fixture["optimized_query"]
            assert max_results == 3
            assert search_depth == "basic"
            return {"results": fixture["results"]}

    monkeypatch.setattr(rag_graph, "TavilyClient", FakeTavily)

    result = rag_graph.web_search.func(
        optimized_query=fixture["optimized_query"],
        max_results=3,
        current_docs=[],
        tool_call_id="call-meridian-mismatch",
        entity_name=fixture["entity_name"],
    )

    assert len(result) == 2
    assert isinstance(result[0], ToolMessage)
    message = result[0].content
    assert "**0 matched the requested entity 'Meridian Arcworks'**" in message
    assert "3 mismatched result(s) were excluded" in message
    assert "NOT added to answer evidence" in message
    assert "facebook.com" in message
    assert "sec.gov" in message
    assert "Meridian Health Services" in message
    assert "Meridian Arcworks" in message
    excluded_docs = result[1].update["retrieved_docs"]
    assert len(excluded_docs) == 3
    assert all(doc.metadata["excluded_entity_mismatch"] for doc in excluded_docs)
    assert rag_graph._dedupe_docs(excluded_docs) == []
    assert fixture["expected"]["accepted_results"] == 0
    assert fixture["expected"]["excluded_results"] == 3


def test_tavily_keeps_exact_entity_match_and_marks_match_provenance(monkeypatch):
    class FakeTavily:
        def __init__(self, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            return {
                "results": [
                    {
                        "title": "FY26 performance bonus update",
                        "url": "https://www.meridianarcworks.com/news/bonus-update",
                        "content": "The FY26 performance bonus programme was updated.",
                        "published_date": "2026-12-12",
                        "score": 0.91,
                    },
                    {
                        "title": "Meridian Health Services bonus news",
                        "url": "https://example.org/meridian-health",
                        "content": "A separate health-services organization's bonus news.",
                        "score": 0.99,
                    },
                ]
            }

    monkeypatch.setattr(rag_graph, "TavilyClient", FakeTavily)

    result = rag_graph.web_search.func(
        optimized_query="Meridian Arcworks FY26 performance bonus update",
        max_results=3,
        current_docs=[],
        tool_call_id="call-meridian-match",
        entity_name="Meridian Arcworks",
    )

    assert len(result) == 2
    assert isinstance(result[0], ToolMessage)
    assert "kept 1 result(s) matching 'Meridian Arcworks'" in result[0].content
    assert "excluded 1 mismatched result(s)" in result[0].content

    docs = result[1].update["retrieved_docs"]
    assert len(docs) == 2
    usable_docs = rag_graph._dedupe_docs(docs)
    assert len(usable_docs) == 1
    assert usable_docs[0].metadata["entity_name"] == "Meridian Arcworks"
    assert usable_docs[0].metadata["entity_match"] is True
    assert usable_docs[0].metadata["entity_match_method"] == "url_compact"
    manifest = rag_graph._build_document_citation_manifest(usable_docs)
    assert manifest[0]["domain"] == "meridianarcworks.com"
    assert manifest[0]["entity_name"] == "Meridian Arcworks"
    assert manifest[0]["entity_match"] is True
    assert manifest[0]["entity_match_method"] == "url_compact"


def test_tavily_mismatch_urls_are_deduplicated_on_follow_up_search(monkeypatch):
    fixture_path = Path(__file__).parent / "fixtures" / "tavily_entity_mismatch_results.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    class FirstSearch:
        def __init__(self, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            return {"results": fixture["results"]}

    monkeypatch.setattr(rag_graph, "TavilyClient", FirstSearch)
    first = rag_graph.web_search.func(
        optimized_query=fixture["optimized_query"],
        max_results=3,
        current_docs=[],
        tool_call_id="call-first-mismatch",
        entity_name=fixture["entity_name"],
    )
    rejected_docs = first[1].update["retrieved_docs"]
    assert len(rejected_docs) == 3

    class SecondSearch:
        def __init__(self, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            return {
                "results": [
                    {
                        "title": "Same Meridian Health Services post",
                        "url": fixture["results"][0]["url"] + "?utm_source=retry",
                        "content": fixture["results"][0]["content"],
                        "score": 0.99,
                    },
                    {
                        "title": "FY26 performance bonus update",
                        "url": "https://www.meridianarcworks.com/news/bonus-update",
                        "content": "The FY26 performance bonus programme was updated.",
                        "score": 0.91,
                    },
                ]
            }

    monkeypatch.setattr(rag_graph, "TavilyClient", SecondSearch)
    second = rag_graph.web_search.func(
        optimized_query="Meridian Arcworks official FY26 bonus update",
        max_results=3,
        current_docs=rejected_docs,
        tool_call_id="call-second-search",
        entity_name="Meridian Arcworks",
    )

    assert len(second) == 2
    assert isinstance(second[0], ToolMessage)
    assert "kept 1 result(s) matching 'Meridian Arcworks'" in second[0].content
    updated_docs = second[1].update["retrieved_docs"]
    assert len(updated_docs) == 4
    usable_docs = rag_graph._dedupe_docs(updated_docs)
    assert len(usable_docs) == 1
    assert usable_docs[0].metadata["title"] == "FY26 performance bonus update"


def test_web_search_trace_records_the_named_entity_argument():
    user = HumanMessage(content="Find official updates for Meridian Arcworks.")
    call = AIMessage(
        content="",
        tool_calls=[{
            "name": "web_search",
            "args": {
                "optimized_query": "Meridian Arcworks official bonus update",
                "max_results": 3,
                "entity_name": "Meridian Arcworks",
            },
            "id": "call-web-entity",
            "type": "tool_call",
        }],
    )
    result = ToolMessage(
        content="Tavily returned 3 results; 0 matched the named entity.",
        tool_call_id="call-web-entity",
    )

    trace = rag_graph._collect_current_turn_tool_trace([user, call, result])

    assert trace["tool_calls"][0]["tool"] == "web_search"
    assert trace["tool_calls"][0]["arguments"]["entity_name"] == "Meridian Arcworks"
    assert "0 matched" in trace["tool_results"][0]["result_preview"]


def test_tavily_search_skips_pages_already_retrieved_in_the_same_turn(monkeypatch):
    class FakeTavily:
        def __init__(self, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            return {
                "results": [
                    {
                        "title": "Same official policy",
                        "url": "https://example.org/policy/update?utm_campaign=second-search",
                        "content": "This page was already retrieved in the previous search.",
                        "score": 0.95,
                    },
                    {
                        "title": "New official policy source",
                        "url": "https://example.net/policy/change",
                        "content": "A different and potentially useful primary source.",
                        "score": 0.88,
                    },
                ]
            }

    monkeypatch.setattr(rag_graph, "TavilyClient", FakeTavily)
    existing = [
        Document(
            page_content="Previously retrieved content.",
            metadata={
                "url": "https://www.example.org/policy/update?utm_source=first-search",
                "search_query": "first query",
                "element_type": "Web",
            },
        )
    ]

    result = rag_graph.web_search.func(
        optimized_query="targeted follow-up query",
        max_results=3,
        current_docs=existing,
        tool_call_id="call-web-follow-up",
    )

    new_docs = result[1].update["retrieved_docs"]
    assert len(new_docs) == 2
    assert new_docs[0] is existing[0]
    assert len(new_docs[1:]) == 1
    assert new_docs[1].metadata["title"] == "New official policy source"


def test_tavily_search_reports_when_every_result_was_already_retrieved(monkeypatch):
    class FakeTavily:
        def __init__(self, api_key):
            pass

        def search(self, query, *, max_results, search_depth, include_raw_content=None):
            return {
                "results": [{
                    "title": "Same result",
                    "url": "https://example.org/article?utm_source=repeat",
                    "content": "Previously collected content.",
                    "score": 0.9,
                }]
            }

    monkeypatch.setattr(rag_graph, "TavilyClient", FakeTavily)
    existing = [
        Document(
            page_content="Previously collected content.",
            metadata={
                "url": "https://example.org/article",
                "search_query": "first query",
                "element_type": "Web",
            },
        )
    ]

    result = rag_graph.web_search.func(
        optimized_query="same page again",
        max_results=3,
        current_docs=existing,
        tool_call_id="call-web-repeat",
    )

    assert len(result) == 1
    assert isinstance(result[0], ToolMessage)
    assert "no new usable, unique pages" in result[0].content


def test_explicit_live_web_only_request_is_detected_without_false_positive():
    assert rag_graph._requires_web_only_search(
        "Search the live web only for recent official Meridian Arcworks policy updates."
    )
    assert rag_graph._requires_web_only_search(
        "Use only web sources; do not consult uploaded documents."
    )
    assert not rag_graph._requires_web_only_search(
        "Use the uploaded policy manual and search the web for context."
    )


def test_router_enforces_web_only_mode_even_when_documents_are_loaded(monkeypatch):
    monkeypatch.setattr(
        rag_graph,
        "router_chain",
        SimpleNamespace(invoke=lambda *_: pytest.fail(
            "The general router must be bypassed for an explicit web-only request."
        )),
    )
    query = (
        "Search the live web only for recent official Meridian Arcworks announcements. "
        "Do not use uploaded documents."
    )
    result = rag_graph.router_node({
        "original_query": query,
        "query": query,
        "available_documents": ["Meridian_Arcworks_Policy_Manual"],
        "messages": [HumanMessage(content=query)],
    })

    assert result == {"route": "retrieve", "web_only_mode": True}


def test_web_only_agent_uses_a_model_with_only_tavily_available(monkeypatch):
    captured = {}

    response = AIMessage(
        content="",
        tool_calls=[{
            "name": "web_search",
            "args": {
                "optimized_query": "Meridian Arcworks official L3 bonus update",
                "max_results": 3,
                "entity_name": "Meridian Arcworks",
            },
            "id": "call-web-only",
            "type": "tool_call",
        }],
    )

    class FakeWebOnlyModel:
        def invoke(self, messages):
            captured["messages"] = messages
            return response

    monkeypatch.setattr(rag_graph, "web_only_retrieval_llm", FakeWebOnlyModel())
    monkeypatch.setattr(
        rag_graph,
        "retrieval_llm",
        SimpleNamespace(invoke=lambda *_: pytest.fail("Mixed retrieval model must not be used.")),
    )

    query = "Search the live web only for official Meridian Arcworks bonus updates."
    result = rag_graph.agent_node({
        "original_query": query,
        "query": query,
        "web_only_mode": True,
        "retrieval_attempts": 0,
        "available_documents": ["Meridian_Arcworks_Policy_Manual"],
        "messages": [HumanMessage(content=query)],
    })

    assert [tool.name for tool in rag_graph.WEB_ONLY_TOOLS] == ["web_search"]
    assert response.tool_calls[0]["name"] == "web_search"
    assert "live web" in captured["messages"][0]["content"].lower()
    assert "qdrant" in captured["messages"][0]["content"].lower()
    assert result["retrieval_attempts"] == 1


def test_web_only_agent_routing_uses_isolated_tool_node():
    pending = AIMessage(
        content="",
        tool_calls=[{
            "name": "web_search",
            "args": {
                "optimized_query": "Meridian Arcworks official bonus update",
                "max_results": 3,
                "entity_name": "Meridian Arcworks",
            },
            "id": "call-web-only-routing",
            "type": "tool_call",
        }],
    )

    assert rag_graph.agent_routing({
        "web_only_mode": True,
        "messages": [pending],
    }) == "web_only_retrieval"
    assert rag_graph.agent_routing({
        "web_only_mode": False,
        "messages": [pending],
    }) == "retrieval"


def test_web_only_query_rewrite_preserves_call_budget_and_source_scope(monkeypatch):
    captured = {}

    def fake_invoke(messages):
        captured["messages"] = messages
        return SimpleNamespace(content="Meridian Arcworks official L3 bonus policy announcement")

    monkeypatch.setattr(rag_graph, "llm", SimpleNamespace(invoke=fake_invoke))
    result = rag_graph.query_rewrite_node({
        "original_query": (
            "Search the live web only for official Meridian Arcworks L3 bonus policy updates."
        ),
        "query": "Meridian Arcworks bonus update",
        "rewrite_count": 0,
        "retrieval_attempts": 2,
        "web_only_mode": True,
    })

    assert result["retrieval_attempts"] == 2
    assert result["rewrite_count"] == 1
    assert "STRICT SOURCE CONSTRAINT" in captured["messages"][1]["content"]


def test_web_only_no_evidence_answer_never_exposes_uploaded_document_sources(monkeypatch):
    monkeypatch.setattr(
        rag_graph,
        "_stream_model_answer",
        lambda *_: pytest.fail("An unsupported web-only answer must not invoke free-form generation."),
    )
    uploaded_doc = Document(
        page_content="Fictional baseline bonus policy text.",
        metadata={
            "title": "Meridian_Arcworks_Policy_Manual",
            "source": "Meridian_Arcworks_Policy_Manual.pdf",
            "page_number": 14,
            "element_type": "Text",
        },
    )

    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "web_only_mode": True,
        "original_query": "Search the live web only for an official L3 bonus policy update.",
        "query": "Search the live web only for an official L3 bonus policy update.",
        "messages": [HumanMessage(content="Search the live web only for an official L3 bonus policy update.")],
        "retrieved_docs": [uploaded_doc],
        "is_relevant": False,
        "rewrite_count": 1,
        "relevance_reason": "No relevant live-web evidence was found.",
    })

    assert "I did not find a matching, relevant official live-web source" in result["answer"]
    assert "uploaded documents and Qdrant were not consulted" in result["answer"]
    assert "Meridian_Arcworks_Policy_Manual" not in result["answer"]
    assert result["citation_manifest"] == []

