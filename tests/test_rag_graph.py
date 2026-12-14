from __future__ import annotations

from types import SimpleNamespace
import inspect

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from backend import rag_graph, vector_store
from backend.models import RelevancyDecision


def _doc(content: str, *, title: str = "Policy Manual", page: int = 7, kind: str = "Text"):
    return Document(
        page_content=content,
        metadata={
            "title": title,
            "source": "policy.pdf",
            "page_number": page,
            "element_type": kind,
        },
    )


def test_router_receives_original_question_and_uploaded_document_titles(monkeypatch):
    captured = {}

    class FakeRouter:
        def invoke(self, values):
            captured.update(values)
            from backend.models import RouterDecision
            return RouterDecision(route="retrieve")

    monkeypatch.setattr(rag_graph, "router_chain", FakeRouter())
    result = rag_graph.router_node({
        "messages": [HumanMessage(content="calculate the policy bonus")],
        "original_query": "calculate the policy bonus",
        "query": "rewritten search phrase",
        "available_documents": ["Meridian Arcworks Policy Manual", "Research Paper A"],
    })

    assert result == {"route": "retrieve", "web_only_mode": False}
    assert captured["query"] == "calculate the policy bonus"
    assert "Meridian Arcworks Policy Manual" in captured["available_documents"]
    assert "Research Paper A" in captured["available_documents"]


def test_retrieval_agent_sees_current_turn_evidence_and_not_old_chat_history(monkeypatch):
    captured = {}

    class FakeAgent:
        def invoke(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(tool_calls=[])

    monkeypatch.setattr(rag_graph, "retrieval_llm", FakeAgent())
    current_tool_call = AIMessage(
        content="",
        tool_calls=[{
            "name": "retrieve_from_vectorstore",
            "args": {"query": "bonus target", "k": 4},
            "id": "call-current",
            "type": "tool_call",
        }],
    )
    evidence_message = ToolMessage(
        content="[Result 1] title=Policy Manual; page=14\nL3 bonus target is 10%.",
        tool_call_id="call-current",
    )
    state = {
        "messages": [
            HumanMessage(content="old question about annual leave"),
            AIMessage(content="old answer"),
            HumanMessage(content="calculate the L3 performance bonus"),
            current_tool_call,
            evidence_message,
        ],
        "query": "calculate the L3 performance bonus",
        "available_documents": ["Policy Manual"],
        "retrieval_attempts": 1,
    }

    result = rag_graph.agent_node(state)
    prompt_messages = captured["messages"]

    assert result == {}
    assert "Policy Manual" in prompt_messages[0]["content"]
    assert "L3 bonus target is 10%" in prompt_messages[-1].content
    assert not any(
        "old question about annual leave" in getattr(message, "content", "")
        for message in prompt_messages
    )


def test_retrieval_tool_choice_is_automatic_so_agent_can_stop():
    assert rag_graph.RETRIEVAL_TOOL_CHOICE == "auto"


def test_source_title_filter_is_optional_for_retrieval_tool_calls():
    parameter = inspect.signature(rag_graph.retrieve_from_vectorstore.func).parameters["source_title"]
    assert parameter.default is None


def test_document_preview_includes_source_page_type_and_later_candidates():
    docs = [
        _doc(f"Evidence chunk {index}", page=index, kind="Table" if index == 8 else "Text")
        for index in range(1, 9)
    ]

    preview = rag_graph._format_document_previews(
        docs,
        max_documents=8,
        max_characters=850,
    )

    assert "title=Policy Manual" in preview
    assert "page=8" in preview
    assert "type=Table" in preview
    assert "Evidence chunk 8" in preview


def test_relevance_check_reviews_more_than_first_three_chunks_and_original_query(monkeypatch):
    captured = {}

    class FakeRelevance:
        def invoke(self, messages):
            captured["prompt"] = messages[-1]["content"]
            return RelevancyDecision(is_relevant=True, reason="The exact policy rows are present.")

    monkeypatch.setattr(rag_graph, "relevancy_llm", FakeRelevance())
    docs = [
        _doc(f"Mostly unrelated background {index}", page=index)
        for index in range(1, 8)
    ]
    docs.append(_doc("The exact requested approval threshold is ₹50,00,000.", page=20, kind="Table"))

    result = rag_graph.relevancy_check_node({
        "query": "rewritten keywords for procurement",
        "original_query": "What approval applies at exactly ₹50,00,000?",
        "retrieved_docs": docs,
    })

    assert result["is_relevant"] is True
    assert result["relevance_reason"] == "The exact policy rows are present."
    assert "What approval applies at exactly ₹50,00,000?" in captured["prompt"]
    assert "The exact requested approval threshold is ₹50,00,000." in captured["prompt"]


def test_query_rewrite_preserves_first_pass_evidence(monkeypatch):
    class FakeLLM:
        def invoke(self, messages):
            return SimpleNamespace(content="targeted search for L3 bonus target and rating multiplier")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    existing_docs = [_doc("L3 bonus target equals 10%.", page=6)]
    result = rag_graph.query_rewrite_node({
        "original_query": "Calculate the L3 performance bonus.",
        "query": "performance bonus calculation",
        "rewrite_count": 0,
        "retrieved_docs": existing_docs,
        "retrieval_attempts": 3,
    })

    assert result["query"].startswith("targeted search")
    assert "retrieved_docs" not in result
    assert result["retrieval_attempts"] == 0
    assert result["rewrite_count"] == 1
    assert result["messages"][0].name == "internal_retrieval_query"


def test_source_scoped_retrieval_no_match_keeps_document_scope(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        rag_graph,
        "vs_search",
        lambda **kwargs: captured.update(kwargs) or [],
    )

    result = rag_graph.retrieve_from_vectorstore.func(
        query="L3 bonus formula",
        k=4,
        session_id="session-123",
        current_docs=[],
        available_documents=[
            "Meridian_Arcworks_Policy_Manual",
            "GPT-4 Technical Report",
        ],
        tool_call_id="call-scoped-no-match",
        source_title="Meridian_Arcworks_Policy_Manual",
    )

    assert captured["source_title"] == "Meridian_Arcworks_Policy_Manual"
    assert len(result) == 1
    assert isinstance(result[0], ToolMessage)
    assert "keeping source_title='Meridian_Arcworks_Policy_Manual'" in result[0].content
    assert "Do not remove this source scope" in result[0].content
    assert "session-wide" not in result[0].content
    assert "Never drop an explicit user-requested source restriction" in rag_graph.RETRIEVE_SYSTEM


def test_retrieval_tool_preview_and_audit_include_qdrant_hybrid_trace(monkeypatch):
    retrieval_trace = {
        "strategy": "dense_vector+native_bm25",
        "fusion": "rrf",
        "qdrant_server_version": "1.20.3",
        "bm25_payload_field": "page_content",
        "bm25_index_created": True,
        "candidate_limit_per_retriever": 20,
        "requested_result_count": 5,
        "source_title_filter": "Meridian_Arcworks_Policy_Manual",
        "source_filter_mode": "client_side_exact_post_filter",
        "query": "L3 bonus formula",
        "rrf_score": 0.03125,
    }
    document = Document(
        page_content="L3 bonus target is 10% of CTC.",
        metadata={
            "title": "Meridian_Arcworks_Policy_Manual",
            "source": "Meridian_Arcworks_Policy_Manual.pdf",
            "page_number": 6,
            "element_type": "Table",
            "_papeer_retrieval": retrieval_trace,
        },
    )
    monkeypatch.setattr(rag_graph, "vs_search", lambda **kwargs: [document])

    tool_result = rag_graph.retrieve_from_vectorstore.func(
        query="L3 bonus formula",
        k=5,
        session_id="session-123",
        current_docs=[],
        available_documents=["Meridian_Arcworks_Policy_Manual"],
        tool_call_id="call-hybrid",
        source_title="Meridian_Arcworks_Policy_Manual",
    )

    assert isinstance(tool_result[0], ToolMessage)
    assert "strategy=dense vector + native BM25" in tool_result[0].content
    assert "fusion=RRF" in tool_result[0].content
    assert "server=1.20.3" in tool_result[0].content
    assert "created during this search" in tool_result[0].content
    assert "candidate limit per retriever=20" in tool_result[0].content
    assert "bounded client-side post-filter" in tool_result[0].content
    assert "rrf_score=0.0312" in tool_result[0].content

    traces = rag_graph._collect_document_retrieval_traces([document, document])
    assert len(traces) == 1
    assert traces[0]["strategy"] == "dense_vector+native_bm25"
    assert traces[0]["fusion"] == "rrf"
    assert traces[0]["source_filter_mode"] == "client_side_exact_post_filter"
    assert traces[0]["returned_chunks"] == 2
    assert traces[0]["rrf_scores"] == [0.03125, 0.03125]


def test_final_answer_uses_original_question_and_source_page_labels(monkeypatch):
    captured = {}

    class FakeLLM:
        def stream(self, messages):
            captured["prompt"] = messages[-1]["content"]
            yield SimpleNamespace(content="The policy target is ")
            yield SimpleNamespace(content="10% [S1].")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "rewritten retrieval phrase",
        "original_query": "What is the L3 bonus target?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [_doc("L3 performance bonus target: 10% of CTC.", page=6)],
    })

    assert result["answer"].startswith("The policy target is 10% [S1].")
    assert "### Retrieved source map" in result["answer"]
    assert "[S1] **Policy Manual**" in result["answer"]
    assert "page 6" in result["answer"]
    assert result["citation_manifest"][0]["citation_id"] == "S1"
    assert result["turn_audit"][0]["route"] == "retrieve"
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["S1"]
    assert result["turn_audit"][0]["missing_inline_citations"] is False
    assert "What is the L3 bonus target?" in captured["prompt"]
    assert "rewritten retrieval phrase" not in captured["prompt"]
    assert "[S1] Title: Policy Manual" in captured["prompt"]
    assert "page 6" in captured["prompt"]
    assert "required input is absent" in captured["prompt"]
    assert "Avoid redundancy" in captured["prompt"]
    assert "explain each distinct idea once" in captured["prompt"]
    assert "comparison table" in captured["prompt"]
    assert "Do not add a later comparison section" in captured["prompt"]


def _mock_hybrid_qdrant_search(monkeypatch, docs, captured):
    class FakeEmbeddings:
        def embed_query(self, query):
            captured["embedded_query"] = query
            return [0.1, 0.2, 0.3]

    class FakeQdrant:
        def query_points(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(points=[
                SimpleNamespace(payload={
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                })
                for doc in docs
            ])

    monkeypatch.setattr(vector_store, "get_vectorstore", lambda session_id: object())
    monkeypatch.setattr(vector_store, "ensure_bm25_index", lambda collection: None)
    monkeypatch.setattr(vector_store, "embeddings", FakeEmbeddings())
    monkeypatch.setattr(vector_store, "qdrant_client", FakeQdrant())


def test_vector_search_scopes_source_title_with_bounded_client_side_post_filter(monkeypatch):
    captured = {}
    _mock_hybrid_qdrant_search(
        monkeypatch,
        [
            _doc("Policy evidence.", title="Policy Manual", page=4),
            _doc("Research evidence.", title="Research Paper", page=9),
            _doc("More policy evidence.", title="Policy Manual", page=5),
        ],
        captured,
    )

    result = vector_store.search(
        "expense reimbursement threshold",
        session_id="session-123",
        k=2,
        source_title="Policy Manual",
    )

    assert len(result) == 2
    assert all(doc.metadata["title"] == "Policy Manual" for doc in result)
    assert captured["embedded_query"] == "expense reimbursement threshold"
    assert captured["request"]["collection_name"] == "papeer_session_123"
    assert captured["request"]["limit"] == 24
    assert captured["request"].get("filter") is None
    assert all(item.filter is None for item in captured["request"]["prefetch"])
    assert captured["request"]["with_payload"] is True
    assert captured["request"]["with_vectors"] is False


def test_vector_search_source_scope_returns_empty_when_title_not_in_candidates(monkeypatch):
    captured = {}
    _mock_hybrid_qdrant_search(
        monkeypatch,
        [_doc("Research evidence.", title="Research Paper")],
        captured,
    )

    result = vector_store.search(
        "policy reimbursement",
        session_id="session-123",
        k=4,
        source_title="Policy Manual",
    )

    assert result == []
    assert captured["request"]["limit"] == 24
    assert captured["request"].get("filter") is None
    assert captured["request"]["prefetch"][0].filter is None
    assert captured["request"]["prefetch"][1].filter is None


def test_vector_search_without_source_filter_uses_bounded_candidate_pool_and_top_k(monkeypatch):
    captured = {}
    _mock_hybrid_qdrant_search(
        monkeypatch,
        [_doc(f"Evidence chunk {index}", title="Policy Manual", page=index) for index in range(1, 7)],
        captured,
    )

    result = vector_store.search("general question", session_id="session-123", k=4)

    assert captured["request"]["limit"] == 16
    assert captured["request"].get("filter") is None
    assert all(item.filter is None for item in captured["request"]["prefetch"])
    assert len(result) == 4


def test_direct_answer_uses_original_question(monkeypatch):
    captured = {}

    class FakeLLM:
        def stream(self, messages):
            captured["prompt"] = messages[-1]["content"]
            yield SimpleNamespace(content="Softmax converts logits ")
            yield SimpleNamespace(content="into probabilities.")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    result = rag_graph.generate_answer_node({
        "route": "direct_answer",
        "query": "rewritten search phrase",
        "original_query": "What is softmax?",
    })

    assert result["answer"] == "Softmax converts logits into probabilities."
    assert "What is softmax?" in captured["prompt"]
    assert "rewritten search phrase" not in captured["prompt"]
    audit = result["turn_audit"][0]
    assert audit["route"] == "direct_answer"
    assert audit["citation_manifest"] == []
    assert audit["citation_ids_in_answer"] == []
    assert audit["unmapped_citation_ids"] == []
    assert audit["missing_inline_citations"] is False
    assert audit["tool_trace"] == {"tool_calls": [], "tool_results": []}
    assert audit["verification_queries"] == []
    assert audit["verification_trace"] == []


def test_claim_verification_searches_original_claim(monkeypatch):
    captured = {"queries": []}

    class FakeTavily:
        def __init__(self, api_key):
            captured["api_key"] = api_key

        def search(self, query, *, max_results):
            captured["queries"].append((query, max_results))
            return {
                "results": [{
                    "title": "Search result",
                    "url": "https://example.com/paper",
                    "content": "A short research summary.",
                    "published_date": "2026-11-20",
                    "score": 0.91,
                }]
            }

    class FakeVerification:
        def invoke(self, messages):
            from backend.models import ClaimVerificationResult
            return ClaimVerificationResult(
                is_superseded=False,
                verdict_summary="No superseding work was identified in these results.",
                superseding_papers=[],
            )

    monkeypatch.setattr(rag_graph, "TavilyClient", FakeTavily)
    monkeypatch.setattr(rag_graph, "verification_llm", FakeVerification())

    result = rag_graph.verify_claim_node({
        "messages": [HumanMessage(content="internal rewritten phrase")],
        "query": "internal rewritten phrase",
        "original_query": "Check whether the paper's central claim is still valid.",
    })

    assert len(captured["queries"]) == 2
    assert all(
        "Check whether the paper's central claim is still valid." in query
        for query, _ in captured["queries"]
    )
    assert all(max_results == 5 for _, max_results in captured["queries"])
    assert result["claim_verdict"].startswith("No superseding work")
    assert len(result["verification_results"]) == 1
    assert result["verification_results"][0]["url"] == "https://example.com/paper"
    assert result["verification_results"][0]["search_types"] == ["general_web", "arxiv_targeted"]
    assert result["verification_results"][0]["published_date"] == "2026-11-20"
    assert result["verification_queries"][0].startswith("recent research superseding")
    assert len(result["verification_trace"]) == 2
    assert [item["search_type"] for item in result["verification_trace"]] == [
        "general_web", "arxiv_targeted"
    ]
    assert all(item["provider"] == "Tavily" for item in result["verification_trace"])
    assert all(item["raw_result_count"] == 1 for item in result["verification_trace"])
    assert all(item["usable_unique_source_count"] == 1 for item in result["verification_trace"])


def test_document_citation_manifest_maps_title_section_page_and_table_location():
    document = Document(
        page_content="L3 bonus target: 10% of CTC.",
        metadata={
            "title": "Meridian_Arcworks_Policy_Manual",
            "source": "Meridian_Arcworks_Policy_Manual.pdf",
            "page_number": 6,
            "section_title": "3.2 Performance Bonus",
            "element_type": "Table",
            "table_index": 1,
            "table_part": 0,
            "row_start": 1,
            "row_end": 4,
        },
    )

    manifest = rag_graph._build_document_citation_manifest([document])

    assert manifest == [{
        "citation_id": "S1",
        "label": "[S1]",
        "source_kind": "document",
        "title": "Meridian_Arcworks_Policy_Manual",
        "source": "Meridian_Arcworks_Policy_Manual.pdf",
        "url": None,
        "section": "3.2 Performance Bonus",
        "page": 6,
        "element_type": "Table",
        "snippet": "L3 bonus target: 10% of CTC.",
        "evidence_count": 1,
        "table_index": 1,
        "table_part": 0,
        "row_start": 1,
        "row_end": 4,
    }]


def test_web_citation_manifest_includes_actual_title_url_and_publication_date():
    manifest = rag_graph._build_external_citation_manifest([{
        "title": "Official API Documentation",
        "url": "https://example.com/docs",
        "published_date": "2026-12-01",
        "search_types": ["general_web"],
        "snippet": "Current API reference.",
    }])

    assert manifest[0]["citation_id"] == "W1"
    assert manifest[0]["title"] == "Official API Documentation"
    assert manifest[0]["url"] == "https://example.com/docs"
    assert manifest[0]["published_date"] == "2026-12-01"


def test_source_map_reports_unknown_ids_and_maps_valid_ids():
    manifest = [{
        "citation_id": "S1",
        "label": "[S1]",
        "source_kind": "document",
        "title": "Policy Manual",
        "source": "policy.pdf",
        "section": "Section 3.2",
        "page": 6,
        "element_type": "Table",
    }]

    answer, cited, unmapped = rag_graph._append_source_map(
        "The target is 10% [S1]. An unsupported label [S9] was also emitted.",
        manifest,
    )

    assert cited == ["S1", "S9"]
    assert unmapped == ["S9"]
    assert "[S1] **Policy Manual**" in answer
    assert "section Section 3.2" in answer
    assert "page 6" in answer
    assert "Unmapped citation labels" in answer
    assert "[S9]" in answer


def test_source_map_is_still_present_when_model_omits_inline_citation():
    manifest = [{
        "citation_id": "S1",
        "label": "[S1]",
        "source_kind": "document",
        "title": "Policy Manual",
        "source": "policy.pdf",
        "page": 6,
    }]

    answer, cited, unmapped = rag_graph._append_source_map(
        "The policy target is 10%.",
        manifest,
    )

    assert cited == []
    assert unmapped == []
    assert "No inline source IDs were emitted" in answer
    assert "[S1] **Policy Manual**" in answer


def test_turn_audit_reducer_appends_and_bounds_recent_turns():
    old = [{"turn_id": str(index)} for index in range(25)]
    result = rag_graph._append_turn_audits(old, [{"turn_id": "new-turn"}])

    assert len(result) == 25
    assert result[0]["turn_id"] == "1"
    assert result[-1]["turn_id"] == "new-turn"


def test_turn_audit_captures_current_turn_tool_calls_and_results():
    user = HumanMessage(content="Find the office attendance rule.")
    call = AIMessage(
        content="",
        tool_calls=[{
            "name": "retrieve_from_vectorstore",
            "args": {"query": "L5 attendance 2027", "k": 4, "source_title": "Policy Manual"},
            "id": "call-1",
            "type": "tool_call",
        }],
    )
    tool_result = ToolMessage(
        content="Retrieved 2 chunks. [Result 1] page=3",
        tool_call_id="call-1",
    )

    trace = rag_graph._collect_current_turn_tool_trace([
        HumanMessage(content="Old question."),
        AIMessage(content="Old response"),
        user,
        call,
        tool_result,
    ])

    assert len(trace["tool_calls"]) == 1
    assert trace["tool_calls"][0]["tool"] == "retrieve_from_vectorstore"
    assert trace["tool_calls"][0]["arguments"]["query"] == "L5 attendance 2027"
    assert trace["tool_results"][0]["tool"] == "retrieve_from_vectorstore"
    assert "page=3" in trace["tool_results"][0]["result_preview"]

    retrieval_doc = _doc("L3 bonus target is 10%", page=6, kind="Table")
    retrieval_doc.metadata["_papeer_retrieval"] = {
        "strategy": "dense_vector+native_bm25",
        "fusion": "rrf",
        "qdrant_server_version": "1.20.3",
        "bm25_payload_field": "page_content",
        "bm25_index_created": True,
        "candidate_limit_per_retriever": 16,
        "requested_result_count": 4,
        "source_title_filter": "Policy Manual",
        "query": "L3 bonus target",
        "rrf_score": 0.03125,
    }
    audit = rag_graph._build_turn_audit_record(
        {
            "route": "retrieve",
            "original_query": "L3 bonus target",
            "retrieved_docs": [retrieval_doc, retrieval_doc],
            "messages": [user, call, tool_result],
            "retrieval_attempts": 1,
        },
        "L3 target is 10% [S1]",
        [{"citation_id": "S1"}],
    )
    assert len(audit["document_retrieval_trace"]) == 1
    assert audit["document_retrieval_trace"][0]["strategy"] == "dense_vector+native_bm25"
    assert audit["document_retrieval_trace"][0]["fusion"] == "rrf"
    assert audit["document_retrieval_trace"][0]["qdrant_server_version"] == "1.20.3"
    assert audit["document_retrieval_trace"][0]["bm25_index_created"] is True
    assert audit["document_retrieval_trace"][0]["returned_chunks"] == 2


def test_claim_answer_maps_superseding_paper_to_matching_tavily_url():
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Is the claim still valid?",
        "original_query": "Is the claim still valid?",
        "claim_verdict": "A later paper qualifies the claim.",
        "superseding_papers": [{
            "title": "Later Research",
            "url": "https://example.com/later-paper",
            "summary": "The later paper reports a limitation.",
        }],
        "verification_results": [{
            "title": "Later Research",
            "url": "https://example.com/later-paper",
            "snippet": "The later paper reports a limitation.",
            "published_date": "2026-11-20",
            "search_types": ["general_web"],
        }],
        "verification_queries": ["recent research superseding: claim"],
        "messages": [HumanMessage(content="Is the claim still valid?")],
    })

    assert "https://example.com/later-paper" in result["answer"]
    assert "[W1] **Later Research**" in result["answer"]
    assert result["citation_manifest"][0]["citation_id"] == "W1"
    assert result["citation_manifest"][0]["url"] == "https://example.com/later-paper"
    assert "search result mapping unavailable" not in result["answer"]
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["W1"]
    assert result["turn_audit"][0]["route"] == "verify_claim"
    assert result["turn_audit"][0]["verification_queries"] == ["recent research superseding: claim"]


def test_audit_flags_missing_inline_citation_even_when_source_map_is_appended(monkeypatch):
    class FakeLLM:
        def stream(self, messages):
            yield SimpleNamespace(content="The policy target is 10%.")
        def invoke(self, messages):
            return SimpleNamespace(content="The policy target is 10%.")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the L3 bonus target?",
        "original_query": "What is the L3 bonus target?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [_doc("L3 performance bonus target: 10% of CTC.", page=6)],
        "messages": [HumanMessage(content="What is the L3 bonus target?")],
    })

    assert "### Retrieved source map" in result["answer"]
    assert "[S1] **Policy Manual**" in result["answer"]
    assert result["turn_audit"][0]["citation_ids_in_answer"] == []
    assert result["turn_audit"][0]["missing_inline_citations"] is True
    assert result["turn_audit"][0]["citation_repair_attempted"] is True
    assert result["turn_audit"][0]["citation_repair_succeeded"] is False


def test_duplicate_table_renderings_collapse_to_best_structured_representation():
    flattened = Document(
        page_content="Document: Policy Manual Page: 6 Table 1 Grade Performancebonustarget L3 10%ofCTC",
        metadata={
            "title": "Policy Manual",
            "source": "policy.pdf",
            "page_number": 6,
            "element_type": "Table",
            "table_index": 1,
            "table_part": 0,
            "row_start": 1,
            "row_end": 4,
        },
    )
    formatted = Document(
        page_content=(
            "Document: Policy Manual Page: 6 Table 1\n"
            "| **Grade** | **Performance bonus target** |\n"
            "| --- | --- |\n"
            "| L3 | 10% of CTC |"
        ),
        metadata=dict(flattened.metadata),
    )

    unique = rag_graph._dedupe_docs([flattened, formatted])
    manifest = rag_graph._build_document_citation_manifest(unique)

    assert len(unique) == 1
    assert unique[0].page_content == formatted.page_content
    assert len(manifest) == 1
    assert manifest[0]["citation_id"] == "S1"
    assert manifest[0]["page"] == 6
    assert manifest[0]["table_index"] == 1


def test_multiple_arxiv_html_chunks_share_one_source_id_but_keep_chunk_traceability():
    url = "https://ar5iv.labs.arxiv.org/html/1910.06708"
    docs = [
        Document(
            page_content=f"Paper evidence from chunk {chunk_index}.",
            metadata={
                "title": "[1910.06708] Efficiently Embedding Dynamic Knowledge Graphs",
                "source": url,
                "url": url,
                "element_type": "CompositeElement",
                "chunk_index": chunk_index,
            },
        )
        for chunk_index in [31, 33, 2, 32, 28, 29, 30]
    ]

    context, manifest = rag_graph._prepare_answer_context(docs)

    assert len(manifest) == 1
    assert manifest[0]["citation_id"] == "S1"
    assert manifest[0]["evidence_count"] == 7
    assert manifest[0]["chunk_indices"] == [2, 28, 29, 30, 31, 32, 33]
    assert context.count("[S1] Title:") == 7
    assert "[S2] Title:" not in context


def test_same_document_different_pages_keep_separate_citation_ids():
    docs = [
        Document(
            page_content="Evidence from page 8.",
            metadata={
                "title": "GPT-4 Technical Report",
                "source": "https://arxiv.org/abs/2303.08774",
                "url": "https://arxiv.org/abs/2303.08774",
                "page_number": 8,
                "section_title": "4.1 Visual Inputs",
                "element_type": "Text",
            },
        ),
        Document(
            page_content="Evidence from page 10.",
            metadata={
                "title": "GPT-4 Technical Report",
                "source": "https://arxiv.org/abs/2303.08774",
                "url": "https://arxiv.org/abs/2303.08774",
                "page_number": 10,
                "section_title": "5 Limitations",
                "element_type": "Text",
            },
        ),
    ]

    manifest = rag_graph._build_document_citation_manifest(docs)

    assert [item["citation_id"] for item in manifest] == ["S1", "S2"]
    assert [item["page"] for item in manifest] == [8, 10]


def test_citation_repair_adds_valid_inline_label_without_rewriting_answer(monkeypatch):
    calls = {"count": 0}

    class FakeLLM:
        def stream(self, messages):
            calls["count"] += 1
            yield SimpleNamespace(content="The L3 bonus target is 10% of CTC.")
        def invoke(self, messages):
            calls["count"] += 1
            return SimpleNamespace(content="The L3 bonus target is 10% of CTC [S1].")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the L3 bonus target?",
        "original_query": "What is the L3 bonus target?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [_doc("The L3 bonus target is 10% of CTC.", page=6)],
        "messages": [HumanMessage(content="What is the L3 bonus target?")],
    })

    assert calls["count"] == 2
    assert result["answer"].startswith("The L3 bonus target is 10% of CTC [S1].")
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["S1"]
    assert result["turn_audit"][0]["unmapped_citation_ids"] == []
    assert result["turn_audit"][0]["missing_inline_citations"] is False
    assert result["turn_audit"][0]["citation_repair_attempted"] is True
    assert result["turn_audit"][0]["citation_repair_succeeded"] is True


def test_citation_repair_rejects_rewritten_answer_and_preserves_original(monkeypatch):
    calls = {"count": 0}

    class FakeLLM:
        def stream(self, messages):
            calls["count"] += 1
            yield SimpleNamespace(content="The L3 bonus target is 10%.")
        def invoke(self, messages):
            calls["count"] += 1
            return SimpleNamespace(content="The L3 bonus target equals 10% [S1].")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the L3 bonus target?",
        "original_query": "What is the L3 bonus target?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [_doc("The L3 bonus target is 10%.", page=6)],
        "messages": [HumanMessage(content="What is the L3 bonus target?")],
    })

    assert calls["count"] == 2
    assert result["answer"].startswith("The L3 bonus target is 10%.")
    assert result["turn_audit"][0]["citation_ids_in_answer"] == []
    assert result["turn_audit"][0]["missing_inline_citations"] is True
    assert result["turn_audit"][0]["citation_repair_attempted"] is True
    assert result["turn_audit"][0]["citation_repair_succeeded"] is False




def test_verification_results_group_arxiv_url_variants_and_keep_search_provenance():
    general_results = [
        {
            "title": "[1910.06708] Efficiently Embedding Dynamic Knowledge Graphs",
            "url": "https://ar5iv.arxiv.org/html/1910.06708",
            "content": "The original study discusses relation-path lengths.",
        },
        {
            "title": "[PDF] Efficiently Embedding Dynamic Knowledge Graphs | Semantic Scholar",
            "url": "https://www.semanticscholar.org/paper/577d8eaec36b875c7e85d4489245f0477dec2486",
            "content": "@article{Wu2019EfficientlyED, journal={ArXiv}, volume={abs/1910.06708}}",
        },
        {
            "title": "Updating Embeddings for Dynamic Knowledge Graphs",
            "url": "https://arxiv.org/html/2109.10896v1",
            "content": "A later work about updating dynamic knowledge graph embeddings.",
        },
    ]
    arxiv_results = [
        {
            "title": "[1910.06708v1] Efficiently Embedding Dynamic Knowledge Graphs",
            "url": "https://arxiv.org/abs/1910.06708v1",
            "content": "The same original paper in abstract form.",
        },
        {
            "title": "[2109.10896] Updating Embeddings for Dynamic Knowledge Graphs",
            "url": "https://arxiv.org/abs/2109.10896",
            "content": "The same later paper in abstract form.",
        },
    ]

    normalised = rag_graph._normalise_verification_results(general_results, arxiv_results)
    manifest = rag_graph._build_external_citation_manifest(normalised)

    assert len(normalised) == 2
    original = next(item for item in normalised if item["source_identity"] == "arxiv:1910.06708")
    assert len(original["source_urls"]) == 3
    assert "https://arxiv.org/abs/1910.06708v1" == original["url"]
    assert original["search_types"] == ["general_web", "arxiv_targeted"]
    assert original["evidence_count"] == 3
    assert len(manifest) == 2
    original_manifest = next(item for item in manifest if item["source_identity"] == "arxiv:1910.06708")
    assert original_manifest["citation_id"] == "W1"
    assert len(original_manifest["source_urls"]) == 3
    formatted_source = rag_graph._format_source_map_entry(original_manifest)
    assert "https://ar5iv.arxiv.org/html/1910.06708" in formatted_source
    assert "https://www.semanticscholar.org/paper/" in formatted_source


def test_claim_answer_without_superseding_papers_still_maps_returned_search_records():
    trace = [
        {
            "provider": "Tavily",
            "search_type": "general_web",
            "query": "recent research superseding claim",
            "raw_result_count": 2,
            "usable_unique_source_count": 2,
        }
    ]
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Verify a paper claim.",
        "original_query": "Verify a paper claim.",
        "claim_verdict": "The returned results do not directly test this specific claim.",
        "superseding_papers": [],
        "verification_results": [
            {
                "title": "Original research paper",
                "url": "https://arxiv.org/abs/1910.06708",
                "snippet": "The original paper reports the relation-path-length finding.",
                "search_types": ["general_web"],
            },
            {
                "title": "Later dynamic graph work",
                "url": "https://arxiv.org/abs/2109.10896",
                "snippet": "This later work discusses updating dynamic graph embeddings.",
                "search_types": ["arxiv_targeted"],
            },
        ],
        "verification_queries": ["recent research superseding claim"],
        "verification_trace": trace,
        "messages": [HumanMessage(content="Verify a paper claim.")],
    })

    audit = result["turn_audit"][0]
    assert "**Search-result records reviewed**" in result["answer"]
    assert "[W1]" in result["answer"]
    assert "[W2]" in result["answer"]
    assert "not proof that the original finding remains correct" in result["answer"]
    assert audit["route"] == "verify_claim"
    assert audit["citation_ids_in_answer"] == ["W1", "W2"]
    assert audit["unmapped_citation_ids"] == []
    assert audit["missing_inline_citations"] is False
    assert audit["citation_repair_attempted"] is False
    assert audit["verification_trace"] == trace


def test_claim_answer_matches_superseding_paper_across_arxiv_url_variants():
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Is the claim still valid?",
        "original_query": "Is the claim still valid?",
        "claim_verdict": "A later paper addresses this claim.",
        "superseding_papers": [{
            "title": "Later Research",
            "url": "https://arxiv.org/abs/2109.10896v1",
            "summary": "The later paper reports a relevant update.",
        }],
        "verification_results": [{
            "title": "Later Research",
            "url": "https://ar5iv.labs.arxiv.org/html/2109.10896",
            "snippet": "The later paper reports a relevant update.",
            "search_types": ["arxiv_targeted"],
        }],
        "verification_queries": ["recent research superseding: claim"],
        "messages": [HumanMessage(content="Is the claim still valid?")],
    })

    assert "**Later Research** [W1]" in result["answer"]
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["W1"]
    assert result["turn_audit"][0]["unmapped_citation_ids"] == []
    assert result["turn_audit"][0]["missing_inline_citations"] is False



def test_citation_id_extraction_handles_comma_separated_groups():
    answer = "The target is 10% [S1, S3]. The multiplier is 1.2 [S2]."
    assert rag_graph._extract_citation_ids(answer) == ["S1", "S3", "S2"]
    assert rag_graph._normalise_answer_without_citations(answer) == (
        "The target is 10%. The multiplier is 1.2."
    )


def test_grouped_citations_are_validated_in_source_map_repair_and_turn_audit():
    manifest = [
        {"citation_id": "S1", "label": "[S1]", "source_kind": "document", "title": "Policy A"},
        {"citation_id": "S2", "label": "[S2]", "source_kind": "document", "title": "Policy B"},
        {"citation_id": "W1", "label": "[W1]", "source_kind": "web", "title": "Web source"},
    ]
    answer = "The formula is supported by both policies [S1, S2]. The search confirms context [W1]."

    repaired, attempted, succeeded = rag_graph._repair_missing_inline_citations(answer, manifest)
    mapped, cited, unmapped = rag_graph._append_source_map(answer, manifest)
    audit = rag_graph._build_turn_audit_record(
        {
            "route": "retrieve",
            "original_query": "Check the combined citations.",
            "messages": [HumanMessage(content="Check the combined citations.")],
        },
        answer,
        manifest,
    )

    assert repaired == answer
    assert attempted is False
    assert succeeded is None
    assert cited == ["S1", "S2", "W1"]
    assert unmapped == []
    assert "Citation IDs in the answer resolve" in mapped
    assert audit["citation_ids_in_answer"] == ["S1", "S2", "W1"]
    assert audit["unmapped_citation_ids"] == []
    assert audit["missing_inline_citations"] is False
