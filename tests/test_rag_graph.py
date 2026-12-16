from __future__ import annotations

from types import SimpleNamespace
import inspect

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from backend import rag_graph, vector_store
from backend.models import (
    AnswerClaimAssessment,
    EvidenceCoverageItem,
    GroundedAnswerAssessment,
    RelevancyDecision,
)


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


def test_router_prompt_includes_direct_paper_claim_verification_requests():
    system_prompt = rag_graph.ROUTER_PROMPT.messages[0].prompt.template

    assert "verify, test, check, assess or challenge" in system_prompt
    assert "independently reproduced" in system_prompt
    assert "contradicted, qualified" in system_prompt
    assert "does not need to use the exact phrase 'still valid'" in system_prompt


def test_explicit_web_only_restriction_precedes_document_and_direct_routing(monkeypatch):
    def unexpected_router(_values):
        raise AssertionError("An explicit web-only request must bypass the model router.")

    monkeypatch.setattr(rag_graph, "router_chain", SimpleNamespace(invoke=unexpected_router))
    result = rag_graph.router_node({
        "messages": [HumanMessage(content="Web only: summarize this uploaded document.")],
        "original_query": "Web only: summarize this uploaded document.",
        "query": "Web only: summarize this uploaded document.",
        "available_documents": ["Meridian Arcworks Policy Manual"],
    })

    assert result == {"route": "retrieve", "web_only_mode": True}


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


def test_factual_general_knowledge_direct_route_is_promoted_to_web_grounding(monkeypatch):
    class FakeRouter:
        def invoke(self, values):
            from backend.models import RouterDecision
            return RouterDecision(route="direct_answer")

    monkeypatch.setattr(rag_graph, "router_chain", FakeRouter())
    result = rag_graph.router_node({
        "messages": [HumanMessage(content="What is softmax?")],
        "original_query": "What is softmax?",
        "query": "What is softmax?",
        "available_documents": ["Unrelated Policy Manual"],
    })

    assert result == {
        "route": "retrieve",
        "web_only_mode": False,
        "web_grounding_mode": True,
    }


def test_uploaded_document_request_is_not_forced_to_direct_or_web_only(monkeypatch):
    class MisclassifyingRouter:
        def invoke(self, values):
            from backend.models import RouterDecision
            return RouterDecision(route="direct_answer")

    monkeypatch.setattr(rag_graph, "router_chain", MisclassifyingRouter())
    result = rag_graph.router_node({
        "messages": [HumanMessage(content="Summarize this document")],
        "original_query": "Summarize this document",
        "query": "Summarize this document",
        "available_documents": ["Meridian Arcworks Policy Manual"],
    })

    assert result == {"route": "retrieve", "web_only_mode": False}


def test_exact_uploaded_document_title_routes_to_qdrant_even_when_router_suggests_direct(monkeypatch):
    query = "Rewrite Meridian Arcworks Policy Manual in simpler language."
    class MisclassifyingRouter:
        def invoke(self, values):
            from backend.models import RouterDecision
            return RouterDecision(route="direct_answer")

    monkeypatch.setattr(rag_graph, "router_chain", MisclassifyingRouter())
    result = rag_graph.router_node({
        "messages": [HumanMessage(content=query)],
        "original_query": query,
        "query": query,
        "available_documents": ["Meridian Arcworks Policy Manual"],
    })

    assert result == {"route": "retrieve", "web_only_mode": False}


def test_explicit_text_transformation_overrides_router_retrieval_misclassification(monkeypatch):
    query = (
        "Translate this text into Marathi: What is softmax? "
        "Softmax maps real-valued logits to a probability distribution."
    )

    class MisclassifyingRouter:
        def invoke(self, values):
            from backend.models import RouterDecision
            return RouterDecision(route="retrieve")

    monkeypatch.setattr(rag_graph, "router_chain", MisclassifyingRouter())
    result = rag_graph.router_node({
        "messages": [HumanMessage(content=query)],
        "original_query": query,
        "query": query,
        "available_documents": ["Unrelated Policy Manual"],
    })

    assert result == {"route": "direct_answer", "web_only_mode": False}


def test_bounded_text_transformation_can_still_use_direct_answer(monkeypatch):
    class FakeRouter:
        def invoke(self, values):
            from backend.models import RouterDecision
            return RouterDecision(route="direct_answer")

    monkeypatch.setattr(rag_graph, "router_chain", FakeRouter())
    result = rag_graph.router_node({
        "messages": [HumanMessage(content="Rewrite this paragraph: The model performed well.")],
        "original_query": "Rewrite this paragraph: The model performed well.",
        "query": "Rewrite this paragraph: The model performed well.",
        "available_documents": [],
    })

    assert result == {"route": "direct_answer", "web_only_mode": False}

def test_transformation_payload_with_factual_language_stays_on_direct_answer_route(monkeypatch):
    query = (
        "Translate this text into Marathi: What is softmax? "
        "Softmax maps real-valued logits to a probability distribution."
    )

    class FakeRouter:
        def invoke(self, values):
            from backend.models import RouterDecision
            return RouterDecision(route="direct_answer")

    monkeypatch.setattr(rag_graph, "router_chain", FakeRouter())
    assert rag_graph._is_non_factual_generation_request(query) is True
    result = rag_graph.router_node({
        "messages": [HumanMessage(content=query)],
        "original_query": query,
        "query": query,
        "available_documents": [],
    })

    assert result == {"route": "direct_answer", "web_only_mode": False}


def test_mixed_transform_and_fact_check_instruction_still_uses_retrieval():
    query = (
        "Rewrite this paragraph and fact-check its claims: "
        "The Earth is flat and gravity is fictional."
    )
    assert rag_graph._is_non_factual_generation_request(query) is False


def test_transformation_payload_on_new_line_does_not_change_route():
    query = (
        "Proofread the following paragraph\n"
        "What is softmax? The logits are mapped to probabilities."
    )
    assert rag_graph._is_non_factual_generation_request(query) is True


def test_mixed_writing_and_factual_requests_are_not_routed_to_direct_generation(monkeypatch):
    class FakeRouter:
        def invoke(self, values):
            from backend.models import RouterDecision
            return RouterDecision(route="direct_answer")

    monkeypatch.setattr(rag_graph, "router_chain", FakeRouter())
    for query in (
        "Rewrite this paragraph and fact-check its claims.",
        "Summarise this document and cite supporting sources.",
        "Translate this text and explain the scientific concept.",
    ):
        result = rag_graph.router_node({
            "messages": [HumanMessage(content=query)],
            "original_query": query,
            "query": query,
            "available_documents": [],
        })
        assert result == {
            "route": "retrieve",
            "web_only_mode": False,
            "web_grounding_mode": True,
        }


def test_web_grounding_agent_uses_only_web_tool_surface(monkeypatch):
    captured = {}

    class FakeAgent:
        def invoke(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(tool_calls=[])

    def unexpected_local_agent(_messages):
        raise AssertionError("General factual questions must not call the Qdrant retrieval agent.")

    monkeypatch.setattr(rag_graph, "web_only_retrieval_llm", FakeAgent())
    monkeypatch.setattr(rag_graph, "retrieval_llm", SimpleNamespace(invoke=unexpected_local_agent))
    result = rag_graph.agent_node({
        "messages": [HumanMessage(content="What is softmax?")],
        "query": "What is softmax?",
        "available_documents": ["Unrelated Policy Manual"],
        "retrieval_attempts": 0,
        "web_grounding_mode": True,
    })

    assert result == {}
    assert captured["messages"][0]["content"] == rag_graph.WEB_GROUNDED_RETRIEVE_SYSTEM
    assert "MUST call web_search at least once" in captured["messages"][0]["content"]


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
            return RelevancyDecision(
                is_relevant=True,
                reason="The exact policy rows are present.",
                coverage=[
                    EvidenceCoverageItem(
                        requested_part="approval threshold",
                        status="supported",
                        reason="The requested amount appears in the table.",
                    ),
                    EvidenceCoverageItem(
                        requested_part="exception conditions",
                        status="missing",
                        reason="No exception passage was retrieved.",
                    ),
                ],
            )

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
    assert result["evidence_coverage"] == [
        {
            "requested_part": "approval threshold",
            "status": "supported",
            "reason": "The requested amount appears in the table.",
        },
        {
            "requested_part": "exception conditions",
            "status": "missing",
            "reason": "No exception passage was retrieved.",
        },
    ]
    assert "Return one coverage item for each" in rag_graph.RELEVANCY_CHECK_SYSTEM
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
            captured["messages"] = messages
            captured["prompt"] = messages[-1]["content"]
            captured["system_prompt"] = messages[0]["content"]
            yield SimpleNamespace(content="The policy target is ")
            yield SimpleNamespace(content="10% [S1].")

    class FakeGroundingLLM:
        def invoke(self, messages):
            captured["grounding_prompt"] = messages[-1]["content"]
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The policy target is 10% [S1].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=(
                            "The L3 performance bonus target is 10% of CTC under the approved compensation policy."
                        ),
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "rewritten retrieval phrase",
        "original_query": "What is the L3 bonus target?",
        "is_relevant": True,
        "evidence_coverage": [
            {"requested_part": "bonus target", "status": "supported", "reason": "Found in source."}
        ],
        "rewrite_count": 0,
        "retrieved_docs": [
            _doc(
                "The L3 performance bonus target is 10% of CTC under the approved compensation policy.",
                page=6,
            )
        ],
    })

    assert result["answer"].startswith("The policy target is 10% [S1].")
    assert "### Retrieved source map" in result["answer"]
    assert "[S1] **Policy Manual**" in result["answer"]
    assert "page 6" in result["answer"]
    assert result["citation_manifest"][0]["citation_id"] == "S1"
    assert result["answer_grounding_check"]["status"] == "passed"
    assert result["turn_audit"][0]["answer_grounding_check"]["status"] == "passed"
    assert "bonus target" in captured["prompt"]
    assert "The L3 performance bonus target is 10%" in captured["grounding_prompt"]
    assert result["turn_audit"][0]["route"] == "retrieve"
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["S1"]
    assert result["turn_audit"][0]["missing_inline_citations"] is False
    assert "What is the L3 bonus target?" in captured["prompt"]
    assert "rewritten retrieval phrase" not in captured["prompt"]
    assert "[S1] Title: Policy Manual" in captured["prompt"]
    assert "page 6" in captured["prompt"]
    assert captured["messages"][0]["role"] == "system"
    assert captured["messages"][-1]["role"] == "user"
    assert "required input is absent" in captured["system_prompt"]
    assert "Avoid redundancy" in captured["system_prompt"]
    assert "explain each distinct idea once" in captured["system_prompt"]
    assert "comparison table" in captured["system_prompt"]
    assert "Do not add a later summary" in captured["system_prompt"]


def _mock_hybrid_qdrant_search(monkeypatch, docs, captured):
    response_docs = (
        docs
        if docs and isinstance(docs[0], list)
        else [docs]
    )

    class FakeEmbeddings:
        def embed_query(self, query):
            captured["embedded_query"] = query
            return [0.1, 0.2, 0.3]

    class FakeQdrant:
        def query_points(self, **kwargs):
            requests = captured.setdefault("requests", [])
            requests.append(kwargs)
            captured["request"] = kwargs
            docs_for_call = response_docs[min(len(requests) - 1, len(response_docs) - 1)]
            return SimpleNamespace(points=[
                SimpleNamespace(payload={
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                })
                for doc in docs_for_call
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
    assert len(captured["requests"]) == 1
    assert result[0].metadata["_papeer_retrieval"]["candidate_pool_expanded"] is False
    assert captured["request"].get("filter") is None
    assert all(item.filter is None for item in captured["request"]["prefetch"])
    assert captured["request"]["with_payload"] is True
    assert captured["request"]["with_vectors"] is False


def test_vector_search_source_scope_returns_empty_when_title_not_in_candidates(monkeypatch):
    captured = {}
    unrelated = _doc("Research evidence.", title="Research Paper")
    _mock_hybrid_qdrant_search(
        monkeypatch,
        [[unrelated for _ in range(24)]],
        captured,
    )

    result = vector_store.search(
        "policy reimbursement",
        session_id="session-123",
        k=4,
        source_title="Policy Manual",
    )

    assert result == []
    assert [request["limit"] for request in captured["requests"]] == [24, 120]
    assert captured["request"]["limit"] == 120
    assert captured["request"].get("filter") is None
    assert captured["request"]["prefetch"][0].filter is None
    assert captured["request"]["prefetch"][1].filter is None


def test_vector_search_expands_source_scoped_candidates_when_initial_pool_misses_title(monkeypatch):
    captured = {}
    target = _doc("Exact policy reimbursement threshold evidence.", title="Policy Manual", page=14)
    unrelated = _doc("Unrelated research evidence.", title="Research Paper", page=9)
    initial_pool = [unrelated for _ in range(24)]
    expanded_pool = [unrelated for _ in range(23)] + [target]
    _mock_hybrid_qdrant_search(
        monkeypatch,
        [initial_pool, expanded_pool],
        captured,
    )

    result = vector_store.search(
        "policy reimbursement threshold",
        session_id="session-123",
        k=4,
        source_title="Policy Manual",
    )

    assert len(result) == 1
    assert result[0].page_content == target.page_content
    trace = result[0].metadata["_papeer_retrieval"]
    assert trace["initial_candidate_limit"] == 24
    assert trace["candidate_limit_per_retriever"] == 120
    assert trace["candidate_pool_expanded"] is True
    assert [request["limit"] for request in captured["requests"]] == [24, 120]
    assert all(request.get("filter") is None for request in captured["requests"])


def test_vector_search_expands_saturated_pool_when_named_source_has_too_few_chunks(monkeypatch):
    captured = {}
    target_a = _doc("Policy evidence chunk A.", title="Policy Manual", page=4)
    target_b = _doc("Policy evidence chunk B.", title="Policy Manual", page=5)
    unrelated = _doc("Unrelated research evidence.", title="Research Paper", page=9)
    initial_pool = [target_a] + [unrelated for _ in range(23)]
    expanded_pool = [target_a, target_b] + [unrelated for _ in range(22)]
    _mock_hybrid_qdrant_search(
        monkeypatch,
        [initial_pool, expanded_pool],
        captured,
    )

    result = vector_store.search(
        "policy reimbursement threshold",
        session_id="session-123",
        k=4,
        source_title="Policy Manual",
    )

    assert [doc.page_content for doc in result] == [
        target_a.page_content,
        target_b.page_content,
    ]
    trace = result[0].metadata["_papeer_retrieval"]
    assert trace["candidate_pool_expanded"] is True
    assert trace["initial_candidate_limit"] == 24
    assert trace["candidate_limit_per_retriever"] == 120
    assert [request["limit"] for request in captured["requests"]] == [24, 120]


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
            captured["messages"] = messages
            captured["prompt"] = messages[-1]["content"]
            captured["system_prompt"] = messages[0]["content"]
            yield SimpleNamespace(content="Softmax converts logits ")
            yield SimpleNamespace(content="into probabilities.")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    result = rag_graph.generate_answer_node({
        "route": "direct_answer",
        "query": "rewritten search phrase",
        "original_query": "Rewrite this sentence: Softmax maps logits to probabilities.",
    })

    assert result["answer"] == "Softmax converts logits into probabilities."
    assert "Rewrite this sentence: Softmax maps logits to probabilities." in captured["prompt"]
    assert "rewritten search phrase" not in captured["prompt"]
    assert captured["messages"][0]["role"] == "system"
    assert "writing and text-transformation assistant" in captured["system_prompt"]
    assert "use only facts supplied in the conversation" in captured["system_prompt"]
    assert "Never claim to have searched the web" in captured["system_prompt"]
    audit = result["turn_audit"][0]
    assert audit["route"] == "direct_answer"
    assert audit["citation_manifest"] == []
    assert audit["citation_ids_in_answer"] == []
    assert audit["unmapped_citation_ids"] == []
    assert audit["missing_inline_citations"] is False
    assert audit["tool_trace"] == {"tool_calls": [], "tool_results": []}
    assert audit["verification_queries"] == []
    assert audit["verification_trace"] == []


def test_verify_claim_node_wires_structured_models_and_existing_session_dependencies(monkeypatch):
    captured = {}

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def with_structured_output(self, schema, *, method):
            captured.setdefault("schemas", []).append((self.name, schema.__name__, method))
            return f"{self.name}:{schema.__name__}"

    def fake_run(state, **kwargs):
        captured["state"] = state
        captured["dependencies"] = kwargs
        return {"claim_verdict_code": "inconclusive"}

    monkeypatch.setattr(rag_graph, "llm", FakeModel("main"))
    monkeypatch.setattr(rag_graph, "agent_llm", FakeModel("agent"))
    monkeypatch.setattr(rag_graph, "run_claim_verification", fake_run)

    state = {
        "original_query": "Check whether the paper's claim remains valid.",
        "session_id": "existing-session-123",
        "available_documents": ["Original paper"],
    }
    result = rag_graph.verify_claim_node(state)

    assert result == {"claim_verdict_code": "inconclusive"}
    assert captured["state"] is state
    assert captured["schemas"] == [
        ("main", "ClaimScopeExtraction", "json_schema"),
        ("agent", "ClaimVerificationAssessment", "json_schema"),
        ("main", "ClaimEvidenceSemanticAudit", "json_schema"),
    ]
    dependencies = captured["dependencies"]
    assert dependencies["qdrant_search"] is rag_graph._search_existing_session_collection
    assert dependencies["qdrant_collection_exists"] is rag_graph._session_collection_exists
    assert dependencies["dedupe_docs"] is rag_graph._dedupe_docs
    assert dependencies["document_manifest_builder"] is rag_graph._build_document_citation_manifest
    assert dependencies["group_docs_for_citations"] is rag_graph._group_docs_for_citations
    assert dependencies["external_manifest_builder"] is rag_graph._build_external_citation_manifest
    assert dependencies["tavily_client_factory"] is rag_graph.TavilyClient


def test_raw_tavily_page_evidence_gets_a_larger_bounded_answer_context():
    raw_web_doc = Document(
        page_content=("Introductory page text. " * 100) + "RAW_PAGE_TARGET_FACT",
        metadata={
            "title": "Web Reference",
            "source": "https://example.org/reference",
            "url": "https://example.org/reference",
            "element_type": "Web",
            "raw_content_available": True,
        },
    )
    short_doc = Document(
        page_content=("Introductory document text. " * 100) + "LATE_DOCUMENT_TARGET_FACT",
        metadata={
            "title": "Uploaded Paper",
            "source": "paper.pdf",
            "page_number": 2,
            "element_type": "Text",
        },
    )

    context, manifest = rag_graph._prepare_answer_context([raw_web_doc, short_doc])

    assert "RAW_PAGE_TARGET_FACT" in context
    assert "LATE_DOCUMENT_TARGET_FACT" not in context
    assert len(manifest) == 2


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




def test_claim_answer_does_not_repeat_user_instruction_as_a_claim_after_extraction_failure():
    request = "Check whether the paper's central finding is still valid."
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": request,
        "original_query": request,
        "claim_scope": {
            "claim_found": False,
            "claim_text": "",
            "extraction_status": "failed:RuntimeError",
            "original_source_found": False,
            "original_source_evidence_ids": [],
        },
        "claim_verdict_code": "inconclusive",
        "claim_verdict": "Inconclusive",
        "claim_verdict_summary": "Extraction failed.",
        "claim_coverage": {
            "qdrant_status": "skipped_no_uploaded_documents",
            "tavily_queries_attempted": 0,
            "tavily_queries_succeeded": 0,
            "unique_web_sources": 0,
            "sources_with_raw_content": 0,
        },
        "claim_evidence_matrix": [],
        "verification_results": [],
        "verification_queries": [],
        "messages": [HumanMessage(content=request)],
    })

    assert "> No testable claim could be extracted from the request." in result["answer"]
    assert f"> {request}" not in result["answer"]
    assert "No external claim search was run" in result["answer"]
    assert "failed:RuntimeError" in result["answer"]
    assert result["turn_audit"][0]["claim_verdict_code"] == "inconclusive"


def test_claim_answer_maps_original_and_later_evidence_to_matching_sources():
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Check whether Paper X's finding still holds.",
        "original_query": "Check whether Paper X's finding still holds.",
        "claim_scope": {
            "claim_found": True,
            "claim_text": "Model X achieved 92% accuracy on Dataset Y.",
            "paper_title": "Paper X",
            "original_source_found": True,
            "original_source_evidence_ids": ["S1"],
        },
        "claim_verdict_code": "partially_supported",
        "claim_verdict": "Partially Supported",
        "claim_verdict_summary": "A later independent evaluation qualifies the original finding.",
        "claim_document_manifest": [{
            "citation_id": "S1",
            "label": "[S1]",
            "source_kind": "document",
            "title": "Paper X",
            "source": "paper-x.pdf",
            "page": 3,
            "snippet": "The original source reports the claim.",
        }],
        "claim_external_manifest": [{
            "citation_id": "W1",
            "label": "[W1]",
            "source_kind": "web",
            "source_identity": "doi:10.1000/later-paper",
            "title": "Independent follow-up evaluation",
            "url": "https://doi.org/10.1000/later-paper",
            "source_urls": ["https://doi.org/10.1000/later-paper"],
            "published_date": "2026-11-20",
            "snippet": "The later study qualifies the result.",
        }],
        "claim_subclaim_outcomes": [{
            "subclaim_id": "C1",
            "text": "Model X achieved 92% accuracy on Dataset Y.",
            "verdict": "partially_supported",
            "evidence_ids": ["W1"],
            "summary": "The later evaluation qualifies the claim.",
        }],
        "claim_evidence_matrix": [
            {
                "evidence_id": "S1",
                "title": "Paper X",
                "source_kind": "active_session_document",
                "relationship": "original_source",
                "directness": "direct",
                "quote_verified": True,
                "evidence_excerpt": "The original source reports the claim.",
                "assessment": "This passage records the original proposition.",
            },
            {
                "evidence_id": "W1",
                "title": "Independent follow-up evaluation",
                "source_kind": "live_web",
                "relationship": "qualifies",
                "directness": "direct",
                "subclaim_ids": ["C1"],
                "quote_verified": True,
                "evidence_excerpt": "The follow-up evaluation qualifies the original result under Dataset Y.",
                "assessment": "The later evaluation identifies a boundary condition.",
                "url": "https://doi.org/10.1000/later-paper",
                "published_date": "2026-11-20",
                "publication_source_type": "publisher or venue-hosted record; acceptance status must be checked",
                "study_design": "experimental",
                "verdict_eligible": True,
            },
        ],
        "claim_coverage": {
            "qdrant_status": "success",
            "unique_web_sources": 1,
            "tavily_queries_attempted": 4,
            "tavily_queries_succeeded": 4,
            "sources_with_raw_content": 1,
        },
        "verification_queries": ["focused claim query"],
        "messages": [HumanMessage(content="Check whether Paper X's finding still holds.")],
    })

    assert "**Verdict: Partially Supported**" in result["answer"]
    assert "Original claim passage" in result["answer"]
    assert "**C1 — Partially Supported:**" in result["answer"]
    assert "**Independent follow-up evaluation** [W1]" in result["answer"]
    assert "**model-assessed relationship: qualifies**" in result["answer"]
    assert "model-assessed directness: direct" in result["answer"]
    assert "model-assessed study design: experimental" in result["answer"]
    assert "counted in verdict" in result["answer"]
    assert "https://doi.org/10.1000/later-paper" in result["answer"]
    assert "### Verification source map" in result["answer"]
    assert [item["citation_id"] for item in result["citation_manifest"]] == ["S1", "W1"]
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["S1", "W1"]
    assert result["turn_audit"][0]["unmapped_citation_ids"] == []
    assert result["turn_audit"][0]["claim_verdict_code"] == "partially_supported"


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


def test_inconclusive_claim_answer_distinguishes_discovery_records_from_assessed_evidence():
    trace = [
        {
            "provider": "Tavily",
            "search_type": "subsequent_work",
            "query": "later work query",
            "status": "success",
            "raw_result_count": 2,
            "usable_unique_source_count": 2,
        }
    ]
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Verify a paper claim.",
        "original_query": "Verify a paper claim.",
        "claim_verdict_code": "inconclusive",
        "claim_verdict": "Inconclusive",
        "claim_verdict_summary": (
            "The returned sources do not provide sufficient direct, quote-verified evidence. "
            "An empty search set is not confirmation that the original claim remains valid."
        ),
        "claim_scope": {
            "claim_found": True,
            "claim_text": "The paper reports a relation-path-length finding.",
            "original_source_found": False,
            "original_source_evidence_ids": [],
        },
        "claim_evidence_matrix": [],
        "claim_coverage": {
            "qdrant_status": "skipped_no_uploaded_documents",
            "unique_web_sources": 2,
            "tavily_queries_attempted": 4,
            "tavily_queries_succeeded": 4,
            "sources_with_raw_content": 0,
            "requested_study_targets": [
                "Katz et al.: GPT-4 passes the bar exam",
                "Martínez: Re-evaluating GPT-4's bar exam performance",
            ],
            "requested_study_coverage": [
                {
                    "target": "Katz et al.: GPT-4 passes the bar exam",
                    "status": "search_record_only_no_page_text",
                    "matched_source_titles": ["GPT-4 Passes the Bar Exam - Google Books"],
                },
                {
                    "target": "Martínez: Re-evaluating GPT-4's bar exam performance",
                    "status": "assessed_and_verdict_eligible",
                    "matched_source_titles": ["Re-evaluating GPT-4's bar exam performance"],
                },
            ],
        },
        "verification_results": [
            {
                "title": "Original research paper",
                "url": "https://arxiv.org/abs/1910.06708",
                "snippet": "The original paper reports the relation-path-length finding.",
                "search_types": ["original_paper_and_exact_claim"],
            },
            {
                "title": "Later dynamic graph work",
                "url": "https://arxiv.org/abs/2109.10896",
                "snippet": "This later work discusses updating dynamic graph embeddings.",
                "search_types": ["subsequent_work"],
            },
        ],
        "verification_queries": ["focused claim query"],
        "verification_trace": trace,
        "messages": [HumanMessage(content="Verify a paper claim.")],
    })

    audit = result["turn_audit"][0]
    assert "**Verdict: Inconclusive**" in result["answer"]
    assert "Evidence matrix" in result["answer"]
    assert "discovery records only" in result["answer"].lower()
    assert "**Original research paper** [W1]" in result["answer"]
    assert "**Later dynamic graph work** [W2]" in result["answer"]
    assert "not confirmation" in result["answer"]
    assert "Named studies explicitly included in the targeted search plan" in result["answer"]
    assert "Katz et al.: GPT-4 passes the bar exam" in result["answer"]
    assert "Martínez: Re-evaluating GPT-4's bar exam performance" in result["answer"]
    assert "not retrieval or assessment of every named work" in result["answer"]
    assert "Katz et al.: GPT-4 passes the bar exam**: catalogue/search record found" in result["answer"]
    assert "Martínez: Re-evaluating GPT-4's bar exam performance**: assessed with quote-verified, verdict-eligible evidence" in result["answer"]
    assert "GPT-4 Passes the Bar Exam - Google Books" in result["answer"]
    assert "### Verification source map" in result["answer"]
    assert [item["citation_id"] for item in result["citation_manifest"]] == ["W1", "W2"]
    assert audit["route"] == "verify_claim"
    assert audit["citation_ids_in_answer"] == ["W1", "W2"]
    assert audit["unmapped_citation_ids"] == []
    assert audit["missing_inline_citations"] is False
    assert audit["citation_repair_attempted"] is False
    assert audit["verification_trace"] == trace


def test_claim_answer_maps_arxiv_mirror_using_canonical_source_identity():
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Is the claim still valid?",
        "original_query": "Is the claim still valid?",
        "claim_verdict_code": "supported",
        "claim_verdict": "Supported",
        "claim_verdict_summary": "A later independent study supports this specific claim.",
        "claim_scope": {
            "claim_found": True,
            "claim_text": "The exact claim tested by the study.",
            "original_source_found": False,
            "original_source_evidence_ids": [],
        },
        "claim_external_manifest": [{
            "citation_id": "W1",
            "label": "[W1]",
            "source_kind": "web",
            "source_identity": "arxiv:2109.10896",
            "title": "Later Research",
            "url": "https://arxiv.org/abs/2109.10896",
            "source_urls": [
                "https://ar5iv.labs.arxiv.org/html/2109.10896",
                "https://arxiv.org/abs/2109.10896v1",
            ],
            "snippet": "The later work tests the same claim.",
        }],
        "claim_evidence_matrix": [{
            "evidence_id": "W1",
            "title": "Later Research",
            "source_kind": "live_web",
            "relationship": "reproduces",
            "directness": "direct",
            "subclaim_ids": ["C1"],
            "quote_verified": True,
            "evidence_excerpt": "A verbatim quote with enough words to verify against full source content.",
            "assessment": "The later study independently reproduces the finding.",
            "url": "https://arxiv.org/abs/2109.10896",
        }],
        "claim_coverage": {
            "qdrant_status": "skipped_no_uploaded_documents",
            "unique_web_sources": 1,
            "tavily_queries_attempted": 4,
            "tavily_queries_succeeded": 4,
            "sources_with_raw_content": 1,
        },
        "verification_queries": ["focused query"],
        "messages": [HumanMessage(content="Is the claim still valid?")],
    })

    assert "**Later Research** [W1]" in result["answer"]
    assert "other returned URLs" in result["answer"]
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



def test_grouped_claim_source_map_shows_all_original_document_pages_once():
    entry = {
        "citation_id": "S1",
        "title": "GPT-4 Technical Report",
        "source_kind": "document",
        "source": "gpt-4-report.pdf",
        "source_locations": [
            {"citation_id": "S1", "page": 6, "section": "Benchmarks", "element_type": "Text"},
            {"citation_id": "S2", "page": 5, "section": "Uniform Bar Examination", "element_type": "Text"},
            {"citation_id": "S3", "page": 30, "section": "Technical appendix", "element_type": "Text"},
        ],
        "source_pages": [6, 5, 30],
        "source_sections": ["Benchmarks", "Uniform Bar Examination", "Technical appendix"],
        "source_citation_ids": ["S1", "S2", "S3"],
        "evidence_count": 3,
    }

    formatted = rag_graph._format_source_map_entry(entry)

    assert formatted.count("GPT-4 Technical Report") == 1
    assert "pages 6, 5, 30" in formatted
    assert "sections Benchmarks | Uniform Bar Examination | Technical appendix" in formatted
    assert "3 retrieved chunks" in formatted



def test_claim_answer_groups_one_study_across_subclaims_and_shows_verified_comparison_context(monkeypatch):
    monkeypatch.setattr(
        rag_graph,
        "_repair_missing_inline_citations",
        lambda answer, manifest: (answer, False, None),
    )
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Compare the GPT-4 bar exam percentile evidence.",
        "original_query": "Compare the GPT-4 bar exam percentile evidence.",
        "claim_verdict_code": "inconclusive",
        "claim_verdict": "Inconclusive",
        "claim_verdict_summary": (
            "The supplied study passages do not establish the asserted percentile."
        ),
        "claim_scope": {
            "claim_found": True,
            "claim_text": "GPT-4 achieved approximately the 90th percentile on the UBE.",
            "paper_title": "GPT-4 Technical Report",
            "original_source_found": True,
            "original_source_evidence_ids": ["S1"],
        },
        "claim_external_manifest": [{
            "citation_id": "W1",
            "label": "[W1]",
            "source_kind": "web",
            "source_identity": "url:https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233",
            "title": "Katz et al. study",
            "url": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233",
            "source_urls": ["https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233"],
            "snippet": "The primary study reports a scaled UBE score.",
        }],
        "claim_subclaim_outcomes": [
            {
                "subclaim_id": "C1",
                "text": "GPT-4 was evaluated on the UBE.",
                "verdict": "supported",
                "evidence_ids": ["W1"],
                "summary": "The source reports an exam score.",
            },
            {
                "subclaim_id": "C2",
                "text": "GPT-4 achieved approximately the 90th percentile on the UBE.",
                "verdict": "inconclusive",
                "evidence_ids": [],
                "summary": "The scaled-score passage does not establish a percentile.",
            },
        ],
        "claim_evidence_matrix": [
            {
                "evidence_id": "W1",
                "title": "Katz et al. study",
                "source_kind": "live_web",
                "relationship": "supports",
                "directness": "direct",
                "subclaim_ids": ["C1"],
                "quote_verification_available": True,
                "quote_verified": True,
                "evidence_excerpt": (
                    "GPT-4 scores approximately 297 points, significantly in excess of the passing threshold."
                ),
                "assessment": "The passage reports a scaled examination score.",
                "study_design": "experimental",
                "verdict_eligible": True,
                "url": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233",
                "population_excerpt": (
                    "The comparison sample consisted of 2,000 examinees who completed the Uniform Bar Examination."
                ),
                "methodology_excerpt": (
                    "The examination was scored under the Uniform Bar Examination's scaled scoring system."
                ),
            },
            {
                "evidence_id": "W1",
                "title": "Katz et al. study",
                "source_kind": "live_web",
                "relationship": "supports",
                "directness": "direct",
                "subclaim_ids": ["C2"],
                "quote_verified": True,
                "evidence_excerpt": (
                    "GPT-4 scores approximately 297 points, significantly in excess of the passing threshold."
                ),
                "assessment": "A scaled score cannot establish a percentile by itself.",
                "study_design": "experimental",
                "verdict_eligible": False,
                "verdict_eligibility_reason": (
                    "The exact quotation reports a score or point total but does not state a percentile/rank."
                ),
                "url": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233",
                "population_excerpt": (
                    "The comparison sample consisted of 2,000 examinees who completed the Uniform Bar Examination."
                ),
                "methodology_excerpt": (
                    "The examination was scored under the Uniform Bar Examination's scaled scoring system."
                ),
            },
        ],
        "claim_coverage": {
            "qdrant_status": "success",
            "unique_web_sources": 1,
            "tavily_queries_attempted": 4,
            "tavily_queries_succeeded": 4,
            "sources_with_raw_content": 1,
            "verdict_eligible_evidence_count": 1,
            "requested_study_targets": [],
        },
        "verification_queries": [],
        "messages": [HumanMessage(content="Compare the GPT-4 bar exam percentile evidence.")],
    })

    evidence_section = result["answer"].split("**Evidence matrix**", 1)[1].split(
        "**Search coverage and limitations**", 1
    )[0]
    assert evidence_section.count("**Katz et al. study** [W1]") == 1
    assert "C1, C2" in evidence_section
    assert "Exact quotation (C1, C2)" in evidence_section
    assert "Population/test-taker group (source quote)" in evidence_section
    assert "The comparison sample consisted of 2,000 examinees" in evidence_section
    assert "Evaluation/grading method (source quote)" in evidence_section
    assert "scaled scoring system" in evidence_section
    assert "C2 excluded:" in evidence_section
    assert "extracted source-page text available" in evidence_section
    assert evidence_section.count(
        "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4389233"
    ) == 1
    assert result["turn_audit"][0]["citation_ids_in_answer"].count("W1") == 1


def test_relevance_coverage_overrides_a_positive_boolean_when_every_part_is_missing(monkeypatch):
    class FakeRelevance:
        def invoke(self, messages):
            return RelevancyDecision(
                is_relevant=True,
                reason="The sources discuss the topic but not the requested facts.",
                coverage=[
                    EvidenceCoverageItem(
                        requested_part="exact benchmark score",
                        status="missing",
                        reason="No score was found.",
                    ),
                    EvidenceCoverageItem(
                        requested_part="test dataset",
                        status="missing",
                        reason="No dataset identification was found.",
                    ),
                ],
            )

    monkeypatch.setattr(rag_graph, "relevancy_llm", FakeRelevance())
    result = rag_graph.relevancy_check_node({
        "original_query": "What score did the model achieve and on which dataset?",
        "query": "model benchmark",
        "retrieved_docs": [
            _doc("The paper discusses neural-network evaluation in general.", page=2)
        ],
    })

    assert result["is_relevant"] is False
    assert [item["status"] for item in result["evidence_coverage"]] == [
        "missing", "missing"
    ]


def test_grounded_answer_validation_accepts_exact_quote_and_matching_numeric_fact(monkeypatch):
    document = _doc(
        "The model achieved 92.5% accuracy on the held-out test set in the benchmark.",
        title="Research Paper",
    )
    context, manifest = rag_graph._prepare_answer_context([document])

    class FakeGroundingLLM:
        def invoke(self, messages):
            assert "Draft answer to verify" in messages[-1]["content"]
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The model achieved 92.5% accuracy [S1].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=(
                            "The model achieved 92.5% accuracy on the held-out test set in the benchmark."
                        ),
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "The model achieved 92.5% accuracy [S1].",
        "What accuracy was reported?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is True
    assert result["status"] == "passed"
    assert result["claim_count"] == 1
    assert result["failure_reasons"] == []
    assert result["verified_answer"] == "The model achieved 92.5% accuracy [S1]."
    assert result["citation_assignment_attempted"] is False
    assert result["citation_assignment_succeeded"] is True


def test_grounded_answer_validation_rejects_numeric_mismatch_even_when_model_says_supported(monkeypatch):
    document = _doc(
        "The model achieved 92.5% accuracy on the held-out test set in the benchmark.",
        title="Research Paper",
    )
    context, manifest = rag_graph._prepare_answer_context([document])

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The model achieved 95% accuracy [S1].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=(
                            "The model achieved 92.5% accuracy on the held-out test set in the benchmark."
                        ),
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "The model achieved 95% accuracy [S1].",
        "What accuracy was reported?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is False
    assert "numeric_value_not_in_supporting_quote_or_calculation" in result["failure_reasons"]


def test_numeric_fact_tokens_cover_integers_units_currencies_and_dates():
    tokens = rag_graph._numeric_fact_tokens(
        "The run took 250 milliseconds, used 48 samples, cost ₹12,500, "
        "and was published on May 2025."
    )

    assert ("MILLISECONDS", "250") in tokens
    assert ("SAMPLES", "48") in tokens
    assert ("INR", "12500") in tokens
    assert ("MONTH", "05") in tokens
    assert ("NUMBER", "2025") in tokens


def test_date_fact_tokens_preserve_date_order_and_normalize_month_names():
    iso_date = rag_graph._numeric_fact_tokens("The event occurred on 2026-12-15.")
    named_date = rag_graph._numeric_fact_tokens("The event occurred on 15 Dec 2026.")
    ambiguous_date = rag_graph._numeric_fact_tokens("The event occurred on 03/04/2026.")
    unambiguous_numeric_date = rag_graph._numeric_fact_tokens("The event occurred on 04/15/2026.")

    assert ("DATE", "2026-12-15") in iso_date
    assert ("DATE", "2026-12-15") in named_date
    assert ("DATE_AMBIGUOUS", "03/04/2026") in ambiguous_date
    assert ("DATE", "2026-04-15") in unambiguous_numeric_date
    assert ("DATE", "2026-03-04") not in ambiguous_date


def test_grounded_answer_validation_accepts_source_backed_arithmetic(monkeypatch):
    quote = "Total revenue was ₹500 across 4 regions during the quarter."
    document = _doc(quote, title="Quarterly Report")
    context, manifest = rag_graph._prepare_answer_context([document])

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="Average revenue was ₹125 per region [S1].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=quote,
                        calculation_expression="500 / 4",
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "Average revenue was ₹125 per region [S1].",
        "What was average revenue per region?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is True
    assert result["failure_reasons"] == []


def test_grounded_answer_validation_rejects_calculation_with_unstated_input(monkeypatch):
    quote = "Total revenue was ₹500 across 4 regions during the quarter."
    document = _doc(quote, title="Quarterly Report")
    context, manifest = rag_graph._prepare_answer_context([document])

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="Average revenue was ₹100 per region [S1].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=quote,
                        calculation_expression="500 / 5",
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "Average revenue was ₹100 per region [S1].",
        "What was average revenue per region?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is False
    assert "numeric_value_not_in_supporting_quote_or_calculation" in result["failure_reasons"]


def test_grounded_answer_validation_requires_each_inline_source_to_be_verified(monkeypatch):
    quote_a = (
        "Model X version 2 achieved 92% accuracy on Dataset Y under protocol P "
        "in the independent benchmark."
    )
    quote_b = (
        "A separate evaluation examined Model X version 2 on Dataset Y using protocol P."
    )
    documents = [
        Document(
            page_content=quote_a,
            metadata={
                "title": "Independent Benchmark A",
                "source": "https://example.org/benchmark-a",
                "url": "https://example.org/benchmark-a",
                "page_number": 1,
                "element_type": "Text",
            },
        ),
        Document(
            page_content=quote_b,
            metadata={
                "title": "Independent Evaluation B",
                "source": "https://example.org/evaluation-b",
                "url": "https://example.org/evaluation-b",
                "page_number": 2,
                "element_type": "Text",
            },
        ),
    ]
    context, manifest = rag_graph._prepare_answer_context(documents)
    assert {item["citation_id"] for item in manifest} == {"S1", "S2"}

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="Model X version 2 achieved 92% accuracy on Dataset Y [S1, S2].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=quote_a,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "Model X version 2 achieved 92% accuracy on Dataset Y [S1, S2].",
        "What accuracy was reported?",
        context,
        manifest,
        documents,
    )

    assert result["passed"] is False
    assert "claim_citation_source_not_individually_verified" in result["failure_reasons"]


def test_grounded_answer_validation_rejects_unreviewed_second_fact_in_same_sentence(monkeypatch):
    quote = (
        "The model achieved the target score and used a dedicated validation protocol "
        "during the evaluation."
    )
    document = _doc(quote, title="Research Paper")
    context, manifest = rag_graph._prepare_answer_context([document])

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The model achieved the target score.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=quote,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "The model achieved the target score and used a dedicated validation protocol.",
        "What did the model do?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is False
    assert "answer_statement_not_fully_covered_by_claim_review" in result["failure_reasons"]


def test_grounded_answer_validation_normalises_unicode_quote_punctuation(monkeypatch):
    source_quote = "The model’s score was 92.5% on the held-out test set in the benchmark."
    proposed_quote = "The model's score was 92.5% on the held-out test set in the benchmark."
    document = _doc(source_quote, title="Research Paper")
    context, manifest = rag_graph._prepare_answer_context([document])

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The model's score was 92.5% [S1].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=proposed_quote,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "The model's score was 92.5% [S1].",
        "What score was reported?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is True


def test_grounded_answer_validation_maps_order_changed_claim_to_unique_draft_sentence(monkeypatch):
    source_quote = (
        "Tokyo is the capital of Japan and serves as the seat of Japan's national government."
    )
    document = _doc(source_quote, title="Japan Reference")
    context, manifest = rag_graph._prepare_answer_context([document])

    class ParaphrasingGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        # Same factual terms, different word order and possessive form.
                        claim="Tokyo is Japan's capital.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_quote,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", ParaphrasingGroundingLLM())
    answer = "The capital of Japan is Tokyo."
    result = rag_graph._validate_grounded_answer(
        answer,
        "What is the capital of Japan?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is True
    assert result["failure_reasons"] == []
    assert result["claim_match_modes"] == ["normalised_relation_signature"]
    assert result["verified_answer"] == "The capital of Japan is Tokyo [S1]."
    assert result["citation_assignment_attempted"] is True
    assert result["citation_assignment_succeeded"] is True


def test_grounded_answer_validation_does_not_match_reversed_subject_and_object(monkeypatch):
    source_quote = (
        "Japan is the capital of Tokyo and the source explicitly states this relation."
    )
    document = _doc(source_quote, title="Role Reversal Trap")
    context, manifest = rag_graph._prepare_answer_context([document])

    class ReversedRoleGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        # Same words as the draft, but subject and object are reversed.
                        claim="Tokyo is the capital of Japan.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_quote,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", ReversedRoleGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "Japan is the capital of Tokyo [S1].",
        "What does the source state?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is False
    assert "assessment_claim_not_found_in_draft" in result["failure_reasons"]
    assert "answer_contains_citation_without_verified_claim" in result["failure_reasons"]


def test_grounded_answer_validation_does_not_normalise_away_negation_or_changed_entities(monkeypatch):
    source_quote = (
        "Tokyo is not the capital of Japan; the source explicitly identifies another city."
    )
    document = _doc(source_quote, title="Japan Reference")
    context, manifest = rag_graph._prepare_answer_context([document])

    class IncorrectClaimGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        # The draft contains "not"; the verifier omitted it.
                        claim="Tokyo is the capital of Japan.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_quote,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", IncorrectClaimGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "Tokyo is not the capital of Japan [S1].",
        "What does the source say about Tokyo?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is False
    assert "assessment_claim_not_found_in_draft" in result["failure_reasons"]
    assert "answer_contains_citation_without_verified_claim" in result["failure_reasons"]


def test_grounded_answer_validation_reviews_a_one_word_factual_answer(monkeypatch):
    source_quote = (
        "Tokyo is the capital of Japan and serves as the seat of Japan's national government."
    )
    document = _doc(source_quote, title="Japan Reference")
    context, manifest = rag_graph._prepare_answer_context([document])

    class OneWordGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="Tokyo.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_quote,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", OneWordGroundingLLM())
    assert rag_graph._answer_assertion_units("Tokyo.") == ["Tokyo."]
    result = rag_graph._validate_grounded_answer(
        "Tokyo.",
        "What is the capital of Japan?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is True
    assert result["verified_answer"] == "Tokyo [S1]."


def test_grounded_answer_validation_rejects_quote_from_wrong_or_unmapped_source(monkeypatch):
    document = _doc(
        "The model achieved 92.5% accuracy on the held-out test set in the benchmark.",
        title="Research Paper",
    )
    context, manifest = rag_graph._prepare_answer_context([document])

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The model achieved 92.5% accuracy [S1].",
                        status="supported",
                        evidence_id="S9",
                        evidence_excerpt=(
                            "The model achieved 92.5% accuracy on the held-out test set in the benchmark."
                        ),
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    result = rag_graph._validate_grounded_answer(
        "The model achieved 92.5% accuracy [S1].",
        "What accuracy was reported?",
        context,
        manifest,
        [document],
    )

    assert result["passed"] is False
    assert "unmapped_evidence_id" in result["failure_reasons"]


def test_generated_answer_accepts_role_equivalent_claim_and_assigns_verified_citation(monkeypatch):
    generation_calls = {"count": 0}
    emitted = []
    source_quote = (
        "Tokyo is the capital of Japan and serves as the seat of Japan's national government."
    )
    document = _doc(source_quote, title="Japan Reference")

    class FakeLLM:
        def stream(self, messages):
            generation_calls["count"] += 1
            yield SimpleNamespace(content="The capital of Japan is Tokyo.")

    class ParaphrasingGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="Tokyo is Japan's capital.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_quote,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    monkeypatch.setattr(rag_graph, "grounded_answer_llm", ParaphrasingGroundingLLM())
    monkeypatch.setattr(rag_graph, "_emit_static_answer", emitted.append)
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the capital of Japan?",
        "original_query": "What is the capital of Japan?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [document],
        "messages": [HumanMessage(content="What is the capital of Japan?")],
    })

    assert generation_calls["count"] == 1
    assert result["answer"].startswith("The capital of Japan is Tokyo [S1].")
    assert result["answer_grounding_check"]["status"] == "passed"
    assert result["answer_grounding_check"]["failure_reasons"] == []
    assert result["answer_grounding_check"]["claim_match_modes"] == [
        "normalised_relation_signature"
    ]
    assert result["answer_grounding_check"]["repair_attempted"] is False
    assert result["answer_grounding_check"]["citation_assignment_attempted"] is True
    assert emitted and emitted[0] == result["answer"]


def test_generated_answer_repairs_an_overbroad_draft_then_reverifies_before_display(monkeypatch):
    emitted = []
    generation_calls = {"count": 0}
    verification_calls = {"count": 0}
    source_text = (
        "Tokyo is the capital of Japan and serves as the seat of Japan's national government."
    )
    document = _doc(source_text, title="Reference Source")

    class FakeLLM:
        def stream(self, messages):
            generation_calls["count"] += 1
            prompt = messages[-1]["content"]
            if generation_calls["count"] == 1:
                yield SimpleNamespace(content=(
                    "Tokyo is the capital of Japan. "
                    "Japan's population exceeds one hundred million people."
                ))
            else:
                assert "Checks that failed" in prompt
                assert "claim_unsupported" in prompt
                assert "one sentence" in prompt
                yield SimpleNamespace(content="Tokyo is the capital of Japan.")

    class FakeGroundingLLM:
        def invoke(self, messages):
            verification_calls["count"] += 1
            if verification_calls["count"] == 1:
                return GroundedAnswerAssessment(
                    all_claims_reviewed=True,
                    assessments=[
                        AnswerClaimAssessment(
                            claim="Tokyo is the capital of Japan.",
                            status="supported",
                            evidence_id="S1",
                            evidence_excerpt=source_text,
                        ),
                        AnswerClaimAssessment(
                            claim="Japan's population exceeds one hundred million people.",
                            status="unsupported",
                            evidence_id="",
                            evidence_excerpt="",
                        ),
                    ],
                )
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="Tokyo is the capital of Japan.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_text,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    monkeypatch.setattr(rag_graph, "_emit_static_answer", emitted.append)
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the capital of Japan?",
        "original_query": "What is the capital of Japan?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [document],
        "messages": [HumanMessage(content="What is the capital of Japan?")],
    })

    assert generation_calls["count"] == 2
    assert verification_calls["count"] == 2
    assert result["answer"].startswith("Tokyo is the capital of Japan [S1].")
    assert "population exceeds" not in result["answer"]
    check = result["answer_grounding_check"]
    assert check["status"] == "recovered_after_repair"
    assert check["repair_attempted"] is True
    assert check["repair_succeeded"] is True
    assert check["initial_failure_reasons"] == ["claim_unsupported"]
    assert check["failure_reasons"] == []
    assert result["turn_audit"][0]["answer_grounding_check"]["repair_succeeded"] is True
    assert emitted and emitted[0] == result["answer"]


def test_grounded_verifier_retries_one_transient_execution_error(monkeypatch):
    generation_calls = {"count": 0}
    verification_calls = {"count": 0}
    source_text = "Tokyo is the capital of Japan and serves as the seat of Japan's national government."
    source = _doc(source_text, title="Reference Source")

    class FakeLLM:
        def stream(self, messages):
            generation_calls["count"] += 1
            yield SimpleNamespace(content="Tokyo is the capital of Japan.")

    class IntermittentGroundingLLM:
        def invoke(self, messages):
            verification_calls["count"] += 1
            if verification_calls["count"] == 1:
                raise TimeoutError("temporary verification timeout")
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="Tokyo is the capital of Japan.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_text,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    monkeypatch.setattr(rag_graph, "grounded_answer_llm", IntermittentGroundingLLM())
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the capital of Japan?",
        "original_query": "What is the capital of Japan?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [source],
        "messages": [HumanMessage(content="What is the capital of Japan?")],
    })

    assert generation_calls["count"] == 1
    assert verification_calls["count"] == 2
    assert result["answer"].startswith("Tokyo is the capital of Japan [S1].")
    check = result["answer_grounding_check"]
    assert check["status"] == "passed"
    assert check["verifier_execution_attempts"] == 2
    assert check["verifier_transport_retry_attempted"] is True
    assert check["verifier_transport_retry_completed"] is True
    assert check["verifier_error_types"] == ["TimeoutError"]


def test_grounding_verifier_unavailable_does_not_trigger_unverified_repair(monkeypatch):
    generation_calls = {"count": 0}
    verification_calls = {"count": 0}
    source = _doc(
        "Tokyo is the capital of Japan.",
        title="Reference Source",
    )

    class FakeLLM:
        def stream(self, messages):
            generation_calls["count"] += 1
            yield SimpleNamespace(content="Tokyo is the capital of Japan.")

    class UnavailableGroundingLLM:
        def invoke(self, messages):
            verification_calls["count"] += 1
            raise RuntimeError("verification provider unavailable")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    monkeypatch.setattr(rag_graph, "grounded_answer_llm", UnavailableGroundingLLM())
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the capital of Japan?",
        "original_query": "What is the capital of Japan?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [source],
        "messages": [HumanMessage(content="What is the capital of Japan?")],
    })

    assert generation_calls["count"] == 1
    assert verification_calls["count"] == 2
    assert result["answer"].startswith("PaPEER could not verify every factual statement")
    assert "one bounded retry" in result["answer"]
    assert "RuntimeError" in result["answer"]
    assert result["answer_grounding_check"]["status"] == "verifier_unavailable"
    assert result["answer_grounding_check"]["repair_attempted"] is False
    assert result["answer_grounding_check"]["repair_succeeded"] is None
    assert result["answer_grounding_check"]["verifier_execution_attempts"] == 2
    assert result["answer_grounding_check"]["verifier_transport_retry_attempted"] is True
    assert result["answer_grounding_check"]["verifier_transport_retry_completed"] is False
    assert result["answer_grounding_check"]["verifier_error_types"] == ["RuntimeError", "RuntimeError"]


def test_generated_answer_is_withheld_when_grounding_or_numeric_check_fails(monkeypatch):
    emitted = []
    document = _doc(
        "The model achieved 92.5% accuracy on the held-out test set in the benchmark.",
        title="Research Paper",
    )

    class FakeLLM:
        def stream(self, messages):
            yield SimpleNamespace(content="The model achieved 95% accuracy [S1].")

    class FakeGroundingLLM:
        def invoke(self, messages):
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The model achieved 95% accuracy [S1].",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=(
                            "The model achieved 92.5% accuracy on the held-out test set in the benchmark."
                        ),
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    monkeypatch.setattr(rag_graph, "_emit_static_answer", emitted.append)
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "model accuracy",
        "original_query": "What accuracy did the model achieve?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [document],
        "messages": [HumanMessage(content="What accuracy did the model achieve?")],
    })

    assert result["answer"].startswith("PaPEER could not verify every factual statement")
    assert "The model achieved 95% accuracy" not in result["answer"]
    assert result["answer_grounding_check"]["status"] == "blocked"
    assert result["answer_grounding_check"]["repair_attempted"] is True
    assert result["answer_grounding_check"]["repair_succeeded"] is False
    assert emitted and emitted[0].startswith("PaPEER could not verify every factual statement")
