from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from backend import rag_graph
from backend.models import AnswerClaimAssessment, GroundedAnswerAssessment
from backend.streaming import stream_graph_response


class FakeGraph:
    def __init__(self, events, answer=None, error=None):
        self.events = events
        self.answer = answer
        self.error = error
        self.stream_calls = []
        self.state_calls = []

    def stream(self, input_state, config, **kwargs):
        self.stream_calls.append((input_state, config, kwargs))
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error

    def get_state(self, config):
        self.state_calls.append(config)
        return SimpleNamespace(values={"answer": self.answer})


def test_stream_helper_forwards_only_explicit_custom_ui_events_and_returns_checkpoint_answer():
    final_answer = (
        "Grounded answer [S1].\n\n"
        "### Retrieved source map\n\n[S1] **Policy Manual** — page 6"
    )
    graph = FakeGraph(
        events=[
            {"type": "custom", "data": {"kind": "status", "text": "Searching uploaded papers…"}},
            {"type": "updates", "data": {"generate_answer": {"messages": ["INTERNAL MESSAGE"]}}},
            {"type": "custom", "data": {"kind": "tool_arguments", "text": "private query arguments"}},
            {"type": "custom", "data": {"kind": "answer_delta", "text": "Grounded "}},
            {"type": "messages", "data": ("private model/tool message", {"node": "agent_node"})},
            {"type": "custom", "data": {"kind": "answer_delta", "text": "answer [S1]."}},
        ],
        # The checkpoint is authoritative and contains post-stream citations.
        answer=final_answer,
    )
    deltas = []
    statuses = []
    config = {"configurable": {"thread_id": "existing-session-123"}}

    result = stream_graph_response(
        graph,
        {"messages": [HumanMessage(content="What is the bonus target?")]},
        config,
        on_delta=deltas.append,
        on_status=statuses.append,
    )

    assert statuses == ["Searching uploaded papers…"]
    assert "".join(deltas) == "Grounded answer [S1]."
    assert result == final_answer
    assert graph.stream_calls[0][1] == config
    assert graph.stream_calls[0][2] == {"stream_mode": "custom", "version": "v2"}
    assert graph.state_calls == [config]


def test_stream_helper_propagates_interrupted_graph_without_returning_partial_as_final():
    graph = FakeGraph(
        events=[
            {"type": "custom", "data": {"kind": "answer_delta", "text": "partial text"}},
        ],
        answer=None,
        error=RuntimeError("provider stream interrupted"),
    )
    deltas = []

    with pytest.raises(RuntimeError, match="provider stream interrupted"):
        stream_graph_response(
            graph,
            {"messages": []},
            {"configurable": {"thread_id": "session-interrupted"}},
            on_delta=deltas.append,
        )

    assert deltas == ["partial text"]
    assert graph.state_calls == []


def test_stream_helper_rejects_completed_run_without_saved_final_answer():
    graph = FakeGraph(events=[], answer="   ")

    with pytest.raises(RuntimeError, match="without saving a final assistant answer"):
        stream_graph_response(
            graph,
            {"messages": []},
            {"configurable": {"thread_id": "session-empty"}},
        )


def test_direct_answer_node_streams_one_model_call_and_keeps_exact_final_message(monkeypatch):
    emitted = []
    calls = {"stream": 0, "invoke": 0}
    monkeypatch.setattr(
        rag_graph,
        "_emit_chat_event",
        lambda kind, text: emitted.append((kind, text)),
    )

    class FakeLLM:
        def stream(self, messages):
            calls["stream"] += 1
            assert "What is softmax?" in messages[-1]["content"]
            yield SimpleNamespace(content="Softmax converts logits ")
            yield SimpleNamespace(content="into probabilities.")

        def invoke(self, messages):
            calls["invoke"] += 1
            raise AssertionError("The answer must not be generated a second time.")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    result = rag_graph.generate_answer_node({
        "route": "direct_answer",
        "query": "What is softmax?",
        "original_query": "What is softmax?",
        "messages": [HumanMessage(content="What is softmax?")],
    })

    deltas = [text for kind, text in emitted if kind == "answer_delta"]
    assert "".join(deltas) == "Softmax converts logits into probabilities."
    assert result["answer"] == "Softmax converts logits into probabilities."
    assert result["messages"][0].content == result["answer"]
    assert calls == {"stream": 1, "invoke": 0}
    assert result["turn_audit"][0]["route"] == "direct_answer"
    assert result["citation_manifest"] == []


def test_retrieval_answer_streams_once_and_still_finalizes_citations_manifest_and_audit(monkeypatch):
    emitted = []
    calls = {"stream": 0, "invoke": 0}
    monkeypatch.setattr(
        rag_graph,
        "_emit_chat_event",
        lambda kind, text: emitted.append((kind, text)),
    )

    class FakeLLM:
        def stream(self, messages):
            calls["stream"] += 1
            assert "[S1] Title: Policy Manual" in messages[-1]["content"]
            yield SimpleNamespace(content="The policy target is ")
            yield SimpleNamespace(content="10% [S1].")

        def invoke(self, messages):
            calls["invoke"] += 1
            raise AssertionError("A valid citation must not trigger citation repair.")

    class FakeGroundingLLM:
        def invoke(self, messages):
            assert "The policy target is 10% [S1]." in messages[-1]["content"]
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
    source = Document(
        page_content=(
            "The L3 performance bonus target is 10% of CTC under the approved compensation policy."
        ),
        metadata={
            "title": "Policy Manual",
            "source": "policy.pdf",
            "page_number": 6,
            "element_type": "Text",
            "chunk_index": 2,
        },
    )
    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the L3 bonus target?",
        "original_query": "What is the L3 bonus target?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [source],
        "messages": [HumanMessage(content="What is the L3 bonus target?")],
    })

    deltas = [text for kind, text in emitted if kind == "answer_delta"]
    assert "".join(deltas) == result["answer"]
    assert "### Retrieved source map" in "".join(deltas)
    assert result["answer"].startswith("The policy target is 10% [S1].")
    assert "### Retrieved source map" in result["answer"]
    assert "[S1] **Policy Manual**" in result["answer"]
    assert result["messages"][0].content == result["answer"]
    assert result["citation_manifest"][0]["citation_id"] == "S1"
    assert result["answer_grounding_check"]["status"] == "passed"
    assert result["turn_audit"][0]["answer_grounding_check"]["status"] == "passed"
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["S1"]
    assert result["turn_audit"][0]["missing_inline_citations"] is False
    assert calls == {"stream": 1, "invoke": 0}


def test_retrieval_answer_without_model_citations_gets_verified_source_ids(monkeypatch):
    emitted = []
    calls = {"stream": 0, "invoke": 0}
    monkeypatch.setattr(
        rag_graph,
        "_emit_chat_event",
        lambda kind, text: emitted.append((kind, text)),
    )

    class FakeLLM:
        def stream(self, messages):
            calls["stream"] += 1
            yield SimpleNamespace(content="The L3 performance bonus target is 10%.")

        def invoke(self, messages):
            calls["invoke"] += 1
            raise AssertionError(
                "Citation assignment must use the verified evidence_id, not another LLM repair call."
            )

    source_text = (
        "The L3 performance bonus target is 10% of CTC under the approved compensation policy."
    )

    class FakeGroundingLLM:
        def invoke(self, messages):
            assert "Do not require the draft to contain an inline source label" in messages[-1]["content"]
            return GroundedAnswerAssessment(
                all_claims_reviewed=True,
                assessments=[
                    AnswerClaimAssessment(
                        claim="The L3 performance bonus target is 10%.",
                        status="supported",
                        evidence_id="S1",
                        evidence_excerpt=source_text,
                    )
                ],
            )

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    monkeypatch.setattr(rag_graph, "grounded_answer_llm", FakeGroundingLLM())
    source = Document(
        page_content=source_text,
        metadata={
            "title": "Policy Manual",
            "source": "policy.pdf",
            "page_number": 6,
            "element_type": "Text",
            "chunk_index": 2,
        },
    )

    result = rag_graph.generate_answer_node({
        "route": "retrieve",
        "query": "What is the L3 performance bonus target?",
        "original_query": "What is the L3 performance bonus target?",
        "is_relevant": True,
        "rewrite_count": 0,
        "retrieved_docs": [source],
        "messages": [
            HumanMessage(content="What is the L3 performance bonus target?")
        ],
    })

    assert result["answer_grounding_check"]["status"] == "passed", (
        f"Grounding check diagnostics: {result['answer_grounding_check']}"
    )
    assert result["answer"].startswith(
        "The L3 performance bonus target is 10% [S1]."
    )
    assert "### Retrieved source map" in result["answer"]
    assert result["answer_grounding_check"]["status"] == "passed"
    assert result["answer_grounding_check"]["citation_assignment_attempted"] is True
    audit = result["turn_audit"][0]
    assert audit["citation_ids_in_answer"] == ["S1"]
    assert audit["missing_inline_citations"] is False
    assert audit["citation_repair_attempted"] is True
    assert audit["citation_repair_succeeded"] is True
    assert calls == {"stream": 1, "invoke": 0}
    deltas = [text for kind, text in emitted if kind == "answer_delta"]
    assert "".join(deltas) == result["answer"]


def test_claim_verification_emits_preformatted_result_without_changing_structured_method(monkeypatch):
    emitted = []
    monkeypatch.setattr(
        rag_graph,
        "_emit_chat_event",
        lambda kind, text: emitted.append((kind, text)),
    )

    class NoCallLLM:
        def stream(self, messages):
            raise AssertionError("Claim verification formatting must not add an LLM generation call.")

        def invoke(self, messages):
            raise AssertionError("The already-computed structured verdict must be reused.")

    monkeypatch.setattr(rag_graph, "llm", NoCallLLM())
    result = rag_graph.generate_answer_node({
        "route": "verify_claim",
        "query": "Is this finding still valid?",
        "original_query": "Is this finding still valid?",
        "claim_verdict": "Inconclusive from the returned search results.",
        "superseding_papers": [],
        "verification_results": [{
            "title": "A returned research record",
            "url": "https://example.org/research-record",
            "snippet": "A short result summary.",
            "search_types": ["general_web"],
        }],
        "verification_queries": ["recent research superseding: finding"],
        "verification_trace": [],
        "messages": [HumanMessage(content="Is this finding still valid?")],
    })

    deltas = [text for kind, text in emitted if kind == "answer_delta"]
    assert "".join(deltas) == result["answer"]
    assert "**Claim Verification Result**" in result["answer"]
    assert "**Verdict: Inconclusive from the returned search results.**" in result["answer"]
    assert "### Verification source map" in result["answer"]
    assert "discovery records only" in result["answer"]
    assert result["turn_audit"][0]["citation_ids_in_answer"] == ["W1"]
    assert result["messages"][0].content == result["answer"]
    assert result["citation_manifest"][0]["citation_id"] == "W1"
    assert result["turn_audit"][0]["route"] == "verify_claim"



def test_compiled_graph_streams_and_persists_final_answer_in_the_same_session_checkpoint(
    monkeypatch,
    tmp_path,
):
    model_calls = {"stream": 0}

    # Keep the real LangGraph stream writer active so this test exercises the
    # custom-event transport, rather than replacing the writer with a mock.
    monkeypatch.setattr(
        rag_graph,
        "router_node",
        lambda state: {"route": "direct_answer"},
    )

    class FakeLLM:
        def stream(self, messages):
            model_calls["stream"] += 1
            yield SimpleNamespace(content="A checkpointed ")
            yield SimpleNamespace(content="streamed answer.")

        def invoke(self, messages):
            raise AssertionError("The graph must not make a second answer-generation call.")

    monkeypatch.setattr(rag_graph, "llm", FakeLLM())
    graph = rag_graph.build_graph(db_path=str(tmp_path / "stream-checkpoints.db"))
    config = {"configurable": {"thread_id": "session-stream-checkpoint-1"}}
    input_state = {
        "messages": [HumanMessage(content="Give a short direct answer.")],
        "session_id": "session-stream-checkpoint-1",
        "available_documents": [],
        "original_query": "Give a short direct answer.",
        "query": "Give a short direct answer.",
        "route": None,
        "retrieved_docs": [],
        "retrieval_attempts": 0,
        "claim_verdict": None,
        "claim_source": None,
        "superseding_papers": [],
        "verification_results": [],
        "verification_queries": [],
        "verification_trace": [],
        "citation_manifest": [],
        "answer": None,
        "is_relevant": None,
        "relevance_reason": None,
        "rewrite_count": 0,
    }
    deltas = []

    final_answer = stream_graph_response(
        graph,
        input_state,
        config,
        on_delta=deltas.append,
    )

    snapshot = graph.get_state(config)
    saved_messages = snapshot.values["messages"]
    final_messages = [
        message
        for message in saved_messages
        if getattr(message, "name", None) == "assistant_final"
    ]

    assert "".join(deltas) == "A checkpointed streamed answer."
    assert final_answer == "A checkpointed streamed answer."
    assert snapshot.values["answer"] == final_answer
    assert len(final_messages) == 1
    assert final_messages[0].content == final_answer
    assert snapshot.values["turn_audit"][-1]["route"] == "direct_answer"
    assert snapshot.values["citation_manifest"] == []
    assert model_calls["stream"] == 1
