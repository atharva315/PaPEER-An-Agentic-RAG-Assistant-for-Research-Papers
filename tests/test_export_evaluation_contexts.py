from types import SimpleNamespace

from scripts.export_evaluation_contexts import (
    _extract_completed_turn,
    _select_latest_snapshot_per_turn,
)


def test_extract_completed_turn_requires_matching_query_and_saved_answer():
    good = {
        "original_query": "What is FLARE?",
        "answer": "Forward-Looking Active Retrieval.",
        "turn_audit": [{
            "turn_id": "turn-1",
            "original_query": "What is FLARE?",
            "route": "retrieve",
        }],
        "retrieved_docs": [],
    }
    assert _extract_completed_turn(good)["turn_id"] == "turn-1"

    next_turn_not_finished = {
        **good,
        "original_query": "What is BERT?",
        "answer": None,
    }
    assert _extract_completed_turn(next_turn_not_finished) is None


def test_history_selects_one_latest_snapshot_per_completed_turn():
    older = {
        "original_query": "Q1",
        "answer": "A1",
        "turn_audit": [{"turn_id": "t1", "original_query": "Q1", "created_at_utc": "2026-01-01"}],
        "retrieved_docs": [],
    }
    latest = {
        "original_query": "Q1",
        "answer": "A1",
        "turn_audit": [{"turn_id": "t1", "original_query": "Q1", "created_at_utc": "2026-01-01"}],
        "retrieved_docs": [],
    }
    second = {
        "original_query": "Q2",
        "answer": "A2",
        "turn_audit": [
            {"turn_id": "t1", "original_query": "Q1", "created_at_utc": "2026-01-01"},
            {"turn_id": "t2", "original_query": "Q2", "created_at_utc": "2026-01-02"},
        ],
        "retrieved_docs": [],
    }

    result = _select_latest_snapshot_per_turn([
        SimpleNamespace(values=second),
        SimpleNamespace(values=latest),
        SimpleNamespace(values=older),
    ])
    assert [item["turn_id"] for item in result] == ["t1", "t2"]
    assert [item["turn_number"] for item in result] == [1, 2]
