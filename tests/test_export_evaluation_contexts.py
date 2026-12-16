import sqlite3
from pathlib import Path
from types import SimpleNamespace

from scripts.export_evaluation_contexts import (
    _backup_database_read_only,
    _extract_completed_turn,
    _select_latest_snapshot_per_turn,
)


class FakeDocument:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}


def test_extract_completed_turn_requires_matching_query_and_saved_answer():
    good = {
        "original_query": "What is FLARE?",
        "answer": "Forward-Looking Active Retrieval.",
        "route": "retrieve",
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


def test_retrieve_turn_exports_full_documents_and_formatted_generation_context():
    document = FakeDocument(
        "FLARE retrieves when a generated token has low probability.",
        {"title": "Active Retrieval Augmented Generation", "chunk_index": 10},
    )
    values = {
        "original_query": "How does FLARE retrieve?",
        "answer": "It checks token probabilities.",
        "route": "retrieve",
        "turn_audit": [{
            "turn_id": "turn-2",
            "original_query": "How does FLARE retrieve?",
            "route": "retrieve",
        }],
        "retrieved_docs": [document],
    }

    def dedupe(items):
        return items

    def prepare(items):
        assert items == [document]
        return "EXACT CONTEXT SENT TO GENERATION", [{"citation_id": "S1"}]

    result = _extract_completed_turn(
        values,
        dedupe_docs_fn=dedupe,
        prepare_answer_context_fn=prepare,
    )
    assert result["retrieved_contexts"][0]["page_content"] == document.page_content
    assert result["generation_context"] == "EXACT CONTEXT SENT TO GENERATION"
    assert result["generation_context_manifest"] == [{"citation_id": "S1"}]
    assert result["answer"] == "It checks token probabilities."


def test_direct_answer_does_not_receive_retrieval_context():
    values = {
        "original_query": "Explain self-attention.",
        "answer": "Self-attention relates tokens.",
        "route": "direct_answer",
        "turn_audit": [{
            "turn_id": "turn-direct",
            "original_query": "Explain self-attention.",
            "route": "direct_answer",
        }],
        "retrieved_docs": [],
    }
    result = _extract_completed_turn(
        values,
        dedupe_docs_fn=lambda items: items,
        prepare_answer_context_fn=lambda items: ("", []),
    )
    assert result["route"] == "direct_answer"
    assert result["retrieved_contexts"] == []
    assert result["generation_context"] == ""


def test_history_selects_one_latest_snapshot_per_completed_turn():
    q1 = {
        "original_query": "Q1",
        "answer": "A1",
        "turn_audit": [{
            "turn_id": "t1",
            "original_query": "Q1",
            "created_at_utc": "2026-01-01",
            "route": "retrieve",
        }],
        "retrieved_docs": [],
    }
    q2 = {
        "original_query": "Q2",
        "answer": "A2",
        "turn_audit": [
            {"turn_id": "t1", "original_query": "Q1", "created_at_utc": "2026-01-01", "route": "retrieve"},
            {"turn_id": "t2", "original_query": "Q2", "created_at_utc": "2026-01-02", "route": "retrieve"},
        ],
        "retrieved_docs": [],
    }

    result = _select_latest_snapshot_per_turn([
        SimpleNamespace(values=q2),
        SimpleNamespace(values=q1),
    ])
    assert [item["turn_id"] for item in result] == ["t1", "t2"]
    assert [item["turn_number"] for item in result] == [1, 2]


def test_sqlite_backup_reads_original_without_modifying_it(tmp_path: Path):
    source_path = tmp_path / "checkpoints.db"
    destination_path = tmp_path / "backup.db"

    source = sqlite3.connect(source_path)
    source.execute("CREATE TABLE checkpoint_test (value TEXT)")
    source.execute("INSERT INTO checkpoint_test VALUES ('preserve-me')")
    source.commit()
    source.close()

    before = source_path.read_bytes()
    _backup_database_read_only(source_path, destination_path)
    after = source_path.read_bytes()

    assert before == after
    backup = sqlite3.connect(destination_path)
    try:
        value = backup.execute("SELECT value FROM checkpoint_test").fetchone()[0]
    finally:
        backup.close()
    assert value == "preserve-me"
