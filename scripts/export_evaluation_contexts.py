"""Export per-turn retrieval contexts from a LangGraph SQLite checkpoint.

The original checkpoints.db is opened read-only and backed up with SQLite's
online backup API to a temporary database. LangGraph reads only that temporary
copy. The original database, WAL and SHM files are never written by this tool.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote


DEFAULT_THREAD_ID = "965e82e3-4a4d-4400-80e5-b77b49c6d143"


def _normalise_query(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _extract_completed_turn(values: dict[str, Any]) -> dict[str, Any] | None:
    """Return a turn only when the snapshot belongs to its completed query.

    A later request can inherit the previous turn_audit list while resetting
    original_query and retrieved_docs. Matching original_query to the latest
    audit record prevents assigning the later request's empty state to the
    earlier completed turn.
    """
    audits = values.get("turn_audit") or []
    if not audits:
        return None

    audit = audits[-1]
    if not isinstance(audit, dict):
        return None

    audit_query = _normalise_query(audit.get("original_query"))
    state_query = _normalise_query(values.get("original_query"))
    answer = values.get("answer")

    if not audit_query or audit_query != state_query or not answer:
        return None

    docs = []
    for doc in values.get("retrieved_docs") or []:
        page_content = getattr(doc, "page_content", None)
        metadata = getattr(doc, "metadata", None)
        if page_content is None:
            continue
        docs.append({
            "page_content": str(page_content),
            "metadata": dict(metadata or {}),
        })

    return {
        "turn_id": audit.get("turn_id"),
        "created_at_utc": audit.get("created_at_utc"),
        "question": audit.get("original_query"),
        "route": audit.get("route"),
        "answer": str(answer),
        "retrieved_contexts": docs,
        "retrieval_attempts": values.get("retrieval_attempts", audit.get("retrieval_attempts")),
        "rewrite_count": values.get("rewrite_count", audit.get("rewrite_count")),
        "is_relevant": values.get("is_relevant", audit.get("is_relevant")),
        "relevance_reason": values.get("relevance_reason", audit.get("relevance_reason")),
        "citation_manifest": values.get("citation_manifest") or [],
        "turn_audit": audit,
    }


def _select_latest_snapshot_per_turn(snapshots: list[Any]) -> list[dict[str, Any]]:
    """Select one completed checkpoint snapshot per audited turn.

    LangGraph get_state_history yields newest snapshots first. The first
    qualifying snapshot for a turn is therefore the latest completed state
    captured before a subsequent question changes original_query.
    """
    by_turn: dict[str, dict[str, Any]] = {}
    for snapshot in snapshots:
        values = getattr(snapshot, "values", None) or {}
        record = _extract_completed_turn(values)
        if not record:
            continue
        turn_id = str(record.get("turn_id") or "")
        if turn_id and turn_id not in by_turn:
            by_turn[turn_id] = record

    records = list(by_turn.values())
    records.sort(key=lambda item: str(item.get("created_at_utc") or ""))
    for index, item in enumerate(records, start=1):
        item["turn_number"] = index
    return records


def _backup_database_read_only(source_path: Path, destination_path: Path) -> None:
    if not source_path.is_file():
        raise FileNotFoundError("Checkpoint database not found: " + str(source_path))

    # Use a SQLite URI in read-only mode. SQLite's backup API reads a
    # consistent database snapshot, including committed WAL transactions.
    encoded_path = quote(source_path.resolve().as_posix(), safe="/:")
    source_uri = "file:" + encoded_path + "?mode=ro"
    source = sqlite3.connect(source_uri, uri=True, timeout=30)
    destination = sqlite3.connect(str(destination_path), timeout=30)
    try:
        source.backup(destination)
    finally:
        destination.close()
        source.close()


def export_history(
    checkpoint_db: Path,
    thread_id: str,
    output_path: Path,
    expected_turns: int | None = 10,
) -> dict[str, Any]:
    checkpoint_db = checkpoint_db.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    with tempfile.TemporaryDirectory(prefix="papeer-checkpoint-readonly-") as temp_dir:
        snapshot_db = Path(temp_dir) / "checkpoints_snapshot.db"
        _backup_database_read_only(checkpoint_db, snapshot_db)

        # Import after making the backup. build_graph opens only the temporary
        # snapshot database; it does not connect to the original checkpoint DB.
        from backend.rag_graph import build_graph

        graph = build_graph(db_path=str(snapshot_db))
        config = {"configurable": {"thread_id": thread_id}}
        try:
            snapshots = list(graph.get_state_history(config))
            turns = _select_latest_snapshot_per_turn(snapshots)
        finally:
            checkpointer = getattr(graph, "checkpointer", None)
            connection = getattr(checkpointer, "conn", None)
            if connection is not None:
                connection.close()

    if not turns:
        raise RuntimeError(
            "No completed turns were recovered. Check the checkpoint path and thread ID."
        )

    recovered_contexts = sum(len(item["retrieved_contexts"]) for item in turns)
    expected_warning = (
        expected_turns is not None and len(turns) != expected_turns
    )

    payload = {
        "export_name": "PaPEER per-turn retrieval context export",
        "exported_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "thread_id": thread_id,
        "checkpoint_source": checkpoint_db.name,
        "checkpoint_access": "read-only source; queried from temporary SQLite backup",
        "snapshot_count": len(snapshots),
        "recovered_turn_count": len(turns),
        "recovered_retrieved_document_count": recovered_contexts,
        "expected_turn_count": expected_turns,
        "turn_count_warning": expected_warning,
        "turns": turns,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safely export per-turn PaPEER retrieval contexts from checkpoints.db."
    )
    parser.add_argument("--checkpoint-db", default="checkpoints.db")
    parser.add_argument("--thread-id", default=DEFAULT_THREAD_ID)
    parser.add_argument("--expected-turns", type=int, default=10)
    parser.add_argument(
        "--output",
        default=str(Path(tempfile.gettempdir()) / "papeer_eval_retrieval_contexts.json"),
    )
    args = parser.parse_args()

    try:
        result = export_history(
            Path(args.checkpoint_db),
            args.thread_id,
            Path(args.output),
            expected_turns=args.expected_turns,
        )
    except Exception as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 1

    print("Recovered turns: " + str(result["recovered_turn_count"]))
    print("Recovered retrieved documents: " + str(result["recovered_retrieved_document_count"]))
    print("Output file: " + str(Path(args.output).expanduser().resolve()))
    if result["turn_count_warning"]:
        print(
            "WARNING: expected "
            + str(args.expected_turns)
            + " turns, but recovered "
            + str(result["recovered_turn_count"])
            + "."
        )
    for turn in result["turns"]:
        print(
            str(turn["turn_number"])
            + ". "
            + str(turn.get("route"))
            + " | "
            + str(len(turn.get("retrieved_contexts") or []))
            + " retrieved docs | "
            + str(turn.get("question") or "")[:100]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
