"""Export exact per-turn PaPEER execution data from LangGraph checkpoints.

The original SQLite database is opened read-only and copied with SQLite's
online backup API into a temporary directory. LangGraph reads only that copy.
The original checkpoints.db, WAL, and SHM files are never opened for writing.

For retrieve turns, this exports:
- all stored retrieved documents after PaPEER's deduplication;
- the exact formatted context assembled for answer generation;
- the full saved answer and citation/turn metadata.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # Direct execution places scripts/ on sys.path, not the repository root.
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_THREAD_ID = "965e82e3-4a4d-4400-80e5-b77b49c6d143"


def _normalise_query(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _serialise_documents(documents: list[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for document in documents:
        page_content = getattr(document, "page_content", None)
        if page_content is None:
            continue
        result.append({
            "page_content": str(page_content),
            "metadata": dict(getattr(document, "metadata", None) or {}),
        })
    return result


def _extract_completed_turn(
    values: dict[str, Any],
    *,
    dedupe_docs_fn=None,
    prepare_answer_context_fn=None,
) -> dict[str, Any] | None:
    """Extract a completed checkpoint only when its query matches its latest audit."""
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

    route = audit.get("route") or values.get("route")
    raw_docs = list(values.get("retrieved_docs") or [])

    # Mirror the evidence exclusion in generate_answer_node for strict web-only mode.
    if (
        route == "retrieve"
        and values.get("web_only_mode")
        and (not raw_docs or values.get("is_relevant") is False)
    ):
        raw_docs = []

    if route == "retrieve" and dedupe_docs_fn and prepare_answer_context_fn:
        unique_docs = dedupe_docs_fn(raw_docs)
        generation_context, context_manifest = prepare_answer_context_fn(unique_docs)
        # _prepare_answer_context selects at most 12 deduplicated documents.
        generation_context_docs = unique_docs[:12]
    else:
        unique_docs = []
        generation_context = ""
        context_manifest = []
        generation_context_docs = []

    return {
        "turn_id": audit.get("turn_id"),
        "created_at_utc": audit.get("created_at_utc"),
        "question": audit.get("original_query"),
        "route": route,
        "answer": str(answer),
        "retrieved_contexts": _serialise_documents(unique_docs),
        "generation_context_documents": _serialise_documents(generation_context_docs),
        "generation_context": generation_context,
        "generation_context_manifest": context_manifest,
        "retrieval_attempts": values.get(
            "retrieval_attempts", audit.get("retrieval_attempts")
        ),
        "rewrite_count": values.get("rewrite_count", audit.get("rewrite_count")),
        "is_relevant": values.get("is_relevant", audit.get("is_relevant")),
        "relevance_reason": values.get(
            "relevance_reason", audit.get("relevance_reason")
        ),
        "citation_manifest": values.get("citation_manifest") or [],
        "turn_audit": audit,
    }


def _select_latest_snapshot_per_turn(
    snapshots: list[Any],
    *,
    dedupe_docs_fn=None,
    prepare_answer_context_fn=None,
) -> list[dict[str, Any]]:
    """Select the latest completed snapshot once for each turn UUID."""
    by_turn: dict[str, dict[str, Any]] = {}
    for snapshot in snapshots:
        values = getattr(snapshot, "values", None) or {}
        record = _extract_completed_turn(
            values,
            dedupe_docs_fn=dedupe_docs_fn,
            prepare_answer_context_fn=prepare_answer_context_fn,
        )
        if not record:
            continue
        turn_id = str(record.get("turn_id") or "")
        if turn_id and turn_id not in by_turn:
            # LangGraph history is newest-first; preserve the first valid snapshot.
            by_turn[turn_id] = record

    records = list(by_turn.values())
    records.sort(key=lambda item: str(item.get("created_at_utc") or ""))
    for number, record in enumerate(records, start=1):
        record["turn_number"] = number
    return records


def _backup_database_read_only(source_path: Path, destination_path: Path) -> None:
    if not source_path.is_file():
        raise FileNotFoundError("Checkpoint database not found: " + str(source_path))

    # as_uri encodes spaces and Windows drive paths correctly for SQLite URI mode.
    source_uri = source_path.resolve().as_uri() + "?mode=ro"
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

        # Import after adding PROJECT_ROOT to sys.path. This is the same graph
        # implementation used by the app; it is connected only to the temp copy.
        from backend.rag_graph import (
            _dedupe_docs,
            _prepare_answer_context,
            build_graph,
        )

        graph = build_graph(db_path=str(snapshot_db))
        config = {"configurable": {"thread_id": thread_id}}
        try:
            snapshots = list(graph.get_state_history(config))
            turns = _select_latest_snapshot_per_turn(
                snapshots,
                dedupe_docs_fn=_dedupe_docs,
                prepare_answer_context_fn=_prepare_answer_context,
            )
        finally:
            checkpointer = getattr(graph, "checkpointer", None)
            connection = getattr(checkpointer, "conn", None)
            if connection is not None:
                connection.close()

    if not turns:
        raise RuntimeError(
            "No completed turns were recovered. Check the checkpoint path and thread ID."
        )

    retrieved_count = sum(len(turn["retrieved_contexts"]) for turn in turns)
    context_count = sum(bool(turn["generation_context"]) for turn in turns)
    expected_warning = expected_turns is not None and len(turns) != expected_turns

    payload = {
        "export_name": "PaPEER per-turn answers and retrieval contexts",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "checkpoint_source": checkpoint_db.name,
        "checkpoint_access": "read-only original; history read from a temporary SQLite backup",
        "snapshot_count": len(snapshots),
        "recovered_turn_count": len(turns),
        "recovered_retrieved_document_count": retrieved_count,
        "turns_with_generation_context": context_count,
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
        description="Safely export per-turn PaPEER answers and exact generation contexts."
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
    print("Retrieved document records: " + str(result["recovered_retrieved_document_count"]))
    print("Turns with generation context: " + str(result["turns_with_generation_context"]))
    print("Output file: " + str(Path(args.output).expanduser().resolve()))
    if result["turn_count_warning"]:
        print(
            "WARNING: expected "
            + str(args.expected_turns)
            + " completed turns, recovered "
            + str(result["recovered_turn_count"])
            + ". Review before using this export."
        )

    for turn in result["turns"]:
        print(
            str(turn["turn_number"])
            + ". "
            + str(turn.get("route"))
            + " | retrieved docs="
            + str(len(turn.get("retrieved_contexts") or []))
            + " | generation-context characters="
            + str(len(turn.get("generation_context") or ""))
            + " | "
            + str(turn.get("question") or "")[:100]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
