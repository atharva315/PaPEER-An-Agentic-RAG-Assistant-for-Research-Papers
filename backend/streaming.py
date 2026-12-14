"""Safe, user-facing streaming helpers for PaPEER's main LangGraph chat."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from backend.llm_utils import content_to_text


def stream_graph_response(
    graph: Any,
    input_state: dict,
    config: dict,
    *,
    on_delta: Callable[[str], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> str:
    """Stream only explicitly-authored UI events, then return the saved final answer.

    The graph is executed exactly once. Internal graph messages, model reasoning,
    tool calls, tool arguments and state updates are never forwarded to callbacks.
    The returned value is read from the completed checkpoint so that citation
    repair and the deterministic source map are included exactly as persisted.
    """

    for part in graph.stream(
        input_state,
        config,
        stream_mode="custom",
        version="v2",
    ):
        if not isinstance(part, Mapping) or part.get("type") != "custom":
            continue

        payload = part.get("data")
        if not isinstance(payload, Mapping):
            continue

        kind = payload.get("kind")
        value = payload.get("text")
        if not isinstance(value, str) or not value:
            continue

        if kind == "answer_delta" and on_delta is not None:
            on_delta(value)
        elif kind == "status" and on_status is not None:
            on_status(value)

    snapshot = graph.get_state(config)
    values = getattr(snapshot, "values", None)
    if not isinstance(values, Mapping):
        raise RuntimeError(
            "The graph completed without a readable final checkpoint."
        )

    final_answer = content_to_text(values.get("answer")).strip()
    if not final_answer:
        raise RuntimeError(
            "The graph completed without saving a final assistant answer."
        )

    return final_answer
