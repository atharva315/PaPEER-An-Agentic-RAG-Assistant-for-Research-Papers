import json
import logging
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import (
    GOOGLE_API_KEY,
    GEMINI_CHAT_MODEL,
    GEMINI_MAX_RETRIES,
    GEMINI_TIMEOUT,
)

from backend.llm_utils import content_to_text, user_facing_error

from backend.btw_handler import handle_btw
from backend.streaming import stream_graph_response
from backend.paper_loader import build_asset_dir, load_arxiv, load_document, load_webpage
from backend.rag_graph import build_graph
from backend.vector_store import (
    add_paper,
    get_ingestion_status,
    list_ingestion_jobs,
    list_papers,
)

st.set_page_config(page_title="PaPEER — Agentic RAG Assistant for Research Papers", page_icon="📚", layout="centered")

logger = logging.getLogger(__name__)


@st.cache_resource
def get_graph():
    return build_graph()


SESSIONS_FILE = Path("sessions.json")
_rename_llm = ChatGoogleGenerativeAI(
    model=GEMINI_CHAT_MODEL,
    api_key=GOOGLE_API_KEY,
    max_retries=GEMINI_MAX_RETRIES,
    timeout=GEMINI_TIMEOUT,
    thinking_level="minimal",
)


def load_sessions() -> dict:
    try:
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_sessions(sessions_meta: dict) -> None:
    SESSIONS_FILE.write_text(json.dumps(sessions_meta, indent=2), encoding="utf-8")


def _serialize_state(values: dict) -> dict:
    out = {}
    for k, v in values.items():
        if k == "messages":
            serialized_messages = []
            for message in (v or []):
                item = {
                    "type": type(message).__name__,
                    "content": content_to_text(message.content)[:1200],
                }

                message_name = getattr(message, "name", None)
                if message_name:
                    item["name"] = message_name

                tool_calls = getattr(message, "tool_calls", None) or []
                if tool_calls:
                    item["tool_calls"] = [
                        {
                            "name": call.get("name"),
                            "args": call.get("args", {}),
                        }
                        for call in tool_calls
                    ]

                tool_call_id = getattr(message, "tool_call_id", None)
                if tool_call_id:
                    item["tool_call_id"] = tool_call_id

                serialized_messages.append(item)

            out[k] = serialized_messages
        elif k == "retrieved_docs":
            out[k] = [
                {"content": d.page_content[:1000], "metadata": d.metadata}
                for d in (v or [])
            ]
        elif k == "turn_audit":
            out[k] = (v or [])[-25:]
        elif k in {"citation_manifest", "verification_results", "verification_queries", "verification_trace"}:
            out[k] = v or []
        else:
            out[k] = v
    return out


def generate_session_name(first_message: str) -> str:
    try:
        response = _rename_llm.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Generate a concise 3-5 word title for a research chat session "
                        "based on the user's first message. Return only the title, "
                        "no punctuation at the end, no quotes."
                    ),
                },
                {"role": "user", "content": first_message[:500]},
            ]
        )
        return content_to_text(response.content).strip()
    except Exception:
        return "New Session"


def maybe_rename_session(session_id: str, first_message: str) -> None:
    if st.session_state.sessions_meta.get(session_id, {}).get("is_named"):
        return
    name = generate_session_name(first_message)
    st.session_state.sessions_meta[session_id]["name"] = name
    st.session_state.sessions_meta[session_id]["is_named"] = True
    save_sessions(st.session_state.sessions_meta)


def create_session() -> str:
    sid = str(uuid.uuid4())
    st.session_state.sessions_meta[sid] = {
        "id": sid,
        "name": "New Session",
        "created_at": datetime.now().isoformat(),
        "is_named": False,
    }
    save_sessions(st.session_state.sessions_meta)
    st.session_state.chats[sid] = []
    return sid


def load_session_chats(session_id: str) -> list[dict]:
    """Restore user-facing turns, collapsing legacy duplicate agent answers."""
    config = {"configurable": {"thread_id": session_id}}
    try:
        state = graph.get_state(config)
        if not state or not state.values:
            return []

        chats = []
        pending_user = None
        pending_assistant = None

        def flush_pending_turn() -> None:
            nonlocal pending_user, pending_assistant
            if pending_user is not None:
                chats.append({"role": "user", "content": pending_user})
                if pending_assistant:
                    chats.append({"role": "assistant", "content": pending_assistant})
            pending_user = None
            pending_assistant = None

        for msg in state.values.get("messages", []):
            type_name = type(msg).__name__
            content = content_to_text(msg.content).strip()
            message_name = getattr(msg, "name", None)

            if type_name == "HumanMessage":
                if not content or message_name == "internal_retrieval_query":
                    continue

                if pending_user is None:
                    pending_user = content
                elif pending_assistant:
                    # A new real user turn starts after the previous answer.
                    flush_pending_turn()
                    pending_user = content
                # Otherwise this is a legacy, unmarked retrieval rewrite.

            elif type_name in ("AIMessage", "AIMessageChunk"):
                if (
                    not content
                    or getattr(msg, "tool_calls", None)
                    or message_name == "internal_retrieval_agent"
                ):
                    continue

                if pending_user is not None and message_name in (None, "assistant_final"):
                    # Keep only the latest contentful assistant message in this turn.
                    # This collapses the legacy agent-answer + final-answer pair.
                    pending_assistant = content

        flush_pending_turn()
        return chats
    except Exception:
        logger.exception("Could not restore chat history for session %s", session_id)
        return []


def switch_session(session_id: str) -> None:
    st.session_state.active_session_id = session_id
    if session_id not in st.session_state.chats:
        st.session_state.chats[session_id] = load_session_chats(session_id)
graph = get_graph()

# ── Bootstrap ──────────────────────────────────────────────────────────────────
if "sessions_meta" not in st.session_state:
    st.session_state.sessions_meta = load_sessions()
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "active_session_id" not in st.session_state:
    if st.session_state.sessions_meta:
        latest = max(
            st.session_state.sessions_meta.values(),
            key=lambda s: s["created_at"],
        )
        switch_session(latest["id"])
    else:
        sid = create_session()
        st.session_state.active_session_id = sid

active_sid = st.session_state.active_session_id

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    if st.button("+ New Chat", use_container_width=True):
        new_sid = create_session()
        st.session_state.active_session_id = new_sid
        active_sid = new_sid
        st.rerun()
    st.divider()
    st.markdown("## 💬 Sessions")

    sorted_sessions = sorted(
        st.session_state.sessions_meta.values(),
        key=lambda s: s["created_at"],
        reverse=True,
    )
    for session in sorted_sessions:
        sid = session["id"]
        is_active = sid == st.session_state.active_session_id
        btn_type = "primary" if is_active else "secondary"
        if st.button(
            session["name"],
            key=f"sess_{sid}",
            use_container_width=True,
            type=btn_type,
        ):
            if not is_active:
                switch_session(sid)
                st.rerun()

    st.divider()
    st.markdown("## 📄 Documents")

    # ── Section 1: File upload ─────────────────────────────────────────────────
    st.markdown("**Upload Files**")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or Markdown",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=f"uploader_{active_sid}",
        label_visibility="collapsed",
    )
    if st.button("Add Files", use_container_width=True, key="btn_add_files"):
        if uploaded_files:
            processed_key = f"processed_files_{active_sid}"
            if processed_key not in st.session_state:
                st.session_state[processed_key] = set()
            with st.spinner("Processing files…"):
                for f in uploaded_files:
                    if f.name in st.session_state[processed_key]:
                        st.info(f"Already loaded: {f.name}")
                        continue
                    suffix = Path(f.name).suffix
                    tmp_path = None
                    index_progress = None
                    try:
                        file_started = time.perf_counter()
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(f.getvalue())
                            tmp_path = tmp.name

                        docs = load_document(
                            tmp_path,
                            title=Path(f.name).stem,
                            source_name=f.name,
                            asset_dir=build_asset_dir(active_sid, f.name),
                        )
                        parse_seconds = time.perf_counter() - file_started

                        index_progress = st.progress(
                            0.0,
                            text="Index status: PENDING",
                        )

                        def update_index_progress(job: dict) -> None:
                            total = max(int(job.get("total_records", 0)), 1)
                            completed = int(job.get("completed_records", 0))
                            ratio = min(max(completed / total, 0.0), 1.0)
                            index_progress.progress(
                                ratio,
                                text=(
                                    f"Index status: {job['status']} "
                                    f"({completed}/{total} records)"
                                ),
                            )

                        index_started = time.perf_counter()
                        index_result = add_paper(
                            docs,
                            active_sid,
                            source_name=f.name,
                            progress_callback=update_index_progress,
                        )
                        index_seconds = time.perf_counter() - index_started

                        st.session_state[processed_key].add(f.name)
                        element_counts = {}
                        vision_counts = {}
                        for doc in docs:
                            kind = doc.metadata.get("element_type", "Text")
                            element_counts[kind] = element_counts.get(kind, 0) + 1
                            vision_status = doc.metadata.get("vision_status")
                            if vision_status:
                                vision_counts[vision_status] = vision_counts.get(vision_status, 0) + 1

                        vision_summary = (
                            ", ".join(f"{name}={count}" for name, count in vision_counts.items())
                            or "not applicable"
                        )
                        st.success(
                            f"Added: {f.name} ({len(docs)} records) — "
                            f"extract {parse_seconds:.1f}s · index {index_seconds:.1f}s"
                        )
                        st.caption(
                            f"Index status: {index_result['status']} · "
                            f"newly indexed: {index_result['indexed_records']} · "
                            f"already present: {index_result['skipped_records']} · "
                            f"batch size: {index_result['batch_size']}"
                        )
                        st.caption(
                            f"Extracted content types: {element_counts} · "
                            f"Visual analysis: {vision_summary}"
                        )
                    except Exception as e:
                        logger.exception("Document ingestion failed: %s", f.name)
                        st.error(f"Failed: {f.name} — {e}")
                        job = get_ingestion_status(active_sid, source_name=f.name)
                        if job:
                            if index_progress is not None:
                                total = max(int(job.get("total_records", 0)), 1)
                                completed = int(job.get("completed_records", 0))
                                index_progress.progress(
                                    min(max(completed / total, 0.0), 1.0),
                                    text=(
                                        f"Index status: {job['status']} "
                                        f"({completed}/{total} records)"
                                    ),
                                )
                            st.caption(
                                f"Index status: {job['status']} — "
                                f"{job['completed_records']}/{job['total_records']} records "
                                f"confirmed in Qdrant. Re-upload the same file in this chat "
                                f"to resume; previously indexed records will be skipped."
                            )
                    finally:
                        if tmp_path:
                            Path(tmp_path).unlink(missing_ok=True)
            st.rerun()
        else:
            st.warning("No files selected.")

    # ── Section 2: Web URL loader ──────────────────────────────────────────────
    st.markdown("**Web Pages**")
    url_input = st.text_area(
        "URLs (one per line)",
        key=f"url_area_{active_sid}",
        height=80,
        label_visibility="collapsed",
        placeholder="https://example.com/paper",
    )
    web_feedback_key = f"web_ingestion_feedback_{active_sid}"
    if st.button("Load URLs", use_container_width=True, key="btn_load_urls"):
        urls = [u.strip() for u in url_input.splitlines() if u.strip()]
        if urls:
            feedback = []
            with st.spinner("Loading web pages…"):
                for url in urls:
                    try:
                        logger.info("Starting webpage ingestion: %s", url)
                        docs = load_webpage(url)
                        logger.info(
                            "Webpage extraction completed: url=%s records=%s",
                            url,
                            len(docs),
                        )
                        index_result = add_paper(docs, active_sid)
                        feedback.append(
                            {
                                "url": url,
                                "status": "success",
                                "message": (
                                    f"Loaded {len(docs)} records — "
                                    f"index status: {index_result['status']}"
                                ),
                            }
                        )
                    except Exception as e:
                        logger.exception("Webpage ingestion failed for %s", url)
                        feedback.append(
                            {
                                "url": url,
                                "status": "error",
                                "message": f"{type(e).__name__}: {str(e)[:600]}",
                            }
                        )
            # Keep the result in session state: an immediate st.rerun() here
            # would clear transient st.success/st.error messages before users
            # can see whether extraction or indexing failed.
            st.session_state[web_feedback_key] = feedback
        else:
            st.warning("Enter at least one URL.")

    for result in st.session_state.get(web_feedback_key, []):
        if result["status"] == "success":
            st.success(f"Loaded: {result['url'][:80]} — {result['message']}")
        else:
            st.error(f"Failed: {result['url'][:80]} — {result['message']}")

    # ── Section 3: ArXiv loader ────────────────────────────────────────────────
    st.markdown("**ArXiv Papers**")
    arxiv_title = st.text_input(
        "Paper title or ArXiv ID",
        key=f"arxiv_input_{active_sid}",
        label_visibility="collapsed",
        placeholder="1706.03762  or  Attention Is All You Need",
    )
    if st.button("Load ArXiv Paper", use_container_width=True, key="btn_load_arxiv"):
        if arxiv_title.strip():
            with st.spinner("Loading from ArXiv…"):
                try:
                    docs = load_arxiv(
                        arxiv_title.strip(),
                        asset_dir=build_asset_dir(
                            active_sid,
                            f"arxiv-{arxiv_title.strip()}",
                        ),
                    )
                    index_result = add_paper(docs, active_sid)
                    loaded_title = docs[0].metadata.get("title") if docs else arxiv_title.strip()
                    st.success(
                        f"Loaded: {loaded_title} ({len(docs)} records) — "
                        f"index status: {index_result['status']}"
                    )
                except Exception as e:
                    st.error(f"Failed: {e}")
            st.rerun()
        else:
            st.warning("Enter a paper title or ArXiv ID.")

    # ── Loaded Documents list ──────────────────────────────────────────────────
    st.divider()
    st.markdown("### Loaded Documents")
    try:
        doc_titles = list_papers(active_sid)
    except Exception:
        doc_titles = None
    if doc_titles is None:
        st.caption("Could not load document list — try refreshing.")
    elif doc_titles:
        for title in doc_titles:
            st.markdown(f"- {title}")
    else:
        st.caption("No documents loaded yet.")

    jobs = list_ingestion_jobs(active_sid)
    if jobs:
        st.markdown("### Indexing Status")
        for job in jobs:
            st.caption(
                f"{job['source']} — {job['status']} "
                f"({job['completed_records']}/{job['total_records']} records)"
            )
            if job["status"] == "FAILED" and job.get("last_error"):
                st.caption(f"Last indexing error: {job['last_error'][:400]}")

# ── Page header ────────────────────────────────────────────────────────────────
st.title("📚 PaPEER: An Agentic RAG Assistant for Research Papers")
st.markdown(
    "🔍 **Ask questions** from your uploaded papers &nbsp;·&nbsp; "
    "✅ **Verify claims** against recent literature &nbsp;·&nbsp; "
    "🌐 **Search the web** for the latest findings\n\n"
    "> Upload documents in the sidebar and start chatting below."
)
st.divider()

# ── Chat display ───────────────────────────────────────────────────────────────
for msg in st.session_state.chats.get(active_sid, []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about your papers, verify a claim, or search the web…"):
    is_btw = prompt.strip().lower().startswith("/btw")

    if is_btw:
        query = prompt.strip()[4:].strip()

        with st.chat_message("user"):
            st.markdown(prompt)
            st.caption("Side channel — not saved to session history.")

        with st.chat_message("assistant"):
            if not query:
                st.markdown("Please add a question after `/btw`, e.g. `/btw What is attention?`")
            else:
                placeholder = st.empty()
                response_text = ""
                try:
                    for chunk in handle_btw(query):
                        response_text += chunk
                        placeholder.markdown(response_text + "▌")
                    placeholder.markdown(response_text)
                except Exception as exc:
                    logger.exception("PaPEER /btw request failed")
                    st.error(user_facing_error(exc))
            st.caption("Side channel — not saved to session history.")

    else:
        if active_sid not in st.session_state.chats:
            st.session_state.chats[active_sid] = []
        is_first_message = len(st.session_state.chats[active_sid]) == 0

        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chats[active_sid].append({"role": "user", "content": prompt})
        if is_first_message:
            maybe_rename_session(active_sid, prompt)

        input_state = {
            "messages": [HumanMessage(content=prompt)],
            "session_id": active_sid,
            "available_documents": doc_titles or [],
            "original_query": prompt,
            "query": prompt,
            "route": None,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "claim_verdict": None,
            "claim_verdict_code": None,
            "claim_verdict_summary": None,
            "claim_assessment_summary": None,
            "claim_source": None,
            "claim_scope": {},
            "claim_subclaim_outcomes": [],
            "claim_evidence_matrix": [],
            "claim_coverage": {},
            "claim_document_manifest": [],
            "claim_external_manifest": [],
            "claim_model_limitations": [],
            "related_papers": [],
            "verification_results": [],
            "verification_queries": [],
            "verification_trace": [],
            "citation_manifest": [],
            "answer": None,
            "is_relevant": None,
            "relevance_reason": None,
            "rewrite_count": 0,
        }
        config = {"configurable": {"thread_id": active_sid}}

        response_text: str | None = None
        streamed_parts: list[str] = []
        first_answer_chunk_seconds: list[float | None] = [None]
        request_started_at = time.perf_counter()

        with st.chat_message("assistant"):
            answer_placeholder = st.empty()
            status_placeholder = st.empty()

            def render_answer_delta(delta: str) -> None:
                if first_answer_chunk_seconds[0] is None:
                    first_answer_chunk_seconds[0] = (
                        time.perf_counter() - request_started_at
                    )
                streamed_parts.append(delta)
                status_placeholder.empty()
                answer_placeholder.markdown("".join(streamed_parts) + "▌")

            def render_status(status: str) -> None:
                status_placeholder.caption(status)

            try:
                status_placeholder.caption("Starting your request…")
                response_text = stream_graph_response(
                    graph,
                    input_state,
                    config,
                    on_delta=render_answer_delta,
                    on_status=render_status,
                )
                total_elapsed_seconds = time.perf_counter() - request_started_at
                first_chunk_label = (
                    f"First answer chunk: {first_answer_chunk_seconds[0]:.2f}s"
                    if first_answer_chunk_seconds[0] is not None
                    else "No progressive answer text was emitted"
                )
                status_placeholder.caption(
                    f"{first_chunk_label} · Total: {total_elapsed_seconds:.2f}s"
                )
                # Replace the transient stream with the exact answer recovered
                # from the completed LangGraph checkpoint (including citations).
                answer_placeholder.markdown(response_text)

            except Exception as exc:
                logger.exception("PaPEER LangGraph streaming execution failed")
                if streamed_parts:
                    answer_placeholder.markdown("".join(streamed_parts))
                status_placeholder.warning(
                    "Generation was interrupted. This partial output was not saved "
                    "as a completed assistant answer. Please retry."
                )
                st.error(user_facing_error(exc))

        # Only a successfully checkpointed final answer enters chat history.
        # A partial stream or failed run must never be stored as a completed turn.
        if response_text is not None:
            st.session_state.chats[active_sid].append(
                {"role": "assistant", "content": response_text}
            )

            if is_first_message:
                st.rerun()

# ── Latest graph state for the active chat ─────────────────────────────────────
try:
    latest_snapshot = graph.get_state(
        {"configurable": {"thread_id": active_sid}}
    )
    if latest_snapshot and latest_snapshot.values:
        with st.expander("📊 Latest Graph State", expanded=False):
            st.json(_serialize_state(latest_snapshot.values))
except Exception:
    logger.exception(
        "Could not load the latest graph state for session %s", active_sid
    )
