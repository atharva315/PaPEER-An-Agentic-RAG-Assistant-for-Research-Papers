from __future__ import annotations

import hashlib
from contextlib import closing
import json
import logging
import os
import random
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Any

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, VectorParams

from backend.config import (
    PROJECT_ROOT,
    GOOGLE_API_KEY,
    QDRANT_URL,
    QDRANT_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_DIM,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------
# Indexing configuration
# --------------------------------------------------

EMBEDDING_DIM = GEMINI_EMBEDDING_DIM
INDEX_BATCH_SIZE = int(os.getenv("PAPEER_INDEX_BATCH_SIZE", "16"))
INDEX_MAX_ATTEMPTS = int(os.getenv("PAPEER_INDEX_MAX_ATTEMPTS", "4"))
INDEX_RETRY_BASE_SECONDS = float(os.getenv("PAPEER_INDEX_RETRY_BASE_SECONDS", "2"))
INDEX_RETRY_MAX_SECONDS = float(os.getenv("PAPEER_INDEX_RETRY_MAX_SECONDS", "60"))
INGESTION_STATE_DB = PROJECT_ROOT / "ingestion_jobs.sqlite3"

if INDEX_BATCH_SIZE < 1:
    raise ValueError("PAPEER_INDEX_BATCH_SIZE must be at least 1.")
if INDEX_MAX_ATTEMPTS < 1:
    raise ValueError("PAPEER_INDEX_MAX_ATTEMPTS must be at least 1.")
if INDEX_RETRY_BASE_SECONDS < 0 or INDEX_RETRY_MAX_SECONDS < 0:
    raise ValueError("Embedding retry delays cannot be negative.")

INGESTION_STATUSES = {
    "PENDING",
    "IN_PROGRESS",
    "COMPLETED",
    "FAILED",
}


class EmbeddingQuotaExceededError(RuntimeError):
    """Raised when the Gemini embedding quota cannot recover via short retries."""

    def __init__(self, message: str, retry_after_seconds: float | None = None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


# --------------------------------------------------
# Gemini task-aware embedding adapter
# --------------------------------------------------

class GeminiTaskAwareEmbeddings(Embeddings):
    """
    Uses separate Gemini retrieval task types for
    document ingestion and query embedding.
    """

    def __init__(self):
        self.model = GoogleGenerativeAIEmbeddings(
            model=GEMINI_EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
            output_dimensionality=EMBEDDING_DIM,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.embed_documents(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIM,
        )

    def embed_query(self, text: str) -> list[float]:
        return self.model.embed_query(
            text,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIM,
        )


# --------------------------------------------------
# Embedding cache
# --------------------------------------------------

base_embeddings = GeminiTaskAwareEmbeddings()

embedding_file_store = LocalFileStore(
    str(PROJECT_ROOT / "embedding_cache")
)

embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=f"{GEMINI_EMBEDDING_MODEL}-{EMBEDDING_DIM}",
    query_embedding_cache=True,
    key_encoder="blake2b",
)


# --------------------------------------------------
# Qdrant client and session collections
# --------------------------------------------------

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=120,
)


def get_collection_name(session_id: str) -> str:
    return f"papeer_{session_id.replace('-', '_')}"


def get_vectorstore(session_id: str) -> QdrantVectorStore:
    collection_name = get_collection_name(session_id)

    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )

    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )


# --------------------------------------------------
# Durable ingestion-job state
# --------------------------------------------------

def _connect_ingestion_db() -> sqlite3.Connection:
    INGESTION_STATE_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(INGESTION_STATE_DB, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS ingestion_jobs (
            job_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            source TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN ('PENDING', 'IN_PROGRESS', 'COMPLETED', 'FAILED')
            ),
            total_records INTEGER NOT NULL,
            completed_records INTEGER NOT NULL DEFAULT 0,
            indexed_records INTEGER NOT NULL DEFAULT 0,
            skipped_records INTEGER NOT NULL DEFAULT 0,
            batch_size INTEGER NOT NULL,
            last_error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(session_id, source, fingerprint)
        )
        """
    )
    connection.commit()
    return connection


def _write_job(
    *,
    job_id: str,
    session_id: str,
    source: str,
    fingerprint: str,
    status: str,
    total_records: int,
    completed_records: int,
    indexed_records: int,
    skipped_records: int,
    batch_size: int,
    last_error: str | None = None,
) -> dict[str, Any]:
    if status not in INGESTION_STATUSES:
        raise ValueError(f"Unsupported ingestion status: {status}")

    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect_ingestion_db()) as connection:
        connection.execute(
            """
            INSERT INTO ingestion_jobs (
                job_id, session_id, source, fingerprint, status,
                total_records, completed_records, indexed_records,
                skipped_records, batch_size, last_error, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status = excluded.status,
                total_records = excluded.total_records,
                completed_records = excluded.completed_records,
                indexed_records = excluded.indexed_records,
                skipped_records = excluded.skipped_records,
                batch_size = excluded.batch_size,
                last_error = excluded.last_error,
                updated_at = excluded.updated_at
            """,
            (
                job_id,
                session_id,
                source,
                fingerprint,
                status,
                total_records,
                completed_records,
                indexed_records,
                skipped_records,
                batch_size,
                (last_error or "")[:3000] or None,
                now,
                now,
            ),
        )
        connection.commit()
    return {
        "job_id": job_id,
        "session_id": session_id,
        "source": source,
        "fingerprint": fingerprint,
        "status": status,
        "total_records": total_records,
        "completed_records": completed_records,
        "indexed_records": indexed_records,
        "skipped_records": skipped_records,
        "batch_size": batch_size,
        "last_error": (last_error or "")[:3000] or None,
        "updated_at": now,
    }


def get_ingestion_status(
    session_id: str,
    source_name: str | None = None,
) -> dict[str, Any] | None:
    """Return the latest durable indexing status for a session/source."""
    with closing(_connect_ingestion_db()) as connection:
        if source_name:
            row = connection.execute(
                """
                SELECT * FROM ingestion_jobs
                WHERE session_id = ? AND source = ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (session_id, source_name),
            ).fetchone()
        else:
            row = connection.execute(
                """
                SELECT * FROM ingestion_jobs
                WHERE session_id = ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
    return dict(row) if row else None


def list_ingestion_jobs(
    session_id: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """List recent indexing jobs for the active chat."""
    with closing(_connect_ingestion_db()) as connection:
        rows = connection.execute(
            """
            SELECT * FROM ingestion_jobs
            WHERE session_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (session_id, max(1, min(int(limit), 100))),
        ).fetchall()
    return [dict(row) for row in rows]


# --------------------------------------------------
# Stable document and point identities
# --------------------------------------------------

def _source_for_documents(
    docs: list[Document],
    source_name: str | None,
) -> str:
    if source_name:
        return source_name
    for document in docs:
        source = document.metadata.get("source") or document.metadata.get("title")
        if source:
            return str(source)
    return "unnamed-document"


def _documents_fingerprint(docs: list[Document]) -> str:
    digest = hashlib.sha256()
    for index, document in enumerate(docs):
        metadata = json.dumps(
            document.metadata,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
            separators=(",", ":"),
        )
        digest.update(str(index).encode("utf-8"))
        digest.update(b"\0")
        digest.update(document.page_content.encode("utf-8", errors="replace"))
        digest.update(b"\0")
        digest.update(metadata.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _make_job_and_point_ids(
    docs: list[Document],
    session_id: str,
    source: str,
) -> tuple[str, str, list[str]]:
    fingerprint = _documents_fingerprint(docs)
    job_key = f"papeer-ingestion:{session_id}:{source}:{fingerprint}"
    job_id = str(uuid.uuid5(uuid.NAMESPACE_URL, job_key))
    point_ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{job_id}:record:{index}"))
        for index in range(len(docs))
    ]
    return job_id, fingerprint, point_ids


def _existing_point_ids(
    collection_name: str,
    point_ids: list[str],
    lookup_batch_size: int = 256,
) -> set[str]:
    existing: set[str] = set()
    for start in range(0, len(point_ids), lookup_batch_size):
        batch_ids = point_ids[start:start + lookup_batch_size]
        points = qdrant_client.retrieve(
            collection_name=collection_name,
            ids=batch_ids,
            with_payload=False,
            with_vectors=False,
        )
        existing.update(str(point.id) for point in points)
    return existing


# --------------------------------------------------
# Rate-limit-aware retries
# --------------------------------------------------

def _error_text(error: BaseException) -> str:
    parts = [str(error)]
    for attribute in ("status_code", "code", "message"):
        value = getattr(error, attribute, None)
        if value is not None:
            parts.append(str(value))
    return " ".join(parts)


def _is_daily_quota_error(error: BaseException) -> bool:
    text = _error_text(error).lower()
    return any(
        marker in text
        for marker in (
            "requests per day",
            "request per day",
            "per_day",
            "perday",
            "embed_content_free_tier_requests",
            "daily quota",
            "daily limit",
        )
    )


def _retry_after_seconds(error: BaseException) -> float | None:
    text = _error_text(error)

    retry_delay = re.search(
        r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s",
        text,
        flags=re.IGNORECASE,
    )
    if retry_delay:
        return float(retry_delay.group(1))

    natural_delay = re.search(
        r"retry in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?",
        text,
        flags=re.IGNORECASE,
    )
    if natural_delay and any(natural_delay.groups()):
        hours, minutes, seconds = natural_delay.groups()
        return (
            int(hours or 0) * 3600
            + int(minutes or 0) * 60
            + float(seconds or 0)
        )
    return None


def _is_transient_error(error: BaseException) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        try:
            if int(status_code) in {408, 429, 500, 502, 503, 504}:
                return True
        except (TypeError, ValueError):
            pass

    text = _error_text(error).lower()
    if re.search(r"\b(408|429|500|502|503|504)\b", text):
        return True
    return any(
        marker in text
        for marker in (
            "too many requests",
            "resource_exhausted",
            "service unavailable",
            "temporarily unavailable",
            "deadline_exceeded",
            "timed out",
            "timeout",
            "connection reset",
            "connection aborted",
        )
    )


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)


def _run_with_retries(operation: Callable[[], Any], batch_number: int) -> Any:
    for attempt in range(INDEX_MAX_ATTEMPTS):
        try:
            return operation()
        except Exception as error:
            if _is_daily_quota_error(error):
                retry_after = _retry_after_seconds(error)
                retry_note = (
                    f" Google suggested retrying in about {_format_duration(retry_after)}."
                    if retry_after is not None
                    else ""
                )
                raise EmbeddingQuotaExceededError(
                    "Gemini's daily embedding quota is exhausted."
                    f"{retry_note} No automatic long wait was attempted. "
                    "The indexing job is saved as FAILED and can be resumed by "
                    "re-uploading the same file in the same chat after quota reset.",
                    retry_after_seconds=retry_after,
                ) from error

            if not _is_transient_error(error) or attempt >= INDEX_MAX_ATTEMPTS - 1:
                raise

            exponential_delay = INDEX_RETRY_BASE_SECONDS * (2 ** attempt)
            server_delay = _retry_after_seconds(error) or 0.0
            delay = max(exponential_delay, server_delay)
            if delay > INDEX_RETRY_MAX_SECONDS:
                raise RuntimeError(
                    "The service requested a retry delay of "
                    f"{_format_duration(delay)}, which is above the configured "
                    f"automatic retry ceiling of {_format_duration(INDEX_RETRY_MAX_SECONDS)}. "
                    "The job is resumable; retry it later."
                ) from error

            jitter = random.uniform(0, min(0.5, delay * 0.2)) if delay else 0
            wait_seconds = delay + jitter
            logger.warning(
                "Transient indexing error in batch %s (attempt %s/%s). "
                "Retrying in %.2f seconds: %s",
                batch_number,
                attempt + 1,
                INDEX_MAX_ATTEMPTS,
                wait_seconds,
                error,
            )
            time.sleep(wait_seconds)


# --------------------------------------------------
# Public indexing API
# --------------------------------------------------

def add_paper(
    docs: list[Document],
    session_id: str,
    *,
    source_name: str | None = None,
    batch_size: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Index documents in bounded batches with durable status and safe resume.

    Re-uploading the exact same source into the same session produces the same
    job and Qdrant point IDs. Already-upserted records are detected and skipped.
    """
    if not docs:
        raise ValueError("Cannot index an empty document list.")

    effective_batch_size = batch_size or INDEX_BATCH_SIZE
    if effective_batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    source = _source_for_documents(docs, source_name)
    job_id, fingerprint, point_ids = _make_job_and_point_ids(
        docs,
        session_id,
        source,
    )
    collection_name = get_collection_name(session_id)
    total_records = len(docs)
    completed_records = 0
    indexed_records = 0
    skipped_records = 0

    def notify(job: dict[str, Any]) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(dict(job))
        except Exception:
            # UI/progress callbacks must never interrupt a durable indexing job.
            logger.exception("Indexing progress callback failed.")

    job = _write_job(
        job_id=job_id,
        session_id=session_id,
        source=source,
        fingerprint=fingerprint,
        status="PENDING",
        total_records=total_records,
        completed_records=0,
        indexed_records=0,
        skipped_records=0,
        batch_size=effective_batch_size,
    )
    notify(job)

    try:
        vectorstore = get_vectorstore(session_id)
        existing_ids = _existing_point_ids(collection_name, point_ids)
        already_indexed = len(existing_ids)
        pending_indices = [
            index for index, point_id in enumerate(point_ids)
            if point_id not in existing_ids
        ]

        skipped_records = already_indexed
        completed_records = already_indexed
        job = _write_job(
            job_id=job_id,
            session_id=session_id,
            source=source,
            fingerprint=fingerprint,
            status="IN_PROGRESS",
            total_records=total_records,
            completed_records=completed_records,
            indexed_records=indexed_records,
            skipped_records=skipped_records,
            batch_size=effective_batch_size,
        )
        notify(job)

        batch_number = 0
        for start in range(0, len(pending_indices), effective_batch_size):
            batch_number += 1
            indices = pending_indices[start:start + effective_batch_size]
            batch_docs = [docs[index] for index in indices]
            batch_ids = [point_ids[index] for index in indices]

            _run_with_retries(
                lambda: vectorstore.add_documents(
                    batch_docs,
                    ids=batch_ids,
                    batch_size=len(batch_docs),
                ),
                batch_number,
            )

            batch_count = len(batch_docs)
            indexed_records += batch_count
            completed_records += batch_count
            job = _write_job(
                job_id=job_id,
                session_id=session_id,
                source=source,
                fingerprint=fingerprint,
                status="IN_PROGRESS",
                total_records=total_records,
                completed_records=completed_records,
                indexed_records=indexed_records,
                skipped_records=skipped_records,
                batch_size=effective_batch_size,
            )
            notify(job)

        job = _write_job(
            job_id=job_id,
            session_id=session_id,
            source=source,
            fingerprint=fingerprint,
            status="COMPLETED",
            total_records=total_records,
            completed_records=total_records,
            indexed_records=indexed_records,
            skipped_records=skipped_records,
            batch_size=effective_batch_size,
        )
        notify(job)
        logger.info(
            "Document indexing completed: session=%s source=%s job=%s "
            "records=%s indexed=%s skipped=%s batch_size=%s",
            session_id,
            source,
            job_id,
            total_records,
            indexed_records,
            skipped_records,
            effective_batch_size,
        )
        return job

    except Exception as error:
        job = _write_job(
            job_id=job_id,
            session_id=session_id,
            source=source,
            fingerprint=fingerprint,
            status="FAILED",
            total_records=total_records,
            completed_records=completed_records,
            indexed_records=indexed_records,
            skipped_records=skipped_records,
            batch_size=effective_batch_size,
            last_error=str(error),
        )
        notify(job)
        logger.exception(
            "Document indexing failed: session=%s source=%s job=%s "
            "completed=%s/%s",
            session_id,
            source,
            job_id,
            completed_records,
            total_records,
        )
        raise


# --------------------------------------------------
# Read and search APIs
# --------------------------------------------------

def list_papers(session_id: str) -> list[str]:
    collection_name = get_collection_name(session_id)

    if not qdrant_client.collection_exists(collection_name):
        return []

    seen: set[str] = set()
    titles: list[str] = []
    offset = None

    while True:
        points, offset = qdrant_client.scroll(
            collection_name=collection_name,
            with_payload=True,
            limit=100,
            offset=offset,
        )

        for point in points:
            title = (
                (point.payload or {})
                .get("metadata", {})
                .get("title")
            )

            if title and title not in seen:
                seen.add(title)
                titles.append(title)

        if offset is None:
            break

    return titles


def search(
    query: str,
    session_id: str,
    k: int = 4,
    source_title: str | None = None,
) -> list[Document]:
    """Search the active session collection, optionally restricting one exact document title."""
    qdrant_filter = None
    if source_title:
        # QdrantVectorStore stores LangChain document metadata under the
        # default 'metadata' payload key. This filters existing payloads only;
        # no collection or payload migration is required.
        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="metadata.title",
                    match=MatchValue(value=source_title),
                )
            ]
        )

    return get_vectorstore(session_id).similarity_search(
        query,
        k=k,
        filter=qdrant_filter,
    )
