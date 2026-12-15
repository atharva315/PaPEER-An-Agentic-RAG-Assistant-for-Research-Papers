from __future__ import annotations

import hashlib
from contextlib import closing
import json
import logging
import os
import random
import re
import sqlite3
import threading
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
from qdrant_client.http import models
from qdrant_client.models import Distance, VectorParams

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

# BM25 is computed by Qdrant from the existing page_content payload. This avoids
# a second embedding model, sparse-vector backfill, and changes to stored vectors.
BM25_PAYLOAD_FIELD = "page_content"
BM25_MIN_SERVER_VERSION = (1, 20, 0)
_BM25_INDEXED_COLLECTIONS: set[str] = set()
_BM25_INDEX_LOCK = threading.RLock()
_QDRANT_SERVER_VERSION: tuple[int, int, int] | None = None


class QdrantBM25CompatibilityError(RuntimeError):
    """Raised when a Qdrant collection/server cannot support native BM25 search."""


def _require_native_bm25_support() -> tuple[int, int, int]:
    """Confirm the connected server supports BM25 scoring on text payload indexes."""
    global _QDRANT_SERVER_VERSION

    if _QDRANT_SERVER_VERSION is None:
        info = qdrant_client.info()
        raw_version = (
            info.get("version")
            if isinstance(info, dict)
            else getattr(info, "version", None)
        )
        match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(raw_version or ""))
        if not match:
            raise QdrantBM25CompatibilityError(
                "Could not determine the Qdrant server version. Native BM25 retrieval "
                "requires Qdrant server 1.20.0 or newer."
            )
        _QDRANT_SERVER_VERSION = tuple(int(part) for part in match.groups())

    if _QDRANT_SERVER_VERSION < BM25_MIN_SERVER_VERSION:
        version = ".".join(str(part) for part in _QDRANT_SERVER_VERSION)
        raise QdrantBM25CompatibilityError(
            f"Qdrant server {version} does not support native BM25 scoring. "
            "PaPEER hybrid retrieval requires Qdrant server 1.20.0 or newer. "
            "Upgrade the Qdrant Cloud cluster before using hybrid retrieval; "
            "existing dense vectors and collections do not need to be recreated."
        )

    return _QDRANT_SERVER_VERSION


def _index_has_bm25_scoring(index_info: Any) -> bool:
    """Return whether an existing payload index already provides BM25 scoring."""
    data_type = getattr(index_info, "data_type", None)
    if isinstance(index_info, dict):
        data_type = index_info.get("data_type", data_type)
    data_type = getattr(data_type, "value", data_type)
    if str(data_type).lower() != "text":
        return False

    params = getattr(index_info, "params", None)
    if isinstance(index_info, dict):
        params = index_info.get("params", params)
    scoring = getattr(params, "scoring", None)
    if isinstance(params, dict):
        scoring = params.get("scoring", scoring)
    if scoring is True:
        return True

    scoring_type = getattr(scoring, "type", scoring)
    if isinstance(scoring, dict):
        scoring_type = scoring.get("type", scoring_type)
    scoring_type = getattr(scoring_type, "value", scoring_type)
    return str(scoring_type).lower() == "bm25"


def _bm25_index_schema(existing_index: Any | None) -> models.TextIndexParams:
    """Build a BM25 text-index schema without changing an existing text tokenizer."""
    if existing_index is None:
        return models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            scoring=True,
        )

    params = getattr(existing_index, "params", None)
    if isinstance(existing_index, dict):
        params = existing_index.get("params", params)

    if params is None:
        raise QdrantBM25CompatibilityError(
            "The existing page_content text index does not expose its settings. "
            "PaPEER will not rebuild it with guessed tokenizer options."
        )

    if hasattr(params, "model_copy"):
        return params.model_copy(update={"scoring": True})

    if isinstance(params, dict):
        preserved_params = dict(params)
        preserved_params["scoring"] = True
        return models.TextIndexParams.model_validate(preserved_params)

    raise QdrantBM25CompatibilityError(
        "Could not safely preserve the existing page_content text-index settings. "
        "PaPEER will not replace the index automatically."
    )


def ensure_bm25_index(collection_name: str) -> bool:
    """Ensure the native BM25 index exists; return whether this call created it.

    Qdrant builds this index from existing page_content values. Dense vectors,
    point IDs, collection names and document payloads are not re-created.
    """
    with _BM25_INDEX_LOCK:
        if collection_name in _BM25_INDEXED_COLLECTIONS:
            return False

        _require_native_bm25_support()
        collection_info = qdrant_client.get_collection(collection_name)
        payload_schema = getattr(collection_info, "payload_schema", None) or {}
        existing_index = payload_schema.get(BM25_PAYLOAD_FIELD)
        index_created = False

        if existing_index is not None and not _index_has_bm25_scoring(existing_index):
            data_type = getattr(existing_index, "data_type", None)
            if isinstance(existing_index, dict):
                data_type = existing_index.get("data_type", data_type)
            data_type = getattr(data_type, "value", data_type)
            if str(data_type).lower() not in {"text", "none"}:
                raise QdrantBM25CompatibilityError(
                    f"Qdrant payload field '{BM25_PAYLOAD_FIELD}' already has an "
                    f"incompatible index type ({data_type}). PaPEER will not replace it "
                    "automatically."
                )

            logger.info(
                "Enabling native BM25 scoring on existing Qdrant text index: %s",
                collection_name,
            )

        if existing_index is None or not _index_has_bm25_scoring(existing_index):
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name=BM25_PAYLOAD_FIELD,
                field_schema=_bm25_index_schema(existing_index),
                wait=True,
            )
            index_created = True

        _BM25_INDEXED_COLLECTIONS.add(collection_name)
        return index_created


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
    create_collection_if_missing: bool = True,
) -> list[Document]:
    """Run dense + native BM25 retrieval and fuse rankings with Qdrant RRF.

    The BM25 full-text index reads the existing page_content payload field.
    Exact source-title scoping remains a bounded client-side post-filter because
    Qdrant Cloud strict mode can reject unindexed metadata.title filters.
    """
    if not query or not query.strip():
        return []

    requested_k = max(1, int(k))
    collection_name = get_collection_name(session_id)
    if create_collection_if_missing:
        get_vectorstore(session_id)  # Preserve existing ordinary-retrieval behavior.
    elif not qdrant_client.collection_exists(collection_name):
        # Verification must never create an empty collection for a missing/cleared session.
        return []
    index_created = ensure_bm25_index(collection_name)
    server_version = ".".join(str(part) for part in (_QDRANT_SERVER_VERSION or ()))

    # Qdrant Cloud strict mode may reject exact filtering on metadata.title
    # unless a persistent keyword payload index exists. Preserve the project's
    # no-extra-index design: over-fetch a bounded candidate set, then apply the
    # exact source-title check locally after RRF.
    candidate_k = (
        min(max(requested_k * 6, 24), 60)
        if source_title
        else min(max(requested_k * 4, 12), 40)
    )
    dense_query = embeddings.embed_query(query)

    def run_hybrid_query(candidate_limit: int):
        return qdrant_client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    limit=candidate_limit,
                ),
                models.Prefetch(
                    query=models.TextQuery(text=query),
                    using=BM25_PAYLOAD_FIELD,
                    limit=candidate_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=candidate_limit,
            with_payload=True,
            with_vectors=False,
        )

    initial_candidate_k = candidate_k
    response = run_hybrid_query(candidate_k)
    candidate_pool_expanded = False

    # Exact title filtering is intentionally local to avoid a new persistent
    # Qdrant payload index. If the first bounded pool contains no chunk from the
    # requested document, widen it once before reporting a false no-match.
    if source_title:
        matching_source_count = 0
        for point in response.points:
            payload = point.payload or {}
            metadata = payload.get("metadata")
            if (
                isinstance(payload.get(BM25_PAYLOAD_FIELD), str)
                and payload.get(BM25_PAYLOAD_FIELD, "").strip()
                and isinstance(metadata, dict)
                and metadata.get("title") == source_title
            ):
                matching_source_count += 1

        expanded_candidate_k = min(max(candidate_k * 2, 120), 180)
        candidate_pool_is_saturated = len(response.points) >= candidate_k
        source_results_are_insufficient = matching_source_count < requested_k
        if (
            candidate_pool_is_saturated
            and source_results_are_insufficient
            and expanded_candidate_k > candidate_k
        ):
            response = run_hybrid_query(expanded_candidate_k)
            candidate_k = expanded_candidate_k
            candidate_pool_expanded = True

    candidates: list[Document] = []
    for point in response.points:
        payload = point.payload or {}
        page_content = payload.get(BM25_PAYLOAD_FIELD)
        if not isinstance(page_content, str) or not page_content.strip():
            continue

        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}

        # Apply the exact source-title filter locally after RRF. If the first
        # candidate pool missed the requested title, one wider bounded query was
        # attempted above; no persistent payload index or stored-data mutation is needed.
        if source_title and metadata.get("title") != source_title:
            continue

        metadata = dict(metadata)
        retrieval_trace = {
            "strategy": "dense_vector+native_bm25",
            "fusion": "rrf",
            "qdrant_server_version": server_version,
            "bm25_payload_field": BM25_PAYLOAD_FIELD,
            "bm25_index_created": index_created,
            "candidate_limit_per_retriever": candidate_k,
            "initial_candidate_limit": initial_candidate_k,
            "candidate_pool_expanded": candidate_pool_expanded,
            "requested_result_count": requested_k,
            "source_title_filter": source_title,
            "source_filter_mode": "client_side_exact_post_filter" if source_title else "none",
            "query": query[:500],
        }
        if isinstance(getattr(point, "score", None), (int, float)):
            retrieval_trace["rrf_score"] = float(point.score)
        metadata["_papeer_retrieval"] = retrieval_trace

        candidates.append(
            Document(
                page_content=page_content,
                metadata=metadata,
            )
        )
        if len(candidates) >= requested_k:
            break

    return candidates
