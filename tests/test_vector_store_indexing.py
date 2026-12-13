from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from backend import vector_store


class FakeQdrantClient:
    def __init__(self):
        self.ids: set[str] = set()

    def retrieve(
        self,
        *,
        collection_name: str,
        ids: list[str],
        with_payload: bool,
        with_vectors: bool,
    ):
        return [
            SimpleNamespace(id=point_id)
            for point_id in ids
            if point_id in self.ids
        ]


class FakeVectorStore:
    def __init__(self, qdrant: FakeQdrantClient):
        self.qdrant = qdrant
        self.calls: list[list[str]] = []
        self.fail_on_call: int | None = None
        self.failure: Exception | None = None
        self.failures_remaining = 0

    def add_documents(self, documents, *, ids, batch_size):
        assert len(documents) == len(ids)
        assert batch_size == len(documents)
        self.calls.append(list(ids))

        if self.failures_remaining:
            self.failures_remaining -= 1
            assert self.failure is not None
            raise self.failure

        if self.fail_on_call == len(self.calls):
            assert self.failure is not None
            raise self.failure

        # Simulate the Qdrant upsert using caller-provided deterministic IDs.
        self.qdrant.ids.update(ids)
        return ids


@pytest.fixture
def indexing_environment(monkeypatch, tmp_path):
    qdrant = FakeQdrantClient()
    store = FakeVectorStore(qdrant)

    monkeypatch.setattr(
        vector_store,
        "INGESTION_STATE_DB",
        tmp_path / "ingestion_jobs.sqlite3",
    )
    monkeypatch.setattr(vector_store, "qdrant_client", qdrant)
    monkeypatch.setattr(
        vector_store,
        "get_vectorstore",
        lambda session_id: store,
    )
    monkeypatch.setattr(vector_store, "INDEX_BATCH_SIZE", 10)
    monkeypatch.setattr(vector_store, "INDEX_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(vector_store, "INDEX_RETRY_BASE_SECONDS", 0.01)
    monkeypatch.setattr(vector_store, "INDEX_RETRY_MAX_SECONDS", 1.0)

    return qdrant, store


def sample_documents(count: int = 23) -> list[Document]:
    return [
        Document(
            page_content=f"Benchmark record {index}: evidence for indexing test.",
            metadata={
                "title": "Benchmark Manual",
                "source": "benchmark.pdf",
                "element_type": "Text",
                "page_number": (index // 4) + 1,
                "chunk_index": index,
            },
        )
        for index in range(count)
    ]


def test_indexing_uses_bounded_batches_and_marks_completed(indexing_environment):
    qdrant, store = indexing_environment
    docs = sample_documents(23)

    result = vector_store.add_paper(docs, "session-1")

    assert [len(batch) for batch in store.calls] == [10, 10, 3]
    assert len(qdrant.ids) == 23
    assert result["status"] == "COMPLETED"
    assert result["total_records"] == 23
    assert result["completed_records"] == 23
    assert result["indexed_records"] == 23
    assert result["skipped_records"] == 0
    assert all(str(uuid.UUID(point_id)) == point_id for point_id in qdrant.ids)

    stored = vector_store.get_ingestion_status("session-1", "benchmark.pdf")
    assert stored is not None
    assert stored["status"] == "COMPLETED"
    assert stored["completed_records"] == 23


def test_failed_job_resumes_without_reinserting_existing_batches(indexing_environment):
    qdrant, store = indexing_environment
    docs = sample_documents(23)
    store.fail_on_call = 2
    store.failure = RuntimeError(
        "429 RESOURCE_EXHAUSTED: quota exceeded for embed_content_free_tier_requests"
        " (requests per day limit exceeded)"
    )

    with pytest.raises(vector_store.EmbeddingQuotaExceededError):
        vector_store.add_paper(docs, "session-resume")

    failed = vector_store.get_ingestion_status("session-resume", "benchmark.pdf")
    assert failed is not None
    assert failed["status"] == "FAILED"
    assert failed["completed_records"] == 10
    assert len(qdrant.ids) == 10

    # Simulate re-upload after the quota reset. The already-upserted first
    # batch is discovered by deterministic ID and is not embedded/upserted again.
    store.fail_on_call = None
    store.failure = None
    store.calls.clear()

    resumed = vector_store.add_paper(docs, "session-resume")

    assert [len(batch) for batch in store.calls] == [10, 3]
    assert len(qdrant.ids) == 23
    assert resumed["status"] == "COMPLETED"
    assert resumed["completed_records"] == 23
    assert resumed["indexed_records"] == 13
    assert resumed["skipped_records"] == 10


def test_reupload_of_completed_document_is_idempotent(indexing_environment):
    qdrant, store = indexing_environment
    docs = sample_documents(7)

    first = vector_store.add_paper(docs, "session-idempotent")
    initial_call_count = len(store.calls)
    second = vector_store.add_paper(docs, "session-idempotent")

    assert first["job_id"] == second["job_id"]
    assert len(store.calls) == initial_call_count
    assert len(qdrant.ids) == len(docs)
    assert second["status"] == "COMPLETED"
    assert second["indexed_records"] == 0
    assert second["skipped_records"] == len(docs)


def test_transient_rate_limit_retries_with_backoff(
    indexing_environment,
    monkeypatch,
):
    _, store = indexing_environment
    store.failures_remaining = 1
    store.failure = RuntimeError("429 TOO MANY REQUESTS; retry in 0.01s")
    sleeps: list[float] = []
    monkeypatch.setattr(vector_store.time, "sleep", lambda delay: sleeps.append(delay))
    monkeypatch.setattr(vector_store.random, "uniform", lambda low, high: 0)

    result = vector_store.add_paper(sample_documents(3), "session-retry")

    assert result["status"] == "COMPLETED"
    assert len(store.calls) == 2
    assert len(sleeps) == 1
    assert 0 <= sleeps[0] <= vector_store.INDEX_RETRY_MAX_SECONDS


def test_daily_quota_error_fails_fast_without_long_sleep(
    indexing_environment,
    monkeypatch,
):
    _, store = indexing_environment
    store.failures_remaining = 1
    store.failure = RuntimeError(
        "429 RESOURCE_EXHAUSTED: Embed content requests per day limit exceeded. "
        "Please retry in 12h12m27s."
    )
    sleeps: list[float] = []
    monkeypatch.setattr(vector_store.time, "sleep", lambda delay: sleeps.append(delay))

    with pytest.raises(vector_store.EmbeddingQuotaExceededError) as error:
        vector_store.add_paper(sample_documents(3), "session-quota")

    assert error.value.retry_after_seconds == pytest.approx(12 * 3600 + 12 * 60 + 27)
    assert sleeps == []
    status = vector_store.get_ingestion_status("session-quota", "benchmark.pdf")
    assert status is not None
    assert status["status"] == "FAILED"
    assert status["completed_records"] == 0


def test_progress_callback_receives_only_supported_statuses(indexing_environment):
    _, _ = indexing_environment
    updates: list[dict] = []

    result = vector_store.add_paper(
        sample_documents(3),
        "session-progress",
        progress_callback=updates.append,
    )

    assert result["status"] == "COMPLETED"
    assert {update["status"] for update in updates} <= {
        "PENDING",
        "IN_PROGRESS",
        "COMPLETED",
        "FAILED",
    }
    assert updates[0]["status"] == "PENDING"
    assert updates[-1]["status"] == "COMPLETED"
