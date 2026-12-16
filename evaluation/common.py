from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_DATASET = Path(r"C:\PaPEER\private-eval-inputs\PaPEER_Evaluation_Dataset_Final_v1.json")
DEFAULT_OUTPUT_ROOT = Path(r"C:\PaPEER\evaluation-runs")

DEEPEVAL_METRICS = {
    "answer_correctness": "G-Eval correctness",
    "answer_relevancy": "AnswerRelevancyMetric",
    "faithfulness": "FaithfulnessMetric",
    "context_precision": "ContextualPrecisionMetric",
    "context_recall": "ContextualRecallMetric",
    "context_relevancy": "ContextualRelevancyMetric",
}

RAGAS_METRICS = {
    "answer_correctness": "AnswerCorrectness",
    "answer_relevancy": "AnswerRelevancy",
    "faithfulness": "Faithfulness",
    "context_precision": "ContextPrecision",
    "context_recall": "ContextRecall",
    "context_relevancy": "ContextRelevance",
}

ARXIV_GROUPS = {
    "1706.03762": "transformer",
    "1810.04805": "bert",
    "2309.15217": "ragas",
    "2405.07437": "rag_survey",
    "2305.06983": "flare",
}

TITLE_GROUPS = {
    "attention is all you need": "transformer",
    "bert pre training of deep bidirectional transformers": "bert",
    "ragas automated evaluation of retrieval augmented generation": "ragas",
    "evaluation of retrieval augmented generation a survey": "rag_survey",
    "active retrieval augmented generation": "flare",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_dataset(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Save the supplied finalized JSON outside the repository at this path, "
            "or pass --dataset with its actual location."
        )
    raw = path.read_bytes()
    dataset = json.loads(raw.decode("utf-8"))
    cases = dataset.get("cases")
    if not isinstance(cases, list) or len(cases) != 10:
        raise ValueError("Expected the finalized dataset with exactly 10 cases.")
    case_ids = [case.get("case_id") for case in cases]
    if len(set(case_ids)) != 10 or any(not cid for cid in case_ids):
        raise ValueError("Dataset case IDs must be present and unique.")
    if cases[0].get("route") != "direct_answer":
        raise ValueError("PAP-EVAL-001 must remain the direct_answer case.")
    if cases[0].get("retrieved_contexts") or cases[0].get("generation_context"):
        raise ValueError("PAP-EVAL-001 must not receive retrieval context metrics.")
    for case in cases[1:]:
        if case.get("route") != "retrieve":
            raise ValueError(f"Unexpected route for {case.get('case_id')}: {case.get('route')}")
        if not case.get("generation_context") or not case.get("retrieved_contexts"):
            raise ValueError(f"Missing captured generation context for {case.get('case_id')}")
    if cases[7].get("case_id") != "PAP-EVAL-008":
        raise ValueError("PAP-EVAL-008 must remain the eighth negative retrieval case.")
    return dataset, sha256_bytes(raw)


def reference_evidence_text(case: dict[str, Any]) -> str:
    """Combine manually verified evidence paraphrases for retrieval metrics.

    Keep this distinct from expected_output, which is reserved for answer
    correctness/relevance. The source-grounded reference_contexts are the
    relevance/coverage target for context precision and recall.
    """
    contexts = case.get("reference_contexts") or []
    cleaned = [str(item).strip() for item in contexts if str(item).strip()]
    if not cleaned:
        raise ValueError(f"Missing reference_contexts for {case.get('case_id')}")
    return "\n\n".join(cleaned)


def expected_metric_names(case: dict[str, Any]) -> list[str]:
    metrics = ["answer_correctness", "answer_relevancy"]
    if case.get("route") == "retrieve":
        metrics.extend(
            ["faithfulness", "context_precision", "context_recall", "context_relevancy"]
        )
    return metrics


def safe_error(exc: BaseException, api_key: str | None) -> str:
    message = f"{type(exc).__name__}: {exc}"
    if api_key:
        message = message.replace(api_key, "[REDACTED_API_KEY]")
    message = re.sub(r"(?i)(AIza[0-9A-Za-z_\-]{20,})", "[REDACTED_API_KEY]", message)
    return message[:4000]



def _exception_chain(exc: BaseException) -> list[BaseException]:
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    chain: list[BaseException] = []
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        for nested in (
            getattr(current, "__cause__", None),
            getattr(current, "__context__", None),
        ):
            if isinstance(nested, BaseException):
                pending.append(nested)
    return chain


def is_gemini_503_error(exc: BaseException) -> bool:
    """Return True only for an HTTP 503 / UNAVAILABLE service-overload error."""
    for current in _exception_chain(exc):
        for candidate in (
            getattr(current, "status_code", None),
            getattr(current, "code", None),
            getattr(getattr(current, "response", None), "status_code", None),
            getattr(getattr(current, "response", None), "status", None),
        ):
            if candidate == 503 or str(candidate).strip() == "503":
                return True
            candidate_name = getattr(candidate, "name", None)
            if candidate_name and str(candidate_name).upper() == "UNAVAILABLE":
                return True
        if re.search(r"\b503\b", str(current)):
            return True
    return False


def is_transient_connection_error(exc: BaseException) -> bool:
    """Recognize transport disconnects/timeouts, not quota or input errors."""
    transient_names = {
        "RemoteProtocolError", "ConnectError", "ReadError", "WriteError",
        "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
        "TimeoutException", "RequestTimeoutError",
    }
    for current in _exception_chain(exc):
        if type(current).__name__ in transient_names:
            return True
        message = str(current).lower()
        if "server disconnected without sending a response" in message:
            return True
    return False


class GeminiRequestPacer:
    """One shared minimum interval across sync and async Google GenAI HTTP calls.

    The default 6-second spacing targets at most 10 request starts/minute, below
    the 15 RPM Free Tier limit shown in the supplied Gemini error. Rate limits
    are project-scoped, so this is a conservative local throttle, not a quota
    guarantee if other processes use the same Google Cloud project.
    """

    def __init__(self, min_interval_seconds: float = 6.0) -> None:
        if min_interval_seconds <= 0 or min_interval_seconds > 60:
            raise ValueError("Gemini minimum request interval must be >0 and <=60 seconds.")
        self.min_interval_seconds = float(min_interval_seconds)
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait_sync(self) -> float:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next_slot - now)
            self._next_slot = max(now, self._next_slot) + self.min_interval_seconds
        if delay > 0:
            time.sleep(delay)
        return delay

    def sync_request_hook(self, request: Any) -> None:
        delay = self.wait_sync()
        if delay >= 1.0:
            print(f"[Gemini pacing] waiting {delay:.1f}s before next API request", flush=True)

    async def async_request_hook(self, request: Any) -> None:
        delay = await asyncio.to_thread(self.wait_sync)
        if delay >= 1.0:
            print(f"[Gemini pacing] waiting {delay:.1f}s before next API request", flush=True)


def build_rate_limited_genai_client(api_key: str) -> tuple[Any, GeminiRequestPacer]:
    """Build google-genai client with shared sync/async HTTP request pacing.

    google-genai HttpOptions forwards client_args/async_client_args to its
    underlying HTTP clients. The standard HTTP request hooks run for every
    model-generation and embedding request made through this client.
    """
    from google import genai
    from google.genai import types

    raw_interval = os.getenv("PAPEER_EVAL_GEMINI_MIN_INTERVAL_SECONDS", "6")
    try:
        interval = float(raw_interval)
    except ValueError as exc:
        raise ValueError("PAPEER_EVAL_GEMINI_MIN_INTERVAL_SECONDS must be numeric.") from exc
    pacer = GeminiRequestPacer(interval)
    http_options = types.HttpOptions(
        client_args={"event_hooks": {"request": [pacer.sync_request_hook]}},
        async_client_args={"event_hooks": {"request": [pacer.async_request_hook]}},
    )
    client = genai.Client(api_key=api_key, http_options=http_options)
    return client, pacer


def run_with_transient_retry(
    operation: Callable[[], Any],
    *,
    case_id: str,
    metric_name: str,
    initial_delay: float = 2.0,
    maximum_delay: float = 60.0,
    max_connection_retries: int = 5,
) -> tuple[Any, int]:
    """Retry current metric forever for 503, but only briefly for network drops.

    HTTP 429 remains fail-fast: the global request pacer is intended to prevent
    free-tier RPM bursts; quota/day/account errors require operator inspection.
    Authentication, invalid requests and programming errors are also fail-fast.
    """
    attempt = 0
    connection_retries = 0
    while True:
        attempt += 1
        try:
            return operation(), attempt
        except Exception as exc:
            if is_gemini_503_error(exc):
                backoff = min(initial_delay * (2 ** min(attempt - 1, 20)), maximum_delay)
                delay = min(maximum_delay, backoff * random.uniform(0.8, 1.2))
                print(
                    f"\n[503 retry] {case_id} {metric_name}: attempt {attempt} failed with 503; "
                    f"retrying this metric in {delay:.1f}s. Press Ctrl+C to stop.",
                    flush=True,
                )
                time.sleep(delay)
                continue

            if is_transient_connection_error(exc):
                connection_retries += 1
                if connection_retries > max_connection_retries:
                    raise
                backoff = min(initial_delay * (2 ** (connection_retries - 1)), 30.0)
                delay = min(30.0, backoff * random.uniform(0.8, 1.2))
                print(
                    f"\n[network retry] {case_id} {metric_name}: connection dropped; "
                    f"retry {connection_retries}/{max_connection_retries} in {delay:.1f}s.",
                    flush=True,
                )
                time.sleep(delay)
                continue
            raise

def metric_record_is_successful(record: dict[str, Any] | None) -> bool:
    """Only regard a saved metric as complete when it has a finite numeric score."""
    if not record or record.get("status") != "ok":
        return False
    score = record.get("score")
    try:
        return score is not None and math.isfinite(float(score))
    except (TypeError, ValueError, OverflowError):
        return False

def normalize_title(value: str) -> str:
    value = value.lower().replace("&", " and ")
    value = re.sub(r"arxiv:\s*\d{4}\.\d{4,5}(v\d+)?", " ", value)
    value = re.sub(r"\[[0-9]{4}\.\d{4,5}\]", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def source_group_from_text(*values: Any) -> str | None:
    joined = " ".join(str(v) for v in values if v is not None).lower()
    for arxiv_id, group in ARXIV_GROUPS.items():
        if arxiv_id in joined:
            return group
    normalized = normalize_title(joined)
    # Test the most specific title keys first.
    for marker, group in TITLE_GROUPS.items():
        if marker in normalized:
            return group
    # Tolerate title prefixes/suffixes without silently classifying unrelated titles.
    if "attention is all you need" in normalized:
        return "transformer"
    if "bert" in normalized and "bidirectional transformers" in normalized:
        return "bert"
    if "ragas" in normalized:
        return "ragas"
    if "retrieval augmented generation" in normalized and "survey" in normalized:
        return "rag_survey"
    if "active retrieval augmented generation" in normalized:
        return "flare"
    return None


def citation_and_source_audit(case: dict[str, Any]) -> dict[str, Any]:
    if case.get("route") == "direct_answer":
        return {
            "applicable": False,
            "reason": "Direct-answer route; citation/source mapping is not applicable.",
        }

    body = case.get("actual_output_for_metrics") or ""
    cited_ids = sorted(set(re.findall(r"\[(S\d+)\]", body)))
    citation_manifest = case.get("citation_manifest") or []
    generation_manifest = case.get("generation_context_manifest") or []
    citation_ids = {
        str(item.get("citation_id"))
        for item in citation_manifest
        if isinstance(item, dict) and item.get("citation_id")
    }
    generation_ids = {
        str(item.get("citation_id"))
        for item in generation_manifest
        if isinstance(item, dict) and item.get("citation_id")
    }
    manifest_by_id = {
        str(item.get("citation_id")): item
        for item in citation_manifest
        if isinstance(item, dict) and item.get("citation_id")
    }
    unmapped = sorted(set(cited_ids) - citation_ids)
    not_in_generation_context = sorted(set(cited_ids) - generation_ids)
    cited_source_records = []
    for citation_id in cited_ids:
        item = manifest_by_id.get(citation_id)
        if item:
            cited_source_records.append(
                {
                    "citation_id": citation_id,
                    "title": item.get("title"),
                    "source": item.get("source"),
                    "url": item.get("url"),
                }
            )

    document = case.get("document") or {}
    expected_group = source_group_from_text(document.get("canonical_url"), document.get("title"), document.get("stored_source_name"))

    def summarize_documents(key: str) -> tuple[dict[str, int], list[dict[str, Any]]]:
        counts: dict[str, int] = {}
        unexpected: list[dict[str, Any]] = []
        for index, record in enumerate(case.get(key) or []):
            metadata = (record or {}).get("metadata") or {}
            title = metadata.get("title") or metadata.get("source") or ""
            source = metadata.get("source") or ""
            url = metadata.get("url") or metadata.get("source_url") or ""
            group = source_group_from_text(title, source, url)
            group_name = group or "unclassified"
            counts[group_name] = counts.get(group_name, 0) + 1
            if expected_group and group and group != expected_group:
                unexpected.append(
                    {
                        "index": index,
                        "source_group": group,
                        "title": title,
                        "source": source,
                        "url": url,
                    }
                )
        return counts, unexpected

    generation_counts, unexpected_generation = summarize_documents("generation_context_documents")
    retrieved_counts, unexpected_retrieved = summarize_documents("retrieved_documents")

    audit = case.get("turn_audit") or {}
    return {
        "applicable": True,
        "expected_source_group": expected_group,
        "inline_citation_ids": cited_ids,
        "citation_manifest_ids": sorted(citation_ids),
        "generation_context_manifest_ids": sorted(generation_ids),
        "unmapped_inline_citation_ids": unmapped,
        "inline_citations_not_in_generation_context_manifest": not_in_generation_context,
        "inline_citations_all_resolve_to_citation_manifest": bool(cited_ids) and not unmapped,
        "missing_inline_citations": bool(audit.get("missing_inline_citations", not bool(cited_ids))),
        "cited_source_records": cited_source_records,
        "generation_context_source_counts": generation_counts,
        "unexpected_generation_context_sources": unexpected_generation,
        "retrieved_document_source_counts": retrieved_counts,
        "unexpected_retrieved_document_sources": unexpected_retrieved,
        "audit_unmapped_citation_ids": audit.get("unmapped_citation_ids", []),
    }


def prepare_run(
    *,
    framework: str,
    run_id: str,
    dataset_path: Path,
    dataset_sha: str,
    model_name: str,
    embedding_model: str,
    package_version: str,
    cases: list[dict[str, Any]],
    output_root: Path,
) -> tuple[Path, dict[str, Any]]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
        raise ValueError("run-id must be 1–80 safe filename characters (letters, numbers, dot, underscore, hyphen).")
    run_dir = output_root / framework / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    case_ids = [case["case_id"] for case in cases]
    signature_payload = {
        "framework": framework,
        "package_version": package_version,
        "dataset_sha256": dataset_sha,
        "model_name": model_name,
        "embedding_model": embedding_model,
        "case_ids": case_ids,
        "metrics_by_case": {case["case_id"]: expected_metric_names(case) for case in cases},
    }
    signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    meta_path = run_dir / "run_metadata.json"
    if meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("run_signature") != signature:
            raise RuntimeError(
                f"Run directory already belongs to a different dataset/configuration: {run_dir}. "
                "Choose a new --run-id; existing results were not changed."
            )
    else:
        contents = [item for item in run_dir.iterdir() if item.name != "run_metadata.json"]
        if contents:
            raise RuntimeError(
                f"Run directory exists and is not empty but has no metadata: {run_dir}. "
                "Choose a new --run-id; nothing was overwritten."
            )
        atomic_write_json(
            meta_path,
            {
                "framework": framework,
                "run_id": run_id,
                "created_at_utc": utc_now(),
                "dataset_path_at_run": str(dataset_path),
                "dataset_sha256": dataset_sha,
                "model_name": model_name,
                "embedding_model": embedding_model,
                "package_version": package_version,
                "case_ids": case_ids,
                "metrics_by_case": signature_payload["metrics_by_case"],
                "run_signature": signature,
            },
        )
    (run_dir / "cases").mkdir(exist_ok=True)
    return run_dir, signature_payload


def get_case_state(run_dir: Path, case: dict[str, Any], signature_payload: dict[str, Any]) -> dict[str, Any]:
    path = run_dir / "cases" / f"{case['case_id']}.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("case_id") != case["case_id"]:
            raise RuntimeError(f"Case-result identity mismatch: {path}")
        if existing.get("run_signature_payload") != signature_payload:
            raise RuntimeError(f"Case-result configuration mismatch: {path}")
        return existing
    return {
        "case_id": case["case_id"],
        "turn_id": case.get("turn_id"),
        "route": case.get("route"),
        "document": (case.get("document") or {}).get("title"),
        "question": case.get("input"),
        "manual_assessment": case.get("manual_assessment"),
        "citation_source_audit": citation_and_source_audit(case),
        "run_signature_payload": signature_payload,
        "status": "pending",
        "metrics": {},
        "updated_at_utc": utc_now(),
    }


def save_case_state(run_dir: Path, state: dict[str, Any]) -> None:
    state["updated_at_utc"] = utc_now()
    atomic_write_json(run_dir / "cases" / f"{state['case_id']}.json", state)


def update_case_status(state: dict[str, Any], required_metrics: list[str]) -> None:
    statuses = [state.get("metrics", {}).get(name, {}).get("status") for name in required_metrics]
    if statuses and all(status == "ok" for status in statuses):
        state["status"] = "complete"
    elif any(status in ("ok", "error") for status in statuses):
        state["status"] = "partial"
    else:
        state["status"] = "pending"


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", required=True, help="Stable ID reused to resume this exact run.")
    parser.add_argument("--case-id", action="append", default=None, help="Optional case filter; repeat to select more than one.")
    return parser


def load_google_environment(repo_root: Path) -> tuple[str, str, str]:
    # Read credentials only. Never print them and never import production config.py,
    # which also requires Qdrant and Tavily credentials.
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError("python-dotenv is required in the isolated evaluation environment.") from exc
    env_key_present_before_dotenv = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    load_dotenv(repo_root / ".env", override=False)
    selected_env_name = "GOOGLE_API_KEY" if os.getenv("GOOGLE_API_KEY") else "GEMINI_API_KEY"
    api_key = os.getenv(selected_env_name)
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY in the existing project .env or process environment.")
    # The selected variable name/source are safe to display; never print the secret.
    key_source = "existing process environment" if env_key_present_before_dotenv else "project .env"
    print(f"Gemini API key source: {key_source}; selected variable: {selected_env_name} (value hidden)")
    if os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
        print("Both key variables are set; GOOGLE_API_KEY takes precedence over GEMINI_API_KEY.")
    model_name = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    return api_key, model_name, embedding_model


def configure_deepeval_isolated_storage(run_dir: Path) -> None:
    # Isolate all DeepEval filesystem state from the repository's existing .deepeval
    # folder and eval_results.json. No CLI settings are written to .env.
    cache_dir = run_dir / "deepeval_cache"
    result_dir = run_dir / "deepeval_exports"
    cache_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DEEPEVAL_CACHE_FOLDER"] = str(cache_dir.resolve())
    os.environ["DEEPEVAL_RESULTS_FOLDER"] = str(result_dir.resolve())
    os.environ["DEEPEVAL_LOCAL_STORE"] = "json"
    os.environ["DEEPEVAL_EVAL_MODE"] = "llm"


def package_version(name: str) -> str:
    from importlib.metadata import version
    return version(name)


def result_payload(result: Any) -> dict[str, Any]:
    reason = getattr(result, "reason", None)
    reason_text = str(reason) if reason is not None else None
    value = getattr(result, "value", None)
    if value is None:
        value = getattr(result, "score", None)
    if value is None:
        raise ValueError(f"Metric returned no numeric score; judge_reason={reason_text!r}.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(
            f"Metric returned a non-finite score ({value!r}); this is not a valid success; "
            f"judge_reason={reason_text!r}."
        )
    return {"score": value, "reason": reason_text}
