from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
from functools import lru_cache
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import (
    GEMINI_MAX_RETRIES,
    GEMINI_TIMEOUT,
    GEMINI_VISION_MODEL,
    GOOGLE_API_KEY,
)
from backend.llm_utils import content_to_text

logger = logging.getLogger(__name__)
_PROMPT_VERSION = "papeer-visual-evidence-v1"


@lru_cache(maxsize=1)
def _get_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=GEMINI_VISION_MODEL,
        api_key=GOOGLE_API_KEY,
        temperature=0,
        max_retries=GEMINI_MAX_RETRIES,
        timeout=GEMINI_TIMEOUT,
        thinking_level="minimal",
    )


def _cache_file(
    image_bytes: bytes,
    cache_dir: Path,
    context_key: str,
) -> tuple[str, Path]:
    digest = hashlib.sha256(
        image_bytes
        + GEMINI_VISION_MODEL.encode("utf-8")
        + _PROMPT_VERSION.encode("utf-8")
        + context_key.encode("utf-8")
    ).hexdigest()
    return digest, cache_dir / f"{digest}.json"


def analyze_visual(
    image_path: str | Path,
    *,
    document_title: str,
    page_number: int,
    caption: str = "",
    surrounding_context: str = "",
    cache_dir: str | Path = "visual_cache",
) -> dict[str, Any]:
    """Generate evidence-focused visual notes, cached by image, model, and prompt."""
    path = Path(image_path)
    image_bytes = path.read_bytes()
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    context_key = json.dumps(
        {
            "document_title": document_title,
            "page_number": page_number,
            "caption": caption,
            "surrounding_context": surrounding_context,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest, cache_path = _cache_file(image_bytes, cache_root, context_key)

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("prompt_version") == _PROMPT_VERSION:
                return {
                    "description": cached["description"],
                    "status": "cached",
                    "image_hash": digest,
                    "model": GEMINI_VISION_MODEL,
                }
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            logger.warning("Ignoring invalid visual-cache entry: %s", cache_path)

    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    prompt = (
        "You are extracting evidence from a research-paper visual. Be precise and "
        "conservative.\n\n"
        f"Document: {document_title}\nPDF page: {page_number}\n"
        f"Nearby caption: {caption or 'Not detected'}\n"
        f"Nearby paper text: {surrounding_context or 'Not detected'}\n\n"
        "Analyze the supplied image and return concise, structured notes for scientific "
        "question answering. Cover the visual type; visible title/caption; axes and units; "
        "categories and legend; each series; exact printed values that are legible; the "
        "main trend or comparison; and any unreadable, cropped, or ambiguous content. "
        "Distinguish exact printed values from qualitative visual interpretation. Never "
        "estimate unreadable values or invent labels, units, series, or conclusions. "
        "When values cannot be read, say so explicitly."
    )

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "media",
                "mime_type": mime_type,
                "data": image_bytes,
                "media_resolution": "ultra_high",
            },
        ]
    )
    response = _get_model().invoke([message])
    description = content_to_text(response.content).strip()
    if not description:
        raise ValueError(f"Gemini Vision returned empty content for {path.name}.")

    cache_entry = {
        "prompt_version": _PROMPT_VERSION,
        "image_hash": digest,
        "model": GEMINI_VISION_MODEL,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{digest}.",
        suffix=".tmp",
        dir=cache_root,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(cache_entry, handle, ensure_ascii=False, indent=2)
        os.replace(temporary_name, cache_path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)

    return {
        "description": description,
        "status": "generated",
        "image_hash": digest,
        "model": GEMINI_VISION_MODEL,
    }
