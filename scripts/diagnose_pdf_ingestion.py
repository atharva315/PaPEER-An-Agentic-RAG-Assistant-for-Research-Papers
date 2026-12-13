"""Run PDF parsing independently of Streamlit, Gemini embeddings and Qdrant.

Usage:
    uv run --no-sync python scripts/diagnose_pdf_ingestion.py path/to/paper.pdf
    uv run --no-sync python scripts/diagnose_pdf_ingestion.py path/to/paper.pdf --no-vision
"""

from __future__ import annotations

import argparse
import faulthandler
import logging
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.paper_loader import build_asset_dir, load_pdf
from backend.pdf_processor import PAPEER_ENABLE_VISION


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose local PaPEER PDF ingestion.")
    parser.add_argument("pdf", type=Path, help="Path to a text-based PDF.")
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="Skip Gemini Vision calls and measure local extraction only.",
    )
    args = parser.parse_args()

    if not args.pdf.is_file():
        parser.error(f"PDF file does not exist: {args.pdf}")

    faulthandler.enable()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    started = time.perf_counter()
    try:
        documents = load_pdf(
            str(args.pdf.resolve()),
            title=args.pdf.stem,
            source_name=args.pdf.name,
            asset_dir=build_asset_dir("diagnostic", args.pdf.name),
            enable_vision=PAPEER_ENABLE_VISION and not args.no_vision,
        )
    except Exception:
        logging.exception("Standalone PDF ingestion failed.")
        return 1

    elapsed = time.perf_counter() - started
    counts = Counter(
        document.metadata.get("element_type", "Unknown")
        for document in documents
    )
    pages = sorted({
        int(document.metadata["page_number"])
        for document in documents
        if document.metadata.get("page_number") is not None
    })
    import pymupdf
    with pymupdf.open(args.pdf) as pdf:
        missing_pages = sorted(set(range(1, len(pdf) + 1)) - set(pages))
    vision_statuses = Counter(
        document.metadata.get("vision_status", "not applicable")
        for document in documents
        if document.metadata.get("element_type") in {"Figure", "Table"}
    )

    print("\nPDF INGESTION RESULT")
    print(f"File: {args.pdf}")
    print(f"Searchable records: {len(documents)}")
    print(f"Content types: {dict(counts)}")
    print(f"Pages represented: {pages}")
    print(f"Pages missing from extracted records: {missing_pages}")
    print(f"Figure/table vision statuses: {dict(vision_statuses)}")
    print(f"Total parser time: {elapsed:.2f}s")
    print(f"Vision enabled: {PAPEER_ENABLE_VISION and not args.no_vision}")
    print("Gemini text embeddings and Qdrant were not called.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
