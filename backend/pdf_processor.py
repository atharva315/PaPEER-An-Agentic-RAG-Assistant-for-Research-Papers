from __future__ import annotations

import hashlib
import logging
import math
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from backend.config import (
    PAPEER_ENABLE_VISION,
    PAPEER_PDF_DPI,
    PAPEER_VISION_CACHE_DIR,
)
from backend.vision_processor import analyze_visual

logger = logging.getLogger(__name__)

TEXT_CHUNK_SIZE = 1200
TEXT_CHUNK_OVERLAP = 180
MIN_TEXT_CHARS = 80
MIN_TEXT_CHARS_PER_PAGE = 20

IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)", re.IGNORECASE)
CAPTION_RE = re.compile(
    r"\b(?:fig(?:ure)?\.?|table)\s+(?:[IVX]+|\d+[A-Za-z]?)\b",
    re.IGNORECASE,
)
PIPE_TABLE_RE = re.compile(r"^\s*\|.*\|\s*$")

_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "section_h1"),
        ("##", "section_h2"),
        ("###", "section_h3"),
        ("####", "section_h4"),
    ],
    strip_headers=False,
)
_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=TEXT_CHUNK_SIZE,
    chunk_overlap=TEXT_CHUNK_OVERLAP,
    add_start_index=True,
)


class ScannedPDFError(ValueError):
    """Raised when a PDF has insufficient selectable text for PaPEER's supported flow."""


def validate_pdf_text_layer(file_path: str | Path) -> dict[str, Any]:
    """Reject fully scanned/image-only PDFs, including scanned pages in mixed files."""
    counts: list[int] = []
    scanned_pages: list[int] = []

    with pymupdf.open(file_path) as pdf:
        page_count = len(pdf)
        for page_index, page in enumerate(pdf):
            character_count = sum(
                char.isalnum() for char in page.get_text("text")
            )
            counts.append(character_count)

            # A near-full-page raster with almost no selectable text is a scanned page.
            if character_count < MIN_TEXT_CHARS_PER_PAGE:
                page_area = max(float(page.rect.get_area()), 1.0)
                covered_area = 0.0
                for image_info in page.get_images(full=True):
                    try:
                        xref = int(image_info[0])
                        for image_rect in page.get_image_rects(xref):
                            clipped = image_rect & page.rect
                            if not clipped.is_empty:
                                covered_area += float(clipped.get_area())
                    except Exception:
                        logger.debug(
                            "Could not inspect image coverage on page %s.",
                            page_index + 1,
                            exc_info=True,
                        )
                if min(covered_area / page_area, 1.0) >= 0.75:
                    scanned_pages.append(page_index + 1)

    if page_count == 0:
        raise ValueError("The PDF contains no pages.")

    total_chars = sum(counts)
    pages_with_text = sum(count >= MIN_TEXT_CHARS_PER_PAGE for count in counts)
    minimum_total = max(MIN_TEXT_CHARS, page_count * MIN_TEXT_CHARS_PER_PAGE)
    minimum_pages = max(1, math.ceil(page_count * 0.2))

    if (
        total_chars < minimum_total
        or pages_with_text < minimum_pages
        or scanned_pages
    ):
        details = (
            f" Detected image-only scanned pages: {scanned_pages}."
            if scanned_pages
            else ""
        )
        raise ScannedPDFError(
            "This PDF appears to be scanned or contains too little selectable text. "
            "PaPEER currently accepts text-based PDFs only." + details
        )

    return {
        "page_count": page_count,
        "extractable_characters": total_chars,
        "pages_with_text": pages_with_text,
        "scanned_pages": scanned_pages,
    }


def normalize_table_rows(extracted: list[list[Any]]) -> list[list[str]]:
    """Rebuild rows when PDF cell extraction merges aligned multiline values."""
    rows = [
        [str(cell or "").strip() for cell in row]
        for row in (extracted or [])
    ]
    rows = [row for row in rows if any(row)]
    if len(rows) < 2:
        return rows

    header, body = rows[0], rows[1:]
    if len(body) != 1:
        return rows

    cells = body[0]
    cell_lines = [
        [line.strip() for line in cell.splitlines() if line.strip()]
        for cell in cells
    ]
    nonempty_counts = [len(lines) for lines in cell_lines if lines]
    if not nonempty_counts:
        return rows

    row_count = max(set(nonempty_counts), key=nonempty_counts.count)
    matching_columns = sum(count == row_count for count in nonempty_counts)

    # Reconstruct only when several columns show aligned line counts.
    # This avoids splitting ordinary multi-line prose cells into false rows.
    if (
        row_count > 1
        and matching_columns >= max(2, math.ceil(len(cells) * 0.6))
        and max(nonempty_counts) - min(nonempty_counts) <= 1
    ):
        rebuilt = [
            [
                cell_lines[column][row_index]
                if row_index < len(cell_lines[column])
                else ""
                for column in range(len(cells))
            ]
            for row_index in range(row_count)
        ]
        return [header, *rebuilt]

    return rows


def _escape_cell(value: str) -> str:
    return re.sub(r"\s+", " ", value).replace("|", r"\|").strip()


def rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    column_count = max(len(row) for row in rows)
    normalized = [
        row + [""] * (column_count - len(row))
        for row in rows
    ]
    lines = [
        "| " + " | ".join(_escape_cell(cell) for cell in normalized[0]) + " |",
        "| " + " | ".join(["---"] * column_count) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_escape_cell(cell) for cell in row) + " |"
        for row in normalized[1:]
    )
    return "\n".join(lines)


def chunk_table_rows(
    rows: list[list[str]],
    *,
    max_characters: int = TEXT_CHUNK_SIZE,
) -> list[tuple[str, int, int]]:
    """Split large tables at row boundaries and repeat their header in each part."""
    if not rows:
        return []
    if len(rows) == 1:
        return [(rows_to_markdown(rows), 0, 0)]

    header = rows[0]
    header_text = rows_to_markdown([header])
    current_rows: list[list[str]] = []
    current_start = 1
    current_size = len(header_text)
    chunks: list[tuple[str, int, int]] = []

    for row_index, row in enumerate(rows[1:], start=1):
        row_size = len(rows_to_markdown([header, row])) - len(header_text)
        if current_rows and current_size + row_size > max_characters:
            chunks.append(
                (
                    rows_to_markdown([header, *current_rows]),
                    current_start,
                    row_index - 1,
                )
            )
            current_rows = []
            current_start = row_index
            current_size = len(header_text)

        current_rows.append(row)
        current_size += row_size

    if current_rows:
        chunks.append(
            (
                rows_to_markdown([header, *current_rows]),
                current_start,
                len(rows) - 1,
            )
        )

    return chunks


def _parse_markdown_tables(text: str) -> tuple[list[str], str]:
    """Return complete pipe-table blocks and non-table page text."""
    lines = text.splitlines()
    tables: list[str] = []
    retained: list[str] = []
    index = 0

    while index < len(lines):
        if not PIPE_TABLE_RE.match(lines[index]):
            retained.append(lines[index])
            index += 1
            continue

        end = index
        block: list[str] = []
        while end < len(lines) and PIPE_TABLE_RE.match(lines[end]):
            block.append(lines[end])
            end += 1

        is_table = (
            len(block) >= 2
            and bool(re.search(r":?-{3,}:?", block[1]))
        )
        if is_table:
            tables.append("\n".join(block))
            index = end
        else:
            retained.extend(block)
            index = end

    return tables, "\n".join(retained)


def _markdown_table_to_rows(markdown: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in markdown.splitlines():
        if not PIPE_TABLE_RE.match(line):
            continue

        # Parse separators without splitting escaped literal pipes inside cells.
        source = line.strip()
        if source.startswith("|"):
            source = source[1:]
        if source.endswith("|") and not source.endswith(r"\|"):
            source = source[:-1]

        cells: list[str] = []
        current: list[str] = []
        index = 0
        while index < len(source):
            character = source[index]
            if character == "\\" and index + 1 < len(source) and source[index + 1] == "|":
                current.append("|")
                index += 2
                continue
            if character == "|":
                cells.append("".join(current).strip())
                current = []
            else:
                current.append(character)
            index += 1
        cells.append("".join(current).strip())

        cells = [
            re.sub(r"<br\s*/?>", "\n", cell, flags=re.IGNORECASE)
            for cell in cells
        ]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        if cells:
            rows.append(cells)
    return rows


def _asset_path_from_reference(reference: str, asset_dir: Path) -> Path | None:
    reference = reference.strip().strip("<>")
    if not reference:
        return None

    parsed_path = urllib.parse.unquote(
        reference.split("#", 1)[0].split("?", 1)[0]
    )
    raw_path = Path(parsed_path)
    candidates = [raw_path] if raw_path.is_absolute() else [
        Path.cwd() / raw_path,
        asset_dir / raw_path,
    ]

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            resolved.relative_to(asset_dir.resolve())
        except (OSError, ValueError):
            continue
        if resolved.is_file():
            return resolved

    return None


def _page_visual_paths(
    page_chunk: dict[str, Any],
    page: pymupdf.Page,
    pdf: pymupdf.Document,
    asset_dir: Path,
    page_number: int,
) -> list[Path]:
    """Collect PyMuPDF4LLM image/vector-graphic files plus embedded-image fallbacks."""
    paths: list[Path] = []
    seen_hashes: set[str] = set()
    page_text = str(page_chunk.get("text") or "")

    for match in IMAGE_LINK_RE.finditer(page_text):
        path = _asset_path_from_reference(match.group(1), asset_dir)
        if path and path not in paths:
            paths.append(path)

    for collection_name in ("images", "graphics"):
        for item in page_chunk.get(collection_name) or []:
            reference = None
            if isinstance(item, str):
                reference = item
            elif isinstance(item, dict):
                for key in ("path", "image_path", "filename", "file_name", "name"):
                    value = item.get(key)
                    if value and Path(str(value)).suffix.lower() in {
                        ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"
                    }:
                        reference = str(value)
                        break
            if reference:
                path = _asset_path_from_reference(reference, asset_dir)
                if path and path not in paths:
                    paths.append(path)

    # The page-chunk "images" metadata contains the display rectangles for
    # embedded images. PyMuPDF4LLM has already rendered those regions as Markdown
    # image files; avoid indexing the same raster a second time from its source xref.
    rendered_image_rects: list[pymupdf.Rect] = []
    for item in page_chunk.get("images") or []:
        if isinstance(item, dict) and item.get("bbox"):
            try:
                rendered_image_rects.append(pymupdf.Rect(item["bbox"]))
            except (TypeError, ValueError):
                continue

    def already_rendered(rect: pymupdf.Rect) -> bool:
        area = max(float(rect.get_area()), 1.0)
        for rendered_rect in rendered_image_rects:
            intersection = rect & rendered_rect
            if not intersection.is_empty and float(intersection.get_area()) / area >= 0.85:
                return True
        return False

    # Fallback for embedded raster images not represented by a page-chunk crop.
    # Tiny logos/marks are filtered; all larger unrepresented images remain searchable.
    for existing_path in paths:
        try:
            seen_hashes.add(hashlib.sha256(existing_path.read_bytes()).hexdigest())
        except OSError:
            logger.warning("Could not hash extracted image %s", existing_path)

    for image_info in page.get_images(full=True):
        xref = int(image_info[0])
        try:
            placements = page.get_image_rects(xref)
            if placements and all(already_rendered(rect) for rect in placements):
                continue

            extracted = pdf.extract_image(xref)
            width = int(extracted.get("width") or 0)
            height = int(extracted.get("height") or 0)
            image_bytes = extracted.get("image", b"")
            if width < 64 or height < 64 or not image_bytes:
                continue
            digest = hashlib.sha256(image_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            extension = extracted.get("ext") or "bin"
            path = asset_dir / f"page-{page_number:03d}-embedded-{xref}.{extension}"
            if not path.exists():
                path.write_bytes(image_bytes)
            if path not in paths:
                paths.append(path)
        except Exception:
            logger.exception(
                "Could not extract embedded image xref=%s from page=%s",
                xref,
                page_number,
            )

    return paths


def _caption_context(page_text: str, image_path: Path, image_index: int) -> tuple[str, str]:
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    path_index = next(
        (i for i, line in enumerate(lines) if image_path.name.lower() in line.lower()),
        None,
    )

    if path_index is not None:
        nearby = lines[max(0, path_index - 4): path_index + 5]
    else:
        caption_lines = [i for i, line in enumerate(lines) if CAPTION_RE.search(line)]
        caption_index = (
            caption_lines[min(image_index, len(caption_lines) - 1)]
            if caption_lines
            else None
        )
        nearby = (
            lines[max(0, caption_index - 2): caption_index + 4]
            if caption_index is not None
            else lines[:8]
        )

    caption = next((line for line in nearby if CAPTION_RE.search(line)), "")
    context = " ".join(line for line in nearby if line != caption)
    return caption, context


def _save_table_crop(
    page: pymupdf.Page,
    bbox: tuple[float, float, float, float],
    asset_dir: Path,
    page_number: int,
    table_index: int,
) -> Path:
    path = asset_dir / f"page-{page_number:03d}-table-{table_index:02d}.png"
    scale = PAPEER_PDF_DPI / 72
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        clip=pymupdf.Rect(bbox),
        alpha=False,
    )
    pixmap.save(path)
    return path


def _relative_asset_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _make_table_documents(
    rows: list[list[str]],
    *,
    title: str,
    source: str,
    page_number: int,
    table_index: int,
    asset_path: Path | None,
    enable_vision: bool,
    visual_cache_dir: Path,
) -> list[Document]:
    normalized = normalize_table_rows(rows)
    if len(normalized) < 2:
        return []

    visual_note = ""
    vision_status = "disabled"
    if enable_vision and asset_path and asset_path.is_file():
        try:
            result = analyze_visual(
                asset_path,
                document_title=title,
                page_number=page_number,
                caption=f"Table {table_index}, page {page_number}",
                surrounding_context=(
                    "Check whether the visible rows, columns, labels and values agree "
                    "with the accompanying machine-extracted table. Do not guess."
                ),
                cache_dir=visual_cache_dir,
            )
            visual_note = result["description"]
            vision_status = result["status"]
        except Exception:
            logger.exception(
                "Visual table verification failed for page=%s table=%s",
                page_number,
                table_index,
            )
            vision_status = "failed"

    documents: list[Document] = []
    for part_index, (markdown, first_row, last_row) in enumerate(
        chunk_table_rows(normalized)
    ):
        content = (
            f"Document: {title}\nPage: {page_number}\n"
            f"Table {table_index}, data rows {first_row}-{last_row}\n{markdown}"
        )
        if visual_note:
            content += (
                "\n\nVisual verification notes (secondary, non-authoritative; "
                "the extracted table cells above remain the source of truth):\n"
                f"{visual_note}"
            )

        metadata: dict[str, Any] = {
            "title": title,
            "source": source,
            "element_type": "Table",
            "page_number": page_number,
            "table_index": table_index,
            "table_part": part_index,
            "row_start": first_row,
            "row_end": last_row,
            "row_count": len(normalized) - 1,
            "column_count": max(len(row) for row in normalized),
            "vision_status": vision_status,
        }
        if asset_path:
            metadata["asset_path"] = _relative_asset_path(asset_path)

        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def _extract_tables(
    page: pymupdf.Page,
    *,
    page_text: str,
    title: str,
    source: str,
    page_number: int,
    asset_dir: Path,
    enable_vision: bool,
    visual_cache_dir: Path,
) -> tuple[list[Document], str]:
    documents: list[Document] = []
    extracted_regions: list[tuple[float, float, float, float]] = []
    extracted_signatures: set[tuple[tuple[str, ...], ...]] = set()

    try:
        try:
            finder = page.find_tables(strategy="lines", refine=True)
        except TypeError:
            finder = page.find_tables(strategy="lines")

        for table_index, table in enumerate(finder.tables, start=1):
            try:
                rows = normalize_table_rows(table.extract())
                if len(rows) < 2:
                    logger.warning(
                        "Table candidate page=%s index=%s has insufficient rows.",
                        page_number,
                        table_index,
                    )
                    continue

                table_image = _save_table_crop(
                    page,
                    table.bbox,
                    asset_dir,
                    page_number,
                    table_index,
                )
                documents.extend(
                    _make_table_documents(
                        rows,
                        title=title,
                        source=source,
                        page_number=page_number,
                        table_index=table_index,
                        asset_path=table_image,
                        enable_vision=enable_vision,
                        visual_cache_dir=visual_cache_dir,
                    )
                )
                extracted_signatures.add(_table_signature(rows))
            except Exception:
                logger.exception(
                    "Table extraction failed page=%s index=%s",
                    page_number,
                    table_index,
                )
    except Exception:
        logger.exception("PyMuPDF table detection failed on page %s", page_number)

    markdown_tables, non_table_text = _parse_markdown_tables(page_text)
    for markdown_index, markdown_table in enumerate(markdown_tables, start=1):
        rows = normalize_table_rows(_markdown_table_to_rows(markdown_table))
        if len(rows) < 2 or _table_signature(rows) in extracted_signatures:
            continue
        documents.extend(
            _make_table_documents(
                rows,
                title=title,
                source=source,
                page_number=page_number,
                table_index=markdown_index,
                asset_path=None,
                enable_vision=False,
                visual_cache_dir=visual_cache_dir,
            )
        )

    return documents, non_table_text


def _table_signature(rows: list[list[str]]) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(re.sub(r"\s+", " ", str(cell).replace("<br>", " ")).strip().casefold() for cell in row)
        for row in rows
    )


def _text_documents(
    page_text: str,
    *,
    title: str,
    source: str,
    page_number: int,
) -> list[Document]:
    page_text = page_text.strip()
    if not page_text:
        return []

    try:
        sections = _HEADER_SPLITTER.split_text(page_text)
    except Exception:
        logger.exception("Markdown heading split failed on page %s", page_number)
        sections = [Document(page_content=page_text, metadata={})]

    documents: list[Document] = []
    for section_index, section in enumerate(sections):
        text = section.page_content.strip()
        if not text:
            continue
        section_title = next(
            (
                section.metadata.get(key)
                for key in ("section_h4", "section_h3", "section_h2", "section_h1")
                if section.metadata.get(key)
            ),
            None,
        )
        base = Document(
            page_content=text,
            metadata={
                "title": title,
                "source": source,
                "element_type": "Text",
                "page_number": page_number,
                "section_index": section_index,
                **({"section_title": str(section_title)} if section_title else {}),
            },
        )
        chunks = _TEXT_SPLITTER.split_documents([base])
        for chunk_index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = chunk_index
            documents.append(chunk)

    return documents


def _visual_documents(
    image_paths: list[Path],
    page_chunk: dict[str, Any],
    *,
    title: str,
    source: str,
    page_number: int,
    enable_vision: bool,
    visual_cache_dir: Path,
) -> list[Document]:
    documents: list[Document] = []
    page_text = str(page_chunk.get("text") or "")

    for image_index, image_path in enumerate(image_paths, start=1):
        caption, context = _caption_context(page_text, image_path, image_index - 1)
        description = ""
        status = "disabled"
        model = ""

        if enable_vision:
            try:
                result = analyze_visual(
                    image_path,
                    document_title=title,
                    page_number=page_number,
                    caption=caption,
                    surrounding_context=context,
                    cache_dir=visual_cache_dir,
                )
                description = result["description"]
                status = result["status"]
                model = result.get("model", "")
            except Exception:
                logger.exception(
                    "Figure analysis failed for %s on page %s",
                    image_path.name,
                    page_number,
                )
                status = "failed"

        fallback = (
            f"Figure or graphic from {title}, page {page_number}. "
            f"Caption: {caption or 'Not detected.'} "
            f"Nearby context: {context or 'Not detected.'}"
        )
        content = fallback
        if description:
            content += f"\n\nVisual analysis:\n{description}"

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "title": title,
                    "source": source,
                    "element_type": "Figure",
                    "page_number": page_number,
                    "figure_index": image_index,
                    "caption": caption,
                    "asset_path": _relative_asset_path(image_path),
                    "vision_status": status,
                    "vision_model": model,
                },
            )
        )

    return documents


def load_pdf_documents(
    file_path: str | Path,
    *,
    title: str | None = None,
    source: str | None = None,
    asset_dir: str | Path,
    enable_vision: bool = PAPEER_ENABLE_VISION,
    visual_cache_dir: str | Path = PAPEER_VISION_CACHE_DIR,
) -> list[Document]:
    """Create searchable page, table and figure records from a text-based PDF."""
    source_title = title or Path(file_path).stem
    source_name = source or Path(file_path).name
    asset_root = Path(asset_dir)
    cache_root = Path(visual_cache_dir)
    asset_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    preflight_started = time.perf_counter()
    pdf_stats = validate_pdf_text_layer(file_path)
    preflight_seconds = time.perf_counter() - preflight_started

    # Import the layout-aware parser only after scanned-page preflight has passed.
    import pymupdf4llm

    logger.info(
        "PDF extraction started: title=%s pages=%s dpi=%s vision=%s",
        source_title,
        pdf_stats["page_count"],
        PAPEER_PDF_DPI,
        enable_vision,
    )
    layout_started = time.perf_counter()
    page_chunks = pymupdf4llm.to_markdown(
        str(file_path),
        page_chunks=True,
        write_images=True,
        image_path=str(asset_root),
        image_format="png",
        dpi=PAPEER_PDF_DPI,
        image_size_limit=0.0,
        show_progress=False,
        use_ocr=False,
    )
    layout_seconds = time.perf_counter() - layout_started

    documents: list[Document] = []
    counts = {"Text": 0, "Table": 0, "Figure": 0}
    visual_started = time.perf_counter()

    with pymupdf.open(file_path) as pdf:
        for index, page_chunk in enumerate(page_chunks):
            page_metadata = page_chunk.get("metadata") or {}
            page_number = int(
                page_metadata.get("page_number")
                or page_metadata.get("page")
                or index + 1
            )
            if page_number < 1 or page_number > len(pdf):
                page_number = index + 1

            page = pdf[page_number - 1]
            page_text = str(page_chunk.get("text") or "")
            # The image itself is indexed as a separate Figure record below.
            # Avoid leaking the local Markdown image path into the text embedding.
            page_text = IMAGE_LINK_RE.sub("", page_text)
            table_documents, text_without_tables = _extract_tables(
                page,
                page_text=page_text,
                title=source_title,
                source=source_name,
                page_number=page_number,
                asset_dir=asset_root,
                enable_vision=enable_vision,
                visual_cache_dir=cache_root,
            )

            image_paths = _page_visual_paths(
                page_chunk,
                page,
                pdf,
                asset_root,
                page_number,
            )
            figure_documents = _visual_documents(
                image_paths,
                page_chunk,
                title=source_title,
                source=source_name,
                page_number=page_number,
                enable_vision=enable_vision,
                visual_cache_dir=cache_root,
            )
            text_documents = _text_documents(
                text_without_tables,
                title=source_title,
                source=source_name,
                page_number=page_number,
            )

            documents.extend(text_documents)
            documents.extend(table_documents)
            documents.extend(figure_documents)
            counts["Text"] += len(text_documents)
            counts["Table"] += len(table_documents)
            counts["Figure"] += len(figure_documents)

            if not text_documents and not table_documents and not figure_documents:
                logger.warning(
                    "No searchable content extracted from page %s of %s.",
                    page_number,
                    source_title,
                )

    visual_seconds = time.perf_counter() - visual_started
    if not documents:
        raise ValueError(f"No searchable content extracted from {source_title}.")

    covered_pages = {
        int(document.metadata["page_number"])
        for document in documents
        if document.metadata.get("page_number") is not None
    }
    missing_pages = sorted(
        set(range(1, pdf_stats["page_count"] + 1)) - covered_pages
    )

    logger.info(
        "PDF extraction completed: title=%s pages=%s records=%s text=%s tables=%s figures=%s "
        "preflight_s=%.2f layout_s=%.2f visual_s=%.2f missing_pages=%s",
        source_title,
        pdf_stats["page_count"],
        len(documents),
        counts["Text"],
        counts["Table"],
        counts["Figure"],
        preflight_seconds,
        layout_seconds,
        visual_seconds,
        missing_pages,
    )
    return documents
