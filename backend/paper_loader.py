import hashlib
import logging
import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import PAPEER_ENABLE_VISION, PAPEER_VISION_CACHE_DIR
from backend.pdf_processor import load_pdf_documents

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?)")
logger = logging.getLogger(__name__)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    add_start_index=True,
)
_MARKDOWN_SPLITTER = RecursiveCharacterTextSplitter.from_language(
    "markdown",
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    add_start_index=True,
)


def build_asset_dir(session_id: str, source_key: str) -> Path:
    """Build a stable, traversal-safe asset directory scoped to a chat session."""
    session_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", session_id).strip("_") or "session"
    source_stem = Path(source_key).stem if source_key else "document"
    source_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", source_stem).strip("-._")[:48]
    source_slug = source_slug or "document"
    digest = hashlib.sha256(
        source_key.encode("utf-8", errors="replace")
    ).hexdigest()[:10]
    return Path("document_assets") / session_slug / f"{source_slug}-{digest}"


def _unstructured_components():
    """Load only Unstructured's lightweight Markdown/HTML partitioners."""
    try:
        from unstructured.chunking.title import chunk_by_title
        from unstructured.partition.html import partition_html
        from unstructured.partition.md import partition_md
    except ImportError as exc:
        raise RuntimeError(
            "Unstructured Markdown/HTML support is not installed. Install "
            "requirements-ingestion.txt in the project environment."
        ) from exc

    return chunk_by_title, partition_html, partition_md


def _metadata_value(element: Any, key: str, default: Any = None) -> Any:
    metadata = getattr(element, "metadata", None)
    if metadata is None:
        return default
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return getattr(metadata, key, default)


def _table_html_to_markdown(table_html: str | None) -> str:
    if not table_html:
        return ""

    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table") or soup
    rows: list[list[str]] = []

    for row in table.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)
        if not cells:
            cells = row.find_all(["th", "td"])
        values = [
            cell.get_text(" ", strip=True).replace("|", r"\|")
            for cell in cells
        ]
        if values:
            rows.append(values)

    if not rows:
        return ""

    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    lines = [
        "| " + " | ".join(normalized[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in normalized[1:])
    return "\n".join(lines)


def _unstructured_elements_to_documents(
    elements: list[Any],
    *,
    title: str,
    source: str,
) -> list[Document]:
    chunk_by_title, _, _ = _unstructured_components()
    if not elements:
        return []

    chunks = chunk_by_title(
        elements,
        max_characters=CHUNK_SIZE,
        new_after_n_chars=800,
        overlap=CHUNK_OVERLAP,
        overlap_all=False,
        combine_text_under_n_chars=200,
        isolate_table=True,
        repeat_table_headers=True,
        include_orig_elements=True,
    )

    documents: list[Document] = []
    for index, chunk in enumerate(chunks):
        content = str(getattr(chunk, "text", "") or "").strip()
        category = str(getattr(chunk, "category", "Text") or "Text")
        table_html = _metadata_value(chunk, "text_as_html")

        if category in {"Table", "TableChunk"}:
            content = _table_html_to_markdown(table_html) or content

        if not content:
            continue

        page_number = _metadata_value(chunk, "page_number")
        metadata: dict[str, Any] = {
            "title": title,
            "source": source,
            "element_type": category,
            "chunk_index": index,
        }
        if page_number is not None:
            try:
                metadata["page_number"] = int(page_number)
            except (TypeError, ValueError):
                pass
        if category in {"Table", "TableChunk"} and table_html:
            metadata["table_html"] = str(table_html)

        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def load_pdf(
    file_path: str,
    *,
    title: str | None = None,
    source_name: str | None = None,
    asset_dir: str | Path | None = None,
    enable_vision: bool = PAPEER_ENABLE_VISION,
) -> list[Document]:
    source_title = title or Path(file_path).stem
    source = source_name or Path(file_path).name
    return load_pdf_documents(
        file_path,
        title=source_title,
        source=source,
        asset_dir=asset_dir or build_asset_dir("unassigned", source),
        enable_vision=enable_vision,
        visual_cache_dir=PAPEER_VISION_CACHE_DIR,
    )


def load_text(
    file_path: str,
    *,
    title: str | None = None,
    source_name: str | None = None,
) -> list[Document]:
    documents = TextLoader(file_path, encoding="utf-8").load()
    source_title = title or Path(file_path).stem
    for document in documents:
        document.metadata.update(
            {"title": source_title, "source": source_name or Path(file_path).name}
        )
    return _TEXT_SPLITTER.split_documents(documents)


def load_markdown(
    file_path: str,
    *,
    title: str | None = None,
    source_name: str | None = None,
) -> list[Document]:
    _, _, partition_md = _unstructured_components()
    source_title = title or Path(file_path).stem
    elements = partition_md(filename=file_path)
    documents = _unstructured_elements_to_documents(
        elements,
        title=source_title,
        source=source_name or Path(file_path).name,
    )
    if not documents:
        raise ValueError(f"No searchable Markdown content extracted from {source_title}.")
    return documents


def _fallback_webpage_documents(
    soup: BeautifulSoup,
    *,
    title: str,
    source: str,
) -> list[Document]:
    """Create searchable text chunks when Unstructured cannot parse an HTML page."""
    content_root = soup.find("article") or soup.find("main") or soup.body or soup
    page_text = content_root.get_text(separator="\\n", strip=True)
    if not page_text:
        return []

    chunks = _TEXT_SPLITTER.split_text(page_text)
    return [
        Document(
            page_content=chunk,
            metadata={
                "title": title,
                "source": source,
                "element_type": "Text",
                "chunk_index": index,
                "extraction_method": "beautifulsoup_fallback",
            },
        )
        for index, chunk in enumerate(chunks)
        if chunk.strip()
    ]


def load_webpage(url: str) -> list[Document]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Only valid HTTP or HTTPS webpage URLs are supported.")

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "PaPEER/1.0 "
                "(research paper ingestion; "
                "https://github.com/atharva315/PaPEER-An-Agentic-RAG-Assistant-for-Research-Papers)"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        html = response.read().decode(charset, errors="replace")
        logger.info(
            "Webpage downloaded: url=%s status=%s content_type=%s bytes=%s",
            url,
            getattr(response, "status", "unknown"),
            response.headers.get("Content-Type", "unknown"),
            len(html.encode("utf-8")),
        )

    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "noscript", "svg", "iframe"]):
        element.decompose()

    title_element = soup.find("title")
    title = title_element.get_text(" ", strip=True) if title_element else url

    documents: list[Document] = []
    try:
        _, partition_html, _ = _unstructured_components()
        elements = partition_html(text=str(soup))
        documents = _unstructured_elements_to_documents(
            elements,
            title=title or url,
            source=url,
        )
    except Exception:
        logger.exception(
            "Unstructured HTML extraction failed for %s; trying plain-text fallback.",
            url,
        )

    if not documents:
        documents = _fallback_webpage_documents(
            soup,
            title=title or url,
            source=url,
        )
        if documents:
            logger.warning(
                "Webpage extracted with BeautifulSoup fallback: url=%s records=%s",
                url,
                len(documents),
            )

    if not documents:
        raise ValueError(
            f"No searchable webpage content extracted from {url}. "
            "The page may require JavaScript or block automated requests."
        )

    logger.info(
        "Webpage extraction completed: url=%s records=%s first_record_chars=%s",
        url,
        len(documents),
        len(documents[0].page_content),
    )
    return documents


def _extract_arxiv_id(query: str) -> str | None:
    match = _ARXIV_ID_RE.search(query)
    if match:
        return re.sub(r"v\d+$", "", match.group(1))
    return None


def _arxiv_api_lookup(arxiv_id: str) -> str:
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    with urllib.request.urlopen(url, timeout=10) as response:
        xml = response.read().decode("utf-8", errors="replace")
    titles = re.findall(r"<title>(.*?)</title>", xml, re.DOTALL)
    return re.sub(r"\s+", " ", titles[1]).strip() if len(titles) > 1 else arxiv_id


def _arxiv_search(query: str) -> str:
    phrase = query.strip('"')
    search_query = urllib.parse.quote(f'ti:"{phrase}"')
    url = (
        "https://export.arxiv.org/api/query?"
        f"search_query={search_query}&max_results=1&sortBy=relevance"
    )
    with urllib.request.urlopen(url, timeout=15) as response:
        xml = response.read().decode("utf-8", errors="replace")

    match = re.search(
        r"<id>https?://arxiv\.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)</id>",
        xml,
    )
    if not match:
        raise ValueError(f"No ArXiv paper found for: {query}")
    return re.sub(r"v\d+$", "", match.group(1))


def _load_arxiv_by_id(
    arxiv_id: str,
    *,
    asset_dir: str | Path | None = None,
    enable_vision: bool = PAPEER_ENABLE_VISION,
) -> list[Document]:
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    request = urllib.request.Request(
        pdf_url,
        headers={"User-Agent": "PaPEER/1.0 (+document ingestion)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        pdf_bytes = response.read()

    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temporary_file:
            temporary_file.write(pdf_bytes)
            temporary_path = temporary_file.name

        try:
            title = _arxiv_api_lookup(arxiv_id)
        except Exception:
            title = f"arXiv-{arxiv_id}"

        return load_pdf(
            temporary_path,
            title=title,
            source_name=f"https://arxiv.org/abs/{arxiv_id}",
            asset_dir=asset_dir or build_asset_dir("unassigned", f"arxiv-{arxiv_id}"),
            enable_vision=enable_vision,
        )
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


def load_arxiv(
    query: str,
    *,
    asset_dir: str | Path | None = None,
    enable_vision: bool = PAPEER_ENABLE_VISION,
) -> list[Document]:
    arxiv_id = _extract_arxiv_id(query) or _arxiv_search(query)
    return _load_arxiv_by_id(
        arxiv_id,
        asset_dir=asset_dir,
        enable_vision=enable_vision,
    )


def load_document(
    source: str,
    *,
    title: str | None = None,
    source_name: str | None = None,
    asset_dir: str | Path | None = None,
    enable_vision: bool = PAPEER_ENABLE_VISION,
) -> list[Document]:
    """Dispatch by URL or local-file extension."""
    if source.startswith(("http://", "https://")):
        return load_webpage(source)

    extension = Path(source).suffix.lower()
    source_title = title or Path(source).stem

    if extension == ".pdf":
        return load_pdf(
            source,
            title=source_title,
            source_name=source_name,
            asset_dir=asset_dir,
            enable_vision=enable_vision,
        )
    if extension == ".txt":
        return load_text(source, title=source_title, source_name=source_name)
    if extension in {".md", ".markdown"}:
        return load_markdown(source, title=source_title, source_name=source_name)

    raise ValueError(f"Unsupported file type: {extension}")
