from __future__ import annotations

import base64
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from langchain_core.documents import Document

from backend import pdf_processor
from backend import paper_loader
from backend import vision_processor



class _FakeHtmlHeaders(dict):
    def get_content_charset(self):
        return "utf-8"


class _FakeHtmlResponse:
    def __init__(self, html: str):
        self._html = html.encode("utf-8")
        self.status = 200
        self.headers = _FakeHtmlHeaders({"Content-Type": "text/html; charset=utf-8"})

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self._html


def test_webpage_loader_extracts_html_and_preserves_source(monkeypatch):
    url = "https://example.com/research"
    html = (
        "<html><head><title>Research Page</title></head>"
        "<body><main><h1>Research finding</h1>"
        "<p>Evidence from the webpage is searchable.</p></main></body></html>"
    )
    captured = {}
    element = SimpleNamespace(
        text="Evidence from the webpage is searchable.",
        category="NarrativeText",
        metadata=SimpleNamespace(),
    )

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return _FakeHtmlResponse(html)

    def fake_partition_html(*, text):
        captured["html"] = text
        return [element]

    def fake_chunk_by_title(elements, **kwargs):
        return elements

    monkeypatch.setattr(paper_loader.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        paper_loader,
        "_unstructured_components",
        lambda: (fake_chunk_by_title, fake_partition_html, lambda **kwargs: []),
    )

    documents = paper_loader.load_webpage(url)

    assert documents
    assert documents[0].page_content == "Evidence from the webpage is searchable."
    assert documents[0].metadata["title"] == "Research Page"
    assert documents[0].metadata["source"] == url
    assert captured["timeout"] == 45
    assert "Research finding" in captured["html"]


def test_webpage_loader_falls_back_to_plain_text_when_unstructured_fails(monkeypatch):
    url = "https://example.com/fallback"
    html = (
        "<html><head><title>Fallback Page</title></head>"
        "<body><main><h1>Important heading</h1>"
        "<p>Useful webpage content must remain searchable after parser failure.</p>"
        "</main></body></html>"
    )

    def fake_urlopen(request, timeout):
        return _FakeHtmlResponse(html)

    def failing_partition_html(*, text):
        raise RuntimeError("simulated HTML parser failure")

    def fake_chunk_by_title(elements, **kwargs):
        return elements

    monkeypatch.setattr(paper_loader.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        paper_loader,
        "_unstructured_components",
        lambda: (fake_chunk_by_title, failing_partition_html, lambda **kwargs: []),
    )

    documents = paper_loader.load_webpage(url)

    assert documents
    assert any("Important heading" in document.page_content for document in documents)
    assert any(
        document.metadata.get("extraction_method") == "beautifulsoup_fallback"
        for document in documents
    )
    assert all(document.metadata["source"] == url for document in documents)


def test_webpage_loader_rejects_non_http_urls():
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        paper_loader.load_webpage("file:///tmp/local.html")


def test_iavp_style_multiline_comparison_table_reconstructs_seven_rows():
    extracted = [
        ["Model", "Accuracy", "Precision", "Recall", "F1 Score"],
        [
            "Logistic Regression\nDecision Tree\nRandom Forest\nGradient Boosting\nSVM\nMLP\nXGBoost",
            "99.59%\n99.92%\n99.91%\n99.84%\n99.72%\n99.84%\n99.94%",
            "99.63%\n99.93%\n99.96%\n99.97%\n99.87%\n99.88%\n99.97%",
            "99.60%\n99.91%\n99.88%\n99.71%\n99.61%\n99.71%\n99.92%",
            "99.62%\n99.92%\n99.92%\n99.84%\n99.74%\n99.85%\n99.94%",
        ],
    ]

    rows = pdf_processor.normalize_table_rows(extracted)

    assert len(rows) == 8  # one header + seven model rows
    assert len(rows[0]) == 5
    assert rows[1] == ["Logistic Regression", "99.59%", "99.63%", "99.60%", "99.62%"]
    assert rows[-1] == ["XGBoost", "99.94%", "99.97%", "99.92%", "99.94%"]


def test_multiline_table_that_is_not_aligned_is_not_split():
    extracted = [
        ["Parameter", "Description", "Value"],
        ["Learning rate", "A multi-line explanatory cell\nwith an extra line", "0.001"],
    ]

    rows = pdf_processor.normalize_table_rows(extracted)

    assert len(rows) == 2
    assert rows[1][1].count("\n") == 1


def test_large_tables_are_chunked_only_at_row_boundaries_and_repeat_header():
    rows = [
        ["Model", "Accuracy"],
        ["Model A", "90%"],
        ["Model B", "91%"],
        ["Model C", "92%"],
        ["Model D", "93%"],
    ]

    chunks = pdf_processor.chunk_table_rows(rows, max_characters=65)

    assert len(chunks) > 1
    for markdown, start, end in chunks:
        assert "| Model | Accuracy |" in markdown
        assert start <= end
        assert markdown.splitlines()[0] == "| Model | Accuracy |"


def test_table_markdown_escapes_pipe_characters():
    markdown = pdf_processor.rows_to_markdown(
        [["Metric", "Value"], ["Precision | Recall", "0.95"]]
    )
    assert r"Precision \| Recall" in markdown


def test_markdown_table_fallback_reconstructs_rows():
    markdown = (
        "| Model | Accuracy |\n"
        "|---|---|\n"
        "| Model A<br>Model B | 90%<br>91% |\n"
    )
    rows = pdf_processor.normalize_table_rows(
        pdf_processor._markdown_table_to_rows(markdown)
    )

    assert rows == [
        ["Model", "Accuracy"],
        ["Model A", "90%"],
        ["Model B", "91%"],
    ]


def test_scanned_or_image_only_pdf_is_rejected(tmp_path):
    path = tmp_path / "scanned.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(path)
    document.close()

    with pytest.raises(pdf_processor.ScannedPDFError):
        pdf_processor.validate_pdf_text_layer(path)


def test_pdf_parser_preserves_page_numbers_without_vision(tmp_path, monkeypatch):
    path = tmp_path / "two-pages.pdf"
    document = pymupdf.open()
    for page_number in (1, 2):
        page = document.new_page()
        page.insert_text(
            (72, 72),
            f"Page {page_number}. " + ("Selectable research text. " * 12),
        )
    document.save(path)
    document.close()

    calls = {}

    def fake_to_markdown(filename, **kwargs):
        calls.update(kwargs)
        return [
            {
                "metadata": {"page_number": 1, "page_count": 2},
                "text": "# Introduction\n\n" + ("First page evidence. " * 12),
                "images": [],
                "graphics": [],
            },
            {
                "metadata": {"page_number": 2, "page_count": 2},
                "text": "# Results\n\n" + ("Second page evidence. " * 12),
                "images": [],
                "graphics": [],
            },
        ]

    monkeypatch.setitem(
        sys.modules,
        "pymupdf4llm",
        SimpleNamespace(to_markdown=fake_to_markdown),
    )

    documents = pdf_processor.load_pdf_documents(
        path,
        title="Two Page Test",
        source="two-pages.pdf",
        asset_dir=tmp_path / "assets",
        enable_vision=False,
        visual_cache_dir=tmp_path / "visual-cache",
    )

    assert calls["page_chunks"] is True
    assert calls["write_images"] is True
    assert calls["dpi"] == pdf_processor.PAPEER_PDF_DPI
    assert calls["use_ocr"] is False
    assert {doc.metadata["page_number"] for doc in documents} == {1, 2}
    assert all(doc.metadata["title"] == "Two Page Test" for doc in documents)


def test_pdf_parser_indexes_table_and_figure_with_page_metadata(tmp_path, monkeypatch):
    path = tmp_path / "visual-page.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Figure 1. ROC curve. " + ("Evidence around figure. " * 12))
    document.save(path)
    document.close()

    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    figure_path = asset_dir / "figure-1.png"
    # Minimal PNG signature and payload; parser only needs to retain and reference bytes.
    figure_path.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/"
            "lWQAAAAASUVORK5CYII="
        )
    )

    table_markdown = (
        "| Model | Accuracy |\n"
        "|---|---|\n"
        "| Model A<br>Model B | 90%<br>91% |\n"
    )

    def fake_to_markdown(filename, **kwargs):
        return [{
            "metadata": {"page_number": 1, "page_count": 1},
            "text": (
                "# Results\n\n"
                "Figure 1. ROC curve.\n"
                "![figure](figure-1.png)\n\n"
                + table_markdown
                + "\nMore page explanation."
            ),
            "images": [{"path": "figure-1.png"}],
            "graphics": [],
        }]

    monkeypatch.setitem(
        sys.modules,
        "pymupdf4llm",
        SimpleNamespace(to_markdown=fake_to_markdown),
    )

    documents = pdf_processor.load_pdf_documents(
        path,
        title="Visual Test",
        source="visual-page.pdf",
        asset_dir=asset_dir,
        enable_vision=False,
        visual_cache_dir=tmp_path / "visual-cache",
    )

    table_documents = [d for d in documents if d.metadata["element_type"] == "Table"]
    figure_documents = [d for d in documents if d.metadata["element_type"] == "Figure"]

    assert table_documents
    assert "| Model A | 90% |" in table_documents[0].page_content
    assert "| Model B | 91% |" in table_documents[0].page_content
    assert figure_documents
    assert figure_documents[0].metadata["page_number"] == 1
    assert Path(figure_documents[0].metadata["asset_path"]).is_file()


def test_vision_analysis_is_cached_by_image_and_context(tmp_path, monkeypatch):
    image_path = tmp_path / "figure.png"
    image_path.write_bytes(b"same test image bytes")

    calls = {"count": 0}

    class FakeModel:
        def invoke(self, messages):
            calls["count"] += 1
            return SimpleNamespace(content="Chart showing a rising trend; exact labels noted.")

    monkeypatch.setattr(vision_processor, "_get_model", lambda: FakeModel())
    cache_dir = tmp_path / "visual-cache"

    first = vision_processor.analyze_visual(
        image_path,
        document_title="Paper A",
        page_number=2,
        caption="Figure 1. Results",
        cache_dir=cache_dir,
    )
    second = vision_processor.analyze_visual(
        image_path,
        document_title="Paper A",
        page_number=2,
        caption="Figure 1. Results",
        cache_dir=cache_dir,
    )
    third = vision_processor.analyze_visual(
        image_path,
        document_title="Paper A",
        page_number=3,
        caption="Figure 2. Results",
        cache_dir=cache_dir,
    )

    assert first["status"] == "generated"
    assert second["status"] == "cached"
    assert third["status"] == "generated"
    assert calls["count"] == 2


def test_asset_directory_is_stable_and_traversal_safe():
    first = __import__("backend.paper_loader", fromlist=["build_asset_dir"]).build_asset_dir(
        "../../unsafe/session",
        "../../uploads/research-paper.pdf",
    )
    second = __import__("backend.paper_loader", fromlist=["build_asset_dir"]).build_asset_dir(
        "../../unsafe/session",
        "../../uploads/research-paper.pdf",
    )

    assert first == second
    assert ".." not in first.parts
    assert first.parts[0] == "document_assets"


def test_scanned_page_inside_otherwise_digital_pdf_is_rejected(tmp_path):
    path = tmp_path / "mixed-scanned.pdf"
    image_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/"
        "lWQAAAAASUVORK5CYII="
    )

    document = pymupdf.open()
    digital_page = document.new_page()
    digital_page.insert_text(
        (72, 72),
        "Selectable text page. " + ("This is digital text content. " * 12),
    )
    scanned_page = document.new_page()
    scanned_page.insert_image(scanned_page.rect, stream=image_bytes)
    document.save(path)
    document.close()

    with pytest.raises(pdf_processor.ScannedPDFError, match="scanned"):
        pdf_processor.validate_pdf_text_layer(path)
