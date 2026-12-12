# High-accuracy document ingestion

## Architecture

PaPEER uses a local-first, page-aware extraction pipeline.

- PDF and ArXiv PDF: PyMuPDF4LLM extracts reading-order-aware Markdown, page boundaries, tables, raster images and vector-graphic regions. PyMuPDF independently extracts table cells and renders a high-resolution table crop.
- Visual understanding: Gemini Vision describes figures, charts, diagrams and verifies table crops. Results are cached by image hash, model and prompt version.
- Markdown and webpages: Unstructured lightweight Markdown/HTML partitioners with title-aware chunking. The heavyweight Unstructured PDF inference extra is not installed.
- TXT: the existing LangChain text loader.
- Indexing: the existing Gemini task-aware text embedding adapter, embedding cache, Qdrant collections and downstream LangGraph retrieval remain unchanged.

Scanned/image-only PDF files are rejected. Text-based PDFs may contain embedded figures or plots, which are extracted and analyzed.

## Windows setup (Python 3.12)

From the project root:

    uv sync --locked
    uv pip install --python .venv\Scripts\python.exe -r requirements-ingestion.txt

The main pyproject dependency list and uv.lock are intentionally unchanged. The optional requirements pin PyMuPDF4LLM 1.27.2.3 to match the repository's PyMuPDF 1.27.2.3 baseline and install Unstructured without its PDF model extras.

Tesseract and Poppler are not required by this ingestion pipeline. The PyMuPDF4LLM call explicitly sets `use_ocr=False`, disabling its default hybrid OCR behavior. Fully scanned/image-only PDFs (including mixed PDFs containing a full-page scanned page) are rejected by preflight; OCR fallback is deliberately not run.

## Configuration

Add these values to the existing .env file (do not replace your API keys):

    GEMINI_VISION_MODEL=gemini-3.5-flash-lite
    PAPEER_ENABLE_VISION=true
    PAPEER_PDF_DPI=240
    PAPEER_VISION_CACHE_DIR=visual_cache

PAPEER_PDF_DPI must be between 144 and 360. It controls rendering resolution for extracted figure/vector graphics and table crops. Raster images already embedded in the PDF retain their source pixels.

Gemini Vision uses the existing GOOGLE_API_KEY. Each previously unseen visual may require an additional multimodal API request. This consumes model quota and can incur charges depending on the account's active free-tier quota and billing settings. To avoid unexpected API usage, vision is disabled by default. Set PAPEER_ENABLE_VISION=true only when you explicitly want figure descriptions and table-crop verification. The cache prevents repeating analysis for the same image, model, caption and context.

## PDF extraction and representation

1. Validate that the PDF has a selectable text layer.
2. Call PyMuPDF4LLM with page_chunks enabled, image writing enabled, multi-column layout reconstruction, table-to-Markdown conversion and 240-DPI visual output.
3. Use each page's Markdown as a page-aware source. Split at detected headings, then into overlapping text chunks. Every text chunk carries its original page number.
4. Independently run PyMuPDF find_tables on each page. Normalize extracted cells. If the table detector returns one body row containing aligned newline-separated cell values, reconstruct the original rows only when multiple columns show matching line counts. This specifically handles the model-performance table in IAVP_Paper1.pdf.
5. Split large tables only at row boundaries and repeat their header in every table chunk. Retain a page/table image crop alongside the exact machine-extracted cell text.
6. Extract embedded raster images and PyMuPDF4LLM-rendered vector graphics. Associate each visual with the nearest figure caption and local page context. Store the original visual as a file and place only a path reference in Qdrant metadata.
7. When enabled, call Gemini Vision for an evidence-focused description. The prompt requires axes, units, legends, visible values, trends and uncertainty to be reported separately. Unreadable values must not be guessed.
8. Log page coverage. A page with no searchable text, table or figure record is surfaced as a warning.

## Important accuracy boundaries

- Extracting a plot image is not the same as recovering every plotted data point. Vision analysis can transcribe legible labels and numbers, but it must report uncertainty for small or blurred labels.
- A table crop is retained for visual checking; the indexed table text remains the machine-extracted cells. Visual commentary does not silently overwrite those cells.
- Page coverage means that content was extracted or represented for a page. It is not proof that every glyph, formula, table cell or visual detail was recovered.
- Complex borderless tables, nested tables, unusual reading order and vector-heavy diagrams require validation on representative papers.
- This pipeline does not embed raw image pixels into Qdrant. It embeds the text and visual descriptions while storing the source image path in metadata. Actual image-semantic retrieval is a later multimodal retrieval enhancement.

## Standalone PDF diagnostic

Run the parser independently from Streamlit, Gemini embeddings and Qdrant:

    uv run --no-sync python scripts\diagnose_pdf_ingestion.py .\IAVP_Paper1.pdf

The script reports page coverage, text/table/figure record counts, local extraction time, vision time and missing pages. If visual analysis is enabled, uncached visuals will call Gemini. Use --no-vision to measure local extraction only.

## Automated tests

    uv run --no-sync python -m pytest tests\test_document_ingestion.py -q

Tests cover multiline table reconstruction, repeated table headers, scanned-PDF rejection, page-level extraction and visual-analysis caching. The actual IAVP_Paper1.pdf remains the integration benchmark.

## Deployment notes

- Linux containers need libmagic for Unstructured HTML/Markdown partitioning. PyMuPDF4LLM runs without a GPU.
- Install and persist document_assets and visual_cache as writable application directories.
- Keep the visual cache across container restarts so previously analyzed figures do not trigger repeat Gemini requests.
- Do not delete document_assets while Qdrant payloads still refer to those image paths.


## Licensing note

PyMuPDF and PyMuPDF4LLM are dual-licensed under AGPL-3.0 or an Artifex commercial licence. Review the licence obligations before using this stack in a closed-source commercial product or service. The package being available from PyPI without a per-call fee does not remove the applicable software licence obligations.
