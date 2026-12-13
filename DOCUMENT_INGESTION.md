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

## Batched, resumable Qdrant indexing

The parser returns \`Document\` records first. The application then passes those records to \`backend.vector_store.add_paper()\`, which controls embedding and Qdrant insertion.

### Batch processing

- Default indexing batch size is 16 records (\`PAPEER_INDEX_BATCH_SIZE\`). This keeps each embedding/upsert operation bounded; the Gemini embedding wrapper's maximum request batch is 100 texts.
- Each batch is embedded through the existing task-aware Gemini document embedding path and upserted into the active chat's Qdrant collection.
- The existing embedding cache remains enabled. Previously cached embeddings are reused, while only cache misses are sent to Gemini.
- The Qdrant upsert uses a batch-size equal to the current record batch.

### Rate-limit handling

- Transient throttling and service errors (HTTP 408, 429, 500, 502, 503 and 504, when not classified as a daily quota exhaustion) are retried with bounded exponential backoff, jitter and a parsed server retry hint.
- The default maximum is 4 attempts including the initial attempt. Defaults for the base and maximum automatic wait are 2 and 60 seconds.
- Daily embedding quota exhaustion is identified from the provider error and is not retried in a long sleep. PaPEER marks the job \`FAILED\`, preserves progress, and surfaces any provider-supplied retry estimate for the user.

### Duplicate-safe resume

- A document fingerprint is computed from ordered record contents and metadata. The session, source and fingerprint identify a durable indexing job.
- Each record receives a deterministic UUID based on that job identity and record position. The same parsed document uploaded again to the same chat produces the same Qdrant IDs.
- Before processing new batches, PaPEER asks Qdrant which IDs are already present. Those records are counted as skipped. Only missing records are embedded and upserted.
- Progress is recorded in the local SQLite file \`ingestion_jobs.sqlite3\` after every completed batch. Qdrant is the source of truth for records actually stored, so a crash between a successful upsert and the progress write is reconciled on the next upload.
- To resume a failed job, re-upload the same unchanged source in the same chat. The parser runs again, the fingerprint is recomputed, existing IDs are skipped and missing records continue. The job database stores progress metadata, not the original file or parsed document bodies; the file must be supplied again.
- A changed file or a changed parsed record set produces a new fingerprint and a new job.

### Indexing statuses

Only these four statuses are used:

| Status | Meaning |
|---|---|
| \`PENDING\` | The indexing job is registered and awaiting vector-store processing. |
| \`IN_PROGRESS\` | Existing IDs are being reconciled or remaining batches are being embedded and upserted. |
| \`COMPLETED\` | Every record ID is confirmed in Qdrant. |
| \`FAILED\` | Indexing stopped on an error. Confirmed progress remains recorded and the same source can be re-uploaded to resume. |

There is deliberately no \`PARTIAL\` status. The confirmed, indexed and skipped record counts describe progress while the status remains one of the four values above.

The job database is local runtime state and should be persisted with the application if resumability across restarts is required. It is excluded from version control. In deployments with ephemeral filesystems, mount a persistent writable volume for \`ingestion_jobs.sqlite3\` (and its SQLite WAL files).

### Configuration

Optional values in \`.env\`:

    PAPEER_INDEX_BATCH_SIZE=16
    PAPEER_INDEX_MAX_ATTEMPTS=4
    PAPEER_INDEX_RETRY_BASE_SECONDS=2
    PAPEER_INDEX_RETRY_MAX_SECONDS=60

The index batch size is separate from text chunk size. It controls how many already-created LangChain \`Document\` records are embedded and upserted in one indexing operation.

## Deployment notes

- Linux containers need libmagic for Unstructured HTML/Markdown partitioning. PyMuPDF4LLM runs without a GPU.
- Install and persist document_assets and visual_cache as writable application directories.
- Keep the visual cache across container restarts so previously analyzed figures do not trigger repeat Gemini requests.
- Do not delete document_assets while Qdrant payloads still refer to those image paths.


## Licensing note

PyMuPDF and PyMuPDF4LLM are dual-licensed under AGPL-3.0 or an Artifex commercial licence. Review the licence obligations before using this stack in a closed-source commercial product or service. The package being available from PyPI without a per-call fee does not remove the applicable software licence obligations.
