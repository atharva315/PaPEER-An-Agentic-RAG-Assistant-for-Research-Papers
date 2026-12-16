# Document ingestion and indexing

This document describes the document-loading, extraction, visual processing and Qdrant indexing pipeline implemented by PaPEER.

## Supported inputs

The application supports PDF, ArXiv papers loaded by title or identifier, TXT files, Markdown files and webpage URLs.

The Streamlit upload interface accepts PDF, TXT and Markdown files. Webpages and ArXiv papers use their dedicated loading actions.

## PDF and ArXiv PDF processing

PDF ingestion is implemented in **backend/pdf_processor.py** and called by **backend/paper_loader.py**.

### Text-layer preflight

Before layout extraction, PyMuPDF checks that each PDF page has a selectable text layer. Scanned/image-only pages are rejected. The extraction call explicitly sets OCR to disabled; Tesseract and Poppler are not used by this pipeline.

### Page-aware layout extraction

PyMuPDF4LLM is called with page chunks, image writing, PNG output, configured DPI and layout-aware Markdown conversion. Page numbers are retained in document metadata. The parser removes local Markdown image references from the text content because the underlying visual is represented by a separate figure record.

### Table extraction

PyMuPDF independently detects and extracts table cells. The table pipeline:

1. Normalizes extracted rows and cell values.
2. Reconstructs aligned multiline columns where row boundaries can be identified.
3. Converts structured rows to Markdown.
4. Renders and retains a table crop.
5. Splits large tables only at row boundaries.
6. Repeats table headers in each table chunk.
7. Stores page, table, part, row-range and column-count metadata.

If the parser's Markdown output contains a table that was not already captured by the independent table extractor, the Markdown table is used as a fallback. Optional Gemini Vision table-crop analysis is stored as secondary visual notes; it does not replace the extracted table cells.

### Figure and graphic extraction

The PDF parser collects PyMuPDF4LLM-rendered images and vector-graphic regions, with a PyMuPDF fallback for embedded raster images not already represented. Duplicate visual assets are filtered using content hashes and image placement metadata.

Each searchable figure record retains its document title, source, page number, figure index, caption, local asset path and visual-analysis status.

### Optional Gemini Vision

Vision analysis is disabled by default. When enabled, **backend/vision_processor.py** sends the image with its document title, page, caption and nearby text to the configured Gemini Vision model.

The prompt requests visual type, axes, units, labels, legends, series, legible printed values, trends and unreadable or ambiguous regions. It instructs the model not to estimate values that cannot be read.

Descriptions are cached by image content, model, prompt version and context. The original extracted image remains a local asset.

## TXT, Markdown and webpage processing

### TXT

The LangChain text loader reads UTF-8 text. The recursive character splitter uses:

- Chunk size: 1,000 characters.
- Chunk overlap: 200 characters.
- Start-index metadata.

### Markdown

Unstructured's Markdown partitioner converts document elements into LangChain Document records. Title-aware chunking uses a maximum chunk size of 1,000 characters, a new-chunk threshold of 800 characters and a 200-character overlap. Tables are isolated and table headers are repeated.

### Webpages

The webpage loader accepts HTTP and HTTPS URLs, downloads HTML, removes script/style/noscript elements, extracts the page title and partitions the remaining content with Unstructured's HTML partitioner. The returned records retain the original URL as source metadata.

### ArXiv

The ArXiv loader accepts an identifier or title. It resolves titles through the ArXiv API, downloads the corresponding PDF and sends it through the same PDF extraction pipeline. The source metadata retains the ArXiv abstract URL.

## Document record structure

Each extracted record is a LangChain Document with searchable **page_content** and metadata.

Common metadata includes:

- **title**
- **source**
- **element_type**
- **page_number** when available
- **chunk_index** or table/figure location fields

PDF table records additionally retain **table_index**, **table_part**, **row_start**, **row_end**, row and column counts, and an asset path when a table crop exists. Figure records retain figure index, caption and asset path.

## Session-scoped Qdrant indexing

Indexing is implemented in **backend/vector_store.py**.

### Embeddings

**GeminiTaskAwareEmbeddings** uses the configured Gemini embedding model and dimension:

- Document records use **RETRIEVAL_DOCUMENT**.
- Search queries use **RETRIEVAL_QUERY**.

LangChain's file-backed embedding cache is namespaced by embedding model and dimension.

### Batches and stable point IDs

The default ingestion batch size is 16 records. A deterministic fingerprint is generated from the ordered document contents and metadata. The session ID, source name and fingerprint identify an indexing job. Each record receives a deterministic UUID derived from the job identity and its position.

Before new records are upserted, the application checks which expected point IDs already exist in the session collection. Existing IDs are skipped; only missing records are embedded and inserted.

### Job persistence and resume

The local **ingestion_jobs.sqlite3** database stores job metadata and progress. The four job states are:

| State | Meaning |
|---|---|
| **PENDING** | The indexing job has been registered. |
| **IN_PROGRESS** | Existing IDs are reconciled or remaining batches are being processed. |
| **COMPLETED** | All expected record IDs are confirmed in Qdrant. |
| **FAILED** | Processing stopped on an error; confirmed progress remains recorded. |

Re-uploading the same unchanged source into the same chat recomputes the same job and point IDs. The indexer skips records already present and continues with missing records. The source file must be supplied again because the local job database stores progress metadata rather than the original file or parsed document bodies.

### Retry configuration

The indexer retries transient throttling and service errors using bounded exponential backoff, jitter and a parsed provider retry hint. Daily embedding-quota exhaustion is handled without a prolonged automatic sleep; the job is marked **FAILED** with its confirmed progress retained.

Configuration variables include:

~~~text
PAPEER_INDEX_BATCH_SIZE=16
PAPEER_INDEX_MAX_ATTEMPTS=4
PAPEER_INDEX_RETRY_BASE_SECONDS=2
PAPEER_INDEX_RETRY_MAX_SECONDS=60
~~~

## Runtime assets and persistence

Extracted visuals are stored under **document_assets/**, scoped to the session and source. Vision descriptions are stored under the configured **visual_cache/** directory. Embeddings are stored in **embedding_cache/**.

Do not delete extracted assets while Qdrant payloads still refer to their paths. Preserve SQLite databases together with their WAL/SHM files when copying or backing up local application state.

## Configuration

The ingestion configuration is read from **.env** through **backend/config.py**.

- **PAPEER_ENABLE_VISION** enables or disables Gemini Vision analysis; default is false.
- **GEMINI_VISION_MODEL** selects the visual-analysis model.
- **PAPEER_PDF_DPI** controls image and table-crop rendering; the accepted range is 144–360 DPI.
- **PAPEER_VISION_CACHE_DIR** selects the local visual cache directory.
- **PAPEER_INDEX_BATCH_SIZE** controls indexing batch size.
- **PAPEER_INDEX_MAX_ATTEMPTS**, **PAPEER_INDEX_RETRY_BASE_SECONDS** and **PAPEER_INDEX_RETRY_MAX_SECONDS** control retry behaviour.

The dependency installation for the optional ingestion stack is defined in **requirements-ingestion.txt**.
