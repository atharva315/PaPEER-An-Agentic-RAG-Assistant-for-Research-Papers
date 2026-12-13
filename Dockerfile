FROM python:3.12

WORKDIR /app

# libmagic is used by Unstructured's lightweight HTML/Markdown loaders.
# Fully scanned/image-only PDFs are rejected; this pipeline has no OCR runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# Keep optional ingestion dependencies separate from the core project lock.
COPY requirements.txt requirements-ingestion.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ingestion.txt

ENV DO_NOT_TRACK=true
ENV PAPEER_PDF_DPI=240
ENV PAPEER_ENABLE_VISION=false
ENV PAPEER_VISION_CACHE_DIR=/app/visual_cache

RUN mkdir -p /app/document_assets /app/visual_cache /app/embedding_cache
VOLUME ["/app/document_assets", "/app/visual_cache", "/app/embedding_cache"]

COPY backend/ backend/
COPY documents/ documents/
COPY app.py .
COPY evaluate.py .
COPY main.py .
COPY goldens.json .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
