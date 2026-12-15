# Docker Deployment Guide

Replace placeholders with your own image name and Docker Hub account before running commands.

## Host prerequisites

Install Docker Engine on the build host and on the Ubuntu EC2 host before running the commands below. Use the official installation instructions for the host's operating system: [Docker Engine installation](https://docs.docker.com/engine/install/). Verify the daemon is available with \`docker version\` and test the installation with \`sudo docker run hello-world\` on a Linux host.

## 1. Build the image

    docker build -t papeer .

The image installs the core app dependencies plus requirements-ingestion.txt. It uses PyMuPDF4LLM and Unstructured's lightweight Markdown/HTML loaders; the Unstructured PDF inference extra, PyTorch, YOLOX and Table Transformer are not installed.

## 2. Log in to Docker Hub and publish the image

    docker login
    docker tag papeer <dockerhub-username>/papeer:latest
    docker push <dockerhub-username>/papeer:latest

## 3. Prepare runtime environment variables on the host

Create a private environment file on the deployment host. Do not bake API keys into the Docker image or commit this file to Git.

Example .env:

    GOOGLE_API_KEY=your_google_gemini_api_key
    GOOGLE_GENAI_USE_VERTEXAI=false
    GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
    GEMINI_EMBEDDING_MODEL=gemini-embedding-001
    GEMINI_EMBEDDING_DIM=3072
    GEMINI_MAX_RETRIES=1
    GEMINI_TIMEOUT=60
    TAVILY_API_KEY=your_tavily_api_key
    QDRANT_URL=https://your-qdrant-cluster-url
    QDRANT_API_KEY=your_qdrant_api_key

    # Enable only after checking Gemini vision quota/billing.
    GEMINI_VISION_MODEL=gemini-3.5-flash-lite
    PAPEER_ENABLE_VISION=false
    PAPEER_PDF_DPI=240
    PAPEER_VISION_CACHE_DIR=/app/visual_cache

Restrict file permissions where supported (for example, chmod 600 .env on Linux).

## 4. Pull and run the container on EC2

    docker pull <dockerhub-username>/papeer:latest

    docker volume create papeer-assets
    docker volume create papeer-visual-cache
    docker volume create papeer-embedding-cache

    docker run -d \
      --name papeer \
      --env-file .env \
      -p 8501:8501 \
      -v papeer-assets:/app/document_assets \
      -v papeer-visual-cache:/app/visual_cache \
      -v papeer-embedding-cache:/app/embedding_cache \
      <dockerhub-username>/papeer:latest

These volumes retain extracted images/vector graphics, cached visual descriptions and cached text embeddings across container replacement. Qdrant Cloud continues to store the searchable text chunks, vectors and metadata.

## 5. Access the app

Open:

    http://<your-ec2-public-ip>:8501

Ensure TCP port 8501 is permitted by the EC2 security group. For public production access, place the application behind HTTPS and an appropriate reverse proxy or load balancer.

## Useful commands

    docker ps
    docker logs papeer
    docker stop papeer
    docker start papeer
    docker rm papeer

## Persistence and security notes

- Qdrant Cloud stores document chunks, vectors and metadata. Local extracted image paths must resolve inside the mounted document_assets volume.
- The visual_cache volume stores Gemini Vision descriptions. It avoids repeated requests for the same image and context.
- The embedding_cache volume preserves the existing Gemini embedding cache.
- The application's SQLite checkpoint database and session metadata remain in the container filesystem in this baseline. Configure and test durable storage for those files before relying on session history across container replacement or redeployment.
- The resumable-ingestion job ledger (ingestion_jobs.sqlite3, including SQLite WAL/SHM files) also resides on the local filesystem. The example container command does not currently mount a persistent volume for this database. Add and validate a persistent writable state mount/configurable database path before relying on resume after container replacement.
- Vision is disabled by default in the image. Set PAPEER_ENABLE_VISION=true in the runtime env file only after reviewing API quota and billing.
- User authentication and per-user authorization are also required before exposing the current shared session UI to multiple public users.
