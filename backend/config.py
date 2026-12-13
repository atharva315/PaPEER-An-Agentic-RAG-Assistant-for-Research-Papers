import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# Gemini credentials
GOOGLE_API_KEY = (
    os.getenv("GOOGLE_API_KEY")
    or os.getenv("GEMINI_API_KEY")
)

if not GOOGLE_API_KEY:
    raise RuntimeError("Google Gemini API key is missing.")

# External service credentials
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be configured.")

if not TAVILY_API_KEY:
    raise RuntimeError("TAVILY_API_KEY is missing.")

# LLM configuration
GEMINI_CHAT_MODEL = os.getenv(
    "GEMINI_CHAT_MODEL",
    "gemini-3.5-flash-lite",
)

GEMINI_MAX_RETRIES = int(
    os.getenv("GEMINI_MAX_RETRIES", "1")
)

GEMINI_TIMEOUT = float(
    os.getenv("GEMINI_TIMEOUT", "60")
)

# Embedding configuration
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001",
)

GEMINI_EMBEDDING_DIM = int(
    os.getenv("GEMINI_EMBEDDING_DIM", "3072")
)

if GEMINI_EMBEDDING_DIM not in (768, 1536, 3072):
    raise ValueError("Unsupported Gemini embedding dimension.")

# Multimodal document-ingestion settings
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", GEMINI_CHAT_MODEL)
PAPEER_ENABLE_VISION = os.getenv("PAPEER_ENABLE_VISION", "false").strip().lower() in {
    "1", "true", "yes", "on"
}

try:
    PAPEER_PDF_DPI = int(os.getenv("PAPEER_PDF_DPI", "240"))
except ValueError as exc:
    raise ValueError("PAPEER_PDF_DPI must be an integer between 144 and 360.") from exc

if not 144 <= PAPEER_PDF_DPI <= 360:
    raise ValueError("PAPEER_PDF_DPI must be between 144 and 360.")

PAPEER_VISION_CACHE_DIR = PROJECT_ROOT / os.getenv(
    "PAPEER_VISION_CACHE_DIR",
    "visual_cache",
)
