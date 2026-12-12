import os

# backend.config validates these at import time; parser unit tests never call the services.
os.environ.setdefault("GOOGLE_API_KEY", "unit-test-key")
os.environ.setdefault("QDRANT_URL", "https://example.invalid")
os.environ.setdefault("QDRANT_API_KEY", "unit-test-qdrant-key")
os.environ.setdefault("TAVILY_API_KEY", "unit-test-tavily-key")
os.environ.setdefault("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
