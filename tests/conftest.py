import os

# Set safe test defaults before importing app modules so fail-fast config loads cleanly.
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("JWT_SECRET", "test-only-secret-key-at-least-32-bytes")
os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("EMBEDDING_PROVIDER", "fake")
os.environ.setdefault("STORAGE_BACKEND", "local")
