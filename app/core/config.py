from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App
    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "DocMind API"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173"

    # Database & Redis
    database_url: str = "postgresql+asyncpg://docmind:docmind@db:5432/docmind"
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = "redis://redis:6379/1"
    celery_result_backend: str = "redis://redis:6379/2"

    # Auth
    jwt_secret: str = Field(..., min_length=16)
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = Field(default=15, ge=1)
    refresh_token_days: int = Field(default=7, ge=1)

    # LLM
    llm_provider: Literal["anthropic", "fake"] = "anthropic"
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    llm_max_output_tokens: int = Field(default=1024, ge=1)

    # Embeddings
    embedding_provider: Literal["local", "openai", "fake"] = "local"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=384, ge=1)
    openai_api_key: str = ""

    # Storage
    storage_backend: Literal["local", "s3"] = "local"
    storage_local_path: str = "/data/uploads"
    s3_bucket: str = ""
    s3_region: str = "us-east-1"
    s3_endpoint_url: str | None = None

    # Upload & Ingestion
    max_upload_mb: int = Field(default=20, ge=1)
    allowed_extensions: str = "pdf,docx,txt,md"
    chunk_size_chars: int = Field(default=3200, ge=200)
    chunk_overlap_chars: int = Field(default=480, ge=0)

    # Retrieval, Caching & Rate Limiting
    retrieval_top_k: int = Field(default=6, ge=1)
    retrieval_min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    rate_limit_ask_per_min: int = Field(default=30, ge=1)
    rate_limit_upload_per_min: int = Field(default=5, ge=1)
    rate_limit_auth_per_min: int = Field(default=10, ge=1)
    answer_cache_ttl_seconds: int = Field(default=3600, ge=0)

    # WebSocket
    ws_ping_interval_seconds: float = Field(default=20.0, gt=0)
    ws_idle_timeout_seconds: float = Field(default=300.0, gt=0)
    ws_max_connections_per_user: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _validate_provider_requirements(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_SIZE_CHARS.")
        if self.llm_provider == "anthropic" and not self.anthropic_api_key.strip():
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic.")
        if self.embedding_provider == "openai" and not self.openai_api_key.strip():
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        if self.storage_backend == "s3" and not self.s3_bucket.strip():
            raise ValueError("S3_BUCKET is required when STORAGE_BACKEND=s3.")
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_extensions_set(self) -> frozenset[str]:
        return frozenset(
            ext.strip().lstrip(".").lower()
            for ext in self.allowed_extensions.split(",")
            if ext.strip()
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings, failing fast if configuration is invalid."""
    return Settings()
