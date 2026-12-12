import asyncio
from typing import Any
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy.exc import OperationalError

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import worker_session_scope
from app.schemas.summary import SummaryStyle
from app.services.embeddings.base import get_embedding_provider
from app.services.ingestion.pipeline import _mark_failed, run_ingestion_pipeline
from app.services.llm.base import get_llm_provider
from app.services.storage.base import get_storage_backend
from app.services.summary_service import generate_summary_pipeline
from app.workers.celery_app import celery_app

logger = get_logger(__name__)

_TRANSIENT_EXCEPTIONS = (ConnectionError, TimeoutError, OSError, OperationalError)


async def _ingest_document_async(document_id: UUID) -> None:
    settings = get_settings()
    storage = get_storage_backend(settings)
    embedder = get_embedding_provider(settings)
    async with worker_session_scope(settings.database_url) as db:
        await run_ingestion_pipeline(
            db,
            document_id=document_id,
            storage=storage,
            embedder=embedder,
            settings=settings,
        )


@celery_app.task(
    bind=True,
    name="docmind.ingest_document",
    max_retries=3,
)
def ingest_document(self: Any, document_id: str) -> None:
    """Celery task that runs the full document ingestion pipeline."""
    doc_uuid = UUID(document_id)
    try:
        asyncio.run(_ingest_document_async(doc_uuid))
    except _TRANSIENT_EXCEPTIONS as exc:
        retries = getattr(self.request, "retries", 0)
        if retries < self.max_retries:
            countdown = 2**retries * 5
            logger.warning(
                "ingest_retrying",
                document_id=document_id,
                attempt=retries + 1,
                countdown=countdown,
            )
            raise self.retry(exc=exc, countdown=countdown) from exc
        asyncio.run(_mark_failed_in_new_scope(doc_uuid, "Ingestion failed after retries."))
    except Exception:
        asyncio.run(_mark_failed_in_new_scope(doc_uuid, "Unexpected error during ingestion."))


async def _mark_failed_in_new_scope(document_id: UUID, message: str) -> None:
    settings = get_settings()
    async with worker_session_scope(settings.database_url) as db:
        await _mark_failed(db, document_id, message)


async def _generate_summary_async(document_id: UUID, style: SummaryStyle) -> None:
    settings = get_settings()
    llm = get_llm_provider(settings)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        async with worker_session_scope(settings.database_url) as db:
            await generate_summary_pipeline(
                db,
                redis,
                document_id=document_id,
                style=style,
                llm=llm,
                settings=settings,
            )
    finally:
        await redis.aclose()


@celery_app.task(
    bind=True,
    name="docmind.generate_summary",
    max_retries=3,
)
def generate_summary(self: Any, document_id: str, style: SummaryStyle) -> None:
    """Celery task that runs direct or map-reduce document summarization."""
    doc_uuid = UUID(document_id)
    try:
        asyncio.run(_generate_summary_async(doc_uuid, style))
    except _TRANSIENT_EXCEPTIONS as exc:
        retries = getattr(self.request, "retries", 0)
        if retries < self.max_retries:
            countdown = 2**retries * 5
            raise self.retry(exc=exc, countdown=countdown) from exc
        raise
