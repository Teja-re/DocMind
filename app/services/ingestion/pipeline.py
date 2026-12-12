from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.models.chunk import Chunk
from app.db.models.document import Document
from app.services.embeddings.base import EmbeddingProvider
from app.services.ingestion.chunker import chunk_pages
from app.services.ingestion.extractors import DocumentParseError, clean_pages, extract_pages
from app.services.storage.base import StorageBackend

logger = get_logger(__name__)

_EMBED_BATCH_SIZE = 32


async def run_ingestion_pipeline(
    db: AsyncSession,
    *,
    document_id: UUID,
    storage: StorageBackend,
    embedder: EmbeddingProvider,
    settings: Settings,
) -> None:
    """Extract, clean, chunk, embed, and persist document chunks."""
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if document is None:
        logger.warning("ingest_document_missing", document_id=str(document_id))
        return

    document.status = "processing"
    document.error_message = None
    await db.commit()

    try:
        raw_bytes = await storage.get(document.storage_key)
        raw_pages = extract_pages(raw_bytes, document.content_type)
        cleaned_pages = clean_pages(raw_pages)
        text_chunks = chunk_pages(
            cleaned_pages,
            chunk_size_chars=settings.chunk_size_chars,
            overlap_chars=settings.chunk_overlap_chars,
        )
        if not text_chunks:
            raise DocumentParseError("Document produced zero chunks after cleaning.")

        # Clear any partial chunks from an interrupted earlier attempt.
        await db.execute(delete(Chunk).where(Chunk.document_id == document.id))

        chunk_rows: list[Chunk] = []
        for start in range(0, len(text_chunks), _EMBED_BATCH_SIZE):
            batch = text_chunks[start : start + _EMBED_BATCH_SIZE]
            vectors = await embedder.embed_documents([item.text for item in batch])
            for item, vector in zip(batch, vectors, strict=True):
                chunk_rows.append(
                    Chunk(
                        document_id=document.id,
                        chunk_index=item.chunk_index,
                        page_number=item.page_number,
                        text=item.text,
                        token_estimate=item.token_estimate,
                        embedding=vector,
                    )
                )

        db.add_all(chunk_rows)
        document.page_count = len(raw_pages)
        document.chunk_count = len(chunk_rows)
        document.status = "ready"
        document.error_message = None
        await db.commit()

        logger.info(
            "document_ingested",
            document_id=str(document.id),
            page_count=document.page_count,
            chunk_count=document.chunk_count,
        )
    except DocumentParseError as exc:
        await db.rollback()
        await _mark_failed(db, document_id, str(exc))
    except Exception:
        await db.rollback()
        logger.exception("ingest_transient_or_unexpected_error", document_id=str(document_id))
        raise


async def _mark_failed(db: AsyncSession, document_id: UUID, message: str) -> None:
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if document is None:
        return
    document.status = "failed"
    document.error_message = message[:500]
    await db.commit()
    logger.warning("document_ingest_failed", document_id=str(document_id))
