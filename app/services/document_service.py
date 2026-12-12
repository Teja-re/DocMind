import hashlib
import re
from collections.abc import Callable
from uuid import UUID, uuid4

from fastapi import UploadFile
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.core.logging import get_logger
from app.db.models.document import Document
from app.services.cache_service import AnswerCacheService
from app.services.storage.base import StorageBackend

logger = get_logger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK_READ_BYTES = 64 * 1024

_CANONICAL_CONTENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "md": "text/markdown",
}


def sanitize_filename(raw_name: str | None, fallback_ext: str) -> str:
    base = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return f"document.{fallback_ext}"
    if len(cleaned) > 255:
        stem, dot, ext = cleaned.rpartition(".")
        if dot and ext:
            max_stem = max(1, 255 - len(ext) - 1)
            cleaned = f"{stem[:max_stem]}.{ext}"
        else:
            cleaned = cleaned[:255]
    return cleaned


def extract_extension(filename: str | None) -> str:
    base = (filename or "").replace("\\", "/").split("/")[-1]
    _, dot, ext = base.rpartition(".")
    if not dot:
        return ""
    return ext.strip().lower()


def validate_magic_bytes(data: bytes, ext: str) -> str:
    if not data:
        raise UnsupportedMediaTypeError("Uploaded file is empty.")

    if ext == "pdf":
        if not data.startswith(b"%PDF-"):
            raise UnsupportedMediaTypeError("File signature does not match PDF.")
        return _CANONICAL_CONTENT_TYPES["pdf"]

    if ext == "docx":
        if not data.startswith(b"PK\x03\x04"):
            raise UnsupportedMediaTypeError("File signature does not match DOCX.")
        return _CANONICAL_CONTENT_TYPES["docx"]

    if ext in {"txt", "md"}:
        if b"\x00" in data:
            raise UnsupportedMediaTypeError("Binary content is not allowed for text documents.")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnsupportedMediaTypeError("Text documents must be valid UTF-8.") from exc
        return _CANONICAL_CONTENT_TYPES[ext]

    raise UnsupportedMediaTypeError(f"Unsupported file extension '.{ext}'.")


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_CHUNK_READ_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def upload_document(
    db: AsyncSession,
    *,
    user_id: UUID,
    upload: UploadFile,
    settings: Settings,
    storage: StorageBackend,
    enqueue_ingest: Callable[[UUID], None],
) -> Document:
    ext = extract_extension(upload.filename)
    if ext not in settings.allowed_extensions_set:
        allowed = ", ".join(sorted(settings.allowed_extensions_set))
        raise UnsupportedMediaTypeError(f"Unsupported file extension. Allowed: {allowed}.")

    data = await _read_upload_bounded(upload, settings.max_upload_bytes)
    canonical_type = validate_magic_bytes(data, ext)
    content_hash = hashlib.sha256(data).hexdigest()

    existing_id = await db.scalar(
        select(Document.id).where(
            Document.user_id == user_id,
            Document.content_hash == content_hash,
        )
    )
    if existing_id is not None:
        raise ConflictError(
            "An identical document has already been uploaded.",
            code="duplicate_document",
            extra={"existing_document_id": str(existing_id)},
        )

    doc_id = uuid4()
    safe_name = sanitize_filename(upload.filename, ext)
    storage_key = f"{user_id}/{doc_id}/{uuid4()}.{ext}"

    await storage.put(storage_key, data, content_type=canonical_type)

    document = Document(
        id=doc_id,
        user_id=user_id,
        filename=safe_name,
        content_type=canonical_type,
        size_bytes=len(data),
        storage_key=storage_key,
        status="queued",
        chunk_count=0,
        content_hash=content_hash,
    )
    db.add(document)

    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        await storage.delete(storage_key)
        race_existing_id = await db.scalar(
            select(Document.id).where(
                Document.user_id == user_id,
                Document.content_hash == content_hash,
            )
        )
        extra = (
            {"existing_document_id": str(race_existing_id)}
            if race_existing_id is not None
            else None
        )
        raise ConflictError(
            "An identical document has already been uploaded.",
            code="duplicate_document",
            extra=extra,
        ) from exc

    await db.refresh(document)
    enqueue_ingest(document.id)
    logger.info(
        "document_uploaded",
        document_id=str(document.id),
        size_bytes=document.size_bytes,
        content_type=document.content_type,
    )
    return document


async def list_documents(
    db: AsyncSession,
    *,
    user_id: UUID,
    status_filter: str | None,
    limit: int,
    offset: int,
) -> tuple[list[Document], int]:
    base_where = [Document.user_id == user_id]
    if status_filter:
        base_where.append(Document.status == status_filter)

    total = int(await db.scalar(select(func.count()).select_from(Document).where(*base_where)) or 0)
    rows = await db.scalars(
        select(Document)
        .where(*base_where)
        .order_by(Document.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(rows.all()), total


async def get_user_document(
    db: AsyncSession,
    *,
    user_id: UUID,
    document_id: UUID,
) -> Document:
    # Filter by user_id in the query so cross-user probes always see 404, never 403.
    document = await db.scalar(
        select(Document).where(Document.id == document_id, Document.user_id == user_id)
    )
    if document is None:
        raise NotFoundError("Document not found.", code="document_not_found")
    return document


async def delete_document(
    db: AsyncSession,
    *,
    user_id: UUID,
    document_id: UUID,
    storage: StorageBackend,
    redis: Redis,
    settings: Settings,
) -> None:
    document = await get_user_document(db, user_id=user_id, document_id=document_id)
    storage_key = document.storage_key

    await db.delete(document)
    await db.commit()

    await storage.delete(storage_key)
    await AnswerCacheService(redis, settings.answer_cache_ttl_seconds).invalidate_document(
        document_id
    )
    logger.info("document_deleted", document_id=str(document_id))
