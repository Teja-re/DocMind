from collections.abc import Callable
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    get_app_settings,
    get_current_user,
    get_db,
    get_ingest_dispatcher,
    get_redis,
    get_storage,
    rate_limit_upload,
)
from app.core.config import Settings
from app.db.models.user import User
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentStatus,
    DocumentStatusResponse,
)
from app.services.document_service import (
    delete_document,
    get_user_document,
    list_documents,
    upload_document,
)
from app.services.storage.base import StorageBackend

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentResponse,
    dependencies=[Depends(rate_limit_upload)],
)
async def create_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage),
    enqueue_ingest: Callable[[UUID], None] = Depends(get_ingest_dispatcher),
) -> DocumentResponse:
    document = await upload_document(
        db,
        user_id=current_user.id,
        upload=file,
        settings=settings,
        storage=storage,
        enqueue_ingest=enqueue_ingest,
    )
    return DocumentResponse.model_validate(document)


@router.get("", response_model=DocumentListResponse)
async def list_user_documents(
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    items, total = await list_documents(
        db,
        user_id=current_user.id,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(doc) for doc in items],
        total=total,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    document = await get_user_document(db, user_id=current_user.id, document_id=document_id)
    return DocumentResponse.model_validate(document)


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentStatusResponse:
    document = await get_user_document(db, user_id=current_user.id, document_id=document_id)
    return DocumentStatusResponse(
        status=document.status,
        error_message=document.error_message,
        chunk_count=document.chunk_count,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_document(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    redis: Redis = Depends(get_redis),
    settings: Settings = Depends(get_app_settings),
) -> Response:
    await delete_document(
        db,
        user_id=current_user.id,
        document_id=document_id,
        storage=storage,
        redis=redis,
        settings=settings,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
