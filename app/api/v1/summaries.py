from collections.abc import Callable
from typing import Literal, cast
from uuid import UUID

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    get_current_user,
    get_db,
    get_redis,
    get_summary_dispatcher,
)
from app.db.models.user import User
from app.schemas.summary import (
    SummaryCreateRequest,
    SummaryResponse,
    SummaryStatusResponse,
    SummaryStyle,
)
from app.services.summary_service import get_summary_or_pending, request_summary_generation

router = APIRouter(prefix="/documents/{document_id}/summaries", tags=["summaries"])


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=SummaryStatusResponse,
)
async def create_summary(
    document_id: UUID,
    body: SummaryCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
    enqueue_summary: Callable[[UUID, SummaryStyle], None] = Depends(get_summary_dispatcher),
) -> SummaryStatusResponse:
    await request_summary_generation(
        db,
        redis,
        user_id=current_user.id,
        document_id=document_id,
        style=body.style,
        enqueue_summary=enqueue_summary,
    )
    return SummaryStatusResponse(status="queued", style=body.style)


@router.get(
    "/{style}",
    response_model=SummaryResponse,
    responses={202: {"model": SummaryStatusResponse}},
)
async def fetch_summary(
    document_id: UUID,
    style: SummaryStyle,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
) -> SummaryResponse | JSONResponse:
    pending_state, summary = await get_summary_or_pending(
        db,
        redis,
        user_id=current_user.id,
        document_id=document_id,
        style=style,
    )
    if pending_state is not None:
        state = cast(Literal["queued", "processing"], pending_state)
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=SummaryStatusResponse(status=state, style=style).model_dump(),
        )
    return SummaryResponse.model_validate(summary)
