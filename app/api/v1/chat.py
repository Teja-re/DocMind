from uuid import UUID

from fastapi import APIRouter, Depends, Response, status
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    get_app_settings,
    get_current_user,
    get_db,
    get_embedder,
    get_llm,
    get_redis,
    rate_limit_ask,
)
from app.core.config import Settings
from app.db.models.user import User
from app.schemas.chat import (
    AskRequest,
    AskResponse,
    ConversationListResponse,
    ConversationResponse,
    MessageListResponse,
    MessageResponse,
)
from app.services.chat_service import (
    ask_document,
    delete_conversation,
    list_conversation_messages,
    list_document_conversations,
)
from app.services.embeddings.base import EmbeddingProvider
from app.services.llm.base import LLMProvider

router = APIRouter(tags=["chat"])


@router.post(
    "/documents/{document_id}/ask",
    response_model=AskResponse,
    dependencies=[Depends(rate_limit_ask)],
)
async def ask(
    document_id: UUID,
    body: AskRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
    embedder: EmbeddingProvider = Depends(get_embedder),
    llm: LLMProvider = Depends(get_llm),
    settings: Settings = Depends(get_app_settings),
) -> AskResponse:
    result = await ask_document(
        db,
        redis,
        user_id=current_user.id,
        document_id=document_id,
        question=body.question,
        conversation_id=body.conversation_id,
        embedder=embedder,
        llm=llm,
        settings=settings,
    )
    return AskResponse.model_validate(result)


@router.get("/documents/{document_id}/conversations", response_model=ConversationListResponse)
async def get_conversations(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ConversationListResponse:
    items = await list_document_conversations(db, user_id=current_user.id, document_id=document_id)
    return ConversationListResponse(items=[ConversationResponse.model_validate(c) for c in items])


@router.get("/conversations/{conversation_id}/messages", response_model=MessageListResponse)
async def get_messages(
    conversation_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MessageListResponse:
    items = await list_conversation_messages(
        db, user_id=current_user.id, conversation_id=conversation_id
    )
    return MessageListResponse(items=[MessageResponse.model_validate(m) for m in items])


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_conversation(
    conversation_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    await delete_conversation(db, user_id=current_user.id, conversation_id=conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
