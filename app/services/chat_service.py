from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError
from app.db.models.conversation import Conversation
from app.db.models.message import Message
from app.services.cache_service import AnswerCacheService
from app.services.document_service import get_user_document
from app.services.embeddings.base import EmbeddingProvider
from app.services.llm.base import ChatMessage, LLMProvider
from app.services.llm.prompts import (
    NOT_FOUND_FALLBACK,
    QA_SYSTEM_PROMPT,
    build_qa_user_message,
)
from app.services.retrieval_service import (
    RetrievedChunk,
    format_context_blocks,
    parse_citations,
    retrieve_chunks,
)

_HISTORY_TURNS = 4


@dataclass(slots=True)
class PreparedChatTurn:
    document_id: UUID
    user_id: UUID
    question: str
    conversation_id: UUID
    is_new_conversation: bool
    assistant_message_id: UUID
    cached_answer: str | None = None
    cached_citations: list[dict[str, Any]] | None = None
    no_relevant_chunks: bool = False
    chunks: list[RetrievedChunk] | None = None
    llm_messages: list[ChatMessage] | None = None


async def _get_user_conversation(
    db: AsyncSession,
    *,
    conversation_id: UUID,
    user_id: UUID,
    document_id: UUID | None = None,
) -> Conversation:
    conditions = [Conversation.id == conversation_id, Conversation.user_id == user_id]
    if document_id is not None:
        conditions.append(Conversation.document_id == document_id)
    conversation = await db.scalar(select(Conversation).where(*conditions))
    if conversation is None:
        raise NotFoundError("Conversation not found.", code="conversation_not_found")
    return conversation


async def _load_recent_history(db: AsyncSession, conversation_id: UUID) -> list[ChatMessage]:
    rows = (
        await db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc())
            .limit(_HISTORY_TURNS * 2)
        )
    ).all()
    ordered = list(reversed(rows))
    return [
        ChatMessage(
            role="user" if msg.role == "user" else "assistant",
            content=msg.content,
        )
        for msg in ordered
    ]


async def prepare_chat_turn(
    db: AsyncSession,
    redis: Redis,
    *,
    user_id: UUID,
    document_id: UUID,
    question: str,
    conversation_id: UUID | None,
    embedder: EmbeddingProvider,
    settings: Settings,
) -> PreparedChatTurn:
    document = await get_user_document(db, user_id=user_id, document_id=document_id)
    if document.status != "ready":
        raise ConflictError(
            "Document is not ready for questions yet.",
            code="document_not_ready",
        )

    is_new = conversation_id is None
    if conversation_id is not None:
        await _get_user_conversation(
            db,
            conversation_id=conversation_id,
            user_id=user_id,
            document_id=document_id,
        )
        resolved_conv_id = conversation_id
    else:
        resolved_conv_id = uuid4()

    assistant_msg_id = uuid4()

    # Single-turn cache avoids stale context on multi-turn follow-up questions.
    if is_new:
        cache = AnswerCacheService(redis, settings.answer_cache_ttl_seconds)
        cached = await cache.get(document_id, question)
        if cached is not None:
            return PreparedChatTurn(
                document_id=document_id,
                user_id=user_id,
                question=question,
                conversation_id=resolved_conv_id,
                is_new_conversation=True,
                assistant_message_id=assistant_msg_id,
                cached_answer=str(cached["answer"]),
                cached_citations=list(cached.get("citations", [])),
            )

    query_vector = await embedder.embed_query(question)
    chunks = await retrieve_chunks(
        db,
        document_id=document_id,
        query_vector=query_vector,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )

    if not chunks:
        return PreparedChatTurn(
            document_id=document_id,
            user_id=user_id,
            question=question,
            conversation_id=resolved_conv_id,
            is_new_conversation=is_new,
            assistant_message_id=assistant_msg_id,
            no_relevant_chunks=True,
            chunks=[],
        )

    history = [] if is_new else await _load_recent_history(db, resolved_conv_id)
    context_blocks = format_context_blocks(chunks)
    llm_messages = [
        *history,
        ChatMessage(role="user", content=build_qa_user_message(context_blocks, question)),
    ]

    return PreparedChatTurn(
        document_id=document_id,
        user_id=user_id,
        question=question,
        conversation_id=resolved_conv_id,
        is_new_conversation=is_new,
        assistant_message_id=assistant_msg_id,
        chunks=chunks,
        llm_messages=llm_messages,
    )


async def finalize_chat_turn(
    db: AsyncSession,
    redis: Redis,
    *,
    prepared: PreparedChatTurn,
    answer_text: str,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cached: bool,
    settings: Settings,
) -> tuple[list[dict[str, Any]], Message]:
    if cached:
        citations = list(prepared.cached_citations or [])
    elif prepared.chunks:
        citations = parse_citations(answer_text, prepared.chunks)
    else:
        citations = []

    if prepared.is_new_conversation:
        db.add(
            Conversation(
                id=prepared.conversation_id,
                document_id=prepared.document_id,
                user_id=prepared.user_id,
                title=prepared.question[:200],
            )
        )

    db.add(
        Message(
            conversation_id=prepared.conversation_id,
            role="user",
            content=prepared.question,
            citations=None,
            cached=False,
        )
    )
    assistant_msg = Message(
        id=prepared.assistant_message_id,
        conversation_id=prepared.conversation_id,
        role="assistant",
        content=answer_text,
        citations=citations,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached=cached,
    )
    db.add(assistant_msg)
    await db.commit()

    if prepared.is_new_conversation and not cached and not prepared.no_relevant_chunks:
        cache = AnswerCacheService(redis, settings.answer_cache_ttl_seconds)
        await cache.set(
            prepared.document_id,
            prepared.question,
            answer=answer_text,
            citations=citations,
        )

    return citations, assistant_msg


async def ask_document(
    db: AsyncSession,
    redis: Redis,
    *,
    user_id: UUID,
    document_id: UUID,
    question: str,
    conversation_id: UUID | None,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    settings: Settings,
) -> dict[str, Any]:
    prepared = await prepare_chat_turn(
        db,
        redis,
        user_id=user_id,
        document_id=document_id,
        question=question,
        conversation_id=conversation_id,
        embedder=embedder,
        settings=settings,
    )

    if prepared.cached_answer is not None:
        citations, msg = await finalize_chat_turn(
            db,
            redis,
            prepared=prepared,
            answer_text=prepared.cached_answer,
            model=None,
            input_tokens=0,
            output_tokens=0,
            cached=True,
            settings=settings,
        )
        return _format_ask_response(
            prepared.conversation_id, msg.id, prepared.cached_answer, citations, True, 0, 0
        )

    if prepared.no_relevant_chunks:
        citations, msg = await finalize_chat_turn(
            db,
            redis,
            prepared=prepared,
            answer_text=NOT_FOUND_FALLBACK,
            model=None,
            input_tokens=0,
            output_tokens=0,
            cached=False,
            settings=settings,
        )
        return _format_ask_response(
            prepared.conversation_id, msg.id, NOT_FOUND_FALLBACK, citations, False, 0, 0
        )

    result = await llm.complete(
        system=QA_SYSTEM_PROMPT,
        messages=prepared.llm_messages or [],
        max_tokens=settings.llm_max_output_tokens,
    )
    citations, msg = await finalize_chat_turn(
        db,
        redis,
        prepared=prepared,
        answer_text=result.text,
        model=result.model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cached=False,
        settings=settings,
    )
    return _format_ask_response(
        prepared.conversation_id,
        msg.id,
        result.text,
        citations,
        False,
        result.input_tokens,
        result.output_tokens,
    )


def _format_ask_response(
    conversation_id: UUID,
    message_id: UUID,
    answer: str,
    citations: list[dict[str, Any]],
    cached: bool,
    input_tokens: int,
    output_tokens: int,
) -> dict[str, Any]:
    return {
        "conversation_id": conversation_id,
        "message_id": message_id,
        "answer": answer,
        "citations": citations,
        "cached": cached,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


async def list_document_conversations(
    db: AsyncSession,
    *,
    user_id: UUID,
    document_id: UUID,
) -> list[Conversation]:
    await get_user_document(db, user_id=user_id, document_id=document_id)
    rows = await db.scalars(
        select(Conversation)
        .where(Conversation.document_id == document_id, Conversation.user_id == user_id)
        .order_by(Conversation.created_at.desc())
    )
    return list(rows.all())


async def list_conversation_messages(
    db: AsyncSession,
    *,
    user_id: UUID,
    conversation_id: UUID,
) -> list[Message]:
    await _get_user_conversation(db, conversation_id=conversation_id, user_id=user_id)
    rows = await db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )
    return list(rows.all())


async def delete_conversation(
    db: AsyncSession,
    *,
    user_id: UUID,
    conversation_id: UUID,
) -> None:
    conversation = await _get_user_conversation(
        db, conversation_id=conversation_id, user_id=user_id
    )
    await db.delete(conversation)
    await db.commit()
