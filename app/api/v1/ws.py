import asyncio
import json
import time
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.websockets import WebSocketState

from app.api.deps import get_app_settings, get_db, get_embedder, get_llm, get_redis
from app.core.config import Settings
from app.core.errors import AppError, RateLimitedError, UnauthorizedError
from app.core.logging import get_logger
from app.core.rate_limit import SlidingWindowRateLimiter
from app.core.security import decode_token
from app.db.models.document import Document
from app.db.models.user import User
from app.schemas.chat import WSQuestionFrame
from app.services.chat_service import finalize_chat_turn, prepare_chat_turn
from app.services.embeddings.base import EmbeddingProvider
from app.services.llm.base import LLMProvider
from app.services.llm.prompts import NOT_FOUND_FALLBACK, QA_SYSTEM_PROMPT

logger = get_logger(__name__)
router = APIRouter(prefix="/ws", tags=["websocket"])

_WS_CONN_TTL_SECONDS = 600


async def _authenticate_ws(
    token: str | None,
    db: AsyncSession,
    settings: Settings,
) -> User | None:
    if not token:
        return None
    try:
        payload = decode_token(token, settings, expected_type="access")
    except UnauthorizedError:
        return None
    user = await db.scalar(select(User).where(User.id == payload.sub))
    if user is None or not user.is_active:
        return None
    return user


async def _send_ws_error(websocket: WebSocket, *, code: str, message: str) -> None:
    await websocket.send_json({"type": "error", "code": code, "message": message})


@router.websocket("/documents/{document_id}/chat")
async def chat_websocket(
    websocket: WebSocket,
    document_id: UUID,
    token: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
    embedder: EmbeddingProvider = Depends(get_embedder),
    llm: LLMProvider = Depends(get_llm),
    settings: Settings = Depends(get_app_settings),
) -> None:
    # Accept before closing on auth/resource errors so clients receive 4401/4404 close codes.
    await websocket.accept()

    user = await _authenticate_ws(token, db, settings)
    if user is None:
        await websocket.close(code=4401, reason="Unauthorized")
        return

    document = await db.scalar(
        select(Document).where(Document.id == document_id, Document.user_id == user.id)
    )
    if document is None or document.status != "ready":
        await websocket.close(code=4404, reason="Document not found or not ready")
        return

    conn_key = f"ws_conn:{user.id}"
    conn_id = uuid4().hex
    await redis.sadd(conn_key, conn_id)
    await redis.expire(conn_key, _WS_CONN_TTL_SECONDS)
    active_count = await redis.scard(conn_key)
    if int(active_count) > settings.ws_max_connections_per_user:
        await redis.srem(conn_key, conn_id)
        await _send_ws_error(
            websocket,
            code="too_many_connections",
            message="Maximum concurrent WebSocket connections reached.",
        )
        await websocket.close(code=4429, reason="Too many connections")
        return

    limiter = SlidingWindowRateLimiter(redis)
    last_activity = time.monotonic()

    try:
        while True:
            idle_elapsed = time.monotonic() - last_activity
            if idle_elapsed >= settings.ws_idle_timeout_seconds:
                await websocket.close(code=1000, reason="Idle timeout")
                return

            wait_timeout = min(
                settings.ws_ping_interval_seconds,
                max(0.01, settings.ws_idle_timeout_seconds - idle_elapsed),
            )
            try:
                raw_text = await asyncio.wait_for(websocket.receive_text(), timeout=wait_timeout)
            except TimeoutError:
                await redis.expire(conn_key, _WS_CONN_TTL_SECONDS)
                await websocket.send_json({"type": "ping"})
                continue

            last_activity = time.monotonic()

            try:
                raw_payload = json.loads(raw_text)
            except json.JSONDecodeError:
                await _send_ws_error(websocket, code="validation_error", message="Invalid JSON.")
                continue

            if isinstance(raw_payload, dict) and raw_payload.get("type") == "pong":
                continue

            try:
                frame = WSQuestionFrame.model_validate(raw_payload)
            except ValidationError as exc:
                await _send_ws_error(
                    websocket,
                    code="validation_error",
                    message=exc.errors()[0].get("msg", "Invalid message frame."),
                )
                continue

            try:
                await limiter.enforce(
                    scope="ask",
                    identifier=str(user.id),
                    limit=settings.rate_limit_ask_per_min,
                )
            except RateLimitedError as exc:
                await _send_ws_error(websocket, code=exc.code, message=exc.message)
                continue

            try:
                await _handle_question_frame(
                    websocket,
                    db=db,
                    redis=redis,
                    user_id=user.id,
                    document_id=document_id,
                    frame=frame,
                    embedder=embedder,
                    llm=llm,
                    settings=settings,
                )
            except AppError as exc:
                await _send_ws_error(websocket, code=exc.code, message=exc.message)
    except WebSocketDisconnect:
        return
    finally:
        await redis.srem(conn_key, conn_id)


async def _handle_question_frame(
    websocket: WebSocket,
    *,
    db: AsyncSession,
    redis: Redis,
    user_id: UUID,
    document_id: UUID,
    frame: WSQuestionFrame,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    settings: Settings,
) -> None:
    prepared = await prepare_chat_turn(
        db,
        redis,
        user_id=user_id,
        document_id=document_id,
        question=frame.question,
        conversation_id=frame.conversation_id,
        embedder=embedder,
        settings=settings,
    )

    await websocket.send_json(
        {
            "type": "start",
            "conversation_id": str(prepared.conversation_id),
            "message_id": str(prepared.assistant_message_id),
        }
    )

    if prepared.cached_answer is not None:
        await websocket.send_json({"type": "token", "text": prepared.cached_answer})
        citations, _ = await finalize_chat_turn(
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
        await websocket.send_json(
            {
                "type": "end",
                "citations": citations,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "cached": True,
            }
        )
        return

    if prepared.no_relevant_chunks:
        await websocket.send_json({"type": "token", "text": NOT_FOUND_FALLBACK})
        citations, _ = await finalize_chat_turn(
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
        await websocket.send_json(
            {
                "type": "end",
                "citations": citations,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "cached": False,
            }
        )
        return

    chunks_collected: list[str] = []
    model_name: str | None = None
    input_tokens = 0
    output_tokens = 0

    stream_iter = llm.stream(
        system=QA_SYSTEM_PROMPT,
        messages=prepared.llm_messages or [],
        max_tokens=settings.llm_max_output_tokens,
    )
    try:
        async for event in stream_iter:
            if event.type == "token":
                chunks_collected.append(event.text)
                await websocket.send_json({"type": "token", "text": event.text})
            elif event.type == "done":
                model_name = event.model
                input_tokens = event.input_tokens
                output_tokens = event.output_tokens
    finally:
        aclose = getattr(stream_iter, "aclose", None)
        if callable(aclose):
            await aclose()

    if websocket.client_state == WebSocketState.DISCONNECTED:
        return

    full_answer = "".join(chunks_collected).strip()
    citations, _ = await finalize_chat_turn(
        db,
        redis,
        prepared=prepared,
        answer_text=full_answer,
        model=model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached=False,
        settings=settings,
    )
    await websocket.send_json(
        {
            "type": "end",
            "citations": citations,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            "cached": False,
        }
    )
