from collections.abc import AsyncIterator, Callable
from typing import cast
from uuid import UUID

from fastapi import Depends, Request
from fastapi.requests import HTTPConnection
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.errors import UnauthorizedError
from app.core.logging import user_id_ctx
from app.core.rate_limit import SlidingWindowRateLimiter
from app.core.security import decode_token
from app.db.models.user import User
from app.db.session import get_session_factory
from app.schemas.summary import SummaryStyle
from app.services.embeddings.base import EmbeddingProvider, get_embedding_provider
from app.services.llm.base import LLMProvider, get_llm_provider
from app.services.storage.base import StorageBackend, get_storage_backend

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(conn: HTTPConnection) -> Settings:
    settings = getattr(conn.app.state, "settings", None)
    if isinstance(settings, Settings):
        return settings
    return get_settings()


async def get_db(conn: HTTPConnection) -> AsyncIterator[AsyncSession]:
    factory = getattr(conn.app.state, "session_factory", None) or get_session_factory()
    async with factory() as session:
        yield session


async def get_redis(conn: HTTPConnection) -> Redis:
    redis_client = getattr(conn.app.state, "redis", None)
    if redis_client is None:
        settings = get_app_settings(conn)
        redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
        conn.app.state.redis = redis_client
        conn.app.state.owns_redis = True
    return cast(Redis, redis_client)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Missing bearer authentication token.")

    payload = decode_token(credentials.credentials, settings, expected_type="access")
    user = await db.scalar(select(User).where(User.id == payload.sub))
    if user is None or not user.is_active:
        raise UnauthorizedError("User account not found or inactive.")

    user_id_ctx.set(str(user.id))
    return user


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def rate_limit_auth(
    request: Request,
    redis: Redis = Depends(get_redis),
    settings: Settings = Depends(get_app_settings),
) -> None:
    limiter = SlidingWindowRateLimiter(redis)
    await limiter.enforce(
        scope="auth",
        identifier=_client_ip(request),
        limit=settings.rate_limit_auth_per_min,
    )


async def rate_limit_upload(
    current_user: User = Depends(get_current_user),
    redis: Redis = Depends(get_redis),
    settings: Settings = Depends(get_app_settings),
) -> None:
    limiter = SlidingWindowRateLimiter(redis)
    await limiter.enforce(
        scope="upload",
        identifier=str(current_user.id),
        limit=settings.rate_limit_upload_per_min,
    )


async def rate_limit_ask(
    current_user: User = Depends(get_current_user),
    redis: Redis = Depends(get_redis),
    settings: Settings = Depends(get_app_settings),
) -> None:
    limiter = SlidingWindowRateLimiter(redis)
    await limiter.enforce(
        scope="ask",
        identifier=str(current_user.id),
        limit=settings.rate_limit_ask_per_min,
    )


def get_storage(settings: Settings = Depends(get_app_settings)) -> StorageBackend:
    return get_storage_backend(settings)


def get_ingest_dispatcher() -> Callable[[UUID], None]:
    from app.workers.tasks import ingest_document

    return lambda document_id: ingest_document.delay(str(document_id))


def get_summary_dispatcher() -> Callable[[UUID, SummaryStyle], None]:
    from app.workers.tasks import generate_summary

    return lambda document_id, style: generate_summary.delay(str(document_id), style)


def get_embedder(settings: Settings = Depends(get_app_settings)) -> EmbeddingProvider:
    return get_embedding_provider(settings)


def get_llm(settings: Settings = Depends(get_app_settings)) -> LLMProvider:
    return get_llm_provider(settings)
