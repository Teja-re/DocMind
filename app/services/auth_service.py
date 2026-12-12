from datetime import UTC, datetime
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import ConflictError, UnauthorizedError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    dummy_verify,
    hash_password,
    verify_password,
)
from app.db.models.user import User

_REVOKED_REFRESH_PREFIX = "revoked_rt:"


def _normalize_email(email: str) -> str:
    return email.strip().lower()


def _remaining_ttl_seconds(exp_timestamp: int) -> int:
    remaining = exp_timestamp - int(datetime.now(UTC).timestamp())
    return max(1, remaining)


async def register_user(db: AsyncSession, *, email: str, password: str) -> User:
    normalized = _normalize_email(email)
    existing = await db.scalar(select(User.id).where(User.email == normalized))
    if existing is not None:
        raise ConflictError("An account with this email already exists.", code="email_exists")

    user = User(email=normalized, password_hash=hash_password(password))
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictError(
            "An account with this email already exists.", code="email_exists"
        ) from exc

    await db.refresh(user)
    return user


async def authenticate_user(
    db: AsyncSession,
    *,
    email: str,
    password: str,
    settings: Settings,
) -> tuple[str, str, int]:
    normalized = _normalize_email(email)
    user = await db.scalar(select(User).where(User.email == normalized))

    if user is None:
        dummy_verify()
        raise UnauthorizedError("Invalid email or password.")

    if not verify_password(password, user.password_hash) or not user.is_active:
        raise UnauthorizedError("Invalid email or password.")

    return _issue_token_pair(user.id, settings)


async def refresh_tokens(
    db: AsyncSession,
    redis: Redis,
    *,
    refresh_token: str,
    settings: Settings,
) -> tuple[str, str, int]:
    payload = decode_token(refresh_token, settings, expected_type="refresh")

    # Atomically mark this JTI revoked so concurrent refresh requests cannot reuse it.
    revocation_key = f"{_REVOKED_REFRESH_PREFIX}{payload.jti}"
    ttl = _remaining_ttl_seconds(payload.exp)
    was_set = await redis.set(revocation_key, "1", ex=ttl, nx=True)
    if not was_set:
        raise UnauthorizedError("Refresh token has already been used or revoked.")

    user = await db.scalar(select(User).where(User.id == payload.sub))
    if user is None or not user.is_active:
        raise UnauthorizedError("User account is inactive or no longer exists.")

    return _issue_token_pair(user.id, settings)


async def revoke_refresh_token(
    redis: Redis,
    *,
    refresh_token: str,
    settings: Settings,
) -> None:
    payload = decode_token(refresh_token, settings, expected_type="refresh")
    revocation_key = f"{_REVOKED_REFRESH_PREFIX}{payload.jti}"
    ttl = _remaining_ttl_seconds(payload.exp)
    await redis.set(revocation_key, "1", ex=ttl)


def _issue_token_pair(user_id: UUID, settings: Settings) -> tuple[str, str, int]:
    access_token, expires_in = create_access_token(user_id, settings)
    refresh_token, _jti, _ttl = create_refresh_token(user_id, settings)
    return access_token, refresh_token, expires_in
