from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import Settings
from app.core.errors import UnauthorizedError

_password_hasher = PasswordHasher()
# Dummy hash used on login for unknown emails so response timing stays uniform.
_DUMMY_ARGON2_HASH = _password_hasher.hash("dummy-password-for-timing-mitigation")


@dataclass(frozen=True, slots=True)
class TokenPayload:
    sub: UUID
    token_type: Literal["access", "refresh"]
    jti: str
    exp: int
    iat: int


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def dummy_verify() -> None:
    verify_password("not-the-password", _DUMMY_ARGON2_HASH)


def create_access_token(user_id: UUID, settings: Settings) -> tuple[str, int]:
    now = datetime.now(UTC)
    ttl_seconds = settings.access_token_minutes * 60
    expires_at = now + timedelta(seconds=ttl_seconds)
    payload = {
        "sub": str(user_id),
        "type": "access",
        "jti": str(uuid4()),
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, ttl_seconds


def create_refresh_token(user_id: UUID, settings: Settings) -> tuple[str, str, int]:
    now = datetime.now(UTC)
    ttl_seconds = settings.refresh_token_days * 86400
    expires_at = now + timedelta(seconds=ttl_seconds)
    jti = str(uuid4())
    payload = {
        "sub": str(user_id),
        "type": "refresh",
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, jti, ttl_seconds


def decode_token(
    token: str,
    settings: Settings,
    *,
    expected_type: Literal["access", "refresh"],
) -> TokenPayload:
    try:
        raw = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "type", "jti", "exp", "iat"]},
        )
    except jwt.PyJWTError as exc:
        raise UnauthorizedError("Invalid or expired token.") from exc

    if raw.get("type") != expected_type:
        raise UnauthorizedError("Invalid token type.")

    try:
        user_id = UUID(str(raw["sub"]))
        jti = str(raw["jti"])
        exp = int(raw["exp"])
        iat = int(raw["iat"])
    except (ValueError, TypeError, KeyError) as exc:
        raise UnauthorizedError("Malformed token claims.") from exc

    return TokenPayload(sub=user_id, token_type=expected_type, jti=jti, exp=exp, iat=iat)
