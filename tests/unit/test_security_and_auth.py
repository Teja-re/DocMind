from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import fakeredis.aioredis
import jwt
import pytest
from app.api.deps import get_db, get_redis
from app.core.config import Settings
from app.core.errors import RateLimitedError, UnauthorizedError
from app.core.rate_limit import SlidingWindowRateLimiter
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.main import create_app
from httpx import ASGITransport, AsyncClient


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        jwt_secret="test-only-secret-key-at-least-32-bytes",
        llm_provider="fake",
        embedding_provider="fake",
        storage_backend="local",
    )


def test_password_hashing_and_verification() -> None:
    pw_hash = hash_password("correct-horse-battery-staple")
    assert pw_hash.startswith("$argon2")
    assert verify_password("correct-horse-battery-staple", pw_hash) is True
    assert verify_password("wrong-password", pw_hash) is False
    assert verify_password("anything", "not-a-valid-hash") is False


def test_jwt_create_and_decode_validation(settings: Settings) -> None:
    uid = uuid4()
    access, ttl = create_access_token(uid, settings)
    assert ttl == settings.access_token_minutes * 60
    decoded = decode_token(access, settings, expected_type="access")
    assert decoded.sub == uid
    assert decoded.token_type == "access"

    with pytest.raises(UnauthorizedError):
        decode_token(access, settings, expected_type="refresh")

    expired = jwt.encode(
        {
            "sub": str(uid),
            "type": "access",
            "jti": "expired-jti",
            "iat": int((datetime.now(UTC) - timedelta(hours=2)).timestamp()),
            "exp": int((datetime.now(UTC) - timedelta(hours=1)).timestamp()),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(UnauthorizedError):
        decode_token(expired, settings, expected_type="access")


async def test_sliding_window_rate_limiter() -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    limiter = SlidingWindowRateLimiter(redis)

    for _ in range(3):
        await limiter.enforce(scope="ask", identifier="user-1", limit=3, window_seconds=60)

    with pytest.raises(RateLimitedError) as exc_info:
        await limiter.enforce(scope="ask", identifier="user-1", limit=3, window_seconds=60)
    assert exc_info.value.status_code == 429
    assert int(exc_info.value.headers["Retry-After"]) >= 1  # type: ignore[index]
    await redis.aclose()


async def test_auth_endpoints_register_login_refresh_logout_me(settings: Settings) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    users_by_email: dict[str, SimpleNamespace] = {}
    users_by_id: dict[object, SimpleNamespace] = {}

    class FakeSession:
        async def scalar(self, stmt: object) -> object:
            compiled = str(stmt)
            params = stmt.compile().params  # type: ignore[attr-defined]
            if "WHERE users.email" in compiled:
                email = next(iter(params.values()))
                user = users_by_email.get(email)
                if "SELECT users.id" in compiled:
                    return user.id if user else None
                return user
            if "WHERE users.id" in compiled:
                uid = next(iter(params.values()))
                return users_by_id.get(uid)
            return None

        def add(self, obj: object) -> None:
            uid = uuid4()
            obj.id = uid  # type: ignore[attr-defined]
            obj.is_active = True  # type: ignore[attr-defined]
            obj.created_at = datetime.now(UTC)  # type: ignore[attr-defined]
            users_by_email[obj.email] = obj  # type: ignore[attr-defined]
            users_by_id[uid] = obj  # type: ignore[attr-defined]

        async def commit(self) -> None:
            return None

        async def refresh(self, _obj: object) -> None:
            return None

        async def rollback(self) -> None:
            return None

        async def execute(self, _stmt: object) -> MagicMock:
            return MagicMock()

    app = create_app(settings)
    fake_db = FakeSession()
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_redis] = lambda: redis

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Weak password rejected
        bad_reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "alice@example.com", "password": "short"},
        )
        assert bad_reg.status_code == 422

        # Register
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "Alice@Example.com", "password": "a-very-secure-password"},
        )
        assert reg.status_code == 201
        assert reg.json()["email"] == "alice@example.com"

        # Duplicate email rejected
        dup = await client.post(
            "/api/v1/auth/register",
            json={"email": "alice@example.com", "password": "a-very-secure-password"},
        )
        assert dup.status_code == 409

        # Unknown email & wrong password give identical error payloads
        unknown_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "a-very-secure-password"},
        )
        wrong_pw_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "wrong-password-123"},
        )
        assert unknown_login.status_code == 401
        assert wrong_pw_login.status_code == 401
        assert unknown_login.json()["error"]["code"] == wrong_pw_login.json()["error"]["code"]
        assert unknown_login.json()["error"]["message"] == wrong_pw_login.json()["error"]["message"]

        # Valid login
        login = await client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "a-very-secure-password"},
        )
        assert login.status_code == 200
        tokens = login.json()
        assert tokens["token_type"] == "bearer"
        assert tokens["expires_in"] == 900

        # /auth/me works with access token and rejects refresh token
        me = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        assert me.status_code == 200
        assert me.json()["email"] == "alice@example.com"

        me_with_rt = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {tokens['refresh_token']}"},
        )
        assert me_with_rt.status_code == 401

        # Refresh rotation works once, then old refresh token is revoked
        refreshed = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": tokens["refresh_token"]},
        )
        assert refreshed.status_code == 200
        new_tokens = refreshed.json()
        assert new_tokens["refresh_token"] != tokens["refresh_token"]

        reused = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": tokens["refresh_token"]},
        )
        assert reused.status_code == 401

        # Logout revokes the new refresh token
        logout = await client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": new_tokens["refresh_token"]},
        )
        assert logout.status_code == 204

        after_logout = await client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": new_tokens["refresh_token"]},
        )
        assert after_logout.status_code == 401

        # /ready returns 200
        ready_resp = await client.get("/ready")
        assert ready_resp.status_code == 200
        assert ready_resp.json()["status"] == "ready"

    await redis.aclose()


async def test_ready_returns_503_when_db_fails(settings: Settings) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    failing_db = AsyncMock()
    failing_db.execute.side_effect = RuntimeError("db down")

    app = create_app(settings)
    app.dependency_overrides[get_db] = lambda: failing_db
    app.dependency_overrides[get_redis] = lambda: redis

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/ready")

    assert resp.status_code == 503
    assert resp.json()["checks"]["db"] == "error"
    assert resp.json()["checks"]["redis"] == "ok"
    await redis.aclose()


def test_create_refresh_token_returns_jti(settings: Settings) -> None:
    uid = uuid4()
    token, jti, ttl = create_refresh_token(uid, settings)
    assert jti
    assert ttl == settings.refresh_token_days * 86400
    decoded = decode_token(token, settings, expected_type="refresh")
    assert decoded.jti == jti
