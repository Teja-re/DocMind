import os

import pytest
from app.core.config import Settings
from app.main import create_app
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis


@pytest.mark.integration
async def test_auth_flow_against_postgres_and_redis() -> None:
    test_db_url = os.environ.get("TEST_DATABASE_URL")
    test_redis_url = os.environ.get("TEST_REDIS_URL")
    if not test_db_url or not test_redis_url:
        pytest.skip("TEST_DATABASE_URL and TEST_REDIS_URL required for integration tests.")

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        database_url=test_db_url,
        redis_url=test_redis_url,
        jwt_secret="integration-test-secret-key-32-bytes",
        llm_provider="fake",
        embedding_provider="fake",
    )
    app = create_app(settings)
    app.state.redis = Redis.from_url(test_redis_url, decode_responses=True)
    app.state.owns_redis = True

    email = f"pg-user-{os.urandom(4).hex()}@example.com"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": "strong-password-123"},
        )
        assert reg.status_code == 201

        login = await client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "strong-password-123"},
        )
        assert login.status_code == 200
        tokens = login.json()

        me = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        assert me.status_code == 200
        assert me.json()["email"] == email

        ready = await client.get("/ready")
        assert ready.status_code == 200

    await app.state.redis.aclose()
