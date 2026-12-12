from pathlib import Path

import pytest
from app.core.config import Settings
from app.core.errors import NotFoundError
from app.main import create_app
from httpx import ASGITransport, AsyncClient


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        jwt_secret="test-only-secret-key-at-least-32-bytes",
        llm_provider="fake",
        embedding_provider="fake",
        storage_backend="local",
        storage_local_path=str(tmp_path / "uploads"),
    )


async def test_health_and_security_headers(test_settings: Settings) -> None:
    app = create_app(test_settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health", headers={"X-Request-ID": "req-123"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Request-ID"] == "req-123"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"


async def test_error_envelope_for_domain_error(test_settings: Settings) -> None:
    app = create_app(test_settings)

    @app.get("/boom")
    async def boom() -> None:
        raise NotFoundError(message="Document not found.", code="document_not_found")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/boom")

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "document_not_found"
    assert body["error"]["message"] == "Document not found."
    assert body["error"]["request_id"]


def test_settings_fail_fast_without_anthropic_key() -> None:
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            jwt_secret="test-only-secret-key-at-least-32-bytes",
            llm_provider="anthropic",
            anthropic_api_key="",
        )
