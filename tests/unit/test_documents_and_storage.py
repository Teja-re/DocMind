from pathlib import Path
from uuid import UUID

import fakeredis.aioredis
import pytest
from app.api.deps import get_db, get_ingest_dispatcher, get_redis
from app.core.config import Settings
from app.main import create_app
from app.services.cache_service import AnswerCacheService
from app.services.document_service import sanitize_filename
from app.services.storage.local import LocalStorageBackend
from httpx import ASGITransport, AsyncClient
from tests.fakes import FakeAsyncSession


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        jwt_secret="test-only-secret-key-at-least-32-bytes",
        llm_provider="fake",
        embedding_provider="fake",
        storage_backend="local",
        storage_local_path=str(tmp_path / "uploads"),
        max_upload_mb=1,
        rate_limit_upload_per_min=20,
    )


async def _register_and_login(client: AsyncClient, email: str) -> str:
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
    return str(login.json()["access_token"])


def test_sanitize_filename_strips_paths_and_unsafe_chars() -> None:
    assert sanitize_filename("../../etc/passwd", "txt") == "passwd"
    assert sanitize_filename(r"C:\Users\me\my report (v1)!.pdf", "pdf") == "my_report_v1_.pdf"
    assert sanitize_filename("...", "md") == "document.md"


async def test_local_storage_blocks_path_traversal(tmp_path: Path) -> None:
    storage = LocalStorageBackend(tmp_path / "uploads")
    await storage.put("user/doc/file.txt", b"hello")
    assert await storage.get("user/doc/file.txt") == b"hello"
    await storage.delete("user/doc/file.txt")

    with pytest.raises(ValueError, match="escapes base directory"):
        await storage.put("../outside.txt", b"nope")


async def test_document_upload_validation_dedup_isolation_and_delete(
    settings: Settings, tmp_path: Path
) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    fake_db = FakeAsyncSession()
    enqueued: list[UUID] = []

    app = create_app(settings)
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_redis] = lambda: redis
    app.dependency_overrides[get_ingest_dispatcher] = lambda: enqueued.append

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        token_a = await _register_and_login(client, "usera@example.com")
        token_b = await _register_and_login(client, "userb@example.com")
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        # Wrong extension -> 415
        bad_ext = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("script.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_ext.status_code == 415

        # Spoofed magic bytes -> 415
        spoofed_pdf = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("fake.pdf", b"NOT A PDF", "application/pdf")},
        )
        assert spoofed_pdf.status_code == 415

        spoofed_docx = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("fake.docx", b"not a zip", "application/octet-stream")},
        )
        assert spoofed_docx.status_code == 415

        # Oversize -> 413 (max_upload_mb=1)
        too_big = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("big.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
        )
        assert too_big.status_code == 413

        # Happy upload (PDF)
        pdf_bytes = b"%PDF-1.4\n%sample content for upload\n"
        up_pdf = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("../annual report.pdf", pdf_bytes, "application/octet-stream")},
        )
        assert up_pdf.status_code == 202
        doc_data = up_pdf.json()
        doc_id = doc_data["id"]
        assert doc_data["status"] == "queued"
        assert doc_data["content_type"] == "application/pdf"
        assert doc_data["filename"] == "annual_report.pdf"
        assert len(enqueued) == 1

        # Duplicate upload by same user -> 409 with existing_document_id
        dup = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("copy.pdf", pdf_bytes, "application/pdf")},
        )
        assert dup.status_code == 409
        assert dup.json()["error"]["existing_document_id"] == doc_id

        # Same content uploaded by user B is allowed
        up_b = await client.post(
            "/api/v1/documents",
            headers=headers_b,
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_b.status_code == 202

        # List, detail, status for user A
        listed = await client.get("/api/v1/documents", headers=headers_a)
        assert listed.status_code == 200
        assert listed.json()["total"] == 1

        detail = await client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
        assert detail.status_code == 200

        status_resp = await client.get(f"/api/v1/documents/{doc_id}/status", headers=headers_a)
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] == "queued"

        # Cross-user access returns 404 on every document-scoped endpoint
        assert (
            await client.get(f"/api/v1/documents/{doc_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/documents/{doc_id}/status", headers=headers_b)
        ).status_code == 404
        assert (
            await client.delete(f"/api/v1/documents/{doc_id}", headers=headers_b)
        ).status_code == 404

        # Seed a cached answer and ensure delete clears both file and cache
        cache = AnswerCacheService(redis, 3600)
        await cache.set(UUID(doc_id), "What is this?", answer="A test", citations=[])
        assert await cache.get(UUID(doc_id), "what is this?") is not None

        deleted = await client.delete(f"/api/v1/documents/{doc_id}", headers=headers_a)
        assert deleted.status_code == 204
        assert await cache.get(UUID(doc_id), "what is this?") is None
        assert list((tmp_path / "uploads").rglob("*.pdf"))  # User B's file remains
        assert (
            await client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
        ).status_code == 404

    await redis.aclose()
