from pathlib import Path
from uuid import UUID, uuid4

import fakeredis.aioredis
import pytest
from app.api.deps import get_db, get_ingest_dispatcher, get_redis, get_summary_dispatcher
from app.core.config import Settings
from app.db.models import Chunk, Document
from app.main import create_app
from app.schemas.summary import SummaryStyle
from app.services.llm.fake_provider import FakeLLMProvider
from app.services.summary_service import generate_summary_pipeline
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
        storage_local_path=str(tmp_path / "uploads"),
    )


async def _register_and_login(client: AsyncClient, email: str) -> str:
    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "strong-password-123"},
    )
    resp = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "strong-password-123"},
    )
    return str(resp.json()["access_token"])


async def test_summaries_endpoints_and_direct_vs_mapreduce_paths(settings: Settings) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    fake_db = FakeAsyncSession()
    enqueued_summaries: list[tuple[UUID, SummaryStyle]] = []

    app = create_app(settings)
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_redis] = lambda: redis
    app.dependency_overrides[get_ingest_dispatcher] = lambda: lambda _doc_id: None
    app.dependency_overrides[get_summary_dispatcher] = lambda: (
        lambda doc_id, style: enqueued_summaries.append((doc_id, style))
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        token_a = await _register_and_login(client, "alice@example.com")
        token_b = await _register_and_login(client, "bob@example.com")
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        up = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("doc.txt", b"Some text content for summarization.", "text/plain")},
        )
        doc_id = UUID(up.json()["id"])

        # Queued doc cannot be summarized -> 409
        not_ready = await client.post(
            f"/api/v1/documents/{doc_id}/summaries",
            headers=headers_a,
            json={"style": "brief"},
        )
        assert not_ready.status_code == 409

        # Mark ready and attach short chunks
        doc = next(d for d in fake_db.tables[Document] if d.id == doc_id)
        doc.status = "ready"
        fake_db.add(
            Chunk(
                document_id=doc_id,
                chunk_index=0,
                page_number=1,
                text="Quarterly financial revenue grew 12 percent with manageable risks.",
                token_estimate=20,
                embedding=[0.1] * 384,
            )
        )

        # Never requested -> 404
        missing = await client.get(f"/api/v1/documents/{doc_id}/summaries/brief", headers=headers_a)
        assert missing.status_code == 404

        # Request summary -> 202, GET while pending -> 202
        llm = FakeLLMProvider()
        for style in ("brief", "detailed", "bullets"):
            req = await client.post(
                f"/api/v1/documents/{doc_id}/summaries",
                headers=headers_a,
                json={"style": style},
            )
            assert req.status_code == 202
            assert req.json() == {"status": "queued", "style": style}

            pending = await client.get(
                f"/api/v1/documents/{doc_id}/summaries/{style}",
                headers=headers_a,
            )
            assert pending.status_code == 202

            calls_before = llm.call_count
            await generate_summary_pipeline(
                fake_db,  # type: ignore[arg-type]
                redis,
                document_id=doc_id,
                style=style,  # type: ignore[arg-type]
                llm=llm,
                settings=settings,
            )
            assert llm.call_count == calls_before + 1  # Direct single call

            fetched = await client.get(
                f"/api/v1/documents/{doc_id}/summaries/{style}",
                headers=headers_a,
            )
            assert fetched.status_code == 200
            assert fetched.json()["style"] == style
            assert fetched.json()["content"]

        # Cross-user access -> 404
        assert (
            await client.post(
                f"/api/v1/documents/{doc_id}/summaries",
                headers=headers_b,
                json={"style": "brief"},
            )
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/documents/{doc_id}/summaries/brief", headers=headers_b)
        ).status_code == 404

        # Large synthetic document (> 12,000 tokens) triggers map-reduce path
        long_doc_id = uuid4()
        fake_db.add(
            Document(
                id=long_doc_id,
                user_id=doc.user_id,
                filename="huge.txt",
                content_type="text/plain",
                size_bytes=50000,
                storage_key="user/huge.txt",
                status="ready",
                chunk_count=5,
                content_hash="d" * 64,
            )
        )
        for idx in range(5):
            fake_db.add(
                Chunk(
                    document_id=long_doc_id,
                    chunk_index=idx,
                    page_number=idx + 1,
                    text=f"Section {idx} detailed metrics and analysis. " * 40,
                    token_estimate=3000,  # 5 * 3000 = 15,000 > 12,000 -> 3 map + 1 reduce = 4 calls
                    embedding=[0.1] * 384,
                )
            )

        calls_before = llm.call_count
        summary = await generate_summary_pipeline(
            fake_db,  # type: ignore[arg-type]
            redis,
            document_id=long_doc_id,
            style="bullets",
            llm=llm,
            settings=settings,
        )
        assert llm.call_count == calls_before + 4
        assert summary.input_tokens > 0
        assert summary.output_tokens > 0
        assert "- Key takeaway" in summary.content

        # Regenerating overwrites existing summary rather than failing unique constraint
        await generate_summary_pipeline(
            fake_db,  # type: ignore[arg-type]
            redis,
            document_id=long_doc_id,
            style="bullets",
            llm=llm,
            settings=settings,
        )

    await redis.aclose()
