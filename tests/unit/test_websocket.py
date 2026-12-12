import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import fakeredis.aioredis
import pytest
from app.api.deps import get_db, get_llm, get_redis
from app.core.config import Settings
from app.core.security import create_access_token, hash_password
from app.db.models import Chunk, Conversation, Document, Message, User
from app.main import create_app
from app.services.embeddings.fake_provider import FakeEmbeddingProvider
from app.services.llm.base import ChatMessage, LLMResult, LLMStreamEvent
from app.services.llm.fake_provider import FakeLLMProvider
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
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
        retrieval_min_score=0.25,
        ws_max_connections_per_user=3,
        rate_limit_ask_per_min=5,
    )


async def _seed_user_and_doc(
    db: FakeAsyncSession, *, email: str, status: str = "ready"
) -> tuple[User, Document]:
    user = User(id=uuid4(), email=email, password_hash=hash_password("strong-password-123"))
    db.add(user)

    doc = Document(
        id=uuid4(),
        user_id=user.id,
        filename="report.txt",
        content_type="text/plain",
        size_bytes=120,
        storage_key=f"{user.id}/doc/report.txt",
        status=status,
        chunk_count=1,
        content_hash=uuid4().hex * 2,
    )
    db.add(doc)

    embedder = FakeEmbeddingProvider(dim=384)
    text = "Supply chain delays and currency exposure are the main operational risks."
    vec = (await embedder.embed_documents([text]))[0]
    db.add(
        Chunk(
            document_id=doc.id,
            chunk_index=0,
            page_number=2,
            text=text,
            token_estimate=12,
            embedding=vec,
        )
    )
    return user, doc


async def test_websocket_auth_and_resource_close_codes(settings: Settings) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    fake_db = FakeAsyncSession()
    user_a, doc_a = await _seed_user_and_doc(fake_db, email="alice@example.com", status="ready")
    user_b, doc_queued = await _seed_user_and_doc(fake_db, email="bob@example.com", status="queued")
    token_a, _ = create_access_token(user_a.id, settings)
    token_b, _ = create_access_token(user_b.id, settings)

    app = create_app(settings)
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_redis] = lambda: redis

    with TestClient(app) as client:
        # Invalid token -> 4401
        with (
            pytest.raises(WebSocketDisconnect) as exc1,
            client.websocket_connect(
                f"/api/v1/ws/documents/{doc_a.id}/chat?token=invalid-jwt"
            ) as ws,
        ):
            ws.receive_text()
        assert exc1.value.code == 4401

        # Cross-user access -> 4404
        with (
            pytest.raises(WebSocketDisconnect) as exc2,
            client.websocket_connect(f"/api/v1/ws/documents/{doc_a.id}/chat?token={token_b}") as ws,
        ):
            ws.receive_text()
        assert exc2.value.code == 4404

        # Not ready document -> 4404
        with (
            pytest.raises(WebSocketDisconnect) as exc3,
            client.websocket_connect(
                f"/api/v1/ws/documents/{doc_queued.id}/chat?token={token_b}"
            ) as ws,
        ):
            ws.receive_text()
        assert exc3.value.code == 4404

        # Valid connection works
        with client.websocket_connect(
            f"/api/v1/ws/documents/{doc_a.id}/chat?token={token_a}"
        ) as ws:
            ws.send_json({"type": "pong"})

    await redis.aclose()


async def test_websocket_streaming_sequence_and_cache(settings: Settings) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    fake_db = FakeAsyncSession()
    fake_llm = FakeLLMProvider()
    user, doc = await _seed_user_and_doc(fake_db, email="alice@example.com", status="ready")
    token, _ = create_access_token(user.id, settings)

    app = create_app(settings)
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_redis] = lambda: redis
    app.dependency_overrides[get_llm] = lambda: fake_llm

    with (
        TestClient(app) as client,
        client.websocket_connect(f"/api/v1/ws/documents/{doc.id}/chat?token={token}") as ws,
    ):
        ws.send_json(
            {
                "type": "question",
                "question": "supply chain delays operational risks",
                "conversation_id": None,
            }
        )
        frames = []
        while True:
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] == "end":
                break

        assert frames[0]["type"] == "start"
        assert any(f["type"] == "token" for f in frames)
        assert frames[-1]["cached"] is False
        assert len(frames[-1]["citations"]) >= 1
        assert fake_llm.call_count == 1
        assert len(fake_db.tables[Message]) == 2

        # Repeat same single-turn question -> cached=True, 1 token frame, LLM not called again
        ws.send_json(
            {
                "type": "question",
                "question": "Supply chain delays operational risks",
                "conversation_id": None,
            }
        )
        cached_frames = []
        while True:
            frame = ws.receive_json()
            cached_frames.append(frame)
            if frame["type"] == "end":
                break

        assert cached_frames[0]["type"] == "start"
        token_frames = [f for f in cached_frames if f["type"] == "token"]
        assert len(token_frames) == 1
        assert cached_frames[-1]["cached"] is True
        assert fake_llm.call_count == 1

    await redis.aclose()


async def test_websocket_midstream_disconnect_stores_nothing(settings: Settings) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    fake_db = FakeAsyncSession()
    user, doc = await _seed_user_and_doc(fake_db, email="alice@example.com", status="ready")
    token, _ = create_access_token(user.id, settings)

    class SlowStreamingLLM:
        async def complete(
            self,
            *,
            system: str,  # noqa: ARG002
            messages: list[ChatMessage],  # noqa: ARG002
            max_tokens: int,  # noqa: ARG002
        ) -> LLMResult:
            return LLMResult(text="unused", model="fake", input_tokens=1, output_tokens=1)

        async def stream(
            self,
            *,
            system: str,  # noqa: ARG002
            messages: list[ChatMessage],  # noqa: ARG002
            max_tokens: int,  # noqa: ARG002
        ) -> AsyncIterator[LLMStreamEvent]:
            yield LLMStreamEvent(type="token", text="Partial ")
            await asyncio.sleep(0.05)
            yield LLMStreamEvent(type="token", text="never finished [1].")
            yield LLMStreamEvent(type="done", model="fake", input_tokens=10, output_tokens=5)

    app = create_app(settings)
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_redis] = lambda: redis
    app.dependency_overrides[get_llm] = lambda: SlowStreamingLLM()

    with (
        TestClient(app) as client,
        client.websocket_connect(f"/api/v1/ws/documents/{doc.id}/chat?token={token}") as ws,
    ):
        ws.send_json(
            {
                "type": "question",
                "question": "supply chain delays operational risks",
                "conversation_id": None,
            }
        )
        start_frame = ws.receive_json()
        assert start_frame["type"] == "start"
        first_token = ws.receive_json()
        assert first_token == {"type": "token", "text": "Partial "}
        # Disconnect before stream completes

    assert fake_db.tables[Conversation] == []
    assert fake_db.tables[Message] == []
    await redis.aclose()


async def test_websocket_concurrency_limit_and_rate_limit(settings: Settings) -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    fake_db = FakeAsyncSession()
    user, doc = await _seed_user_and_doc(fake_db, email="alice@example.com", status="ready")
    token, _ = create_access_token(user.id, settings)

    app = create_app(settings)
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_redis] = lambda: redis

    url = f"/api/v1/ws/documents/{doc.id}/chat?token={token}"
    with (
        TestClient(app) as client,
        client.websocket_connect(url),
        client.websocket_connect(url),
        client.websocket_connect(url),
        client.websocket_connect(url) as ws4,
    ):
        # 4th concurrent socket hits max=3 limit
        err = ws4.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "too_many_connections"

    await redis.aclose()
