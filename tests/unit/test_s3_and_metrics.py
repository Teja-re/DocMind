import io
from unittest.mock import MagicMock

import pytest
from app.core.config import Settings
from app.core.errors import NotFoundError
from app.main import create_app
from app.services.storage.s3 import S3StorageBackend
from botocore.exceptions import ClientError
from httpx import ASGITransport, AsyncClient


async def test_s3_storage_backend_operations() -> None:
    mock_client = MagicMock()
    mock_client.get_object.return_value = {"Body": io.BytesIO(b"pdf-bytes")}

    s3 = S3StorageBackend(
        bucket="docmind-test",
        region="us-east-1",
        endpoint_url="http://localhost:9000",
        client=mock_client,
    )

    await s3.put("user/doc/a.pdf", b"pdf-bytes", content_type="application/pdf")
    mock_client.put_object.assert_called_once_with(
        Bucket="docmind-test",
        Key="user/doc/a.pdf",
        Body=b"pdf-bytes",
        ContentType="application/pdf",
    )

    data = await s3.get("user/doc/a.pdf")
    assert data == b"pdf-bytes"

    await s3.delete("user/doc/a.pdf")
    mock_client.delete_object.assert_called_once_with(Bucket="docmind-test", Key="user/doc/a.pdf")

    mock_client.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "Not Found"}},
        "GetObject",
    )
    with pytest.raises(NotFoundError):
        await s3.get("user/doc/missing.pdf")


async def test_metrics_endpoint_exposes_prometheus_counters() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        jwt_secret="test-only-secret-key-at-least-32-bytes",
        llm_provider="fake",
        embedding_provider="fake",
    )
    app = create_app(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.get("/health")
        resp = await client.get("/metrics")

    assert resp.status_code == 200
    assert "docmind_http_requests_total" in resp.text
