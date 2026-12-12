import asyncio
from typing import Any

import boto3
from botocore.exceptions import ClientError

from app.core.errors import NotFoundError


class S3StorageBackend:
    """S3-compatible object storage backend (works with AWS S3, MinIO, and LocalStack)."""

    def __init__(
        self,
        *,
        bucket: str,
        region: str,
        endpoint_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._bucket = bucket
        self._client = client or boto3.client(
            "s3",
            region_name=region,
            endpoint_url=endpoint_url,
        )

    async def put(self, key: str, data: bytes, content_type: str | None = None) -> None:
        extra: dict[str, Any] = {}
        if content_type:
            extra["ContentType"] = content_type

        def _put() -> None:
            self._client.put_object(Bucket=self._bucket, Key=key, Body=data, **extra)

        await asyncio.to_thread(_put)

    async def get(self, key: str) -> bytes:
        def _get() -> bytes:
            try:
                response = self._client.get_object(Bucket=self._bucket, Key=key)
            except ClientError as exc:
                error_code = exc.response.get("Error", {}).get("Code", "")
                if error_code in {"NoSuchKey", "404", "NotFound"}:
                    raise NotFoundError(
                        "Stored document file not found.", code="file_not_found"
                    ) from exc
                raise
            return bytes(response["Body"].read())

        return await asyncio.to_thread(_get)

    async def delete(self, key: str) -> None:
        def _delete() -> None:
            self._client.delete_object(Bucket=self._bucket, Key=key)

        await asyncio.to_thread(_delete)
