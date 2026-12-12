from typing import Protocol

from app.core.config import Settings


class StorageBackend(Protocol):
    """Abstract storage interface for uploaded document blobs."""

    async def put(self, key: str, data: bytes, content_type: str | None = None) -> None: ...

    async def get(self, key: str) -> bytes: ...

    async def delete(self, key: str) -> None: ...


def get_storage_backend(settings: Settings) -> StorageBackend:
    if settings.storage_backend == "s3":
        from app.services.storage.s3 import S3StorageBackend

        return S3StorageBackend(
            bucket=settings.s3_bucket,
            region=settings.s3_region,
            endpoint_url=settings.s3_endpoint_url,
        )

    from app.services.storage.local import LocalStorageBackend

    return LocalStorageBackend(settings.storage_local_path)
