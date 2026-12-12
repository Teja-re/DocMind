import asyncio
from pathlib import Path

from app.core.errors import NotFoundError


class LocalStorageBackend:
    """Filesystem-backed document storage with path-traversal protection."""

    def __init__(self, base_path: str | Path) -> None:
        self._base_path = Path(base_path).resolve()

    def _resolve_key(self, key: str) -> Path:
        clean_key = key.lstrip("/\\")
        target = (self._base_path / clean_key).resolve()
        if not target.is_relative_to(self._base_path):
            raise ValueError("Invalid storage key escapes base directory.")
        return target

    async def put(self, key: str, data: bytes, content_type: str | None = None) -> None:  # noqa: ARG002
        target = self._resolve_key(key)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(_write)

    async def get(self, key: str) -> bytes:
        target = self._resolve_key(key)

        def _read() -> bytes:
            if not target.is_file():
                raise NotFoundError("Stored document file not found.", code="file_not_found")
            return target.read_bytes()

        return await asyncio.to_thread(_read)

    async def delete(self, key: str) -> None:
        target = self._resolve_key(key)

        def _remove() -> None:
            try:
                target.unlink()
            except FileNotFoundError:
                return

        await asyncio.to_thread(_remove)
