import asyncio
from typing import Any


class LocalEmbeddingProvider:
    """Local sentence-transformers embedding provider executed off the event loop."""

    def __init__(self, model_name: str, dim: int = 384) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for EMBEDDING_PROVIDER=local. "
                "Install the 'embeddings' extra: uv sync --extra embeddings"
            ) from exc

        self.dim = dim
        self._model: Any = SentenceTransformer(model_name)

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in vectors]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode_sync, texts)

    async def embed_query(self, text: str) -> list[float]:
        result = await self.embed_documents([text])
        return result[0]
