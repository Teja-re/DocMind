from typing import Any


class OpenAIEmbeddingProvider:
    """Optional OpenAI embedding provider."""

    def __init__(self, *, api_key: str, model: str, dim: int = 384) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai package is required for EMBEDDING_PROVIDER=openai. "
                "Install the 'embeddings' extra: uv sync --extra embeddings"
            ) from exc

        self.dim = dim
        self._model = model
        self._client: Any = AsyncOpenAI(api_key=api_key)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = await self._client.embeddings.create(model=self._model, input=texts)
        return [list(item.embedding) for item in response.data]

    async def embed_query(self, text: str) -> list[float]:
        result = await self.embed_documents([text])
        return result[0]
