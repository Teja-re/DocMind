from functools import lru_cache
from typing import Protocol

from app.core.config import Settings


class EmbeddingProvider(Protocol):
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@lru_cache(maxsize=4)
def _cached_provider(
    provider_name: str,
    model_name: str,
    dim: int,
    openai_api_key: str,
) -> EmbeddingProvider:
    if provider_name == "fake":
        from app.services.embeddings.fake_provider import FakeEmbeddingProvider

        return FakeEmbeddingProvider(dim=dim)

    if provider_name == "openai":
        from app.services.embeddings.openai_provider import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(api_key=openai_api_key, model=model_name, dim=dim)

    from app.services.embeddings.local_provider import LocalEmbeddingProvider

    return LocalEmbeddingProvider(model_name=model_name, dim=dim)


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Return a process-cached embedding provider instance."""
    return _cached_provider(
        settings.embedding_provider,
        settings.embedding_model,
        settings.embedding_dim,
        settings.openai_api_key,
    )
