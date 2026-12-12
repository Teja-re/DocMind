from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol

from app.core.config import Settings


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class LLMStreamEvent:
    type: Literal["token", "done"]
    text: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider(Protocol):
    async def complete(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        max_tokens: int,
    ) -> LLMResult: ...

    def stream(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        max_tokens: int,
    ) -> AsyncIterator[LLMStreamEvent]: ...


def get_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        from app.services.llm.fake_provider import FakeLLMProvider

        return FakeLLMProvider(model=settings.llm_model)

    from app.services.llm.anthropic_provider import AnthropicLLMProvider

    return AnthropicLLMProvider(
        api_key=settings.anthropic_api_key,
        model=settings.llm_model,
    )
