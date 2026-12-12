import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TypeVar

import anthropic

from app.core.errors import ServiceUnavailableError
from app.core.logging import get_logger
from app.services.llm.base import ChatMessage, LLMResult, LLMStreamEvent

logger = get_logger(__name__)

_T = TypeVar("_T")
_MAX_ATTEMPTS = 3


def _is_retryable(exc: Exception) -> bool:
    if isinstance(
        exc, (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.APITimeoutError)
    ):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code >= 500
    return False


def _to_sdk_messages(messages: list[ChatMessage]) -> list[anthropic.types.MessageParam]:
    out: list[anthropic.types.MessageParam] = []
    for msg in messages:
        if msg.role == "user":
            out.append({"role": "user", "content": msg.content})
        else:
            out.append({"role": "assistant", "content": msg.content})
    return out


class AnthropicLLMProvider:
    """Anthropic Claude LLM provider with exponential backoff retries."""

    def __init__(self, *, api_key: str, model: str) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model

    async def _with_retry(self, fn: Callable[[], Awaitable[_T]]) -> _T:
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                return await fn()
            except Exception as exc:
                if not _is_retryable(exc) or attempt == _MAX_ATTEMPTS:
                    logger.warning(
                        "anthropic_call_failed", attempt=attempt, exc_type=type(exc).__name__
                    )
                    raise ServiceUnavailableError(
                        "Language model is temporarily unavailable.",
                        code="llm_unavailable",
                    ) from exc
                delay = 2 ** (attempt - 1)
                await asyncio.sleep(delay)
        raise ServiceUnavailableError(
            "Language model is temporarily unavailable.", code="llm_unavailable"
        )

    async def complete(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        max_tokens: int,
    ) -> LLMResult:
        sdk_messages = _to_sdk_messages(messages)

        async def _call() -> anthropic.types.Message:
            return await self._client.messages.create(
                model=self._model,
                system=system,
                messages=sdk_messages,
                max_tokens=max_tokens,
            )

        response = await self._with_retry(_call)
        text_parts = [
            block.text for block in response.content if isinstance(block, anthropic.types.TextBlock)
        ]
        return LLMResult(
            text="".join(text_parts).strip(),
            model=response.model,
            input_tokens=int(response.usage.input_tokens),
            output_tokens=int(response.usage.output_tokens),
        )

    async def stream(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        max_tokens: int,
    ) -> AsyncIterator[LLMStreamEvent]:
        sdk_messages = _to_sdk_messages(messages)

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            emitted_any = False
            try:
                async with self._client.messages.stream(
                    model=self._model,
                    system=system,
                    messages=sdk_messages,
                    max_tokens=max_tokens,
                ) as stream:
                    async for text_chunk in stream.text_stream:
                        emitted_any = True
                        yield LLMStreamEvent(type="token", text=text_chunk)
                    final = await stream.get_final_message()
                    yield LLMStreamEvent(
                        type="done",
                        model=final.model,
                        input_tokens=int(final.usage.input_tokens),
                        output_tokens=int(final.usage.output_tokens),
                    )
                return
            except Exception as exc:
                if emitted_any or not _is_retryable(exc) or attempt == _MAX_ATTEMPTS:
                    logger.warning(
                        "anthropic_stream_failed",
                        attempt=attempt,
                        exc_type=type(exc).__name__,
                    )
                    raise ServiceUnavailableError(
                        "Language model is temporarily unavailable.",
                        code="llm_unavailable",
                    ) from exc
                await asyncio.sleep(2 ** (attempt - 1))
