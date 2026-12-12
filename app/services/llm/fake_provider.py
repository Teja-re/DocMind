import asyncio
import re
from collections.abc import AsyncIterator

from app.services.llm.base import ChatMessage, LLMResult, LLMStreamEvent

_BLOCK_RE = re.compile(r"\[(\d+)\]\s*(?:\([^)]*\))?\s*([^\n]+)")


class FakeLLMProvider:
    """Deterministic offline LLM provider for unit and integration tests."""

    def __init__(self, model: str = "fake-claude") -> None:
        self.model = model
        self.call_count = 0
        self.last_system: str | None = None
        self.last_messages: list[ChatMessage] = []

    def _build_reply(self, system: str, messages: list[ChatMessage]) -> str:
        user_text = messages[-1].content if messages else ""
        if "Question:" in user_text and "<context>" in user_text:
            matches = _BLOCK_RE.findall(user_text)
            if matches:
                ref, snippet = matches[0]
                return f"Based on the document, {snippet[:90].strip()} [{ref}]."
            return "Based on the provided context [1]."

        if "8 to 12 concise bullet points" in system:
            return "\n".join(f"- Key takeaway {i} from the document." for i in range(1, 9))
        if "clear section headings" in system:
            return (
                "## Overview\nDetailed summary of the document.\n\n## Key Facts\nVerified figures."
            )
        if "under 150 words" in system:
            return "Section summary preserving key figures and dates."
        return (
            "This document outlines key operational metrics. "
            "It highlights primary risks. Management plans mitigation steps."
        )

    async def complete(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        max_tokens: int,  # noqa: ARG002
    ) -> LLMResult:
        self.call_count += 1
        self.last_system = system
        self.last_messages = list(messages)
        reply = self._build_reply(system, messages)
        input_tokens = max(1, sum(len(m.content) for m in messages) // 4)
        output_tokens = max(1, len(reply) // 4)
        return LLMResult(
            text=reply,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    async def stream(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        max_tokens: int,
    ) -> AsyncIterator[LLMStreamEvent]:
        result = await self.complete(system=system, messages=messages, max_tokens=max_tokens)
        words = result.text.split(" ")
        for idx, word in enumerate(words):
            token = word if idx == len(words) - 1 else f"{word} "
            await asyncio.sleep(0)
            yield LLMStreamEvent(type="token", text=token)
        yield LLMStreamEvent(
            type="done",
            model=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )
