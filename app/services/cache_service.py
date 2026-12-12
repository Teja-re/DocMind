import hashlib
import json
import re
from typing import Any
from uuid import UUID

from redis.asyncio import Redis

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_question(question: str) -> str:
    return _WHITESPACE_RE.sub(" ", question.strip().lower())


def build_answer_cache_key(document_id: UUID, question: str) -> str:
    normalized = normalize_question(question)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"ans:{document_id}:{digest}"


def _doc_keys_set(document_id: UUID) -> str:
    return f"ans_keys:{document_id}"


class AnswerCacheService:
    """Redis cache for single-turn document Q&A responses."""

    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl_seconds = ttl_seconds

    async def get(self, document_id: UUID, question: str) -> dict[str, Any] | None:
        if self._ttl_seconds <= 0:
            return None
        key = build_answer_cache_key(document_id, question)
        raw = await self._redis.get(key)
        if not raw:
            return None
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
        return None

    async def set(
        self,
        document_id: UUID,
        question: str,
        *,
        answer: str,
        citations: list[dict[str, Any]],
    ) -> None:
        if self._ttl_seconds <= 0:
            return
        key = build_answer_cache_key(document_id, question)
        set_key = _doc_keys_set(document_id)
        payload = json.dumps({"answer": answer, "citations": citations})

        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(key, payload, ex=self._ttl_seconds)
            pipe.sadd(set_key, key)
            pipe.expire(set_key, self._ttl_seconds)
            await pipe.execute()

    async def invalidate_document(self, document_id: UUID) -> None:
        set_key = _doc_keys_set(document_id)
        keys = await self._redis.smembers(set_key)
        to_delete = list(keys) + [set_key]
        if to_delete:
            await self._redis.delete(*to_delete)
