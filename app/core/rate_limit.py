import math
import time
from dataclasses import dataclass
from uuid import uuid4

from redis.asyncio import Redis

from app.core.errors import RateLimitedError


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """Redis sorted-set sliding window rate limiter."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def check(
        self, *, scope: str, identifier: str, limit: int, window_seconds: int = 60
    ) -> RateLimitResult:
        now = time.time()
        window_start = now - window_seconds
        key = f"rl:{scope}:{identifier}"

        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zcard(key)
            pipe.zrange(key, 0, 0, withscores=True)
            _, current_count, oldest_entries = await pipe.execute()

        if int(current_count) >= limit:
            retry_after = window_seconds
            if oldest_entries:
                oldest_ts = float(oldest_entries[0][1])
                retry_after = max(1, math.ceil((oldest_ts + window_seconds) - now))
            return RateLimitResult(allowed=False, remaining=0, retry_after_seconds=retry_after)

        member = f"{now:.6f}:{uuid4().hex}"
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.zadd(key, {member: now})
            pipe.expire(key, window_seconds + 5)
            await pipe.execute()

        remaining = max(0, limit - int(current_count) - 1)
        return RateLimitResult(allowed=True, remaining=remaining, retry_after_seconds=0)

    async def enforce(
        self, *, scope: str, identifier: str, limit: int, window_seconds: int = 60
    ) -> None:
        result = await self.check(
            scope=scope,
            identifier=identifier,
            limit=limit,
            window_seconds=window_seconds,
        )
        if not result.allowed:
            raise RateLimitedError(result.retry_after_seconds)
