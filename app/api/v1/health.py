from typing import Any

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, get_redis
from app.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness check")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", summary="Readiness check")
async def ready(
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
) -> JSONResponse:
    checks: dict[str, str] = {"db": "ok", "redis": "ok"}
    all_ok = True

    try:
        await db.execute(text("SELECT 1"))
    except Exception:
        logger.warning("readiness_db_failed")
        checks["db"] = "error"
        all_ok = False

    try:
        await redis.ping()
    except Exception:
        logger.warning("readiness_redis_failed")
        checks["redis"] = "error"
        all_ok = False

    payload: dict[str, Any] = {
        "status": "ready" if all_ok else "not_ready",
        "checks": checks,
    }
    code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload)
