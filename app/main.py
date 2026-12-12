import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis

from app.api.v1.health import router as health_router
from app.api.v1.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger, request_id_ctx, user_id_ctx
from app.core.metrics import HTTP_REQUEST_COUNT, HTTP_REQUEST_LATENCY
from app.core.metrics import router as metrics_router

logger = get_logger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    if getattr(app.state, "redis", None) is None and settings.app_env != "test":
        app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
        app.state.owns_redis = True
    try:
        yield
    finally:
        if (
            getattr(app.state, "owns_redis", False)
            and getattr(app.state, "redis", None) is not None
        ):
            await app.state.redis.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=_lifespan,
    )

    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_and_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id

        req_token = request_id_ctx.set(req_id)
        user_token = user_id_ctx.set(None)
        started_at = time.perf_counter()

        try:
            response = await call_next(request)
        finally:
            elapsed_seconds = time.perf_counter() - started_at
            duration_ms = round(elapsed_seconds * 1000, 2)
            # Access log emits IDs/status/latency only; never log bodies, queries, or secrets.
            status_code = response.status_code if "response" in locals() else 500
            route_tmpl = getattr(request.scope.get("route"), "path", request.url.path)
            HTTP_REQUEST_COUNT.labels(
                method=request.method,
                route=route_tmpl,
                status_code=str(status_code),
            ).inc()
            HTTP_REQUEST_LATENCY.labels(method=request.method, route=route_tmpl).observe(
                elapsed_seconds
            )
            logger.info(
                "http_request",
                method=request.method,
                route=request.url.path,
                status_code=status_code,
                duration_ms=duration_ms,
            )
            request_id_ctx.reset(req_token)
            user_id_ctx.reset(user_token)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    register_exception_handlers(app)

    # Mount health checks at root so Docker HEALTHCHECK and probes work without API prefix.
    app.include_router(health_router)
    app.include_router(metrics_router)
    app.include_router(api_v1_router, prefix=cfg.api_prefix)

    return app


app = create_app()
