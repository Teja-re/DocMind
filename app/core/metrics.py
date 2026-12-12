from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

HTTP_REQUEST_COUNT = Counter(
    "docmind_http_requests_total",
    "Total HTTP requests handled by DocMind API",
    ["method", "route", "status_code"],
)

HTTP_REQUEST_LATENCY = Histogram(
    "docmind_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "route"],
)

router = APIRouter(tags=["observability"])


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
