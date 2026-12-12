from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger, request_id_ctx

logger = get_logger(__name__)


class AppError(Exception):
    """Base domain exception mapped to the standard API error envelope."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers


class UnauthorizedError(AppError):
    def __init__(
        self, message: str = "Authentication required.", code: str = "unauthorized"
    ) -> None:
        super().__init__(status_code=status.HTTP_401_UNAUTHORIZED, code=code, message=message)


class ForbiddenError(AppError):
    def __init__(self, message: str = "Access denied.", code: str = "forbidden") -> None:
        super().__init__(status_code=status.HTTP_403_FORBIDDEN, code=code, message=message)


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found.", code: str = "not_found") -> None:
        super().__init__(status_code=status.HTTP_404_NOT_FOUND, code=code, message=message)


class ConflictError(AppError):
    def __init__(
        self,
        message: str = "Resource conflict.",
        code: str = "conflict",
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(status_code=status.HTTP_409_CONFLICT, code=code, message=message)
        self.extra = extra


class PayloadTooLargeError(AppError):
    def __init__(self, message: str = "Uploaded file exceeds maximum allowed size.") -> None:
        super().__init__(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            code="payload_too_large",
            message=message,
        )


class UnsupportedMediaTypeError(AppError):
    def __init__(self, message: str = "Unsupported file type.") -> None:
        super().__init__(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            code="unsupported_media_type",
            message=message,
        )


class RateLimitedError(AppError):
    def __init__(self, retry_after_seconds: int) -> None:
        retry_after = max(1, retry_after_seconds)
        super().__init__(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="rate_limited",
            message=f"Rate limit exceeded. Try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


class ServiceUnavailableError(AppError):
    def __init__(
        self,
        message: str = "Downstream service unavailable.",
        code: str = "service_unavailable",
    ) -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, code=code, message=message
        )


def _error_payload(
    *,
    code: str,
    message: str,
    request: Request,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    request_id = getattr(request.state, "request_id", None) or request_id_ctx.get()
    error_body: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": request_id,
    }
    if extra:
        error_body.update(extra)
    return {"error": error_body}


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global exception handlers producing the uniform error JSON shape."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        extra = exc.extra if isinstance(exc, ConflictError) else None
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                code=exc.code, message=exc.message, request=request, extra=extra
            ),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else None
        if first_err is not None:
            loc = ".".join(str(part) for part in first_err.get("loc", ()) if part != "body")
            msg = first_err.get("msg", "Invalid request parameters.")
            message = f"{loc}: {msg}" if loc else msg
        else:
            message = "Invalid request parameters."
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(code="validation_error", message=message, request=request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_map = {
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            409: "conflict",
            413: "payload_too_large",
            415: "unsupported_media_type",
            429: "rate_limited",
        }
        code = code_map.get(exc.status_code, "http_error")
        message = str(exc.detail) if exc.detail else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(code=code, message=message, request=request),
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", path=request.url.path, method=request.method)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                code="internal_error",
                message="An unexpected internal error occurred.",
                request=request,
            ),
        )
