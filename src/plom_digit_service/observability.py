"""Privacy-safe request correlation and access logging."""

from __future__ import annotations

from contextvars import ContextVar
import logging
import time
from uuid import uuid4

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


logger = logging.getLogger("uvicorn.error")
_request_id: ContextVar[str] = ContextVar("request_id", default="unavailable")
_REQUEST_ID_HEADER = b"x-request-id"
_HEALTH_PATHS = frozenset({"/health/live", "/health/ready", "/omr/health/ready"})
_SAFE_LOG_PATHS = frozenset(
    {
        "/docs",
        "/health/live",
        "/health/ready",
        "/omr/health/ready",
        "/omr/infer",
        "/openapi.json",
        "/redoc",
        "/v1/digitid/",
        "/v1/digitid/ndigits/",
    }
)


def current_request_id() -> str:
    """Return the server-generated identifier for the active request."""
    return _request_id.get()


class PrivacySafeRequestMiddleware:
    """Add correlation IDs and log only approved request metadata."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex
        request_id_token = _request_id.set(request_id)
        request_started = time.perf_counter()
        status_code = 500
        response_started = False
        raw_path = str(scope.get("path", ""))
        logged_path = raw_path if raw_path in _SAFE_LOG_PATHS else "<unmatched>"

        async def send_with_request_id(message: Message) -> None:
            nonlocal response_started, status_code
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != _REQUEST_ID_HEADER
                ]
                headers.append((_REQUEST_ID_HEADER, request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            try:
                await self.app(scope, receive, send_with_request_id)
            except Exception as exc:
                status_code = 500
                logger.error(
                    "Unhandled request error request_id=%s error_type=%s",
                    request_id,
                    type(exc).__name__,
                )
                if response_started:
                    raise
                response = JSONResponse(
                    status_code=500,
                    content={
                        "detail": {
                            "error": {
                                "code": "INTERNAL_SERVER_ERROR",
                                "message": "Internal server error.",
                            }
                        }
                    },
                )
                await response(scope, receive, send_with_request_id)
        finally:
            duration_ms = (time.perf_counter() - request_started) * 1000
            log_level = (
                logging.DEBUG
                if logged_path in _HEALTH_PATHS and status_code < 400
                else logging.INFO
            )
            logger.log(
                log_level,
                "Request completed request_id=%s method=%s path=%s "
                "status=%s duration_ms=%.2f",
                request_id,
                scope.get("method", "UNKNOWN"),
                logged_path,
                status_code,
                duration_ms,
            )
            _request_id.reset(request_id_token)
