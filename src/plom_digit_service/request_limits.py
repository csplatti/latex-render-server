"""ASGI request resource limits for inference endpoints."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import logging
from threading import Lock
from typing import Protocol

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .observability import current_request_id


logger = logging.getLogger("uvicorn.error")


class RequestLimitSettings(Protocol):
    """Configuration fields consumed by the request protection middleware."""

    max_request_bytes: int
    max_concurrent_inference: int
    request_timeout_seconds: float


class _RequestBodyTooLarge(Exception):
    """Raised while streaming a body that exceeds the configured maximum."""


class RequestProtectionMiddleware:
    """Bound request bodies, inference concurrency, and response time."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        settings_provider: Callable[[], RequestLimitSettings],
        inference_paths: frozenset[str],
    ) -> None:
        self.app = app
        self.settings_provider = settings_provider
        self.inference_paths = inference_paths
        self._counter_lock = Lock()
        self._active_inference = 0
        self._background_tasks: set[asyncio.Task[None]] = set()

    @staticmethod
    def _content_length(scope: Scope) -> int | None:
        for name, value in scope.get("headers", []):
            if name.lower() != b"content-length":
                continue
            try:
                length = int(value)
            except ValueError:
                return None
            return max(length, 0)
        return None

    @staticmethod
    async def _send_error(
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        status_code: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        response = JSONResponse(
            status_code=status_code,
            content={"detail": {"error": {"code": code, "message": message}}},
            headers=headers,
        )
        await response(scope, receive, send)

    def _acquire_inference_slot(self, maximum: int) -> bool:
        with self._counter_lock:
            if self._active_inference >= maximum:
                return False
            self._active_inference += 1
            return True

    def _release_inference_slot(self) -> None:
        with self._counter_lock:
            self._active_inference -= 1

    def _finish_background_task(self, task: asyncio.Task[None]) -> None:
        self._background_tasks.discard(task)
        self._release_inference_slot()
        if task.cancelled():
            return
        try:
            task.result()
        except _RequestBodyTooLarge:
            return
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error(
                "Timed-out inference failed request_id=%s error_type=%s",
                current_request_id(),
                type(exc).__name__,
            )

    def _track_background_task(self, task: asyncio.Task[None]) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._finish_background_task)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limits = self.settings_provider()
        content_length = self._content_length(scope)
        if content_length is not None and content_length > limits.max_request_bytes:
            await self._send_error(
                scope,
                receive,
                send,
                status_code=413,
                code="REQUEST_TOO_LARGE",
                message=(
                    "Request body exceeds maximum size of "
                    f"{limits.max_request_bytes} bytes."
                ),
            )
            return

        received_bytes = 0

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > limits.max_request_bytes:
                    raise _RequestBodyTooLarge
            return message

        is_inference = (
            scope.get("method") == "POST" and scope.get("path") in self.inference_paths
        )
        if not is_inference:
            try:
                await self.app(scope, limited_receive, send)
            except _RequestBodyTooLarge:
                await self._send_error(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    code="REQUEST_TOO_LARGE",
                    message=(
                        "Request body exceeds maximum size of "
                        f"{limits.max_request_bytes} bytes."
                    ),
                )
            return

        if not self._acquire_inference_slot(limits.max_concurrent_inference):
            await self._send_error(
                scope,
                receive,
                send,
                status_code=503,
                code="SERVER_BUSY",
                message="The server is at its inference concurrency limit.",
                headers={"Retry-After": "1"},
            )
            return

        response_started = False
        suppress_response = False
        release_on_exit = True

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if suppress_response:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        task = asyncio.create_task(self.app(scope, limited_receive, guarded_send))
        try:
            try:
                await asyncio.wait_for(
                    asyncio.shield(task), timeout=limits.request_timeout_seconds
                )
            except TimeoutError:
                if task.done() or response_started:
                    await task
                else:
                    suppress_response = True
                    release_on_exit = False
                    self._track_background_task(task)
                    await self._send_error(
                        scope,
                        receive,
                        send,
                        status_code=504,
                        code="REQUEST_TIMEOUT",
                        message=(
                            "Inference exceeded the response timeout of "
                            f"{limits.request_timeout_seconds:g} seconds."
                        ),
                    )
            except asyncio.CancelledError:
                if not task.done():
                    suppress_response = True
                    release_on_exit = False
                    self._track_background_task(task)
                raise
            except _RequestBodyTooLarge:
                await self._send_error(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    code="REQUEST_TOO_LARGE",
                    message=(
                        "Request body exceeds maximum size of "
                        f"{limits.max_request_bytes} bytes."
                    ),
                )
        finally:
            if release_on_exit:
                self._release_inference_slot()
