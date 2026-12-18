"""Tests for ASGI-level request resource protection."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from latex_service.request_limits import RequestProtectionMiddleware


@dataclass(frozen=True)
class Limits:
    """Small request-limit configuration used by middleware tests."""

    max_request_bytes: int = 1024
    max_concurrent_inference: int = 1
    request_timeout_seconds: float = 1.0


def _test_app(limits: Limits, endpoint) -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        RequestProtectionMiddleware,
        settings_provider=lambda: limits,
        inference_paths=frozenset({"/infer"}),
    )
    app.post("/infer")(endpoint)
    return app


def test_rejects_content_length_over_request_limit() -> None:
    async def scenario() -> None:
        async def endpoint(request: Request) -> dict[str, int]:
            return {"size": len(await request.body())}

        app = _test_app(Limits(max_request_bytes=10), endpoint)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/infer", content=b"x" * 11)

        assert response.status_code == 413
        assert response.json()["detail"]["error"]["code"] == "REQUEST_TOO_LARGE"

    asyncio.run(scenario())


def test_rejects_streamed_body_over_request_limit() -> None:
    async def scenario() -> None:
        async def endpoint(request: Request) -> dict[str, int]:
            return {"size": len(await request.body())}

        async def chunks():
            yield b"x" * 6
            yield b"x" * 6

        app = _test_app(Limits(max_request_bytes=10), endpoint)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/infer", content=chunks())

        assert response.status_code == 413
        assert response.json()["detail"]["error"]["code"] == "REQUEST_TOO_LARGE"

    asyncio.run(scenario())


def test_rejects_inference_when_concurrency_limit_is_reached() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def endpoint() -> dict[str, str]:
            started.set()
            await release.wait()
            return {"status": "ok"}

        app = _test_app(Limits(max_concurrent_inference=1), endpoint)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            first_request = asyncio.create_task(client.post("/infer"))
            await asyncio.wait_for(started.wait(), timeout=1)
            busy_response = await client.post("/infer")
            release.set()
            first_response = await first_request

        assert busy_response.status_code == 503
        assert busy_response.headers["Retry-After"] == "1"
        assert busy_response.json()["detail"]["error"]["code"] == "SERVER_BUSY"
        assert first_response.status_code == 200

    asyncio.run(scenario())


def test_returns_timeout_and_holds_slot_until_work_finishes() -> None:
    async def scenario() -> None:
        first_finished = asyncio.Event()
        calls = 0

        async def endpoint() -> dict[str, str]:
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(0.05)
                first_finished.set()
            return {"status": "ok"}

        limits = Limits(max_concurrent_inference=1, request_timeout_seconds=0.01)
        app = _test_app(limits, endpoint)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            timeout_response = await client.post("/infer")
            busy_response = await client.post("/infer")
            await asyncio.wait_for(first_finished.wait(), timeout=1)
            await asyncio.sleep(0)
            recovered_response = await client.post("/infer")

        assert timeout_response.status_code == 504
        assert timeout_response.json()["detail"]["error"]["code"] == ("REQUEST_TIMEOUT")
        assert busy_response.status_code == 503
        assert recovered_response.status_code == 200

    asyncio.run(scenario())


def test_stalled_body_timeout_releases_slot() -> None:
    async def scenario() -> None:
        never = asyncio.Event()
        sent = []
        called = False

        async def endpoint() -> dict[str, str]:
            nonlocal called
            called = True
            return {"status": "ok"}

        middleware = RequestProtectionMiddleware(
            _test_app(Limits(), endpoint),
            settings_provider=lambda: Limits(request_timeout_seconds=0.01),
            inference_paths=frozenset({"/infer"}),
        )

        async def receive():
            await never.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/infer", "headers": []}
        await middleware(scope, receive, send)
        await asyncio.gather(*list(middleware._background_tasks), return_exceptions=True)
        await asyncio.sleep(0)
        assert sent[0]["status"] == 504
        assert middleware._active_inference == 0
        assert not called

    asyncio.run(scenario())
