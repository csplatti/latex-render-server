"""Tests for the synchronous rendering endpoint."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import api
from latex_service import auth

PNG = b"\x89PNG\r\n\x1a\nexample"


def test_render_returns_png(monkeypatch):
    monkeypatch.setattr(api, "texFragmentToPNG", lambda fragment, **kw: (True, PNG))
    response = TestClient(api.app).post("/api/v1/texpng", json={"fragment": "x"})
    assert response.status_code == 200
    assert response.content == PNG
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "payload",
    [{}, {"fragment": 1}, {"fragment": "x" * 20001}, {"fragment": "x", "extra": 1}],
)
def test_invalid_request_is_redacted(payload):
    response = TestClient(api.app).post("/api/v1/texpng", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request"}


def test_maximum_fragment(monkeypatch):
    monkeypatch.setattr(api, "texFragmentToPNG", lambda fragment, **kw: (True, PNG))
    assert (
        TestClient(api.app)
        .post("/api/v1/texpng", json={"fragment": "x" * 20000})
        .status_code
        == 200
    )


def test_renderer_errors_are_generic(monkeypatch):
    monkeypatch.setattr(
        api, "texFragmentToPNG", lambda *a, **kw: (False, "secret details")
    )
    response = TestClient(api.app).post("/api/v1/texpng", json={"fragment": "x"})
    assert response.status_code == 406
    assert "secret details" not in response.text


def test_unavailable_renderer(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("secret details")

    monkeypatch.setattr(api, "texFragmentToPNG", fail)
    response = TestClient(api.app).post("/api/v1/texpng", json={"fragment": "x"})
    assert response.status_code == 503
    assert "secret details" not in response.text


def test_auth_and_health(monkeypatch):
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token="secret"))
    client = TestClient(api.app)
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 503
    assert client.post("/api/v1/texpng", json={"fragment": "x"}).status_code == 401
    monkeypatch.setattr(api, "texFragmentToPNG", lambda *a, **kw: (True, PNG))
    assert (
        client.post(
            "/api/v1/texpng",
            headers={"Authorization": "Bearer secret"},
            json={"fragment": "x"},
        ).status_code
        == 200
    )
    assert client.get("/health/ready").status_code == 503


def test_lone_surrogate_is_rejected():
    response = TestClient(api.app).post(
        "/api/v1/texpng",
        content=b'{"fragment":"\\ud800"}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request"}


def test_streamed_oversized_body_returns_413(monkeypatch):
    import asyncio

    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(api, "settings", replace(api.settings, max_request_bytes=20))

    async def scenario():
        async def chunks():
            yield b'{"fragment":"'
            yield b"x" * 20
            yield b'"}'

        async with AsyncClient(
            transport=ASGITransport(app=api.app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/v1/texpng",
                content=chunks(),
                headers={"content-type": "application/json"},
            )
        assert response.status_code == 413
        assert response.json()["detail"]["error"]["code"] == "REQUEST_TOO_LARGE"

    asyncio.run(scenario())
