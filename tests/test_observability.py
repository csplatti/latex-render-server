"""Request logging excludes submitted fragments."""
import logging

from fastapi.testclient import TestClient

import api


def test_request_id_and_redaction(monkeypatch, caplog):
    monkeypatch.setattr(api, "texFragmentToPNG", lambda *a, **kw: (False, "private renderer output"))
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = TestClient(api.app).post("/api/v1/texpng", json={"fragment": "private fragment"})
    assert response.headers["X-Request-ID"]
    assert "private fragment" not in caplog.text
    assert "private renderer output" not in caplog.text
