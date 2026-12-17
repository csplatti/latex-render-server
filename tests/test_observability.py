"""Tests for privacy-safe request correlation and application logging."""

from __future__ import annotations

import base64
from dataclasses import replace
from io import BytesIO
import logging
import re

from fastapi.testclient import TestClient
from PIL import Image

import api
from plom_digit_service import auth


class LoggingPredictor:
    """Predictor with a stable result for log-redaction tests."""

    def predict_probabilities(self, image_bytes: bytes) -> list[float]:
        assert image_bytes
        probabilities = [0.01] * 11
        probabilities[7] = 0.90
        return probabilities


class SensitiveFailurePredictor:
    """Predictor whose exception message must never reach production logs."""

    def predict_probabilities(self, image_bytes: bytes) -> list[float]:
        assert image_bytes
        raise RuntimeError("sensitive-third-party-error-text")


class LoggingOMRBackend:
    """Backend stub for OMR log-redaction tests."""


def _png_base64() -> str:
    image = Image.new("L", (20, 20), color=255)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _log_text(caplog) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


def test_response_has_generated_request_id_and_ignores_caller_value(caplog) -> None:
    client = TestClient(api.app)

    with caplog.at_level(logging.DEBUG, logger="uvicorn.error"):
        response = client.get(
            "/health/live",
            headers={"X-Request-ID": "caller-sensitive-identifier"},
        )

    request_id = response.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert request_id != "caller-sensitive-identifier"
    assert request_id in _log_text(caplog)
    assert "caller-sensitive-identifier" not in _log_text(caplog)


def test_successful_digit_log_excludes_request_and_prediction_data(
    monkeypatch, caplog
) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: LoggingPredictor())
    sensitive_token = "private-bearer-token-91573"
    monkeypatch.setattr(
        auth,
        "settings",
        replace(auth.settings, token=sensitive_token),
    )
    client = TestClient(api.app)
    sensitive_crop_id = "private-student-crop-48291"
    sensitive_paper_number = 918_273_645

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = client.post(
            "/v1/digitid/",
            headers={"Authorization": f"Bearer {sensitive_token}"},
            json={
                "crop_id": sensitive_crop_id,
                "paper_number": sensitive_paper_number,
                "digit_position": 3,
                "image": _png_base64(),
            },
        )

    logs = _log_text(caplog)
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] in logs
    assert "Digit inference completed" in logs
    assert sensitive_crop_id not in logs
    assert str(sensitive_paper_number) not in logs
    assert "prediction=" not in logs
    assert "confidence=" not in logs
    assert sensitive_token not in logs
    assert _png_base64() not in logs


def test_failed_digit_log_excludes_identifier_and_exception_message(
    monkeypatch, caplog
) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: SensitiveFailurePredictor())
    client = TestClient(api.app)
    sensitive_crop_id = "private-failed-crop-73921"

    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        response = client.post(
            "/v1/digitid/",
            json={
                "crop_id": sensitive_crop_id,
                "paper_number": 123_456_789,
                "digit_position": 2,
                "image": _png_base64(),
            },
        )

    logs = _log_text(caplog)
    assert response.status_code == 500
    assert "error_type=RuntimeError" in logs
    assert sensitive_crop_id not in logs
    assert "123456789" not in logs
    assert "sensitive-third-party-error-text" not in logs


def test_omr_log_excludes_opaque_id_and_prediction_data(monkeypatch, caplog) -> None:
    def fake_predict_crops(backend, crops, **kwargs):
        return [
            {
                "marked": True,
                "prediction": "filled",
                "confidence": 0.97,
                "prob_fill": 0.97,
                "prob_empty": 0.03,
                "fill_ratio": 0.40,
                "uncertain": False,
            }
        ]

    monkeypatch.setattr(api, "get_omr_backend", lambda: LoggingOMRBackend())
    monkeypatch.setattr(api, "predict_crops", fake_predict_crops)
    client = TestClient(api.app)
    sensitive_opaque_id = "private-omr-item-58271"

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = client.post(
            "/omr/infer",
            json={"items": [{"id": sensitive_opaque_id, "image": _png_base64()}]},
        )

    logs = _log_text(caplog)
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] in logs
    assert "OMR inference completed" in logs
    assert sensitive_opaque_id not in logs
    assert "prediction=filled" not in logs
    assert "confidence=" not in logs
