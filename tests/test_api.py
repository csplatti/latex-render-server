"""Tests for the synchronous Plom ML Server API."""

from __future__ import annotations

import base64
from dataclasses import replace
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest

import api
from plom_digit_service import auth


class FakePredictor:
    """Predictor stub that avoids loading the real ONNX model in API tests."""

    def predict_probabilities(self, image_bytes: bytes) -> list[float]:
        assert image_bytes
        probabilities = [0.01] * 11
        probabilities[10] = 0.90
        return probabilities


class FivePredictor:
    """Predictor stub with a known non-blank argmax."""

    def predict_probabilities(self, image_bytes: bytes) -> list[float]:
        assert image_bytes
        probabilities = [0.02] * 11
        probabilities[5] = 0.80
        return probabilities


class FailingPredictor:
    """Predictor stub that simulates model inference failure."""

    def predict_probabilities(self, image_bytes: bytes) -> list[float]:
        assert image_bytes
        raise RuntimeError("boom")


class ReadyPredictor:
    """Predictor stub used by readiness tests."""


class ReadyOMRBackend:
    """Backend stub used by OMR readiness and prediction tests."""


class FailsOnThirdPredictor:
    """Predictor stub that fails on the third inference call."""

    def __init__(self) -> None:
        self.calls = 0

    def predict_probabilities(self, image_bytes: bytes) -> list[float]:
        assert image_bytes
        self.calls += 1
        if self.calls == 3:
            raise RuntimeError("boom")
        return FakePredictor().predict_probabilities(image_bytes)


def _png_base64() -> str:
    image = Image.new("L", (20, 20), color=255)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_health_live() -> None:
    client = TestClient(api.app)
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_ready_loads_predictor(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: ReadyPredictor())
    client = TestClient(api.app)
    response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_endpoints_do_not_require_auth(monkeypatch) -> None:
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token="secret"))
    monkeypatch.setattr(api, "get_predictor", lambda: ReadyPredictor())
    client = TestClient(api.app)

    response = client.get("/health/live")
    assert response.status_code == 200

    response = client.get("/health/ready")
    assert response.status_code == 200


def test_health_ready_reports_model_load_failure(monkeypatch) -> None:
    def fail_to_load():
        raise RuntimeError("boom")

    monkeypatch.setattr(api, "get_predictor", fail_to_load)
    client = TestClient(api.app)

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["detail"]["error"]["code"] == "MODEL_NOT_READY"


def test_mcq_checkboxes_ready_loads_omr_backend(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_omr_backend", lambda: ReadyOMRBackend())
    client = TestClient(api.app)

    response = client.get("/omr/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_digit_returns_blank_class(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["crop_id"] == "paper17-pos3"
    assert data["paper_number"] == 17
    assert data["digit_position"] == 3
    assert data["prediction"] == "blank"
    assert data["prediction_index"] == 10
    assert data["classes"][10] == "blank"
    assert len(data["probabilities"]) == 11


def test_predict_digit_uses_argmax_for_prediction(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: FivePredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos5",
            "paper_number": 17,
            "digit_position": 5,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "5"
    assert data["prediction_index"] == 5
    assert data["confidence"] == 0.80


def test_predict_digit_accepts_correct_bearer_token(monkeypatch) -> None:
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token="secret"))
    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        headers={"Authorization": "Bearer secret"},
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "blank"


def test_predict_digit_missing_bearer_token_rejected(monkeypatch) -> None:
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token="secret"))
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"]["error"]["code"] == "MISSING_BEARER_TOKEN"


def test_predict_digit_malformed_auth_header_rejected(monkeypatch) -> None:
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token="secret"))
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        headers={"Authorization": "Basic secret"},
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"]["error"]["code"] == (
        "MALFORMED_AUTHORIZATION_HEADER"
    )


def test_predict_digit_wrong_bearer_token_rejected(monkeypatch) -> None:
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token="secret"))
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        headers={"Authorization": "Bearer wrong"},
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"]["error"]["code"] == "INVALID_BEARER_TOKEN"


def test_predict_ndigits_returns_predictions_in_request_order(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/ndigits/",
        json={
            "items": [
                {
                    "crop_id": "paper17-pos1",
                    "paper_number": 17,
                    "digit_position": 1,
                    "image": _png_base64(),
                },
                {
                    "crop_id": "paper17-pos2",
                    "paper_number": 17,
                    "digit_position": 2,
                    "image": _png_base64(),
                },
                {
                    "crop_id": "paper21-pos1",
                    "paper_number": 21,
                    "digit_position": 1,
                    "image": _png_base64(),
                },
            ]
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert [item["crop_id"] for item in data["predictions"]] == [
        "paper17-pos1",
        "paper17-pos2",
        "paper21-pos1",
    ]
    assert [item["paper_number"] for item in data["predictions"]] == [17, 17, 21]
    assert [item["digit_position"] for item in data["predictions"]] == [1, 2, 1]
    assert all(item["prediction"] == "blank" for item in data["predictions"])
    assert all(len(item["probabilities"]) == 11 for item in data["predictions"])


def test_predict_ndigits_invalid_image_includes_item_crop_id(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/ndigits/",
        json={
            "items": [
                {
                    "crop_id": "paper17-pos1",
                    "paper_number": 17,
                    "digit_position": 1,
                    "image": _png_base64(),
                },
                {
                    "crop_id": "paper17-pos2",
                    "paper_number": 17,
                    "digit_position": 2,
                    "image": "not-base64",
                },
            ]
        },
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["crop_id"] == "paper17-pos2"
    assert detail["error"]["code"] == "INVALID_IMAGE"


def test_predict_ndigits_empty_items_rejected() -> None:
    client = TestClient(api.app)

    response = client.post("/v1/digitid/ndigits/", json={"items": []})

    assert response.status_code == 422


def test_predict_ndigits_rejects_batches_over_configured_limit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_batch_items=2),
    )
    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/ndigits/",
        json={
            "items": [
                {
                    "crop_id": f"paper17-pos{position}",
                    "paper_number": 17,
                    "digit_position": position,
                    "image": _png_base64(),
                }
                for position in range(1, 4)
            ]
        },
    )

    assert response.status_code == 413
    detail = response.json()["detail"]
    assert detail["error"]["code"] == "BATCH_TOO_LARGE"
    assert detail["error"]["message"] == "Batch contains 3 items; maximum is 2."


def test_predict_digit_rejects_image_over_decoded_byte_limit(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_image_bytes=10),
    )
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 413
    detail = response.json()["detail"]
    assert detail["crop_id"] == "paper17-pos3"
    assert detail["error"]["code"] == "IMAGE_TOO_LARGE"


def test_predict_digit_rejects_image_over_base64_field_limit(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_base64_chars=10),
    )
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"]["error"]["code"] == "IMAGE_TOO_LARGE"


def test_predict_digit_rejects_image_over_dimension_limit(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_image_width=10),
    )
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"]["error"]["code"] == "IMAGE_TOO_LARGE"


def test_predict_ndigits_rejects_excessive_total_image_bytes(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_batch_image_bytes=1),
    )
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/ndigits/",
        json={
            "items": [
                {
                    "crop_id": "paper17-pos1",
                    "paper_number": 17,
                    "digit_position": 1,
                    "image": _png_base64(),
                }
            ]
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"]["error"]["code"] == "BATCH_BYTES_TOO_LARGE"


def test_predict_ndigits_rejects_excessive_total_pixels(monkeypatch) -> None:
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_batch_pixels=399),
    )
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/ndigits/",
        json={
            "items": [
                {
                    "crop_id": "paper17-pos1",
                    "paper_number": 17,
                    "digit_position": 1,
                    "image": _png_base64(),
                }
            ]
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"]["error"]["code"] == "BATCH_PIXELS_TOO_LARGE"


def test_predict_ndigits_model_failure_includes_failed_item_crop_id(
    monkeypatch,
) -> None:
    predictor = FailsOnThirdPredictor()
    monkeypatch.setattr(api, "get_predictor", lambda: predictor)
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/ndigits/",
        json={
            "items": [
                {
                    "crop_id": "paper17-pos1",
                    "paper_number": 17,
                    "digit_position": 1,
                    "image": _png_base64(),
                },
                {
                    "crop_id": "paper17-pos2",
                    "paper_number": 17,
                    "digit_position": 2,
                    "image": _png_base64(),
                },
                {
                    "crop_id": "paper17-pos3",
                    "paper_number": 17,
                    "digit_position": 3,
                    "image": _png_base64(),
                },
            ]
        },
    )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["crop_id"] == "paper17-pos3"
    assert detail["error"]["code"] == "MODEL_INFERENCE_FAILED"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "crop_id": "",
            "paper_number": 17,
            "digit_position": 3,
            "image": "anything",
        },
        {
            "crop_id": "paper17-pos3",
            "paper_number": 0,
            "digit_position": 3,
            "image": "anything",
        },
        {
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 0,
            "image": "anything",
        },
        {
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
        },
    ],
)
def test_predict_digit_schema_validation_rejects_bad_request(payload) -> None:
    client = TestClient(api.app)

    response = client.post("/v1/digitid/", json=payload)

    assert response.status_code == 422


def test_predict_ndigits_schema_validation_rejects_bad_item() -> None:
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/ndigits/",
        json={
            "items": [
                {
                    "crop_id": "paper17-pos1",
                    "paper_number": 17,
                    "digit_position": 1,
                    "image": _png_base64(),
                },
                {
                    "crop_id": "",
                    "paper_number": 17,
                    "digit_position": 2,
                    "image": _png_base64(),
                },
            ]
        },
    )

    assert response.status_code == 422


def test_invalid_image_includes_crop_id(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": "not-base64",
        },
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["crop_id"] == "paper17-pos3"
    assert detail["error"]["code"] == "INVALID_IMAGE"


def test_model_failure_includes_crop_id(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: FailingPredictor())
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["crop_id"] == "paper17-pos3"
    assert detail["error"]["code"] == "MODEL_INFERENCE_FAILED"
    assert detail["error"]["message"] == "Model inference failed."


def test_digit_model_unavailable_returns_service_specific_503(monkeypatch) -> None:
    def fail_to_load():
        raise RuntimeError("digit model missing")

    monkeypatch.setattr(api, "get_predictor", fail_to_load)
    client = TestClient(api.app)

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": _png_base64(),
        },
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["crop_id"] == "paper17-pos3"
    assert detail["error"]["code"] == "MODEL_NOT_READY"
    assert detail["error"]["message"] == "Digit model is not ready."


def test_predict_mcq_checkboxes_uses_opaque_ids(monkeypatch) -> None:
    captured_payload = {}

    def fake_predict_crops(backend, crops, **kwargs):
        captured_payload["backend"] = backend
        captured_payload["crop_count"] = len(crops)
        return [
            {
                "marked": False,
                "prediction": "empty",
                "confidence": 0.72,
                "prob_fill": 0.18,
                "prob_empty": 0.82,
                "fill_ratio": 0.03,
                "uncertain": False,
            },
            {
                "marked": True,
                "prediction": "filled",
                "confidence": 0.81,
                "prob_fill": 0.91,
                "prob_empty": 0.09,
                "fill_ratio": 0.34,
                "uncertain": False,
            },
        ]

    monkeypatch.setattr(api, "get_omr_backend", lambda: ReadyOMRBackend())
    monkeypatch.setattr(api, "predict_crops", fake_predict_crops)
    client = TestClient(api.app)

    response = client.post(
        "/omr/infer",
        json={
            "items": [
                {"id": "opaque-0", "image": _png_base64()},
                {"id": "opaque-1", "image": _png_base64()},
            ]
        },
    )

    assert response.status_code == 200
    assert captured_payload["crop_count"] == 2
    data = response.json()
    assert data["model"]["name"] == "omr-checkbox-classifier"
    assert [item["id"] for item in data["predictions"]] == [
        "opaque-0",
        "opaque-1",
    ]
    assert [item["marked"] for item in data["predictions"]] == [False, True]
    for prediction in data["predictions"]:
        assert "paper_number" not in prediction
        assert "question_index" not in prediction
        assert "page_number" not in prediction
        assert "version" not in prediction
        assert "label" not in prediction


def test_omr_model_unavailable_returns_service_specific_503(monkeypatch) -> None:
    def fail_to_load():
        raise RuntimeError("OMR model missing")

    monkeypatch.setattr(api, "get_omr_backend", fail_to_load)
    client = TestClient(api.app)

    response = client.post(
        "/omr/infer",
        json={"items": [{"id": "opaque-0", "image": _png_base64()}]},
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["error"]["code"] == "OMR_NOT_READY"
    assert detail["error"]["message"] == "OMR model is not ready."


def test_predict_mcq_checkboxes_invalid_image_includes_opaque_id(
    monkeypatch,
) -> None:
    monkeypatch.setattr(api, "get_omr_backend", lambda: ReadyOMRBackend())
    client = TestClient(api.app)

    response = client.post(
        "/omr/infer",
        json={"items": [{"id": "opaque-0", "image": "not-base64"}]},
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["id"] == "opaque-0"
    assert detail["error"]["code"] == "INVALID_IMAGE"
    assert "paper_number" not in detail


def test_predict_mcq_checkboxes_rejects_batches_over_configured_limit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        api,
        "omr_settings",
        replace(api.omr_settings, max_batch_items=1),
    )
    monkeypatch.setattr(api, "get_omr_backend", lambda: ReadyOMRBackend())
    client = TestClient(api.app)

    response = client.post(
        "/omr/infer",
        json={
            "items": [
                {"id": "opaque-0", "image": _png_base64()},
                {"id": "opaque-1", "image": _png_base64()},
            ]
        },
    )

    assert response.status_code == 413
    detail = response.json()["detail"]
    assert detail["error"]["code"] == "BATCH_TOO_LARGE"
    assert detail["error"]["message"] == "Batch contains 2 items; maximum is 1."


def test_predict_mcq_checkboxes_rejects_excessive_total_image_bytes(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, max_batch_image_bytes=1),
    )
    client = TestClient(api.app)

    response = client.post(
        "/omr/infer",
        json={"items": [{"id": "opaque-0", "image": _png_base64()}]},
    )

    assert response.status_code == 413
    detail = response.json()["detail"]
    assert detail["error"]["code"] == "BATCH_BYTES_TOO_LARGE"


def test_gif_image_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor())
    client = TestClient(api.app)
    image = Image.new("L", (20, 20), color=255)
    buffer = BytesIO()
    image.save(buffer, format="GIF")

    response = client.post(
        "/v1/digitid/",
        json={
            "crop_id": "paper17-pos3",
            "paper_number": 17,
            "digit_position": 3,
            "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
        },
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["crop_id"] == "paper17-pos3"
    assert detail["error"]["code"] == "INVALID_IMAGE"
    assert detail["error"]["message"] == "Image must be PNG or JPEG."
