"""Tests for environment-backed configuration safety rules."""

from __future__ import annotations

import pytest

from plom_digit_service.config import Settings
from plom_omr_service.config import OmrSettings


def test_development_allows_empty_token() -> None:
    settings = Settings(environment="development", token="")

    assert settings.environment == "development"
    assert settings.token == ""


def test_production_requires_token() -> None:
    with pytest.raises(RuntimeError, match="PLOM_DIGIT_TOKEN"):
        Settings(environment="production", token="")


def test_production_rejects_whitespace_only_token() -> None:
    with pytest.raises(RuntimeError, match="PLOM_DIGIT_TOKEN"):
        Settings(environment="production", token="   ")


def test_production_allows_configured_token() -> None:
    settings = Settings(environment="production", token="secret")

    assert settings.environment == "production"
    assert settings.token == "secret"


def test_environment_and_token_are_trimmed() -> None:
    settings = Settings(environment=" production ", token=" secret ")

    assert settings.environment == "production"
    assert settings.token == "secret"


def test_invalid_environment_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="PLOM_DIGIT_ENV"):
        Settings(environment="staging", token="secret")


def test_default_max_batch_items_is_sixteen() -> None:
    settings = Settings()

    assert settings.max_batch_items == 16


def test_max_batch_items_must_be_positive() -> None:
    with pytest.raises(RuntimeError, match="PLOM_DIGIT_MAX_BATCH_ITEMS"):
        Settings(max_batch_items=0)


@pytest.mark.parametrize(
    ("field", "environment_name"),
    [
        ("max_image_bytes", "PLOM_DIGIT_MAX_IMAGE_BYTES"),
        ("max_request_bytes", "PLOM_API_MAX_REQUEST_BYTES"),
        ("max_base64_chars", "PLOM_API_MAX_BASE64_CHARS"),
        ("max_batch_image_bytes", "PLOM_API_MAX_BATCH_IMAGE_BYTES"),
        ("max_image_width", "PLOM_API_MAX_IMAGE_WIDTH"),
        ("max_image_height", "PLOM_API_MAX_IMAGE_HEIGHT"),
        ("max_image_pixels", "PLOM_API_MAX_IMAGE_PIXELS"),
        ("max_batch_pixels", "PLOM_API_MAX_BATCH_PIXELS"),
        ("max_concurrent_inference", "PLOM_API_MAX_CONCURRENT_INFERENCE"),
    ],
)
def test_request_integer_limits_must_be_positive(
    field: str, environment_name: str
) -> None:
    with pytest.raises(RuntimeError, match=environment_name):
        Settings(**{field: 0})


def test_request_timeout_must_be_positive() -> None:
    with pytest.raises(RuntimeError, match="PLOM_API_REQUEST_TIMEOUT_SECONDS"):
        Settings(request_timeout_seconds=0)


def test_digit_model_checksum_must_be_sha256() -> None:
    with pytest.raises(RuntimeError, match="PLOM_DIGIT_MODEL_SHA256"):
        Settings(model_sha256="not-a-sha256")


def test_omr_model_checksum_must_be_sha256() -> None:
    with pytest.raises(RuntimeError, match="OMR_MODEL_SHA256"):
        OmrSettings(model_sha256="not-a-sha256")
