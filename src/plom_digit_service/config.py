"""Environment-backed service configuration."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    return float(value)


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = os.environ.get(name)
    if not value:
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Settings read from environment variables at import time."""

    environment: str = os.environ.get("PLOM_DIGIT_ENV", "development")
    token: str = os.environ.get("PLOM_DIGIT_TOKEN", "")
    model_cache: Path = Path(os.environ.get("PLOM_MODEL_CACHE", "model_cache"))
    model_filename: str = os.environ.get(
        "PLOM_DIGIT_MODEL_FILENAME", "mnist_emnist_blank_cnn_v1.onnx"
    )
    hf_repo_id: str = os.environ.get(
        "PLOM_DIGIT_HF_REPO_ID", "deepshah23/digit-blank-classifier-cnn"
    )
    model_revision: str = os.environ.get(
        "PLOM_DIGIT_MODEL_REVISION",
        "c0a7ecbbcc54210fa7d43b4c607a29fff29d6123",
    )
    model_sha256: str = os.environ.get(
        "PLOM_DIGIT_MODEL_SHA256",
        "c715ca1b26e16bb58cc6937c501730cddfd526fbd92fd50e9cf41a666123f4b8",
    )
    max_image_bytes: int = _env_int("PLOM_DIGIT_MAX_IMAGE_BYTES", 1024 * 1024)
    max_batch_items: int = _env_int("PLOM_DIGIT_MAX_BATCH_ITEMS", 16)
    max_request_bytes: int = _env_int("PLOM_API_MAX_REQUEST_BYTES", 16 * 1024 * 1024)
    max_base64_chars: int = _env_int("PLOM_API_MAX_BASE64_CHARS", 1_400_000)
    max_batch_image_bytes: int = _env_int(
        "PLOM_API_MAX_BATCH_IMAGE_BYTES", 8 * 1024 * 1024
    )
    max_image_width: int = _env_int("PLOM_API_MAX_IMAGE_WIDTH", 4096)
    max_image_height: int = _env_int("PLOM_API_MAX_IMAGE_HEIGHT", 4096)
    max_image_pixels: int = _env_int("PLOM_API_MAX_IMAGE_PIXELS", 4 * 1024 * 1024)
    max_batch_pixels: int = _env_int("PLOM_API_MAX_BATCH_PIXELS", 16 * 1024 * 1024)
    max_concurrent_inference: int = _env_int("PLOM_API_MAX_CONCURRENT_INFERENCE", 2)
    request_timeout_seconds: float = _env_float(
        "PLOM_API_REQUEST_TIMEOUT_SECONDS", 30.0
    )
    onnx_providers: tuple[str, ...] = _env_list(
        "PLOM_DIGIT_ONNX_PROVIDERS", ("CPUExecutionProvider",)
    )

    def __post_init__(self) -> None:
        """Validate deployment safety settings."""
        object.__setattr__(self, "environment", self.environment.strip().lower())
        object.__setattr__(self, "token", self.token.strip())
        object.__setattr__(self, "model_revision", self.model_revision.strip())
        object.__setattr__(self, "model_sha256", self.model_sha256.strip().lower())
        if self.environment not in {"development", "production"}:
            raise RuntimeError(
                "PLOM_DIGIT_ENV must be either 'development' or 'production'."
            )
        if self.environment == "production" and not self.token:
            raise RuntimeError(
                "PLOM_DIGIT_TOKEN must be configured when PLOM_DIGIT_ENV=production."
            )
        positive_integer_settings = {
            "PLOM_DIGIT_MAX_IMAGE_BYTES": self.max_image_bytes,
            "PLOM_DIGIT_MAX_BATCH_ITEMS": self.max_batch_items,
            "PLOM_API_MAX_REQUEST_BYTES": self.max_request_bytes,
            "PLOM_API_MAX_BASE64_CHARS": self.max_base64_chars,
            "PLOM_API_MAX_BATCH_IMAGE_BYTES": self.max_batch_image_bytes,
            "PLOM_API_MAX_IMAGE_WIDTH": self.max_image_width,
            "PLOM_API_MAX_IMAGE_HEIGHT": self.max_image_height,
            "PLOM_API_MAX_IMAGE_PIXELS": self.max_image_pixels,
            "PLOM_API_MAX_BATCH_PIXELS": self.max_batch_pixels,
            "PLOM_API_MAX_CONCURRENT_INFERENCE": self.max_concurrent_inference,
        }
        for name, value in positive_integer_settings.items():
            if value < 1:
                raise RuntimeError(f"{name} must be at least 1.")
        if self.request_timeout_seconds <= 0:
            raise RuntimeError("PLOM_API_REQUEST_TIMEOUT_SECONDS must be positive.")
        if not self.model_revision:
            raise RuntimeError("PLOM_DIGIT_MODEL_REVISION must not be empty.")
        if len(self.model_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.model_sha256
        ):
            raise RuntimeError(
                "PLOM_DIGIT_MODEL_SHA256 must be a 64-character hexadecimal digest."
            )


settings = Settings()
