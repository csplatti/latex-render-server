"""Tests for image decoding and model-boundary preprocessing."""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from plom_digit_service.image import (
    ImageDecodeError,
    ImageLimitError,
    decode_base64_image,
    preprocess_digit_crop,
    validate_image_dimensions,
)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _image_bytes(image: Image.Image, image_format: str) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def test_preprocess_uses_28_by_28_crop_directly() -> None:
    source = np.zeros((28, 28), dtype=np.uint8)
    source[4:24, 10:18] = 255

    tensor = preprocess_digit_crop(_png_bytes(Image.fromarray(source, mode="L")))

    assert tensor.shape == (1, 1, 28, 28)
    np.testing.assert_allclose(tensor[0, 0], source / 255.0)


def test_preprocess_resizes_non_28_by_28_crop() -> None:
    image = Image.new("L", (40, 52), color=128)

    tensor = preprocess_digit_crop(_png_bytes(image))

    assert tensor.shape == (1, 1, 28, 28)
    assert 0.49 < float(tensor.mean()) < 0.51


def test_decode_base64_image_accepts_png_data_url() -> None:
    raw = _png_bytes(Image.new("L", (20, 20), color=255))
    encoded = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    assert decode_base64_image(encoded, max_bytes=1024 * 1024) == raw


def test_decode_base64_image_accepts_jpeg() -> None:
    raw = _image_bytes(Image.new("RGB", (20, 20), color="white"), "JPEG")
    encoded = base64.b64encode(raw).decode("ascii")

    assert decode_base64_image(encoded, max_bytes=1024 * 1024) == raw


def test_decode_base64_image_rejects_wrong_data_url_media_type() -> None:
    raw = _png_bytes(Image.new("L", (20, 20), color=255))
    encoded = "data:image/gif;base64," + base64.b64encode(raw).decode("ascii")

    with pytest.raises(ImageDecodeError, match="Image must be PNG or JPEG"):
        decode_base64_image(encoded, max_bytes=1024 * 1024)


def test_decode_base64_image_rejects_empty_payload() -> None:
    with pytest.raises(ImageDecodeError, match="Image is empty"):
        decode_base64_image("", max_bytes=1024 * 1024)


def test_decode_base64_image_rejects_oversized_payload() -> None:
    raw = _png_bytes(Image.new("L", (20, 20), color=255))
    encoded = base64.b64encode(raw).decode("ascii")

    with pytest.raises(ImageDecodeError, match="Image exceeds maximum size"):
        decode_base64_image(encoded, max_bytes=10)


def test_decode_base64_image_rejects_oversized_encoded_field_before_decode() -> None:
    encoded = "A" * 101

    with pytest.raises(ImageLimitError, match="maximum length of 100 characters"):
        decode_base64_image(
            encoded,
            max_bytes=1024 * 1024,
            max_encoded_chars=100,
        )


def test_validate_image_dimensions_accepts_safe_image() -> None:
    raw = _png_bytes(Image.new("L", (40, 52), color=255))

    dimensions = validate_image_dimensions(
        raw,
        max_width=100,
        max_height=100,
        max_pixels=10_000,
    )

    assert dimensions == (40, 52)


def test_validate_image_dimensions_rejects_excessive_width() -> None:
    raw = _png_bytes(Image.new("L", (101, 10), color=255))

    with pytest.raises(ImageLimitError, match="maximum of 100 pixels"):
        validate_image_dimensions(
            raw,
            max_width=100,
            max_height=100,
            max_pixels=10_000,
        )


def test_validate_image_dimensions_rejects_excessive_pixels() -> None:
    raw = _png_bytes(Image.new("L", (100, 100), color=255))

    with pytest.raises(ImageLimitError, match="maximum of 9,000 pixels"):
        validate_image_dimensions(
            raw,
            max_width=100,
            max_height=100,
            max_pixels=9_000,
        )


def test_preprocess_rejects_tiny_image() -> None:
    raw = _png_bytes(Image.new("L", (1, 1), color=255))

    with pytest.raises(ImageDecodeError, match="Image is too small"):
        preprocess_digit_crop(raw)
