"""Image decoding and model-input preparation for single digit crops."""

from __future__ import annotations

import base64
import binascii
from io import BytesIO
import warnings

import cv2 as cv
import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_DATA_URL_TYPES = {"image/png", "image/jpeg", "image/jpg"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"


class ImageDecodeError(ValueError):
    """Raised when a request image cannot be decoded."""


class ImageLimitError(ImageDecodeError):
    """Raised when an otherwise valid image exceeds a resource limit."""


def _is_png_or_jpeg(raw: bytes) -> bool:
    """Return whether raw bytes look like a PNG or JPEG file."""
    return raw.startswith(PNG_SIGNATURE) or raw.startswith(JPEG_SIGNATURE)


def decode_base64_image(
    encoded: str,
    *,
    max_bytes: int,
    max_encoded_chars: int | None = None,
) -> bytes:
    """Decode plain base64 or a data URL into image bytes."""
    if max_encoded_chars is not None and len(encoded) > max_encoded_chars:
        raise ImageLimitError(
            f"Base64 image exceeds maximum length of {max_encoded_chars} characters."
        )
    value = encoded.strip()
    if "," in value and value.lower().startswith("data:"):
        header, value = value.split(",", 1)
        media_type = header[5:].split(";", 1)[0].lower()
        if media_type and media_type not in SUPPORTED_DATA_URL_TYPES:
            raise ImageDecodeError("Image must be PNG or JPEG.")
    max_payload_chars = 4 * ((max_bytes + 2) // 3)
    if len(value) > max_payload_chars:
        raise ImageLimitError(f"Image exceeds maximum size of {max_bytes} bytes.")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageDecodeError("Image must be valid base64.") from exc
    if not raw:
        raise ImageDecodeError("Image is empty.")
    if len(raw) > max_bytes:
        raise ImageLimitError(f"Image exceeds maximum size of {max_bytes} bytes.")
    if not _is_png_or_jpeg(raw):
        raise ImageDecodeError("Image must be PNG or JPEG.")
    return raw


def validate_image_dimensions(
    image_bytes: bytes,
    *,
    max_width: int,
    max_height: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Inspect image headers and reject oversized rasters before OpenCV decoding."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(image_bytes)) as image:
                width, height = image.size
                image_format = image.format
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageLimitError(
            "Image dimensions exceed the safe decoding limit."
        ) from exc
    except (OSError, UnidentifiedImageError) as exc:
        raise ImageDecodeError("Could not read PNG or JPEG image dimensions.") from exc

    if image_format not in {"PNG", "JPEG"}:
        raise ImageDecodeError("Image must be PNG or JPEG.")
    if width > max_width:
        raise ImageLimitError(f"Image width exceeds maximum of {max_width} pixels.")
    if height > max_height:
        raise ImageLimitError(f"Image height exceeds maximum of {max_height} pixels.")
    if width * height > max_pixels:
        raise ImageLimitError(f"Image exceeds maximum of {max_pixels:,} pixels.")
    return width, height


def preprocess_digit_crop(image_bytes: bytes) -> np.ndarray:
    """Decode and normalize a Plom-prepared digit crop into ``1x1x28x28``."""
    data = np.frombuffer(image_bytes, dtype=np.uint8)
    gray = cv.imdecode(data, cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise ImageDecodeError("Could not decode PNG or JPEG image.")
    if gray.ndim != 2:
        raise ImageDecodeError(f"Unexpected decoded image shape: {gray.shape}.")
    if min(gray.shape) < 2:
        raise ImageDecodeError("Image is too small.")

    if gray.shape != (28, 28):
        gray = cv.resize(gray, (28, 28), interpolation=cv.INTER_AREA)

    return (gray.astype(np.float32) / 255.0)[None, None, :, :]
