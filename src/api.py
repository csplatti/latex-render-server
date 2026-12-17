"""FastAPI routes for Plom ML inference services."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, status

from plom_digit_service.auth import require_token
from plom_digit_service.config import settings
from plom_digit_service.image import (
    ImageDecodeError,
    ImageLimitError,
    decode_base64_image,
    validate_image_dimensions,
)
from plom_digit_service.model import get_predictor
from plom_digit_service.observability import (
    PrivacySafeRequestMiddleware,
    current_request_id,
)
from plom_digit_service.request_limits import RequestProtectionMiddleware
from plom_digit_service.schemas import (
    DIGIT_CLASSES,
    DigitRequest,
    DigitResponse,
    ModelInfo,
    NDigitsRequest,
    NDigitsResponse,
)
from plom_omr_service.config import omr_settings
from plom_omr_service.omr.infer import OnnxBackend, predict_crops
from plom_omr_service.omr_model import get_omr_backend
from plom_omr_service.schemas import (
    OmrInferRequest,
    OmrInferResponse,
    OmrModelInfo,
    OmrPrediction,
)

__version__ = "0.1.5.dev0"

app = FastAPI(title="Lightweight Compute Server", version=__version__)
logger = logging.getLogger("uvicorn.error")

app.add_middleware(
    RequestProtectionMiddleware,
    settings_provider=lambda: settings,
    inference_paths=frozenset({"/v1/digitid/", "/v1/digitid/ndigits/", "/omr/infer"}),
)
app.add_middleware(PrivacySafeRequestMiddleware)


@dataclass(frozen=True)
class _RequestImage:
    content: bytes
    width: int
    height: int


def _error_detail(crop_id: str | None, code: str, message: str) -> dict[str, object]:
    """Build the FastAPI detail payload for request-specific API errors."""
    detail: dict[str, object] = {"error": {"code": code, "message": message}}
    if crop_id:
        detail["crop_id"] = crop_id
    return detail


def _omr_error_detail(
    item_id: str | None, code: str, message: str
) -> dict[str, object]:
    """Build an OMR error payload keyed by the caller's opaque item id."""
    detail: dict[str, object] = {"error": {"code": code, "message": message}}
    if item_id:
        detail["id"] = item_id
    return detail


@app.get("/health/live")
def live() -> dict[str, str]:
    """Return a simple liveness response."""
    return {"status": "ok"}


@app.get("/health/ready")
def ready() -> dict[str, str]:
    """Return readiness after verifying that the predictor can load."""
    try:
        get_predictor()
    except Exception as exc:
        logger.error(
            "Digit readiness failed request_id=%s error_type=%s",
            current_request_id(),
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "code": "MODEL_NOT_READY",
                    "message": "Model is not ready.",
                }
            },
        ) from exc
    return {"status": "ok"}


def _model_info() -> ModelInfo:
    """Return model metadata for API responses."""
    return ModelInfo(
        name="digit-blank-cnn",
        version="v1",
        filename=settings.model_filename,
        revision=settings.model_revision,
        sha256=settings.model_sha256,
    )


def _omr_model_info() -> OmrModelInfo:
    """Return OMR model metadata for API responses."""
    return OmrModelInfo(
        name="omr-checkbox-classifier",
        version="v1",
        filename=omr_settings.model_filename,
        revision=omr_settings.model_revision,
        sha256=omr_settings.model_sha256,
    )


def _decode_request_image(encoded: str) -> _RequestImage:
    """Decode and inspect one request image without expanding its raster."""
    content = decode_base64_image(
        encoded,
        max_bytes=settings.max_image_bytes,
        max_encoded_chars=settings.max_base64_chars,
    )
    width, height = validate_image_dimensions(
        content,
        max_width=settings.max_image_width,
        max_height=settings.max_image_height,
        max_pixels=settings.max_image_pixels,
    )
    return _RequestImage(content=content, width=width, height=height)


def _decode_digit_image(payload: DigitRequest) -> tuple[_RequestImage, float]:
    """Decode a digit image and translate validation errors to the API contract."""
    decode_started = time.perf_counter()
    try:
        image = _decode_request_image(payload.image)
    except ImageLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=_error_detail(payload.crop_id, "IMAGE_TOO_LARGE", str(exc)),
        ) from exc
    except ImageDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_error_detail(payload.crop_id, "INVALID_IMAGE", str(exc)),
        ) from exc
    decode_ms = (time.perf_counter() - decode_started) * 1000
    return image, decode_ms


def _enforce_batch_resource_limits(total_bytes: int, total_pixels: int) -> None:
    """Reject a running batch total that exceeds a resource limit."""
    if total_bytes > settings.max_batch_image_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={
                "error": {
                    "code": "BATCH_BYTES_TOO_LARGE",
                    "message": (
                        f"Batch images total {total_bytes} bytes; maximum is "
                        f"{settings.max_batch_image_bytes}."
                    ),
                }
            },
        )

    if total_pixels > settings.max_batch_pixels:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={
                "error": {
                    "code": "BATCH_PIXELS_TOO_LARGE",
                    "message": (
                        f"Batch images total {total_pixels} pixels; maximum is "
                        f"{settings.max_batch_pixels}."
                    ),
                }
            },
        )


def _predict_one_digit(
    payload: DigitRequest,
    *,
    request_image: _RequestImage | None = None,
    decode_ms: float | None = None,
    log_completion: bool = True,
) -> DigitResponse:
    """Run immediate inference for one cropped digit image."""
    request_started = time.perf_counter()
    if request_image is None:
        request_image, decode_ms = _decode_digit_image(payload)
    assert decode_ms is not None

    try:
        predictor = get_predictor()
    except Exception as exc:
        logger.error(
            "Digit model unavailable request_id=%s error_type=%s",
            current_request_id(),
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_error_detail(
                payload.crop_id,
                "MODEL_NOT_READY",
                "Digit model is not ready.",
            ),
        ) from exc

    try:
        prediction_started = time.perf_counter()
        probabilities = predictor.predict_probabilities(request_image.content)
        prediction_ms = (time.perf_counter() - prediction_started) * 1000
    except ImageDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_error_detail(payload.crop_id, "INVALID_IMAGE", str(exc)),
        ) from exc
    except Exception as exc:
        logger.error(
            "Digit inference failed request_id=%s error_type=%s",
            current_request_id(),
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=_error_detail(
                payload.crop_id,
                "MODEL_INFERENCE_FAILED",
                "Model inference failed.",
            ),
        ) from exc

    prediction_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    prediction = DIGIT_CLASSES[prediction_index]
    confidence = float(probabilities[prediction_index])
    total_ms = (time.perf_counter() - request_started) * 1000
    if log_completion:
        logger.info(
            "Digit inference completed request_id=%s model_revision=%s "
            "batch_items=1 decode_ms=%.2f inference_ms=%.2f total_ms=%.2f",
            current_request_id(),
            settings.model_revision,
            decode_ms,
            prediction_ms,
            total_ms,
        )

    return DigitResponse(
        crop_id=payload.crop_id,
        paper_number=payload.paper_number,
        digit_position=payload.digit_position,
        prediction=prediction,
        prediction_index=prediction_index,
        confidence=confidence,
        probabilities=probabilities,
        model=_model_info(),
    )


@app.post(
    "/v1/digitid/",
    response_model=DigitResponse,
    dependencies=[Depends(require_token)],
)
def predict_digit(payload: DigitRequest) -> DigitResponse:
    """Run immediate inference for one cropped digit image."""
    return _predict_one_digit(payload)


@app.post(
    "/v1/digitid/ndigits/",
    response_model=NDigitsResponse,
    dependencies=[Depends(require_token)],
)
def predict_ndigits(payload: NDigitsRequest) -> NDigitsResponse:
    """Run immediate inference for many cropped digit images."""
    if len(payload.items) > settings.max_batch_items:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={
                "error": {
                    "code": "BATCH_TOO_LARGE",
                    "message": (
                        f"Batch contains {len(payload.items)} items; "
                        f"maximum is {settings.max_batch_items}."
                    ),
                }
            },
        )

    decoded: list[tuple[_RequestImage, float]] = []
    total_bytes = 0
    total_pixels = 0
    for item in payload.items:
        image, decode_ms = _decode_digit_image(item)
        total_bytes += len(image.content)
        total_pixels += image.width * image.height
        _enforce_batch_resource_limits(total_bytes, total_pixels)
        decoded.append((image, decode_ms))

    request_started = time.perf_counter()
    predictions = [
        _predict_one_digit(
            item,
            request_image=image,
            decode_ms=decode_ms,
            log_completion=False,
        )
        for item, (image, decode_ms) in zip(payload.items, decoded)
    ]
    total_ms = (time.perf_counter() - request_started) * 1000
    logger.info(
        "Digit batch inference completed request_id=%s model_revision=%s "
        "batch_items=%s total_ms=%.2f",
        current_request_id(),
        settings.model_revision,
        len(predictions),
        total_ms,
    )
    return NDigitsResponse(predictions=predictions)


# ── OMR checkbox classifier endpoints ─────────────────────────────────────────


@app.get("/omr/health/ready")
def omr_ready() -> dict[str, str]:
    """Return readiness after verifying the OMR model and assets are downloaded."""
    try:
        get_omr_backend()
    except Exception as exc:
        logger.error(
            "OMR readiness failed request_id=%s error_type=%s",
            current_request_id(),
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "code": "OMR_NOT_READY",
                    "message": "OMR model or assets failed to load.",
                }
            },
        ) from exc
    return {"status": "ok"}


def _decode_omr_image(item_id: str, image: str) -> _RequestImage:
    """Decode one OMR request image and preserve its opaque error identifier."""
    try:
        return _decode_request_image(image)
    except ImageLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=_omr_error_detail(item_id, "IMAGE_TOO_LARGE", str(exc)),
        ) from exc
    except ImageDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_omr_error_detail(item_id, "INVALID_IMAGE", str(exc)),
        ) from exc


def _decode_omr_crop(item_id: str, image: _RequestImage) -> np.ndarray:
    """Expand one validated checkbox image into a BGR OpenCV array."""

    arr = np.frombuffer(image.content, np.uint8)
    crop_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if crop_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_omr_error_detail(
                item_id,
                "INVALID_IMAGE",
                "Could not decode image.",
            ),
        )
    return crop_bgr


def _predict_omr_crops(
    backend: OnnxBackend, crops: list[np.ndarray]
) -> list[dict[str, object]]:
    """Run the shared OMR crop classifier."""
    return predict_crops(
        backend,
        crops,
        img_size=omr_settings.img_size,
        mean=omr_settings.img_mean,
        std=omr_settings.img_std,
        threshold=omr_settings.threshold,
        uncertain_margin=omr_settings.uncertain_margin,
        min_confidence=omr_settings.min_confidence,
        batch_size=omr_settings.batch_size,
    )


@app.post(
    "/omr/infer",
    response_model=OmrInferResponse,
    dependencies=[Depends(require_token)],
)
def omr_infer(payload: OmrInferRequest) -> OmrInferResponse:
    """
    Run privacy-preserving OMR inference on pre-cropped checkbox images.

    Each item should include an opaque id and a base64-encoded PNG or JPEG of an
    already-cropped checkbox. Paper, question, page, version, and answer-label
    metadata stay in Plom.
    """
    request_started = time.perf_counter()
    if len(payload.items) > omr_settings.max_batch_items:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={
                "error": {
                    "code": "BATCH_TOO_LARGE",
                    "message": (
                        f"Batch contains {len(payload.items)} items; "
                        f"maximum is {omr_settings.max_batch_items}."
                    ),
                }
            },
        )

    images: list[_RequestImage] = []
    total_bytes = 0
    total_pixels = 0
    for item in payload.items:
        image = _decode_omr_image(item.id, item.image)
        total_bytes += len(image.content)
        total_pixels += image.width * image.height
        _enforce_batch_resource_limits(total_bytes, total_pixels)
        images.append(image)
    crops = [
        _decode_omr_crop(item.id, image) for item, image in zip(payload.items, images)
    ]

    try:
        backend = get_omr_backend()
    except Exception as exc:
        logger.error(
            "OMR model unavailable request_id=%s error_type=%s",
            current_request_id(),
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "code": "OMR_NOT_READY",
                    "message": "OMR model is not ready.",
                }
            },
        ) from exc

    try:
        results = _predict_omr_crops(backend, crops)
    except Exception as exc:
        logger.error(
            "OMR inference failed request_id=%s error_type=%s",
            current_request_id(),
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": {
                    "code": "OMR_INFERENCE_FAILED",
                    "message": "OMR inference failed.",
                }
            },
        ) from exc

    response = OmrInferResponse(
        predictions=[
            OmrPrediction(
                id=item.id,
                marked=bool(result["marked"]),
                prediction=str(result["prediction"]),
                confidence=float(result["confidence"]),
                prob_fill=float(result["prob_fill"]),
                prob_empty=float(result["prob_empty"]),
                fill_ratio=float(result["fill_ratio"]),
                uncertain=bool(result["uncertain"]),
            )
            for item, result in zip(payload.items, results)
        ],
        model=_omr_model_info(),
    )
    total_ms = (time.perf_counter() - request_started) * 1000
    logger.info(
        "OMR inference completed request_id=%s model_revision=%s "
        "batch_items=%s total_ms=%.2f",
        current_request_id(),
        omr_settings.model_revision,
        len(response.predictions),
        total_ms,
    )
    return response
