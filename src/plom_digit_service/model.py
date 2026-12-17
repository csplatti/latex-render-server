"""ONNX model loading and digit prediction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from plom_model_assets import verify_model_file

from .config import settings
from .image import preprocess_digit_crop


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)


def _verified_model_path() -> Path:
    """Return the checksum-verified local model; runtime downloads are forbidden."""
    model_path = settings.model_cache / settings.model_filename
    return verify_model_file(model_path, settings.model_sha256)


class DigitPredictor:
    """Small wrapper around an ONNX Runtime inference session."""

    def __init__(self) -> None:
        model_path = _verified_model_path()
        self.model_filename = model_path.name
        self.session = ort.InferenceSession(
            str(model_path),
            providers=list(settings.onnx_providers),
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_probabilities(self, image_bytes: bytes) -> list[float]:
        """Return probabilities for classes 0-9 plus blank."""
        tensor = preprocess_digit_crop(image_bytes)
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        logits = np.asarray(output)
        if logits.ndim == 2:
            logits = logits[0]
        if logits.ndim != 1:
            raise RuntimeError(f"Unexpected model output shape: {output.shape}")

        probabilities = _softmax(logits, axis=0).astype(float).tolist()
        if len(probabilities) != 11:
            raise RuntimeError(
                f"Expected 11 model outputs for 0-9 plus blank, got {len(probabilities)}"
            )
        return probabilities


@lru_cache(maxsize=1)
def get_predictor() -> DigitPredictor:
    """Return the lazily-created process-local predictor."""
    return DigitPredictor()
