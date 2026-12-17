"""Load both production models and run one deterministic inference through each."""

from __future__ import annotations

from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw

from plom_digit_service.model import get_predictor
from plom_omr_service.config import omr_settings
from plom_omr_service.omr.infer import predict_crops
from plom_omr_service.omr_model import get_omr_backend


def _digit_crop() -> bytes:
    image = Image.new("L", (28, 28), color=255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((7, 3, 20, 24), outline=0, width=3)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _require_probabilities(values: list[float], expected: int, name: str) -> None:
    if len(values) != expected:
        raise RuntimeError(
            f"{name} returned {len(values)} values; expected {expected}."
        )
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
        raise RuntimeError(f"{name} returned invalid probabilities.")


def main() -> None:
    digit = get_predictor()
    digit_probabilities = digit.predict_probabilities(_digit_crop())
    _require_probabilities(digit_probabilities, 11, "Digit model")
    if not math.isclose(sum(digit_probabilities), 1.0, rel_tol=1e-5):
        raise RuntimeError("Digit probabilities do not sum to one.")

    omr = get_omr_backend()
    checkbox_crops = [
        np.full((64, 64, 3), 255, dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.uint8),
    ]
    omr_results = predict_crops(
        omr,
        checkbox_crops,
        img_size=omr_settings.img_size,
        mean=omr_settings.img_mean,
        std=omr_settings.img_std,
        threshold=omr_settings.threshold,
        uncertain_margin=omr_settings.uncertain_margin,
        min_confidence=omr_settings.min_confidence,
        batch_size=omr_settings.batch_size,
    )
    if len(omr_results) != len(checkbox_crops):
        raise RuntimeError("OMR model returned the wrong number of results.")
    for result in omr_results:
        _require_probabilities(
            [float(result["prob_empty"]), float(result["prob_fill"])],
            2,
            "OMR model",
        )
        if not math.isclose(
            float(result["prob_empty"]) + float(result["prob_fill"]),
            1.0,
            rel_tol=1e-5,
        ):
            raise RuntimeError("OMR probabilities do not sum to one.")

    print(
        "Production model smoke test passed: "
        f"digit={digit.model_filename}, omr={omr_settings.model_filename}"
    )


if __name__ == "__main__":
    main()
