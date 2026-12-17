"""Environment-backed configuration for the OMR service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OmrSettings:
    """Settings read from environment variables at import time."""

    model_cache: Path = Path(os.environ.get("PLOM_MODEL_CACHE", "model_cache"))
    hf_repo_id: str = os.environ.get(
        "OMR_HF_REPO_ID", "hermitkk/omr-checkbox-classifier"
    )
    model_filename: str = os.environ.get("OMR_MODEL_FILENAME", "omr_model.onnx")
    model_revision: str = os.environ.get(
        "OMR_MODEL_REVISION",
        "2de4f663e8799ad2536008ee6e0fc91c5e6e1676",
    )
    model_sha256: str = os.environ.get(
        "OMR_MODEL_SHA256",
        "ada735da9eef990edc82e0c98c0621426b8b85bc35f204e3256f7ea89057e115",
    )

    # Model preprocessing parameters
    img_size: int = int(os.environ.get("OMR_IMG_SIZE", "64"))
    img_mean: float = float(os.environ.get("OMR_IMG_MEAN", "0.5"))
    img_std: float = float(os.environ.get("OMR_IMG_STD", "0.5"))

    # Inference decision thresholds
    threshold: float = float(os.environ.get("OMR_THRESHOLD", "0.5"))
    uncertain_margin: float = float(os.environ.get("OMR_UNCERTAIN_MARGIN", "0.10"))
    min_confidence: float = float(os.environ.get("OMR_MIN_CONFIDENCE", "0.55"))
    batch_size: int = int(os.environ.get("OMR_BATCH_SIZE", "256"))
    max_batch_items: int = int(os.environ.get("OMR_MAX_BATCH_ITEMS", "128"))

    def __post_init__(self) -> None:
        """Validate the immutable model identity."""
        object.__setattr__(self, "model_revision", self.model_revision.strip())
        object.__setattr__(self, "model_sha256", self.model_sha256.strip().lower())
        if not self.model_revision:
            raise RuntimeError("OMR_MODEL_REVISION must not be empty.")
        if len(self.model_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.model_sha256
        ):
            raise RuntimeError(
                "OMR_MODEL_SHA256 must be a 64-character hexadecimal digest."
            )


omr_settings = OmrSettings()
