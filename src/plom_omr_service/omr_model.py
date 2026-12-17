"""Checksum-verified OMR model loading and process-local caching."""

from __future__ import annotations

from functools import lru_cache

from plom_model_assets import verify_model_file

from .config import omr_settings
from .omr.infer import OnnxBackend


@lru_cache(maxsize=1)
def get_omr_backend() -> OnnxBackend:
    """Return the lazily-created, process-local OMR inference backend."""
    model_path = omr_settings.model_cache / omr_settings.model_filename
    verify_model_file(model_path, omr_settings.model_sha256)
    return OnnxBackend(model_path)
