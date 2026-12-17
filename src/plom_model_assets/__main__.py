"""Provision pinned, checksum-verified model artifacts."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Callable
from uuid import uuid4

from huggingface_hub import hf_hub_download

from plom_digit_service.config import settings
from plom_omr_service.config import omr_settings

from . import ModelArtifact, ModelArtifactError, verify_model_file


DownloadFunction = Callable[..., str]


def provision_model(
    artifact: ModelArtifact,
    model_cache: Path,
    *,
    download: DownloadFunction = hf_hub_download,
) -> Path:
    """Download an exact revision, verify it, then install it atomically."""
    if Path(artifact.filename).name != artifact.filename:
        raise ValueError("Model filename must not contain directory components.")

    destination = model_cache / artifact.filename
    if destination.exists():
        try:
            return verify_model_file(destination, artifact.sha256)
        except ModelArtifactError:
            pass

    model_cache.mkdir(parents=True, exist_ok=True)
    staged = model_cache / f".{artifact.filename}.{uuid4().hex}.tmp"
    try:
        with TemporaryDirectory(prefix="plom-model-download-") as download_dir:
            downloaded = Path(
                download(
                    repo_id=artifact.repo_id,
                    filename=artifact.filename,
                    revision=artifact.revision,
                    local_dir=download_dir,
                )
            )
            verify_model_file(downloaded, artifact.sha256)
            shutil.copyfile(downloaded, staged)
        verify_model_file(staged, artifact.sha256)
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)

    return verify_model_file(destination, artifact.sha256)


def configured_artifacts() -> list[tuple[ModelArtifact, Path]]:
    """Return the configured immutable model artifacts and their destinations."""
    return [
        (
            ModelArtifact(
                repo_id=settings.hf_repo_id,
                filename=settings.model_filename,
                revision=settings.model_revision,
                sha256=settings.model_sha256,
            ),
            settings.model_cache,
        ),
        (
            ModelArtifact(
                repo_id=omr_settings.hf_repo_id,
                filename=omr_settings.model_filename,
                revision=omr_settings.model_revision,
                sha256=omr_settings.model_sha256,
            ),
            omr_settings.model_cache,
        ),
    ]


def main() -> None:
    """Provision all configured models for local use or image construction."""
    for artifact, model_cache in configured_artifacts():
        path = provision_model(artifact, model_cache)
        print(
            f"Provisioned {artifact.repo_id}@{artifact.revision}:"
            f"{artifact.filename} -> {path} ({artifact.sha256})"
        )


if __name__ == "__main__":
    main()
