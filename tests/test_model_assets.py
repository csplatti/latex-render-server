"""Tests for deterministic model artifact provisioning."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from plom_model_assets import ModelArtifact, ModelArtifactError
from plom_model_assets.__main__ import provision_model


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def test_provision_model_downloads_exact_revision_and_installs_atomically() -> None:
    model_bytes = b"known-model"
    artifact = ModelArtifact(
        repo_id="owner/model",
        filename="model.onnx",
        revision="abc123",
        sha256=_sha256(model_bytes),
    )
    calls: list[dict[str, str]] = []

    def fake_download(**kwargs: str) -> str:
        calls.append(kwargs)
        downloaded = Path(kwargs["local_dir"]) / kwargs["filename"]
        downloaded.write_bytes(model_bytes)
        return str(downloaded)

    with TemporaryDirectory() as tmp_dir:
        destination = provision_model(
            artifact,
            Path(tmp_dir),
            download=fake_download,
        )

        assert destination.read_bytes() == model_bytes
        assert len(calls) == 1
        assert calls[0]["repo_id"] == "owner/model"
        assert calls[0]["filename"] == "model.onnx"
        assert calls[0]["revision"] == "abc123"


def test_provision_model_skips_download_for_verified_local_artifact() -> None:
    model_bytes = b"known-model"
    artifact = ModelArtifact(
        repo_id="owner/model",
        filename="model.onnx",
        revision="abc123",
        sha256=_sha256(model_bytes),
    )

    def fail_download(**kwargs: str) -> str:
        raise AssertionError(f"download should not be called: {kwargs}")

    with TemporaryDirectory() as tmp_dir:
        cache = Path(tmp_dir)
        expected = cache / artifact.filename
        expected.write_bytes(model_bytes)

        assert provision_model(artifact, cache, download=fail_download) == expected


def test_provision_model_does_not_replace_with_untrusted_download() -> None:
    artifact = ModelArtifact(
        repo_id="owner/model",
        filename="model.onnx",
        revision="abc123",
        sha256=_sha256(b"expected-model"),
    )

    def fake_download(**kwargs: str) -> str:
        downloaded = Path(kwargs["local_dir"]) / kwargs["filename"]
        downloaded.write_bytes(b"wrong-model")
        return str(downloaded)

    with TemporaryDirectory() as tmp_dir:
        cache = Path(tmp_dir)
        destination = cache / artifact.filename
        destination.write_bytes(b"existing-corrupt-model")

        with pytest.raises(ModelArtifactError, match="checksum mismatch"):
            provision_model(artifact, cache, download=fake_download)

        assert destination.read_bytes() == b"existing-corrupt-model"
