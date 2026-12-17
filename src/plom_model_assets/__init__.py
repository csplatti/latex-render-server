"""Immutable model artifact definitions and verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
from pathlib import Path


class ModelArtifactError(RuntimeError):
    """Raised when a required model artifact is missing or untrusted."""


@dataclass(frozen=True)
class ModelArtifact:
    """Identity of one immutable model artifact."""

    repo_id: str
    filename: str
    revision: str
    sha256: str


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest for a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_file(path: Path, expected_sha256: str) -> Path:
    """Require a local model file with exactly the expected SHA-256 digest."""
    if not path.is_file():
        raise ModelArtifactError(
            f"Required model artifact is missing: {path}. "
            "Provision pinned models before starting the service."
        )

    actual_sha256 = sha256_file(path)
    if not hmac.compare_digest(actual_sha256, expected_sha256.lower()):
        raise ModelArtifactError(
            f"Model artifact checksum mismatch for {path}: "
            f"expected {expected_sha256.lower()}, got {actual_sha256}."
        )
    return path
