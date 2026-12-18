"""Environment-backed configuration for the LaTeX service."""

import os
from dataclasses import dataclass, field


def _positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class Settings:
    environment: str = field(
        default_factory=lambda: os.environ.get("PLOM_LATEX_ENV", "development")
    )
    token: str = field(default_factory=lambda: os.environ.get("PLOM_LATEX_TOKEN", ""))
    max_request_bytes: int = field(
        default_factory=lambda: _positive_int("PLOM_API_MAX_REQUEST_BYTES", 262144)
    )
    max_concurrent_inference: int = field(
        default_factory=lambda: _positive_int("PLOM_API_MAX_CONCURRENT_INFERENCE", 2)
    )
    request_timeout_seconds: float = field(
        default_factory=lambda: float(
            os.environ.get("PLOM_API_REQUEST_TIMEOUT_SECONDS", "30")
        )
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "environment", self.environment.strip().lower())
        object.__setattr__(self, "token", self.token.strip())
        if self.max_request_bytes <= 0 or self.max_concurrent_inference <= 0:
            raise ValueError("Request limits must be positive")
        if self.environment not in {"development", "production"}:
            raise ValueError("PLOM_LATEX_ENV must be development or production")
        if self.environment == "production" and not self.token:
            raise ValueError("PLOM_LATEX_TOKEN is required in production")
        if not 0 < self.request_timeout_seconds < float("inf"):
            raise ValueError(
                "PLOM_API_REQUEST_TIMEOUT_SECONDS must be positive and finite"
            )
        if self.environment == "production":
            raise ValueError(
                "Production is disabled until renderer isolation is verified"
            )


settings = Settings()
