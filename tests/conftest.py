"""Shared pytest fixtures for LaTeX service tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from latex_service import auth


@pytest.fixture(autouse=True)
def disable_auth_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ordinary API tests independent of shell auth environment.

    Auth-specific tests can still override this by monkeypatching
    ``latex_service.auth.settings`` to use a non-empty token.
    """
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token=""))
