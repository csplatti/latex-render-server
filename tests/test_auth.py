"""Tests for bearer-token authentication."""

from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi import HTTPException

from plom_digit_service import auth


def _enable_auth(monkeypatch: pytest.MonkeyPatch, token: str = "secret") -> None:
    monkeypatch.setattr(auth, "settings", replace(auth.settings, token=token))


def test_auth_disabled_when_token_empty() -> None:
    auth.require_token(None)


def test_missing_authorization_header_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_auth(monkeypatch)

    with pytest.raises(HTTPException) as exc_info:
        auth.require_token(None)

    exc = exc_info.value
    assert exc.status_code == 401
    assert exc.detail["error"]["code"] == "MISSING_BEARER_TOKEN"
    assert exc.detail["error"]["message"] == "Missing bearer token."


def test_malformed_authorization_header_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_auth(monkeypatch)

    with pytest.raises(HTTPException) as exc_info:
        auth.require_token("Basic secret")

    exc = exc_info.value
    assert exc.status_code == 401
    assert exc.detail["error"]["code"] == "MALFORMED_AUTHORIZATION_HEADER"
    assert exc.detail["error"]["message"] == (
        "Authorization header must use the Bearer scheme."
    )


def test_authorization_scheme_is_case_insensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_auth(monkeypatch, token="correct-token")

    auth.require_token("bearer correct-token")


def test_wrong_bearer_token_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_auth(monkeypatch, token="correct-token")

    with pytest.raises(HTTPException) as exc_info:
        auth.require_token("Bearer wrong-token")

    exc = exc_info.value
    assert exc.status_code == 403
    assert exc.detail["error"]["code"] == "INVALID_BEARER_TOKEN"
    assert exc.detail["error"]["message"] == "Invalid bearer token."


def test_correct_bearer_token_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_auth(monkeypatch, token="correct-token")

    auth.require_token("Bearer correct-token")


def test_empty_bearer_token_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_auth(monkeypatch, token="correct-token")

    with pytest.raises(HTTPException) as exc_info:
        auth.require_token("Bearer ")

    exc = exc_info.value
    assert exc.status_code == 403
    assert exc.detail["error"]["code"] == "INVALID_BEARER_TOKEN"
