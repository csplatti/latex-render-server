"""Bearer-token authentication for Plom ML Server endpoints."""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Header, HTTPException, status

from .config import settings


def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
    """Require a bearer token when PLOM_DIGIT_TOKEN is configured."""
    expected = settings.token
    if not expected:
        return

    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
            detail={
                "error": {
                    "code": "MISSING_BEARER_TOKEN",
                    "message": "Missing bearer token.",
                }
            },
        )

    scheme, separator, provided = authorization.partition(" ")
    if scheme.lower() != "bearer" or not separator:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
            detail={
                "error": {
                    "code": "MALFORMED_AUTHORIZATION_HEADER",
                    "message": "Authorization header must use the Bearer scheme.",
                }
            },
        )

    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": {
                    "code": "INVALID_BEARER_TOKEN",
                    "message": "Invalid bearer token.",
                }
            },
        )
