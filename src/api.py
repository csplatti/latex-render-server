"""FastAPI application for the LaTeX rendering service."""

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from latex_service.auth import require_token
from latex_service.config import settings
from latex_service.observability import PrivacySafeRequestMiddleware
from latex_service.renderer import texFragmentToPNG
from latex_service.request_limits import RequestProtectionMiddleware

__version__ = "0.1.0.dev0"

app = FastAPI(title="LaTeX Render Server", version=__version__)
app.add_middleware(
    RequestProtectionMiddleware,
    settings_provider=lambda: settings,
    inference_paths=frozenset({"/api/v1/texpng"}),
)
app.add_middleware(PrivacySafeRequestMiddleware)


class TexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fragment: str = Field(max_length=20_000, strict=True)

    @field_validator("fragment")
    @classmethod
    def valid_unicode(cls, value: str) -> str:
        # JSON can encode lone surrogates, which cannot be written as UTF-8.
        if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
            raise ValueError("Invalid Unicode")
        return value


@app.exception_handler(RequestValidationError)
async def validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": "Invalid request"})


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def ready() -> dict[str, str]:
    raise HTTPException(status_code=503, detail="Renderer isolation unverified")


@app.post("/api/v1/texpng", dependencies=[Depends(require_token)])
def render_tex(request: TexRequest) -> Response:
    try:
        timeout = min(25.0, settings.request_timeout_seconds * 0.8)
        valid, value = texFragmentToPNG(request.fragment, timeout=timeout)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=503, detail="Renderer unavailable") from None
    if not valid:
        raise HTTPException(
            status_code=406,
            detail={"code": "RENDER_FAILED", "message": "Rendering failed."},
        )
    return Response(
        content=value, media_type="image/png", headers={"Cache-Control": "no-store"}
    )
