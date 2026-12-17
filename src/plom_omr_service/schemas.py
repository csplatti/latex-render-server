"""Pydantic schemas for the OMR service public API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class OmrModelInfo(BaseModel):
    """Model metadata returned with checkbox predictions."""

    name: str
    version: str
    filename: str
    revision: str
    sha256: str


class OmrInferItem(BaseModel):
    """A privacy-preserving checkbox crop request."""

    id: str = Field(min_length=1, max_length=200)
    image: str = Field(
        min_length=1,
        description="Base64-encoded PNG or JPEG of one cropped checkbox.",
    )


class OmrInferRequest(BaseModel):
    """One or more cropped checkbox images to classify."""

    items: list[OmrInferItem] = Field(min_length=1)


class OmrPrediction(BaseModel):
    """One privacy-preserving checkbox prediction."""

    id: str
    marked: bool
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)
    prob_fill: float = Field(ge=0.0, le=1.0)
    prob_empty: float = Field(ge=0.0, le=1.0)
    fill_ratio: float = Field(ge=0.0, le=1.0)
    uncertain: bool


class OmrInferResponse(BaseModel):
    """Batch checkbox predictions returned to the caller."""

    predictions: list[OmrPrediction] = Field(min_length=1)
    model: OmrModelInfo
