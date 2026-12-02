"""Pydantic schemas for predictions and explanations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .model import EDUCATIONAL_DISCLAIMER


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    grade: int = Field(ge=0, le=4, description="Predicted grade (0-4).")
    grade_name: str
    score: float = Field(description="Continuous severity score from the regression model.")
    probabilities: dict[str, float] | None = Field(
        description="Approximate ordinal pseudo-probability per grade name, or null without a "
                    "validation calibration. Not classifier probabilities."
    )
    confidence: float | None = Field(description="Pseudo-probability of the predicted grade, or null.")
    model_id: str
    model_version: str
    request_id: str
    metadata: dict[str, Any]
    disclaimer: str = EDUCATIONAL_DISCLAIMER


class ExplanationPayload(BaseModel):
    method: str = "Grad-CAM"
    target_class: int | None = Field(description="Grade explained, or null for the severity score.")
    width: int
    height: int
    heatmap_png_base64: str = Field(description="8-bit grayscale PNG (0-255 = 0.0-1.0), base64 encoded.")
    overlay_png_base64: str = Field(description="RGB PNG with the heatmap blended on the image, base64 encoded.")
    metadata: dict[str, Any]


class ExplanationResponse(BaseModel):
    prediction: PredictionResponse
    explanation: ExplanationPayload
    request_id: str
    disclaimer: str = EDUCATIONAL_DISCLAIMER + " Heatmaps show model attention, not confirmed lesions."


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody
