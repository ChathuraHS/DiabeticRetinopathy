"""Pydantic schemas for model information, grades and health."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

EDUCATIONAL_DISCLAIMER = (
    "Educational research model - not a medical device and not a diagnosis. "
    "Do not use it to make clinical decisions."
)


class HealthResponse(BaseModel):
    status: str = Field(description="'ok' when the model is loaded, otherwise 'degraded'.")
    model_loaded: bool
    version: str = Field(description="Application version.")
    detail: str | None = Field(default=None, description="Why the model is not loaded, if it is not.")


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    architecture: str
    model_version: str = Field(description="First 12 characters of the checkpoint SHA-256.")
    task: str
    num_classes: int
    class_names: list[str]
    input_shape: list[int] = Field(description="Channels, height, width.")
    preprocessing: dict[str, Any]
    decision_thresholds: list[float]
    calibrated: bool = Field(description="Whether approximate class probabilities are available.")
    device: str
    supported_functionality: list[str]
    training_metadata: dict[str, Any]
    api_version: str
    disclaimer: str = EDUCATIONAL_DISCLAIMER


class GradeInfo(BaseModel):
    grade: int = Field(ge=0, le=4)
    name: str
    description: str


class GradesResponse(BaseModel):
    grades: list[GradeInfo]
    disclaimer: str = (
        "These descriptions summarise the dataset's label categories for educational purposes. "
        "They are not clinical guidance and do not suggest any medical action."
    )
