"""Model information and grade descriptions."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..config import Settings, get_settings
from ..dependencies import get_inference_service
from ..schemas.model import GradeInfo, GradesResponse, ModelInfoResponse
from ..services.inference_service import InferenceService

router = APIRouter(tags=["model"])

# Names follow the dataset's label categories (and configs/explainability.json).
GRADES = [
    GradeInfo(grade=0, name="No DR", description="Dataset label: no apparent diabetic retinopathy."),
    GradeInfo(grade=1, name="Mild", description="Dataset label: mild non-proliferative category."),
    GradeInfo(grade=2, name="Moderate", description="Dataset label: moderate non-proliferative category."),
    GradeInfo(grade=3, name="Severe", description="Dataset label: severe non-proliferative category."),
    GradeInfo(grade=4, name="Proliferative", description="Dataset label: proliferative category."),
]


@router.get("/model", response_model=ModelInfoResponse, summary="Loaded model information")
def get_model(
    service: InferenceService = Depends(get_inference_service),
    settings: Settings = Depends(get_settings),
) -> ModelInfoResponse:
    """Architecture, version, classes, input size and preprocessing of the loaded model."""
    info = service.info().to_dict()
    info.pop("disclaimer", None)
    return ModelInfoResponse(**info, api_version="v1")


@router.get("/grades", response_model=GradesResponse, summary="The five dataset grades")
def get_grades() -> GradesResponse:
    """Educational descriptions of the five dataset labels. Not clinical guidance."""
    return GradesResponse(grades=GRADES)
