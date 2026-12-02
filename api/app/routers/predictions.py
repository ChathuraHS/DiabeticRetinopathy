"""Prediction and explanation endpoints."""

from __future__ import annotations

from diabetic_retinopathy import PredictionResult
from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from ..config import Settings, get_settings
from ..dependencies import get_inference_service, get_request_id
from ..schemas.prediction import ErrorResponse, ExplanationPayload, ExplanationResponse, PredictionResponse
from ..services.inference_service import InferenceService
from ..services.uploads import stored_upload

router = APIRouter(
    tags=["predictions"],
    responses={
        413: {"model": ErrorResponse, "description": "Upload too large"},
        415: {"model": ErrorResponse, "description": "Not a JPEG or PNG image"},
        422: {"model": ErrorResponse, "description": "Invalid, empty or corrupted image or arguments"},
        503: {"model": ErrorResponse, "description": "Model not loaded"},
    },
)


def _to_response(result: PredictionResult, request_id: str) -> PredictionResponse:
    return PredictionResponse(
        grade=result.grade, grade_name=result.grade_name, score=result.score,
        probabilities=result.probabilities, confidence=result.confidence,
        model_id=result.model_id, model_version=result.model_id.rsplit("-", 1)[-1],
        request_id=request_id, metadata=result.metadata,
    )


@router.post("/predict", response_model=PredictionResponse, summary="Predict the grade of a retinal image")
async def predict(
    file: UploadFile = File(..., description="Retinal image (JPEG or PNG)."),
    service: InferenceService = Depends(get_inference_service),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> PredictionResponse:
    """Upload one image as multipart/form-data (field name ``file``).

    Educational output only. Probabilities are approximate pseudo-probabilities.
    """
    async with stored_upload(file, settings.max_upload_bytes) as path:
        result = await run_in_threadpool(service.predict, path)
    return _to_response(result, request_id)


@router.post("/explain", response_model=ExplanationResponse, summary="Predict and explain with Grad-CAM")
async def explain(
    file: UploadFile = File(..., description="Retinal image (JPEG or PNG)."),
    target_class: int | None = Query(
        None, ge=0, le=4,
        description="Grade 0-4 to explain. Omit to explain the severity score. Needs a calibrated model.",
    ),
    service: InferenceService = Depends(get_inference_service),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> ExplanationResponse:
    """Returns the prediction plus the Grad-CAM heatmap and overlay as base64-encoded PNGs.

    Heatmaps show where model features influenced the output. They are not proof of a lesion.
    """
    async with stored_upload(file, settings.max_upload_bytes) as path:
        result, payload = await run_in_threadpool(service.explain, path, target_class)
    return ExplanationResponse(
        prediction=_to_response(result.prediction, request_id),
        explanation=ExplanationPayload(**payload),
        request_id=request_id,
    )
