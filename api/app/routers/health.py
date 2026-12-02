"""Health check."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from ..config import Settings, get_settings
from ..schemas.model import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="API and model status")
def health(request: Request, settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Always answers 200 while the API is running; ``model_loaded`` says whether predictions are possible."""
    service = getattr(request.app.state, "inference_service", None)
    loaded = bool(service and service.is_loaded)
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        version=settings.app_version,
        detail=None if loaded else (service.load_error if service else "Model service not started."),
    )
