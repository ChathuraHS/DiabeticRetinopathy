"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Depends, Request

from .config import Settings, get_settings
from .errors import APIError
from .services.inference_service import InferenceService


def get_inference_service(request: Request) -> InferenceService:
    """The model service created at startup; 503 while the model is not loaded."""
    service: InferenceService | None = getattr(request.app.state, "inference_service", None)
    if service is None or not service.is_loaded:
        raise APIError(503, "model_not_loaded", "The model is not loaded. Check GET /health.")
    return service


def get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


__all__ = ["Settings", "get_settings", "get_inference_service", "get_request_id", "Depends"]
