"""Consistent error responses.

Every error has this JSON shape::

    {"error": {"code": "invalid_image", "message": "...", "request_id": "..."}}
"""

from __future__ import annotations

import logging

from diabetic_retinopathy import (
    CorruptedImageError,
    DRError,
    ImageSizeError,
    ImageValidationError,
    InferenceError,
    InvalidArgumentError,
    UnsupportedImageFormatError,
)
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .logging_config import LOGGER_NAME, log


class APIError(Exception):
    """An error with an HTTP status code and a stable machine-readable code."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code, self.code, self.message = status_code, code, message


def error_response(request: Request, status_code: int, code: str, message: str) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers={"X-Request-ID": request_id},
    )


def _sdk_error_to_api_error(error: DRError) -> APIError:
    if isinstance(error, UnsupportedImageFormatError):
        return APIError(415, "unsupported_media_type", str(error))
    if isinstance(error, ImageSizeError):
        return APIError(422, "invalid_image_size", str(error))
    if isinstance(error, (CorruptedImageError, ImageValidationError)):
        return APIError(422, "invalid_image", str(error))
    if isinstance(error, InvalidArgumentError):
        return APIError(422, "invalid_argument", str(error))
    if isinstance(error, InferenceError):
        return APIError(500, "inference_failed", str(error))
    return APIError(500, "internal_error", "The model could not process the request.")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, error: APIError) -> JSONResponse:
        return error_response(request, error.status_code, error.code, error.message)

    @app.exception_handler(DRError)
    async def handle_sdk_error(request: Request, error: DRError) -> JSONResponse:
        api_error = _sdk_error_to_api_error(error)
        if api_error.status_code >= 500:
            log(logging.getLogger(LOGGER_NAME), "SDK error", logging.ERROR, error_type=type(error).__name__)
        return error_response(request, api_error.status_code, api_error.code, api_error.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        # Report which fields are wrong, but never echo the submitted values.
        fields = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()
        )
        return error_response(request, 422, "validation_error", fields or "Invalid request.")

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        codes = {404: "not_found", 405: "method_not_allowed", 413: "payload_too_large"}
        return error_response(request, error.status_code, codes.get(error.status_code, "http_error"), str(error.detail))
