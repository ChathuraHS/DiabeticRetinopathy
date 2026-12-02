"""FastAPI application.

Start it from the ``api/`` directory::

    cd api
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .config import get_settings
from .errors import error_response, register_exception_handlers
from .logging_config import LOGGER_NAME, configure_logging, log, request_id_var
from .routers import health, models, predictions
from .services.inference_service import InferenceService

API_PREFIX = "/api/v1"
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

DESCRIPTION = """
REST API for an **educational** diabetic retinopathy grading model.

**This is not a medical device. Predictions are not diagnoses and must not guide clinical decisions
or treatment.** Probabilities are approximate pseudo-probabilities derived from a regression score,
and Grad-CAM heatmaps show model attention, not confirmed lesions.

Errors always use `{"error": {"code", "message", "request_id"}}`. Send an `X-Request-ID` header to
choose your own request ID; otherwise one is generated and returned in the same header.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup and release it at shutdown."""
    settings = get_settings()
    logger = configure_logging(settings.log_level, settings.json_logs)
    service = InferenceService(settings)
    await run_in_threadpool(service.load)
    app.state.inference_service = service
    if settings.require_model and not service.is_loaded:
        raise RuntimeError(f"Model could not be loaded: {service.load_error}")
    log(logger, "API started", version=settings.app_version, model_loaded=service.is_loaded)
    yield
    service.close()
    log(logger, "API stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Diabetic Retinopathy API (educational)",
        version=settings.app_version,
        description=DESCRIPTION,
        lifespan=lifespan,
    )

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
            expose_headers=["X-Request-ID"],
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Request ID, early upload-size check, timing and one structured log line per request."""
        supplied = request.headers.get("X-Request-ID", "")
        request_id = supplied if REQUEST_ID_PATTERN.match(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        logger = logging.getLogger(LOGGER_NAME)
        started = time.perf_counter()
        try:
            declared = request.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > settings.max_upload_bytes + 64 * 1024:
                response = error_response(
                    request, 413, "payload_too_large", f"Request exceeds the {settings.max_upload_mb} MB upload limit."
                )
            else:
                try:
                    response = await call_next(request)
                except Exception as error:  # last resort; the message is not exposed
                    log(logger, "Unhandled error", logging.ERROR, error_type=type(error).__name__)
                    response = error_response(request, 500, "internal_error", "An unexpected error occurred.")
            response.headers["X-Request-ID"] = request_id
            log(logger, "Request completed", method=request.method, path=request.url.path,
                status=response.status_code, duration_ms=round((time.perf_counter() - started) * 1000, 1))
            return response
        finally:
            request_id_var.reset(token)

    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(models.router, prefix=API_PREFIX)
    app.include_router(predictions.router, prefix=API_PREFIX)

    ui_file = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    async def web_ui() -> FileResponse:
        """Serve the simple educational web UI."""
        return FileResponse(ui_file)

    return app


app = create_app()
