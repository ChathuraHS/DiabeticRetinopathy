"""Inference service: wraps the SDK's ``DRClient`` for use by the API.

All model, preprocessing and Grad-CAM logic lives in the SDK (and the project's
``src/`` code behind it). This class only adds loading, locking and response encoding.

Concurrency: ``DRClient`` is not thread-safe and a 6 GB GPU cannot hold several
640x640 Grad-CAM passes at once, so requests run one at a time behind a lock.
Other requests wait in the web server's thread pool. This is simple and
predictable; add worker processes only if measurements show a need.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
from diabetic_retinopathy import DRClient, DRError, ExplanationResult, ModelInfo, PredictionResult
from PIL import Image

from ..config import Settings
from ..logging_config import LOGGER_NAME, log

logger = logging.getLogger(LOGGER_NAME)


def _png_base64(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class InferenceService:
    """Loads the model once at startup and serves predictions."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: DRClient | None = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    # Lifecycle ---------------------------------------------------------
    def load(self) -> None:
        """Load the model. Records ``load_error`` instead of raising, so ``/health`` can report it."""
        settings = self._settings
        try:
            self._client = DRClient(
                model_path=settings.model_path,
                device=settings.device,
                calibration_path=settings.calibration_path,
                tta=settings.tta,
                backend_dir=settings.backend_dir,
            )
            self.load_error = None
            info = self._client.get_model_info()
            log(logger, "Model loaded", model_id=info.model_id, device=info.device, calibrated=info.calibrated)
        except DRError as error:
            self._client = None
            self.load_error = f"{type(error).__name__}: {error}"
            log(logger, "Model could not be loaded", logging.ERROR, error=self.load_error)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    @property
    def is_loaded(self) -> bool:
        return self._client is not None

    # Inference ---------------------------------------------------------
    def info(self) -> ModelInfo:
        assert self._client is not None
        return self._client.get_model_info()

    def predict(self, image_path: Path) -> PredictionResult:
        assert self._client is not None
        with self._lock:
            try:
                return self._client.predict(image_path)
            finally:
                self._release_gpu_memory()

    def explain(self, image_path: Path, target_class: int | None) -> tuple[ExplanationResult, dict[str, Any]]:
        """Run Grad-CAM and encode the images as base64 PNGs."""
        assert self._client is not None
        with self._lock:
            try:
                result = self._client.explain(image_path, target_class=target_class)
            finally:
                self._release_gpu_memory()
        height, width = result.heatmap.shape
        payload = {
            "target_class": result.target_class,
            "width": int(width),
            "height": int(height),
            "heatmap_png_base64": _png_base64((result.heatmap * 255).round().astype(np.uint8)),
            "overlay_png_base64": _png_base64(result.overlay),
            "metadata": result.metadata,
        }
        return result, payload

    def _release_gpu_memory(self) -> None:
        if self._settings.release_gpu_memory and self._client is not None:
            if self._client.get_model_info().device.startswith("cuda"):
                import torch

                torch.cuda.empty_cache()
