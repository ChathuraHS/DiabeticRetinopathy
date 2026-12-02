"""Structured result objects returned by the SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DISCLAIMER = (
    "Educational research model - not a medical device and not a diagnosis. "
    "Do not use it to make clinical decisions."
)


@dataclass(frozen=True)
class PredictionResult:
    """Prediction for one retinal image.

    Attributes:
        grade: Predicted grade 0-4.
        grade_name: Name of the grade (for example ``"Moderate"``).
        score: Continuous severity score produced by the regression model.
        probabilities: Approximate ordinal pseudo-probability per grade name, or
            ``None`` when no validation calibration is available. These come from
            one regression score; they are not classifier probabilities.
        confidence: Pseudo-probability of the predicted grade, or ``None``.
        model_id: Identifier of the model (architecture and checkpoint hash).
        metadata: Inference details (device, TTA, thresholds, image size, ...).
        disclaimer: Reminder that this is not a medical diagnosis.
    """

    grade: int
    grade_name: str
    score: float
    probabilities: dict[str, float] | None
    confidence: float | None
    model_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dictionary."""
        return {
            "grade": self.grade,
            "grade_name": self.grade_name,
            "score": self.score,
            "probabilities": None if self.probabilities is None else dict(self.probabilities),
            "confidence": self.confidence,
            "model_id": self.model_id,
            "metadata": dict(self.metadata),
            "disclaimer": self.disclaimer,
        }


@dataclass(frozen=True)
class ExplanationResult:
    """Grad-CAM explanation for one retinal image.

    Attributes:
        prediction: The prediction for the same image.
        heatmap: ``(H, W)`` float32 array in ``[0, 1]``; higher means more influence.
        overlay: ``(H, W, 3)`` uint8 RGB image with the heatmap blended on top.
        image: ``(H, W, 3)`` uint8 RGB image the heatmap is aligned with (after the
            project's retina crop and pad step, before Ben Graham enhancement).
        target_class: Grade explained, or ``None`` for the severity score itself.
        metadata: Method, target layer, explained quantity and limitations.
    """

    prediction: PredictionResult
    heatmap: np.ndarray = field(repr=False)
    overlay: np.ndarray = field(repr=False)
    image: np.ndarray = field(repr=False)
    target_class: int | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dictionary. Image arrays are summarised by shape only."""
        return {
            "prediction": self.prediction.to_dict(),
            "target_class": self.target_class,
            "heatmap_shape": list(self.heatmap.shape),
            "overlay_shape": list(self.overlay.shape),
            "metadata": dict(self.metadata),
        }

    def save_overlay(self, path: str | Path) -> Path:
        """Save the overlay image (PNG or JPEG, chosen by file extension)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.overlay).save(path)
        return path


@dataclass(frozen=True)
class ModelInfo:
    """Description of the loaded model."""

    model_id: str
    architecture: str
    model_version: str
    task: str
    num_classes: int
    class_names: tuple[str, ...]
    input_shape: tuple[int, int, int]
    preprocessing: dict[str, Any]
    decision_thresholds: tuple[float, ...]
    calibrated: bool
    device: str
    supported_functionality: tuple[str, ...]
    training_metadata: dict[str, Any] = field(default_factory=dict)
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dictionary."""
        data = dict(self.__dict__)
        for key in ("class_names", "input_shape", "decision_thresholds", "supported_functionality"):
            data[key] = list(data[key])
        return data
