"""Public client for the Diabetic Retinopathy platform.

Educational use only: results are not medical diagnoses.
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from pathlib import Path
from typing import Any

from .exceptions import InferenceError, ImageValidationError, InvalidArgumentError, ModelLoadError
from .models import ExplanationResult, ModelInfo, PredictionResult
from .utils import SDK_VERSION, Backend, load_backend
from .validation import ValidatedImage, validate_class_index, validate_image_path

logger = logging.getLogger(__name__)  # only logs events, never image paths, pixels or predictions

SUPPORTED_FUNCTIONALITY = (
    "predict",
    "explain (Grad-CAM)",
    "get_model_info",
    "cpu and cuda inference",
    "flip test-time augmentation",
)


class DRClient:
    """Load a trained model once and use it for predictions and explanations.

    Example::

        client = DRClient(model_path="models/efficientnet_b0/best_model.pth")
        result = client.predict("retina.png")
        explanation = client.explain("retina.png")
        info = client.get_model_info()

    The checkpoint must come from ``src/train.py`` and is unpickled with
    ``weights_only=False``, so only load files you created yourself. The client
    is not thread-safe; create one per thread.

    Args:
        model_path: Path to ``best_model.pth``.
        device: ``"auto"`` (CUDA when available), ``"cpu"`` or ``"cuda"``.
        calibration_path: Optional ordinal calibration JSON written by
            ``python src/explain.py calibrate``. If omitted, the SDK looks next to the
            checkpoint and in the project's explainability reports folder. Without a
            matching calibration, probabilities and confidence are ``None``.
        tta: Average four flip views, as the project's evaluation does.
        backend_dir: Directory with the project's ``src`` code. Defaults to
            auto-discovery (see ``DR_SRC_DIR``).

    Raises:
        DependencyError, BackendNotFoundError, ModelLoadError, InvalidArgumentError.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        device: str = "auto",
        calibration_path: str | os.PathLike[str] | None = None,
        tta: bool = True,
        backend_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if not isinstance(model_path, (str, os.PathLike)):
            raise InvalidArgumentError(f"model_path must be a str or path-like, got {type(model_path).__name__}.")
        if device not in ("auto", "cpu", "cuda"):
            raise InvalidArgumentError("device must be 'auto', 'cpu' or 'cuda'.")

        self._backend: Backend = load_backend(backend_dir)
        xai = self._backend.explainability
        self._model_path = Path(model_path).expanduser().resolve()
        self._tta = bool(tta)

        try:
            self._device = xai.resolve_device(None if device == "auto" else device)
            self._model, self._checkpoint = xai.load_trained_model(self._model_path, self._device)
            self._config = xai.load_config()
            self._model_sha = xai.file_sha256(self._model_path)
        except FileNotFoundError as error:
            raise ModelLoadError(f"Checkpoint not found: {self._model_path}") from error
        except RuntimeError as error:  # CUDA unavailable, or the weights do not fit the architecture
            raise ModelLoadError(f"Could not load the model: {error}") from error
        except (KeyError, ValueError, OSError, EOFError) as error:
            raise ModelLoadError(f"Invalid checkpoint {self._model_path.name}: {error}") from error
        except Exception as error:  # unpickling problems raise many exception types
            raise ModelLoadError(f"Could not read checkpoint {self._model_path.name}: {error}") from error

        self._model_name: str = self._checkpoint["model_name"]
        self._class_names: tuple[str, ...] = tuple(self._config["class_names"])
        self._thresholds = xai.checkpoint_thresholds(self._checkpoint)
        self._model_id = f"{self._model_name}-{self._model_sha[:12]}"
        self._temperature = self._load_temperature(calibration_path)
        overrides = self._config.get("target_layer_overrides", {})
        self._target_layer = xai.get_target_layer(self._model, self._model_name, overrides.get(self._model_name))
        self._closed = False
        logger.info("Loaded model %s on %s", self._model_id, self._device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, image_path: str | os.PathLike[str]) -> PredictionResult:
        """Predict the retinopathy grade of one retinal image.

        Args:
            image_path: Path to a ``.jpg``, ``.jpeg`` or ``.png`` fundus image.

        Returns:
            A :class:`PredictionResult` with grade, grade name, probabilities,
            confidence, model identifier and inference metadata.

        Raises:
            ImageValidationError: (or a subclass) if the image is invalid.
            InferenceError: if the model fails on a valid image.
        """
        self._check_open()
        image = validate_image_path(image_path)
        xai = self._backend.explainability
        started = time.perf_counter()
        try:
            _, model_input = xai.load_image_for_explanation(image.path)
            score = xai.predict_score(self._model, model_input, tta=self._tta)
        except Exception as error:
            raise self._inference_error(error, image) from error
        return self._build_prediction(score, image, time.perf_counter() - started)

    def explain(
        self, image_path: str | os.PathLike[str], target_class: int | None = None
    ) -> ExplanationResult:
        """Predict and explain one image with Grad-CAM.

        Args:
            image_path: Path to a ``.jpg``, ``.jpeg`` or ``.png`` fundus image.
            target_class: Grade 0-4 to explain. ``None`` (default) explains the
                severity score itself. Class-specific explanations need a
                validation calibration (see ``calibration_path``).

        Returns:
            An :class:`ExplanationResult` with the prediction, heatmap, overlay and
            metadata. Heatmaps show model attention; they are not proof of a lesion.

        Raises:
            InvalidArgumentError: invalid ``target_class`` or missing calibration.
            ImageValidationError: (or a subclass) if the image is invalid.
            InferenceError: if the model fails on a valid image.
        """
        self._check_open()
        if target_class is not None:
            target_class = validate_class_index(target_class, len(self._class_names))
            if self._temperature is None:
                raise InvalidArgumentError(
                    "Class-specific explanations need an ordinal calibration. "
                    "Run `python src/explain.py calibrate` or pass calibration_path."
                )
        image = validate_image_path(image_path)
        xai = self._backend.explainability
        overlay_settings = self._config["overlay"]
        started = time.perf_counter()
        try:
            explanation = xai.explain_image(
                self._model, image.path, self._target_layer, self._thresholds,
                temperature=self._temperature, target_class=target_class, tta=self._tta,
                alpha=overlay_settings["alpha"], colormap=overlay_settings["colormap"],
            )
        except Exception as error:
            raise self._inference_error(error, image) from error

        prediction = self._build_prediction(explanation.score, image, time.perf_counter() - started)
        return ExplanationResult(
            prediction=prediction,
            heatmap=explanation.heatmap,
            overlay=explanation.overlay,
            image=explanation.display_image,
            target_class=explanation.target_class,
            metadata={
                "method": "Grad-CAM",
                "explained_quantity": explanation.target_description,
                "target_layer": self._target_layer_name(),
                "heatmap_value_range": [0.0, 1.0],
                "overlay_alpha": overlay_settings["alpha"],
                "image_frame": "after retina crop and pad (640x640), before Ben Graham enhancement",
                "limitations": (
                    "Heatmaps show where model features influenced the output. They are coarse "
                    "(about 20x20), not proof of a lesion, and not clinical validation."
                ),
            },
        )

    def get_model_info(self) -> ModelInfo:
        """Describe the loaded model, its input and its preprocessing."""
        self._check_open()
        dataset = self._backend.dataset
        size = int(dataset.IMAGE_SIZE)
        saved = {
            key: self._checkpoint[key]
            for key in ("epoch", "learning_rate", "weight_decay", "dropout", "batch_size")
            if key in self._checkpoint
        }
        for key, name in (("qwk", "validation_qwk_default_thresholds"), ("qwk_tta_tuned", "validation_qwk_tta_tuned")):
            if key in self._checkpoint:
                saved[name] = float(self._checkpoint[key])
        return ModelInfo(
            model_id=self._model_id,
            architecture=self._model_name,
            model_version=self._model_sha[:12],
            task=str(self._checkpoint.get("task", "regression")) + " (ordinal grades 0-4)",
            num_classes=len(self._class_names),
            class_names=self._class_names,
            input_shape=(3, size, size),
            preprocessing={
                "steps": ["crop black borders (crop_retina)", "pad to square and resize (INTER_AREA)",
                          "Ben Graham local-colour subtraction", "ImageNet normalisation"],
                "image_size": size,
                "crop_threshold": 15,
                "ben_graham_sigma": size / 50,
                "normalisation_mean": list(dataset.MEAN),
                "normalisation_std": list(dataset.STD),
                "note": "Training used offline-preprocessed 640x640 JPEGs; the SDK applies the runtime steps directly.",
            },
            decision_thresholds=tuple(self._thresholds),
            calibrated=self._temperature is not None,
            device=str(self._device),
            supported_functionality=SUPPORTED_FUNCTIONALITY,
            training_metadata=saved,
        )

    def close(self) -> None:
        """Release the model and free GPU memory. The client cannot be used afterwards."""
        if self._closed:
            return
        self._closed = True
        del self._model
        if self._device.type == "cuda":
            import torch

            torch.cuda.empty_cache()

    def __enter__(self) -> "DRClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise InvalidArgumentError("This DRClient has been closed.")

    def _target_layer_name(self) -> str:
        return next((name for name, module in self._model.named_modules() if module is self._target_layer), "unknown")

    def _load_temperature(self, calibration_path: str | os.PathLike[str] | None) -> float | None:
        xai = self._backend.explainability
        if calibration_path is not None:
            try:
                return float(xai.load_calibration(calibration_path, self._model_path)["temperature"])
            except (FileNotFoundError, ValueError, KeyError, OSError) as error:
                raise ModelLoadError(f"Invalid calibration file: {error}") from error

        candidates = [
            self._model_path.parent / f"{self._model_name}_ordinal_calibration.json",
            xai.calibration_path(self._config, self._model_name),
        ]
        for candidate in candidates:
            try:
                if candidate.is_file():
                    return float(xai.load_calibration(candidate, self._model_path)["temperature"])
            except (ValueError, KeyError, OSError) as error:
                warnings.warn(f"Ignoring calibration file that does not match this model: {error}", stacklevel=3)
        return None

    def _build_prediction(self, score: float, image: ValidatedImage, seconds: float) -> PredictionResult:
        import numpy as np

        xai = self._backend.explainability
        grade = int(np.digitize(score, self._thresholds))
        probabilities = confidence = None
        if self._temperature is not None:
            values = xai.ordinal_probabilities([score], self._thresholds, self._temperature)[0]
            probabilities = {name: float(p) for name, p in zip(self._class_names, values)}
            confidence = float(values[grade])

        metadata: dict[str, Any] = {
            "sdk_version": SDK_VERSION,
            "device": str(self._device),
            "tta": self._tta,
            "tta_views": 4 if self._tta else 1,
            "decision_thresholds": list(self._thresholds),
            "score_margin": float(xai.threshold_margin([score], self._thresholds)[0]),
            "calibrated": self._temperature is not None,
            "image_width": image.width,
            "image_height": image.height,
            "image_format": image.image_format,
            "inference_seconds": round(seconds, 4),
        }
        if self._temperature is None:
            metadata["probability_note"] = (
                "No validation calibration found, so probabilities and confidence are unavailable."
            )
        else:
            metadata["probability_note"] = (
                "Approximate ordinal pseudo-probabilities from one regression score and a "
                f"validation-fitted temperature ({self._temperature:.3f})."
            )
        return PredictionResult(
            grade=grade, grade_name=self._class_names[grade], score=float(score),
            probabilities=probabilities, confidence=confidence, model_id=self._model_id, metadata=metadata,
        )

    @staticmethod
    def _inference_error(error: Exception, image: ValidatedImage) -> Exception:
        """Map backend failures to SDK errors without leaking image contents."""
        if isinstance(error, (FileNotFoundError, ValueError)) and "read image" in str(error):
            return ImageValidationError(f"Could not decode '{image.path.name}' for the model.")
        if isinstance(error, MemoryError) or "out of memory" in str(error).lower():
            return InferenceError("Out of memory during inference. Try device='cpu' or a smaller input.")
        return InferenceError(f"Inference failed: {type(error).__name__}")
