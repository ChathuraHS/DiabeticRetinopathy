"""Python SDK for the Diabetic Retinopathy Detection platform.

Educational use only - results are not medical diagnoses.

    from diabetic_retinopathy import DRClient

    client = DRClient(model_path="models/efficientnet_b0/best_model.pth")
    result = client.predict("retina.png")

Importing this package does not import PyTorch; the model code is loaded when
a :class:`DRClient` is created.
"""

from .client import DRClient
from .exceptions import (
    BackendNotFoundError,
    CorruptedImageError,
    DependencyError,
    DRError,
    ImageNotFoundError,
    ImageSizeError,
    ImageValidationError,
    InferenceError,
    InvalidArgumentError,
    InvalidImagePathError,
    ModelLoadError,
    UnsupportedImageFormatError,
)
from .models import ExplanationResult, ModelInfo, PredictionResult
from .utils import SDK_VERSION as __version__
from .validation import SUPPORTED_EXTENSIONS, validate_image_path

__all__ = [
    "DRClient",
    "PredictionResult",
    "ExplanationResult",
    "ModelInfo",
    "validate_image_path",
    "SUPPORTED_EXTENSIONS",
    "DRError",
    "DependencyError",
    "BackendNotFoundError",
    "ModelLoadError",
    "InvalidArgumentError",
    "ImageValidationError",
    "InvalidImagePathError",
    "ImageNotFoundError",
    "UnsupportedImageFormatError",
    "CorruptedImageError",
    "ImageSizeError",
    "InferenceError",
    "__version__",
]
