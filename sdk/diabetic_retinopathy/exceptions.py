"""Exceptions raised by the Diabetic Retinopathy SDK.

Catch :class:`DRError` to handle every SDK error, or a subclass for a
specific problem. Messages never include image contents.
"""

from __future__ import annotations


class DRError(Exception):
    """Base class for all SDK errors."""


# --- Setup and model loading -------------------------------------------------

class DependencyError(DRError):
    """A required package (for example PyTorch) is not installed."""


class BackendNotFoundError(DRError):
    """The project's ``src/`` code (model, preprocessing, Grad-CAM) was not found."""


class ModelLoadError(DRError):
    """The checkpoint or calibration file is missing, invalid or unusable."""


# --- Inputs ------------------------------------------------------------------

class InvalidArgumentError(DRError, ValueError):
    """A method argument is invalid (for example a class index outside 0-4)."""


class ImageValidationError(DRError):
    """Base class for problems with an input image."""


class InvalidImagePathError(ImageValidationError):
    """The path is not a usable file path (wrong type, empty, a directory, ...)."""


class ImageNotFoundError(ImageValidationError):
    """The image file does not exist."""


class UnsupportedImageFormatError(ImageValidationError):
    """The file extension or the actual image format is not supported."""


class CorruptedImageError(ImageValidationError):
    """The file is empty, truncated, corrupted or cannot be read as an image."""


class ImageSizeError(ImageValidationError):
    """The file or its pixel dimensions are outside the accepted limits."""


# --- Inference ---------------------------------------------------------------

class InferenceError(DRError):
    """The model failed while processing a valid image (for example out of memory)."""
