"""Input validation for retinal image files.

Only needs Pillow, so images can be checked before any model is loaded.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .exceptions import (
    CorruptedImageError,
    ImageNotFoundError,
    ImageSizeError,
    InvalidArgumentError,
    InvalidImagePathError,
    UnsupportedImageFormatError,
)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")  # same formats as scripts/01_audit.py
SUPPORTED_FORMATS = ("JPEG", "PNG")
MAX_FILE_BYTES = 50 * 1024 * 1024
MIN_SIDE_PIXELS = 64
MAX_TOTAL_PIXELS = 100_000_000


@dataclass(frozen=True)
class ValidatedImage:
    """Facts about an image file that passed validation."""

    path: Path
    width: int
    height: int
    image_format: str
    size_bytes: int


def validate_image_path(image_path: str | os.PathLike[str]) -> ValidatedImage:
    """Check that ``image_path`` is a readable JPEG or PNG of acceptable size.

    The file is fully decoded once, so truncated or corrupted files are
    rejected here instead of failing later inside the model.

    Raises:
        InvalidImagePathError: wrong type, empty path or not a regular file.
        ImageNotFoundError: the file does not exist.
        UnsupportedImageFormatError: not a ``.jpg``/``.jpeg``/``.png`` image.
        ImageSizeError: file or image dimensions outside the allowed limits.
        CorruptedImageError: empty, truncated or unreadable file.
    """
    if not isinstance(image_path, (str, os.PathLike)) or isinstance(image_path, bytes):
        raise InvalidImagePathError(
            f"image_path must be a str or path-like object, got {type(image_path).__name__}."
        )
    try:
        path = Path(image_path)
    except (TypeError, ValueError) as error:
        raise InvalidImagePathError("image_path is not a valid path.") from error
    if not str(path).strip() or str(path) == ".":
        raise InvalidImagePathError("image_path is empty.")

    try:
        exists, is_file = path.exists(), path.is_file()
    except (OSError, ValueError) as error:
        raise InvalidImagePathError("image_path is not a valid path.") from error
    if not exists:
        raise ImageNotFoundError(f"Image file not found: {path}")
    if not is_file:
        raise InvalidImagePathError(f"Not a file: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedImageFormatError(
            f"Unsupported extension '{path.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise CorruptedImageError(f"Image file is empty: {path.name}")
    if size_bytes > MAX_FILE_BYTES:
        raise ImageSizeError(f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB: {path.name}")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image_format, (width, height) = image.format, image.size
                if image_format not in SUPPORTED_FORMATS:
                    raise UnsupportedImageFormatError(
                        f"Unsupported image content '{image_format}'. Supported: {', '.join(SUPPORTED_FORMATS)}."
                    )
                if min(width, height) < MIN_SIDE_PIXELS:
                    raise ImageSizeError(
                        f"Image is {width}x{height}; both sides must be at least {MIN_SIDE_PIXELS} pixels."
                    )
                if width * height > MAX_TOTAL_PIXELS:
                    raise ImageSizeError(f"Image has more than {MAX_TOTAL_PIXELS:,} pixels.")
                image.load()  # decodes every pixel, so truncated files fail here
    except (UnsupportedImageFormatError, ImageSizeError):
        raise
    except Image.DecompressionBombError as error:
        raise ImageSizeError("Image has too many pixels.") from error
    except Image.DecompressionBombWarning as error:
        raise ImageSizeError("Image has too many pixels.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as error:
        raise CorruptedImageError(f"Could not read '{path.name}' as an image.") from error

    return ValidatedImage(path, width, height, image_format, size_bytes)


def validate_class_index(target_class: object, num_classes: int = 5) -> int:
    """Return ``target_class`` as an ``int`` between 0 and ``num_classes - 1``."""
    if isinstance(target_class, bool) or not isinstance(target_class, int):
        try:
            import numpy as np

            ok = isinstance(target_class, np.integer)
        except ImportError:  # pragma: no cover
            ok = False
        if not ok or isinstance(target_class, bool):
            raise InvalidArgumentError(
                f"target_class must be an integer, got {type(target_class).__name__}."
            )
    if not 0 <= int(target_class) < num_classes:
        raise InvalidArgumentError(
            f"target_class must be between 0 and {num_classes - 1}, got {target_class}."
        )
    return int(target_class)
