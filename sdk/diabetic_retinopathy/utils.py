"""Helpers for locating and importing the project's model code.

The SDK does not copy the model, preprocessing or Grad-CAM code. It imports
the project's ``src/`` modules (``explainability``, ``dataset``, ``train``)
the first time a :class:`~diabetic_retinopathy.client.DRClient` is created.
Importing the SDK itself does not import PyTorch.
"""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from .exceptions import BackendNotFoundError, DependencyError

SDK_VERSION = "0.1.0"
BACKEND_ENV_VAR = "DR_SRC_DIR"
REQUIRED_BACKEND_FILES = ("train.py", "dataset.py", "explainability.py")


@dataclass(frozen=True)
class Backend:
    """The imported project modules."""

    src_dir: Path
    explainability: ModuleType
    dataset: ModuleType


def _is_backend_dir(path: Path) -> bool:
    return all((path / name).is_file() for name in REQUIRED_BACKEND_FILES)


def find_backend_dir(backend_dir: str | os.PathLike[str] | None = None) -> Path:
    """Find the directory that contains the project's ``src`` modules.

    Search order: the ``backend_dir`` argument, the ``DR_SRC_DIR`` environment
    variable, the repository ``src/`` next to ``sdk/`` (editable install), and
    ``./src`` in the current directory.
    """
    if backend_dir is not None:
        candidate = Path(backend_dir).expanduser().resolve()
        if not _is_backend_dir(candidate):
            raise BackendNotFoundError(
                f"{candidate} does not contain {', '.join(REQUIRED_BACKEND_FILES)}."
            )
        return candidate

    candidates = []
    if os.environ.get(BACKEND_ENV_VAR):
        candidates.append(Path(os.environ[BACKEND_ENV_VAR]))
    candidates.append(Path(__file__).resolve().parents[2] / "src")
    candidates.append(Path.cwd() / "src")
    for candidate in candidates:
        if _is_backend_dir(candidate.expanduser().resolve()):
            return candidate.expanduser().resolve()

    raise BackendNotFoundError(
        "Could not find the project's src/ directory. Pass backend_dir=... to DRClient "
        f"or set the {BACKEND_ENV_VAR} environment variable."
    )


def load_backend(backend_dir: str | os.PathLike[str] | None = None) -> Backend:
    """Import the project modules, adding ``src/`` to ``sys.path`` if needed.

    Raises:
        BackendNotFoundError: ``src/`` was not found, or another module with the
            same name (for example ``dataset``) is already imported.
        DependencyError: PyTorch or another required package is missing.
    """
    src_dir = find_backend_dir(backend_dir)

    if str(src_dir) not in sys.path:
        sys.path.append(str(src_dir))  # appended, so it cannot shadow the host app's modules
    try:
        explainability = importlib.import_module("explainability")
        dataset = importlib.import_module("dataset")
    except ImportError as error:
        missing = getattr(error, "name", None) or str(error)
        raise DependencyError(
            f"Missing package '{missing}'. Install the inference extras: "
            "pip install -e ./sdk[inference] (install PyTorch first from https://pytorch.org)."
        ) from error

    for module in (explainability, dataset):
        module_dir = Path(getattr(module, "__file__", "")).resolve().parent
        if module_dir != src_dir:
            raise BackendNotFoundError(
                f"A different '{module.__name__}' module is already imported from {module_dir}; "
                f"expected {src_dir}."
            )
    return Backend(src_dir, explainability, dataset)
