"""Shared fixtures for CPU-only synthetic tests (no dataset or internet required)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
API_DIR = REPO_ROOT / "api"

for path in (str(REPO_ROOT), str(SRC_DIR), str(API_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


def make_synthetic_fundus(path: Path, size: tuple[int, int] = (160, 140), seed: int = 0) -> Path:
    """Create a synthetic fundus-like RGB image (dark border + bright orange/red disc)."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx, cy = w // 2, h // 2
    r = min(w, h) // 3
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(190, 95, 55))
    # Bright optic-disc-like spot and darker lesion-like dot
    draw.ellipse((cx - r // 3, cy - r // 5, cx, cy + r // 5), fill=(240, 210, 140))
    draw.ellipse((cx + r // 4, cy, cx + r // 2, cy + r // 4), fill=(90, 20, 20))

    arr = np.asarray(img, dtype=np.int16)
    noise = rng.integers(-8, 9, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, format="JPEG" if path.suffix.lower() in {".jpg", ".jpeg"} else "PNG")
    return path


def build_synthetic_checkpoint(checkpoint_path: Path, model_name: str = "resnet18") -> tuple[Path, Path]:
    """Create a tiny untrained checkpoint and matching calibration JSON on CPU."""
    from train import DEFAULT_THRESHOLDS, create_model

    model = create_model(model_name, dropout=0.2, pretrained=False).to("cpu")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "qwk": 0.75,
            "thresholds": list(DEFAULT_THRESHOLDS),
            "task": "regression",
            "model_name": model_name,
            "dropout": 0.2,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "batch_size": 4,
            "epoch": 1,
        },
        checkpoint_path,
    )
    sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    calibration_path = checkpoint_path.parent / f"{model_name}_calibration.json"
    calibration_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "checkpoint_sha256": sha,
                "thresholds": list(DEFAULT_THRESHOLDS),
                "temperature": 0.75,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint_path, calibration_path


@pytest.fixture
def synthetic_checkpoint(tmp_path: Path) -> tuple[Path, Path]:
    return build_synthetic_checkpoint(tmp_path / "models" / "resnet18" / "best_model.pth", "resnet18")


@pytest.fixture
def synthetic_fundus_image(tmp_path: Path) -> Path:
    return make_synthetic_fundus(tmp_path / "sample_retina.png", size=(180, 160), seed=42)
