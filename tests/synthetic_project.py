"""Build a tiny synthetic project for tests and notebook smoke runs.

The images are synthetic fundus-like discs, not real retinal photographs, and
the model is untrained. The outputs only check that the code runs end to end;
they say nothing about model quality.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import TEST_TRANSFORM, RetinopathyDataset
from train import DEVICE, apply_thresholds, create_model, predict_raw


def synthetic_fundus(seed: int, size: tuple[int, int] = (480, 640)) -> np.ndarray:
    """RGB uint8 image with a bright disc on black and a few dark 'spots'."""
    rng = np.random.default_rng(seed)
    height, width = size
    image = np.zeros((height, width, 3), np.uint8)
    centre = (width // 2, height // 2)
    radius = int(min(height, width) * 0.45)
    colour = tuple(int(c) for c in rng.integers(80, 200, size=3))
    cv2.circle(image, centre, radius, colour, -1)
    for _ in range(int(rng.integers(1, 6))):
        offset = rng.integers(-radius // 2, radius // 2, size=2)
        cv2.circle(image, (centre[0] + int(offset[0]), centre[1] + int(offset[1])),
                   int(rng.integers(5, 20)), (40, 20, 20), -1)
    return image


def create_synthetic_project(
    root: Path, model_name: str = "resnet18", images_per_split: int = 10,
    test_without_processed_path: bool = True,
) -> dict:
    """Write images, split CSVs, a checkpoint and evaluation outputs under ``root``."""
    root = Path(root)
    image_dir = root / "data" / "processed" / "images"
    split_dir = root / "data" / "splits"
    reports_dir = root / "reports"
    model_dir = root / "models" / model_name
    for directory in (image_dir, split_dir, reports_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)

    metadata = []
    seed = 0
    for split in ("train", "validation", "test"):
        rows = []
        for i in range(images_per_split):
            image_id = f"{split}{i}_{'left' if i % 2 == 0 else 'right'}"
            path = image_dir / f"{image_id}.jpg"
            cv2.imwrite(str(path), cv2.cvtColor(synthetic_fundus(seed), cv2.COLOR_RGB2BGR))
            seed += 1
            row = {"image": image_id, "level": i % 5, "patient_id": f"{split}{i // 2}",
                   "split": split, "processed_path": str(path)}
            rows.append(row)
            metadata.append(row)
        frame = pd.DataFrame(rows)
        if split == "test" and test_without_processed_path:
            frame = frame.drop(columns="processed_path")
        frame.to_csv(split_dir / f"{split}.csv", index=False)
    pd.DataFrame(metadata).to_csv(reports_dir / "processed_metadata.csv", index=False)

    torch.manual_seed(0)
    model = create_model(model_name, dropout=0.3, pretrained=False)
    thresholds = [np.float64(t) for t in (0.5, 1.5, 2.5, 3.5)]  # numpy scalars, as in real checkpoints
    checkpoint_path = model_dir / "best_model.pth"
    torch.save({
        "model_state_dict": model.state_dict(), "qwk": np.float64(0.0), "thresholds": thresholds,
        "task": "regression", "model_name": model_name, "dropout": 0.3, "learning_rate": 1e-4,
        "weight_decay": 1e-4, "batch_size": 4, "epoch": 1,
    }, checkpoint_path)

    # Same steps as src/evaluate.py, which cannot be pointed at another root.
    test_rows = pd.read_csv(split_dir / "test.csv").merge(
        pd.DataFrame(metadata)[["image", "processed_path"]], on="image", how="left"
    )
    test_csv = root / "test_with_paths.csv"
    test_rows.to_csv(test_csv, index=False)
    loader = DataLoader(RetinopathyDataset(test_csv, TEST_TRANSFORM), batch_size=4, shuffle=False)
    model.to(DEVICE).eval()
    raw, actual = predict_raw(model, loader, tta=True)
    # Shift scores so that several grades and errors appear in the synthetic results.
    raw = raw - raw.mean() + np.linspace(-0.3, 4.3, len(raw))
    pd.DataFrame({"actual": actual, "raw": raw, "predicted": apply_thresholds(raw, thresholds)}).to_csv(
        reports_dir / f"{model_name}_test_predictions.csv", index=False
    )
    return {"root": root, "checkpoint": checkpoint_path, "model": model, "thresholds": thresholds}
