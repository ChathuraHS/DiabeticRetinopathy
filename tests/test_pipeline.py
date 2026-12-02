"""CPU-only tests for data pipeline scripts, preprocessing, dataset loading, and model training helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from conftest import REPO_ROOT, make_synthetic_fundus


def _run_script(script_rel: str, project_root: Path) -> None:
    env = {**os.environ, "DR_PROJECT_ROOT": str(project_root)}
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"{script_rel} failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_end_to_end_data_pipeline_on_synthetic_images(tmp_path: Path) -> None:
    """01_audit -> 02_split -> 03_preprocess -> 04_validate run cleanly with DR_PROJECT_ROOT."""
    raw_dir = tmp_path / "data" / "raw"
    img_dir = tmp_path / "data" / "extracted" / "train"
    raw_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    # Copy tracked preprocessing_config.json so 04_validate reads 640x640 from project_root
    (tmp_path / "preprocessing_config.json").write_text(
        (REPO_ROOT / "preprocessing_config.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    rows = []
    # 20 patients x 2 eyes = 40 images, stratified across grades 0..4 (8 images per grade)
    for pid in range(20):
        grade = pid % 5
        for eye in ("left", "right"):
            image_id = f"{1000 + pid}_{eye}"
            make_synthetic_fundus(img_dir / f"{image_id}.jpeg", size=(120, 100), seed=pid * 2 + (0 if eye == "left" else 1))
            rows.append({"image": image_id, "level": grade})

    pd.DataFrame(rows).to_csv(raw_dir / "trainLabels.csv", index=False)

    _run_script("scripts/01_audit.py", tmp_path)
    _run_script("scripts/02_split.py", tmp_path)
    _run_script("scripts/03_preprocess.py", tmp_path)
    _run_script("scripts/04_validate.py", tmp_path)

    metadata = pd.read_csv(tmp_path / "reports" / "processed_metadata.csv")
    assert len(metadata) == 40
    assert (metadata["processed_width"] == 640).all()
    assert (metadata["processed_height"] == 640).all()

    # Verify RetinopathyDataset works directly on split CSV WITHOUT processed_path column (fixes P1)
    from dataset import TEST_TRANSFORM, RetinopathyDataset

    split_csv = tmp_path / "data" / "splits" / "train.csv"
    assert "processed_path" not in pd.read_csv(split_csv).columns
    ds = RetinopathyDataset(split_csv, transform=TEST_TRANSFORM)
    assert len(ds) > 0
    tensor, label = ds[0]
    assert tuple(tensor.shape) == (3, 640, 640)
    assert label in (0, 1, 2, 3, 4)


def test_dataset_raises_clear_error_for_missing_image(tmp_path: Path) -> None:
    from dataset import RetinopathyDataset

    csv_path = tmp_path / "data" / "splits" / "test.csv"
    csv_path.parent.mkdir(parents=True)
    pd.DataFrame([{"image": "missing_left", "level": 0}]).to_csv(csv_path, index=False)

    ds = RetinopathyDataset(csv_path)
    with pytest.raises(FileNotFoundError, match="Could not read image"):
        _ = ds[0]


def test_thresholds_and_models_on_cpu() -> None:
    from train import apply_thresholds, create_model, optimise_thresholds, qwk_score

    preds = np.array([-0.2, 0.49, 0.5, 1.49, 1.5, 2.5, 3.49, 3.5, 4.9])
    grades = apply_thresholds(preds)
    assert grades.tolist() == [0, 0, 1, 1, 2, 3, 3, 4, 4]

    rng = np.random.default_rng(7)
    labels = rng.integers(0, 5, size=50)
    scores = labels.astype(float) + rng.normal(0.0, 0.35, size=50)
    default_qwk = qwk_score(labels, scores)
    thresholds, tuned_qwk = optimise_thresholds(scores, labels)
    assert thresholds == sorted(thresholds)
    assert tuned_qwk >= default_qwk

    x = torch.randn(2, 3, 64, 64)
    for arch in ("resnet18", "efficientnet_b0"):
        model = create_model(arch, dropout=0.2, pretrained=False).to("cpu")
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert tuple(out.shape) == (2, 1)


def test_validate_expected_size_reads_config(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("validate_script", REPO_ROOT / "scripts" / "04_validate.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = tmp_path / "preprocessing_config.json"
    cfg.write_text(json.dumps({"image_size": [640, 640]}), encoding="utf-8")
    assert mod.expected_image_size(cfg) == (640, 640)
