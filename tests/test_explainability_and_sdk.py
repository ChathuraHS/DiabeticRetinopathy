"""CPU-only tests for Grad-CAM explainability, calibration, and the Python SDK."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SDK_DIR = Path(__file__).resolve().parents[1] / "sdk"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from diabetic_retinopathy import (  # noqa: E402
    CorruptedImageError,
    DRClient,
    ImageNotFoundError,
    ImageSizeError,
    UnsupportedImageFormatError,
)


def test_gradcam_shape_range_and_hook_cleanup(synthetic_checkpoint: tuple[Path, Path]) -> None:
    import explainability as xai

    ckpt_path, _ = synthetic_checkpoint
    model, ckpt = xai.load_trained_model(ckpt_path, torch.device("cpu"))
    target_layer = xai.get_target_layer(model, "resnet18")

    x = torch.randn(1, 3, 128, 128)
    with xai.GradCAM(model, target_layer, thresholds=ckpt["thresholds"], temperature=0.75) as cam:
        assert len(target_layer._forward_hooks) == 1
        exp = cam.generate(x)[0]
        assert exp.heatmap.shape == (128, 128)
        assert exp.heatmap.dtype == np.float32
        assert 0.0 <= float(exp.heatmap.min()) <= float(exp.heatmap.max()) <= 1.0
    assert len(target_layer._forward_hooks) == 0


def test_fit_temperature_and_ordinal_probabilities() -> None:
    import explainability as xai

    thresholds = [0.5, 1.5, 2.5, 3.5]
    scores = np.array([0.1, 1.0, 2.0, 3.0, 3.9])
    labels = np.array([0, 1, 2, 3, 4])
    temp, nll = xai.fit_temperature(scores, labels, thresholds)
    assert temp > 0.0
    assert np.isfinite(nll)

    probs = xai.ordinal_probabilities(scores, thresholds, temp)
    assert probs.shape == (5, 5)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_sdk_client_predict_explain_and_validation(
    synthetic_checkpoint: tuple[Path, Path],
    synthetic_fundus_image: Path,
    tmp_path: Path,
) -> None:
    ckpt_path, cal_path = synthetic_checkpoint

    with DRClient(model_path=ckpt_path, device="cpu", calibration_path=cal_path, tta=False) as client:
        info = client.get_model_info()
        assert info.architecture == "resnet18"
        assert info.calibrated is True
        assert info.input_shape == (3, 640, 640)

        pred = client.predict(synthetic_fundus_image)
        assert 0 <= pred.grade <= 4
        assert pred.probabilities is not None
        assert pytest.approx(sum(pred.probabilities.values()), abs=1e-4) == 1.0
        assert pred.confidence is not None

        exp = client.explain(synthetic_fundus_image)
        assert exp.heatmap.shape == (640, 640)
        assert exp.overlay.shape == (640, 640, 3)
        saved_overlay = exp.save_overlay(tmp_path / "overlay.png")
        assert saved_overlay.is_file()

        # Validation errors
        with pytest.raises(ImageNotFoundError):
            client.predict(tmp_path / "does_not_exist.png")

        txt = tmp_path / "not_an_image.txt"
        txt.write_text("hello", encoding="utf-8")
        with pytest.raises(UnsupportedImageFormatError):
            client.predict(txt)

        bad_png = tmp_path / "corrupt.png"
        bad_png.write_bytes(b"not-a-valid-png")
        with pytest.raises(CorruptedImageError):
            client.predict(bad_png)

        from PIL import Image

        tiny = tmp_path / "tiny.png"
        Image.new("RGB", (32, 32), (10, 20, 30)).save(tiny)
        with pytest.raises(ImageSizeError):
            client.predict(tiny)
