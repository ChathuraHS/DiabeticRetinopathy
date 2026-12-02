"""Tests for src/explainability.py using small synthetic inputs."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

import explainability as xai
from dataset import TEST_TRANSFORM, load_image
from synthetic_project import synthetic_fundus
from train import create_model

THRESHOLDS = [0.5, 1.5, 2.5, 3.5]
CUDA = torch.cuda.is_available()


class TinyClassifier(nn.Module):
    """Small 3-class CNN used to test class-specific (logit) explanations."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def regression_model(name: str, device: str = "cpu") -> nn.Module:
    torch.manual_seed(0)
    return create_model(name, dropout=0.3, pretrained=False).to(device).eval()


@pytest.fixture
def image_batch() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 3, 64, 64)


# --------------------------------------------------
# Heatmap shape, values and normalisation
# --------------------------------------------------

@pytest.mark.parametrize("model_name", ["resnet18", "efficientnet_b0"])
def test_existing_architectures_produce_valid_heatmaps_on_cpu(model_name, image_batch):
    model = regression_model(model_name)
    layer = xai.get_target_layer(model, model_name)

    with xai.GradCAM(model, layer, THRESHOLDS) as cam:
        results = cam.generate(image_batch)

    assert len(results) == 2
    for result in results:
        assert result.heatmap.shape == (64, 64)
        assert np.isfinite(result.heatmap).all()
        assert result.heatmap.min() >= 0.0 and result.heatmap.max() <= 1.0
        assert result.heatmap.max() in (0.0, pytest.approx(1.0))
        assert result.outputs.shape == (1,)
        assert result.predicted_class == int(np.digitize(result.outputs[0], THRESHOLDS))


def test_default_target_layers_are_last_conv_blocks():
    assert xai.get_target_layer(regression_model("resnet18"), "resnet18") is not None
    effnet = regression_model("efficientnet_b0")
    assert xai.get_target_layer(effnet, "efficientnet_b0") is effnet.features[8]
    # Unknown model name falls back to the last Conv2d.
    assert isinstance(xai.get_target_layer(TinyClassifier()), nn.Conv2d)


def test_normalize_heatmap():
    normalised = xai.normalize_heatmap(np.array([[2.0, 4.0], [6.0, 10.0]]))
    assert normalised.min() == 0.0 and normalised.max() == pytest.approx(1.0)
    assert not xai.normalize_heatmap(np.full((3, 3), 5.0)).any()
    with_nan = xai.normalize_heatmap(np.array([[np.nan, 1.0], [np.inf, 2.0]]))
    assert np.isfinite(with_nan).all()


def test_resize_and_overlay_match_original_dimensions_without_modifying_image():
    image = synthetic_fundus(0, size=(97, 131))
    original = image.copy()
    heatmap = xai.normalize_heatmap(np.random.default_rng(0).random((20, 20)))

    resized = xai.resize_heatmap(heatmap, image.shape[:2])
    overlay = xai.overlay_heatmap(image, heatmap, alpha=0.5)

    assert resized.shape == (97, 131) and 0 <= resized.min() and resized.max() <= 1
    assert overlay.shape == image.shape and overlay.dtype == np.uint8
    np.testing.assert_array_equal(image, original)
    with pytest.raises(ValueError):
        xai.overlay_heatmap(image[..., 0], heatmap)
    with pytest.raises(ValueError):
        xai.overlay_heatmap(image, heatmap, alpha=1.5)


# --------------------------------------------------
# Class selection
# --------------------------------------------------

def test_classifier_explains_predicted_or_requested_class(image_batch):
    torch.manual_seed(0)
    model = TinyClassifier().eval()
    with xai.GradCAM(model, model.features[2]) as cam:
        default = cam.generate(image_batch[:1])[0]
        per_class = [cam.generate(image_batch[:1], c)[0].heatmap for c in range(3)]

    logits = model(image_batch[:1])
    assert default.predicted_class == int(logits.argmax())
    np.testing.assert_allclose(default.heatmap, per_class[default.predicted_class], atol=1e-6)
    assert not np.allclose(per_class[0], per_class[1])


@pytest.mark.parametrize("bad_class, error", [(-1, ValueError), (5, ValueError), (1.5, TypeError),
                                               ("2", TypeError), (True, TypeError)])
def test_invalid_class_indices_are_rejected(bad_class, error, image_batch):
    model = regression_model("resnet18")
    with xai.GradCAM(model, model.layer4, THRESHOLDS, temperature=0.5) as cam:
        with pytest.raises(error):
            cam.generate(image_batch[:1], bad_class)


def test_classifier_rejects_class_outside_its_outputs(image_batch):
    model = TinyClassifier(num_classes=3).eval()
    with xai.GradCAM(model, model.features[2]) as cam, pytest.raises(ValueError):
        cam.generate(image_batch[:1], 3)


def test_regression_class_target_requires_validation_temperature(image_batch):
    model = regression_model("resnet18")
    with xai.GradCAM(model, model.layer4, THRESHOLDS) as cam, pytest.raises(ValueError, match="temperature"):
        cam.generate(image_batch[:1], 2)


def test_regression_class_maps_are_increase_or_decrease_severity_maps(image_batch):
    """With one output, a class map equals the score map when d log p_c / d score > 0."""
    model = regression_model("resnet18")
    temperature = 0.5
    with xai.GradCAM(model, model.layer4, THRESHOLDS, temperature) as cam:
        score_result = cam.generate(image_batch[:1])[0]
        score = float(score_result.outputs[0])
        checked = 0
        for grade in range(5):
            step = 1e-4
            log_p = np.log(xai.ordinal_probabilities([score - step, score + step], THRESHOLDS, temperature)[:, grade])
            if (log_p[1] - log_p[0]) / (2 * step) > 1e-3:
                class_map = cam.generate(image_batch[:1], grade)[0].heatmap
                np.testing.assert_allclose(class_map, score_result.heatmap, atol=1e-4)
                checked += 1
    assert checked >= 1


# --------------------------------------------------
# Resources, devices and TTA
# --------------------------------------------------

def test_hooks_removed_and_model_state_restored(image_batch):
    model = regression_model("resnet18").train()
    inputs = image_batch.clone()

    cam = xai.GradCAM(model, model.layer4, THRESHOLDS)
    assert len(model.layer4._forward_hooks) == 1
    cam.generate(inputs)
    cam.remove()
    cam.remove()  # safe to call twice

    assert len(model.layer4._forward_hooks) == 0
    assert model.training
    assert all(p.grad is None for p in model.parameters())
    torch.testing.assert_close(inputs, image_batch)
    assert not inputs.requires_grad


def test_tta_outputs_match_mean_of_flip_views():
    model = regression_model("resnet18")
    image = torch.randn(3, 64, 48)  # non-square, so wrongly flipped axes would fail
    with xai.GradCAM(model, model.layer4, THRESHOLDS) as cam:
        result = xai.generate_with_tta(cam, image)
        # Explaining an image flipped horizontally gives the mirrored heatmap.
        mirrored = xai.generate_with_tta(cam, image.flip(2))

    with torch.no_grad():
        batch = image.unsqueeze(0)
        views = torch.cat([batch.flip(d) if d else batch for d in xai.TTA_FLIPS])
        expected = model(views).mean().item()
    assert result.heatmap.shape == (64, 48) and np.isfinite(result.heatmap).all()
    assert result.outputs[0] == pytest.approx(expected, abs=1e-4)
    np.testing.assert_allclose(mirrored.heatmap, result.heatmap[:, ::-1], atol=1e-4)


@pytest.mark.skipif(not CUDA, reason="CUDA is not available")
@pytest.mark.parametrize("model_name", ["resnet18", "efficientnet_b0"])
def test_gpu_execution(model_name, image_batch):
    model = regression_model(model_name, "cuda")
    with xai.GradCAM(model, xai.get_target_layer(model, model_name), THRESHOLDS) as cam:
        result = cam.generate(image_batch)[0]  # CPU tensor is moved to the model's device
    assert result.heatmap.shape == (64, 64) and np.isfinite(result.heatmap).all()
    assert next(model.parameters()).is_cuda


@pytest.mark.skipif(CUDA, reason="Only meaningful when CUDA is missing")
def test_requesting_unavailable_cuda_raises():
    with pytest.raises(RuntimeError):
        xai.resolve_device("cuda")


# --------------------------------------------------
# Ordinal pseudo-probabilities
# --------------------------------------------------

def test_ordinal_probabilities_are_valid_distributions():
    probs = xai.ordinal_probabilities(np.linspace(-3, 7, 50), THRESHOLDS, 0.4)
    assert probs.shape == (50, 5)
    assert (probs >= 0).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
    assert probs[0].argmax() == 0 and probs[-1].argmax() == 4
    with pytest.raises(ValueError):
        xai.ordinal_probabilities([1.0], THRESHOLDS, 0.0)
    with pytest.raises(ValueError):
        xai.ordinal_probabilities([1.0], [1.5, 0.5, 2.5, 3.5], 1.0)


def test_fit_temperature_recovers_known_value():
    rng = np.random.default_rng(0)
    scores = rng.uniform(-0.5, 4.5, 4000)
    probs = xai.ordinal_probabilities(scores, THRESHOLDS, 0.4)
    labels = np.array([rng.choice(5, p=p / p.sum()) for p in probs])

    temperature, nll = xai.fit_temperature(scores, labels, THRESHOLDS)
    assert temperature == pytest.approx(0.4, abs=0.05)
    assert np.isfinite(nll)
    with pytest.raises(ValueError):
        xai.fit_temperature(scores, np.full_like(labels, 7), THRESHOLDS)


def test_threshold_margin():
    np.testing.assert_allclose(xai.threshold_margin([0.5, 1.0, 5.0], THRESHOLDS), [0.0, 0.5, 1.5])


# --------------------------------------------------
# Loading checkpoints and images (no retraining)
# --------------------------------------------------

def test_load_trained_model_from_existing_checkpoint_format(tmp_path):
    original = regression_model("resnet18")
    path = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": original.state_dict(), "model_name": "resnet18", "dropout": 0.3,
                "thresholds": [np.float64(t) for t in THRESHOLDS], "qwk": np.float64(0.5)}, path)

    model, checkpoint = xai.load_trained_model(path, "cpu")
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(x), original(x))
    assert xai.checkpoint_thresholds(checkpoint) == THRESHOLDS
    assert not model.training

    torch.save({"model_state_dict": {}}, tmp_path / "bad.pth")
    with pytest.raises(KeyError):
        xai.load_trained_model(tmp_path / "bad.pth", "cpu")
    with pytest.raises(FileNotFoundError):
        xai.load_trained_model(tmp_path / "missing.pth", "cpu")


def test_explanation_input_matches_evaluation_preprocessing(tmp_path):
    import cv2

    path = tmp_path / "img.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(synthetic_fundus(3), cv2.COLOR_RGB2BGR))

    display, model_input = xai.load_image_for_explanation(path)
    torch.testing.assert_close(model_input, TEST_TRANSFORM(load_image(path)))
    assert display.shape[:2] == tuple(model_input.shape[-2:])
    with pytest.raises(FileNotFoundError):
        xai.load_image_for_explanation(tmp_path / "missing.jpg")


def test_calibration_must_match_checkpoint(tmp_path):
    import json

    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint-a")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"checkpoint_sha256": xai.file_sha256(checkpoint), "temperature": 0.5}))
    assert xai.load_calibration(calibration, checkpoint)["temperature"] == 0.5

    checkpoint.write_bytes(b"checkpoint-b")
    with pytest.raises(ValueError):
        xai.load_calibration(calibration, checkpoint)


def test_attention_statistics():
    image = np.zeros((100, 100, 3), np.uint8)
    image[20:80, 20:80] = 150  # "retina" square
    outside = np.zeros((100, 100), np.float32)
    outside[:10, :10] = 1.0
    centre = np.zeros((100, 100), np.float32)
    centre[45:55, 45:55] = 1.0

    assert xai.attention_statistics(outside, image)["outside_retina_fraction"] == pytest.approx(1.0)
    centre_stats = xai.attention_statistics(centre, image)
    assert centre_stats["outside_retina_fraction"] == 0.0
    assert centre_stats["retina_rim_fraction"] == 0.0
