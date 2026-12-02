"""Grad-CAM explainability for the diabetic retinopathy CNNs.

Educational use only. A Grad-CAM heatmap shows which regions of the input
most influenced one model output. It is NOT evidence that the model found a
medically meaningful lesion, and it is not a clinical validation.

The trained models in this project (``src/train.py``) are *ordinal regression*
models. Their head is ``Linear(features, 1)``, so each image gives one
continuous severity score. ``apply_thresholds`` then turns that score into a
grade from 0 to 4. There is no softmax over five classes. This module
therefore supports two kinds of explanation target:

* ``target_class=None``: explain the severity score itself. The heatmap shows
  regions whose activation *increases* the predicted severity.
* ``target_class=c``: explain the log of an *ordinal pseudo-probability* of
  grade ``c`` (see :func:`ordinal_probabilities`). This needs a temperature
  fitted on the validation set.

Because the model has a single output, ``d(target)/d(features)`` always equals
``f'(score) * d(score)/d(features)``. Class-specific maps of a regression
model can therefore only be the "increase severity" map or the "decrease
severity" map, depending on the sign of ``f'(score)``. See
``docs/explainability.md`` for details.

Models with several output logits (standard classifiers) are also supported.
In that case ``target_class`` selects the logit to explain.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from matplotlib.figure import Figure
from PIL import Image

from dataset import TEST_TRANSFORM, ben_graham, crop_retina
from train import DEFAULT_THRESHOLDS, create_model

NUM_GRADES = 5
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "explainability.json"

# Last convolutional block of each backbone. Its output has the highest-level
# features that still keep spatial information (20x20 for a 640x640 input).
DEFAULT_TARGET_LAYERS = {
    "resnet18": "layer4",          # output of the final residual stage (512 channels)
    "efficientnet_b0": "features.8",  # final 1x1 Conv + BN + SiLU (1280 channels)
}

# Test-time augmentation views used by src/train.py::predict_raw.
# Each entry lists the tensor dimensions that are flipped (2 = height, 3 = width).
TTA_FLIPS: tuple[tuple[int, ...], ...] = ((), (3,), (2,), (2, 3))

DISCLAIMER = (
    "Educational model output - not a medical diagnosis. "
    "Heatmaps show model attention, not confirmed lesions."
)


# --------------------------------------------------
# Configuration helpers
# --------------------------------------------------

def load_config(path: str | Path = CONFIG_PATH) -> dict:
    """Load the explainability configuration (JSON)."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def project_root(config: dict) -> Path:
    """Return the data/project root. ``DR_PROJECT_ROOT`` overrides the config value."""
    raw = os.environ.get("DR_PROJECT_ROOT") or config["project_root"]
    root = Path(raw)
    if not root.is_absolute():
        return (CONFIG_PATH.parents[1] / root).resolve()
    return root


def resolve_path(config: dict, key: str) -> Path:
    """Resolve a path from ``config["paths"]`` relative to the project root."""
    return project_root(config) / config["paths"][key]


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Pick a device. ``None`` means CUDA when available, otherwise CPU."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available on this machine.")
    return device


# --------------------------------------------------
# Ordinal pseudo-probabilities for the regression models
# --------------------------------------------------

def _check_thresholds(thresholds: Sequence[float]) -> None:
    if len(thresholds) != NUM_GRADES - 1:
        raise ValueError(f"Expected {NUM_GRADES - 1} thresholds, got {len(thresholds)}.")
    if list(thresholds) != sorted(thresholds):
        raise ValueError("Thresholds must be sorted in increasing order.")


def ordinal_probabilities_torch(
    scores: torch.Tensor, thresholds: Sequence[float], temperature: float
) -> torch.Tensor:
    """Differentiable ordinal pseudo-probabilities, shape ``(N, 5)``.

    The model of the probabilities is a cumulative logistic link around the
    stored decision thresholds::

        P(grade > k) = sigmoid((score - threshold_k) / temperature)
        P(grade = k) = P(grade > k - 1) - P(grade > k)

    The temperature controls how quickly probabilities change near a
    threshold. These are approximations derived from a regression score, not
    outputs of a classifier.
    """
    _check_thresholds(thresholds)
    if not temperature > 0:
        raise ValueError("Temperature must be positive.")

    cut_points = torch.as_tensor(list(thresholds), dtype=scores.dtype, device=scores.device)
    above = torch.sigmoid((scores.reshape(-1, 1) - cut_points) / temperature)
    ones = torch.ones_like(above[:, :1])
    zeros = torch.zeros_like(above[:, :1])
    cumulative = torch.cat([ones, above, zeros], dim=1)  # P(grade >= k), k = 0..5
    return (cumulative[:, :-1] - cumulative[:, 1:]).clamp_min(0.0)


def ordinal_probabilities(
    scores: np.ndarray | Sequence[float], thresholds: Sequence[float], temperature: float
) -> np.ndarray:
    """NumPy version of :func:`ordinal_probabilities_torch`."""
    tensor = torch.as_tensor(np.array(scores, dtype=np.float64))
    return ordinal_probabilities_torch(tensor, thresholds, temperature).numpy()


def fit_temperature(
    scores: np.ndarray,
    labels: np.ndarray,
    thresholds: Sequence[float],
    bounds: tuple[float, float] = (1e-3, 10.0),
) -> tuple[float, float]:
    """Fit the ordinal temperature by minimising negative log-likelihood.

    Use **validation** scores and labels only. Fitting on test data would leak
    test information into the reported probabilities.

    Returns:
        ``(temperature, mean_negative_log_likelihood)``
    """
    from scipy.optimize import minimize_scalar

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if scores.ndim != 1 or len(scores) == 0 or len(scores) != len(labels):
        raise ValueError("Scores and labels must be non-empty 1-D arrays of equal length.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain non-finite values.")
    if labels.min() < 0 or labels.max() >= NUM_GRADES:
        raise ValueError("Labels must be grades between 0 and 4.")

    rows = np.arange(len(labels))

    def negative_log_likelihood(log_temperature: float) -> float:
        probs = ordinal_probabilities(scores, thresholds, float(np.exp(log_temperature)))
        return float(-np.mean(np.log(np.clip(probs[rows, labels], 1e-12, None))))

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(np.log(bounds[0]), np.log(bounds[1])),
        method="bounded",
    )
    return float(np.exp(result.x)), float(result.fun)


def threshold_margin(scores: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """Distance from each score to its nearest decision threshold.

    A small margin means a small change in the score would change the grade.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    return np.abs(scores - np.asarray(thresholds, dtype=np.float64)).min(axis=1)


# --------------------------------------------------
# Grad-CAM core
# --------------------------------------------------

def validate_class_index(target_class: object, num_classes: int) -> int:
    """Return ``target_class`` as ``int`` or raise for invalid values."""
    if isinstance(target_class, (bool, np.bool_)) or not isinstance(
        target_class, (int, np.integer)
    ):
        raise TypeError(f"target_class must be an integer, got {type(target_class).__name__}.")
    if not 0 <= int(target_class) < num_classes:
        raise ValueError(f"target_class must be between 0 and {num_classes - 1}, got {target_class}.")
    return int(target_class)


def get_target_layer(
    model: nn.Module, model_name: str | None = None, layer_name: str | None = None
) -> nn.Module:
    """Return the layer whose activations and gradients Grad-CAM will use.

    Priority: explicit ``layer_name`` > default for ``model_name`` > last
    ``nn.Conv2d`` in the model.
    """
    name = layer_name or DEFAULT_TARGET_LAYERS.get(model_name or "")
    if name:
        return model.get_submodule(name)

    conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("The model has no Conv2d layer, so Grad-CAM cannot be applied.")
    return conv_layers[-1]


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Scale a heatmap to ``[0, 1]`` (min-max). A flat map becomes all zeros."""
    heatmap = np.nan_to_num(np.asarray(heatmap, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    heatmap = heatmap - heatmap.min()
    peak = heatmap.max()
    if peak <= 1e-12:
        return np.zeros_like(heatmap)
    return heatmap / peak


def resize_heatmap(heatmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a heatmap to ``(height, width)`` and keep values in ``[0, 1]``."""
    height, width = size
    if height <= 0 or width <= 0:
        raise ValueError("Target size must be positive.")
    resized = cv2.resize(
        np.asarray(heatmap, dtype=np.float32), (int(width), int(height)),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(resized, 0.0, 1.0)


def overlay_heatmap(
    image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4, colormap: str = "jet"
) -> np.ndarray:
    """Blend a coloured heatmap onto an RGB ``uint8`` image.

    The input image is not modified; a new ``uint8`` array is returned. The
    heatmap is resized to the image dimensions when needed.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be an RGB array with shape (H, W, 3).")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    if heatmap.shape != image.shape[:2]:
        heatmap = resize_heatmap(heatmap, image.shape[:2])

    coloured = colormaps[colormap](np.clip(heatmap, 0.0, 1.0))[..., :3] * 255.0
    blended = (1.0 - alpha) * image.astype(np.float32) + alpha * coloured
    return np.clip(blended, 0, 255).astype(np.uint8)


@dataclass
class Explanation:
    """Grad-CAM result for one image.

    Attributes:
        heatmap: ``(H, W)`` float32 array in ``[0, 1]`` at model-input resolution.
        outputs: Raw model outputs (one score for regression models).
        predicted_class: Grade/class predicted from ``outputs``.
        target_class: Class explained, or ``None`` for the regression score.
        target_description: Human-readable description of the explained quantity.
    """

    heatmap: np.ndarray
    outputs: np.ndarray
    predicted_class: int
    target_class: int | None
    target_description: str


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017).

    Steps:
      1. A forward hook stores the target layer's feature maps ``A`` and
         registers a tensor hook that stores their gradients ``dY/dA``.
      2. The chosen target ``Y`` (a logit, the regression score or an ordinal
         log-probability) is back-propagated.
      3. Channel weights are the spatial mean of the gradients.
      4. The map is ``ReLU(sum_k weight_k * A_k)``, upsampled to the input size
         and normalised to ``[0, 1]``.

    Use it as a context manager (or call :meth:`remove`) so hooks are removed::

        with GradCAM(model, get_target_layer(model, "resnet18")) as cam:
            explanation = cam.generate(image_tensor)[0]
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        thresholds: Sequence[float] | None = None,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer
        self.thresholds = [float(t) for t in (thresholds if thresholds is not None else DEFAULT_THRESHOLDS)]
        _check_thresholds(self.thresholds)
        self.temperature = temperature
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    # Hooks --------------------------------------------------------------
    def _forward_hook(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise TypeError("Grad-CAM target layer must output a 4-D tensor (N, C, H, W).")
        self._activations = output
        if output.requires_grad:
            # A tensor hook avoids problems with in-place ReLUs that affect module backward hooks.
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove(self) -> None:
        """Remove the hook and drop stored tensors."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._activations = None
        self._gradients = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.remove()

    # Targets ------------------------------------------------------------
    def _select_targets(
        self, outputs: torch.Tensor, target_class: int | None
    ) -> tuple[torch.Tensor, np.ndarray, str]:
        if outputs.shape[1] == 1:
            scores = outputs[:, 0]
            predicted = np.digitize(scores.detach().cpu().numpy(), self.thresholds)
            if target_class is None:
                return scores, predicted, "severity score (regression output)"
            target_class = validate_class_index(target_class, NUM_GRADES)
            if self.temperature is None:
                raise ValueError(
                    "Class-specific explanations of a regression model need an ordinal "
                    "temperature. Fit it on the validation set (src/explain.py calibrate)."
                )
            log_probs = ordinal_probabilities_torch(scores, self.thresholds, self.temperature)
            target = log_probs[:, target_class].clamp_min(1e-12).log()
            return target, predicted, f"log pseudo-probability of grade {target_class}"

        predicted = outputs.argmax(dim=1)
        if target_class is None:
            classes = predicted
            description = "predicted-class logit"
        else:
            target_class = validate_class_index(target_class, outputs.shape[1])
            classes = torch.full_like(predicted, target_class)
            description = f"logit of class {target_class}"
        target = outputs.gather(1, classes.view(-1, 1)).squeeze(1)
        return target, predicted.cpu().numpy(), description

    # Main entry point ---------------------------------------------------
    def generate(self, images: torch.Tensor, target_class: int | None = None) -> list[Explanation]:
        """Compute Grad-CAM heatmaps for a batch ``(N, 3, H, W)`` or one image ``(3, H, W)``.

        The input tensor is not modified. The model is temporarily put in
        evaluation mode and run in float32 (no autocast) for stable gradients.
        """
        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a torch.Tensor.")
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4:
            raise ValueError("images must have shape (N, C, H, W) or (C, H, W).")

        parameter = next(self.model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        inputs = images.detach().to(device=device, dtype=torch.float32).clone().requires_grad_(True)

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
                self.model.zero_grad(set_to_none=True)
                outputs = self.model(inputs).float()
                if outputs.ndim == 1:
                    outputs = outputs.unsqueeze(1)
                targets, predicted, description = self._select_targets(outputs, target_class)
                targets.sum().backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

            activations = self._activations.detach()
            gradients = self._gradients.detach()
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
            cam_np = cam.squeeze(1).cpu().numpy()
            outputs_np = outputs.detach().cpu().numpy()
        finally:
            self.model.zero_grad(set_to_none=True)
            self._activations = None
            self._gradients = None
            self.model.train(was_training)

        return [
            Explanation(
                heatmap=normalize_heatmap(cam_np[i]),
                outputs=outputs_np[i],
                predicted_class=int(predicted[i]),
                target_class=target_class,
                target_description=description,
            )
            for i in range(len(cam_np))
        ]


@torch.no_grad()
def predict_score(model: nn.Module, image: torch.Tensor, tta: bool = True) -> float:
    """Severity score of one image, without gradients.

    Uses the same four flip views as ``train.predict_raw(..., tta=True)`` and
    averages them. Runs in float32 on the model's device (no autocast), like
    :class:`GradCAM`, so scores agree with explanations. Only for the
    single-output regression models trained by ``src/train.py``.
    """
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("predict_score expects a single image (C, H, W) or (1, C, H, W).")

    device = next(model.parameters()).device
    flips = TTA_FLIPS if tta else ((),)
    batch = torch.cat([image.flip(dims) if dims else image for dims in flips])
    was_training = model.training
    model.eval()
    try:
        outputs = model(batch.to(device, torch.float32)).float()
    finally:
        model.train(was_training)
    if outputs.ndim != 2 or outputs.shape[1] != 1:
        raise ValueError("predict_score supports single-output regression models only.")
    return float(outputs.mean())


def generate_with_tta(
    cam: GradCAM, image: torch.Tensor, target_class: int | None = None
) -> Explanation:
    """Grad-CAM averaged over the four flip views used for TTA in evaluation.

    Each view is explained separately (one at a time, to limit GPU memory),
    its heatmap is flipped back, and the maps are averaged. The returned
    outputs are the mean over views, matching ``predict_raw(..., tta=True)``.
    """
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("generate_with_tta expects a single image (C, H, W) or (1, C, H, W).")

    # For multi-class models, fix the class from the averaged logits so every
    # view explains the same class.
    if target_class is None:
        device = next(cam.model.parameters()).device
        was_training = cam.model.training
        cam.model.eval()
        try:
            with torch.no_grad():
                logits = torch.cat([
                    cam.model((image.flip(dims) if dims else image).to(device, torch.float32))
                    for dims in TTA_FLIPS
                ])
        finally:
            cam.model.train(was_training)
            cam._activations = None
        if logits.ndim == 2 and logits.shape[1] > 1:
            target_class = int(logits.mean(0).argmax())

    heatmaps, outputs, description = [], [], ""
    for dims in TTA_FLIPS:
        view = image.flip(dims) if dims else image
        result = cam.generate(view, target_class)[0]
        axes = [d - 2 for d in dims]  # tensor dims (N,C,H,W) -> heatmap axes (H,W)
        heatmaps.append(np.flip(result.heatmap, axis=axes) if axes else result.heatmap)
        outputs.append(result.outputs)
        description = result.target_description

    mean_outputs = np.mean(outputs, axis=0)
    if mean_outputs.shape[0] == 1:
        predicted = int(np.digitize(mean_outputs[0], cam.thresholds))
    else:
        predicted = int(mean_outputs.argmax())

    return Explanation(
        heatmap=normalize_heatmap(np.mean(heatmaps, axis=0)),
        outputs=mean_outputs,
        predicted_class=predicted,
        target_class=target_class,
        target_description=description + " (mean of 4 flip views)",
    )


# --------------------------------------------------
# Loading models and images (reuses the training code)
# --------------------------------------------------

def load_trained_model(
    checkpoint_path: str | Path, device: str | torch.device | None = None
) -> tuple[nn.Module, dict]:
    """Load a checkpoint written by ``src/train.py`` without retraining.

    ``weights_only=False`` is required because existing checkpoints store
    NumPy scalars. This unpickles arbitrary objects, so only load checkpoint
    files that you created yourself.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = resolve_device(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    missing = {"model_state_dict", "model_name", "dropout"} - set(checkpoint)
    if missing:
        raise KeyError(f"Checkpoint is missing required keys: {sorted(missing)}")

    model = create_model(checkpoint["model_name"], checkpoint["dropout"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def checkpoint_thresholds(checkpoint: dict) -> list[float]:
    """Decision thresholds stored in a checkpoint, as plain floats."""
    return [float(t) for t in checkpoint.get("thresholds", DEFAULT_THRESHOLDS)]


def load_image_for_explanation(path: str | Path) -> tuple[np.ndarray, torch.Tensor]:
    """Load one processed image exactly as evaluation does.

    Returns:
        display_image: RGB ``uint8`` image after ``crop_retina``. It has the
            same geometry as the model input, so heatmaps align with it.
        model_input: Normalised tensor identical to
            ``TEST_TRANSFORM(dataset.load_image(path))``.
    """
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    display_image = crop_retina(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    # ben_graham returns a new array, but copy anyway so the display image can never change.
    model_input = TEST_TRANSFORM(Image.fromarray(ben_graham(display_image.copy())))
    return display_image, model_input


# --------------------------------------------------
# Ordinal calibration file (fitted on the validation set)
# --------------------------------------------------

def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, used to tie a calibration to one checkpoint."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calibration_path(config: dict, model_name: str) -> Path:
    return resolve_path(config, "output_dir") / f"{model_name}_ordinal_calibration.json"


def load_calibration(path: str | Path, checkpoint_path: str | Path) -> dict:
    """Load a calibration file and check that it belongs to this checkpoint."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Ordinal calibration not found: {path}. "
            "Run: python src/explain.py calibrate --model <name>"
        )
    with open(path, encoding="utf-8") as file:
        calibration = json.load(file)
    if calibration.get("checkpoint_sha256") != file_sha256(checkpoint_path):
        raise ValueError(
            "The calibration was fitted for a different checkpoint. Re-run the calibrate command."
        )
    return calibration


# --------------------------------------------------
# Attention heuristics (used to flag potentially misleading attention)
# --------------------------------------------------

def retina_mask(image: np.ndarray, intensity_threshold: float = 15) -> np.ndarray:
    """Boolean mask of retina pixels (same brightness rule as the crop step)."""
    return np.asarray(image).mean(axis=2) > intensity_threshold


def attention_statistics(
    heatmap: np.ndarray,
    image: np.ndarray,
    intensity_threshold: float = 15,
    edge_band_fraction: float = 0.05,
) -> dict[str, float]:
    """Share of heatmap mass outside the retina and on the retina rim.

    High values can indicate attention to background or to the bright rim
    artefact created by Ben Graham preprocessing. This is a heuristic only.
    """
    if heatmap.shape != image.shape[:2]:
        heatmap = resize_heatmap(heatmap, image.shape[:2])

    mask = retina_mask(image, intensity_threshold)
    band = max(1, int(round(edge_band_fraction * max(mask.shape))))
    kernel = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    inner = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    rim = mask & ~inner

    total = float(heatmap.sum())
    if total <= 0:
        return {"outside_retina_fraction": 0.0, "retina_rim_fraction": 0.0,
                "retina_area_fraction": float(mask.mean())}
    return {
        "outside_retina_fraction": float(heatmap[~mask].sum() / total),
        "retina_rim_fraction": float(heatmap[rim].sum() / total),
        "retina_area_fraction": float(mask.mean()),
    }


# --------------------------------------------------
# High-level helper and plots
# --------------------------------------------------

@dataclass
class ImageExplanation:
    """Everything needed to display one explanation."""

    display_image: np.ndarray
    heatmap: np.ndarray
    overlay: np.ndarray
    score: float | None
    predicted_class: int
    probabilities: np.ndarray | None
    target_class: int | None
    target_description: str


def explain_image(
    model: nn.Module,
    image_path: str | Path,
    target_layer: nn.Module,
    thresholds: Sequence[float],
    temperature: float | None = None,
    target_class: int | None = None,
    tta: bool = True,
    alpha: float = 0.4,
    colormap: str = "jet",
) -> ImageExplanation:
    """Load a processed image, run Grad-CAM, and build the overlay."""
    display_image, model_input = load_image_for_explanation(image_path)

    with GradCAM(model, target_layer, thresholds, temperature) as cam:
        if tta:
            result = generate_with_tta(cam, model_input, target_class)
        else:
            result = cam.generate(model_input, target_class)[0]

    heatmap = resize_heatmap(result.heatmap, display_image.shape[:2])

    score: float | None = None
    probabilities = None
    if result.outputs.shape[0] == 1:
        score = float(result.outputs[0])
        if temperature is not None:
            probabilities = ordinal_probabilities([score], thresholds, temperature)[0]
    else:
        probabilities = torch.softmax(torch.as_tensor(result.outputs), dim=0).numpy()

    return ImageExplanation(
        display_image=display_image,
        heatmap=heatmap,
        overlay=overlay_heatmap(display_image, heatmap, alpha, colormap),
        score=score,
        predicted_class=result.predicted_class,
        probabilities=probabilities,
        target_class=result.target_class,
        target_description=result.target_description,
    )


def plot_explanation(
    explanation: ImageExplanation,
    class_names: Sequence[str],
    title: str = "",
    true_class: int | None = None,
    colormap: str = "jet",
) -> Figure:
    """Four panels: image, heatmap, overlay, and approximate grade probabilities."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(explanation.display_image)
    axes[0].set_title("Retinal image (as seen by the model)")
    heat = axes[1].imshow(explanation.heatmap, cmap=colormap, vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM heatmap")
    fig.colorbar(heat, ax=axes[1], fraction=0.046)
    axes[2].imshow(explanation.overlay)
    axes[2].set_title("Overlay")
    for ax in axes[:3]:
        ax.axis("off")

    ax = axes[3]
    if explanation.probabilities is None:
        ax.text(0.5, 0.5, "Probabilities unavailable\n(no validation calibration)",
                ha="center", va="center")
        ax.axis("off")
    else:
        colours = ["tab:gray"] * len(class_names)
        colours[explanation.predicted_class] = "tab:blue"
        if true_class is not None and true_class != explanation.predicted_class:
            colours[true_class] = "tab:orange"
        ax.bar(range(len(class_names)), explanation.probabilities, color=colours)
        ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Approximate probability")
        ax.set_title("Ordinal pseudo-probabilities\n(blue = predicted, orange = true)")

    fig.suptitle(f"{title}\n{DISCLAIMER}", fontsize=11)
    fig.tight_layout()
    return fig


def plot_comparison_grid(
    explanations: Sequence[ImageExplanation], titles: Sequence[str]
) -> Figure:
    """Two rows per comparison: original images on top, overlays below."""
    count = len(explanations)
    if count == 0:
        raise ValueError("No explanations to plot.")
    fig, axes = plt.subplots(2, count, figsize=(4 * count, 8.5), squeeze=False)
    for i, (explanation, title) in enumerate(zip(explanations, titles)):
        axes[0, i].imshow(explanation.display_image)
        axes[0, i].set_title(title, fontsize=9)
        axes[1, i].imshow(explanation.overlay)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle(DISCLAIMER, fontsize=10)
    fig.tight_layout()
    return fig
