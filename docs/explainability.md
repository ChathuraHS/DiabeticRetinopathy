# Explainability with Grad-CAM

> **Educational use only.** Grad-CAM heatmaps show which image regions most influenced a model output. They are **not** evidence that the model detected a medically meaningful lesion, they are **not** a diagnosis, and they are **not** clinical validation.

Code: [`src/explainability.py`](../src/explainability.py) (Grad-CAM and helpers), [`src/misclassification.py`](../src/misclassification.py) (error analysis), [`src/explain.py`](../src/explain.py) (CLI), [`notebooks/03_model_explainability.ipynb`](../notebooks/03_model_explainability.ipynb) (visual walkthrough).

## 1. What Grad-CAM does

Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017) produces a coarse heatmap of the input regions whose features most increased one chosen model output (the *target*).

How it works:

1. A **forward hook** on a convolutional layer stores its feature maps `A` (shape `C × h × w`).
2. The target value `Y` is back-propagated. A tensor hook stores the gradients `∂Y/∂A`.
3. Each channel gets a **weight** equal to the spatial mean of its gradient: `α_k = mean(∂Y/∂A_k)`.
4. The map is `ReLU(Σ_k α_k · A_k)`. The ReLU keeps only regions that *increase* `Y`.
5. The map is **upsampled** bilinearly to the input size and **min–max normalised** to `[0, 1]`. A map with no positive evidence becomes all zeros.
6. For display, the heatmap is resized to the image dimensions and alpha-blended with a colour map. The original image array is never modified.

The implementation runs in float32 with autocast disabled for stable gradients. It moves the input to the model's device (CPU or CUDA), restores the model's train/eval mode, clears parameter gradients, and removes its hook when used as a context manager.

## 2. Which layer is used

| Model | Layer | Feature map for a 640×640 input | Why |
|---|---|---|---|
| ResNet18 | `layer4` (output of the last residual stage) | 512 × 20 × 20 | Last spatial layer before global average pooling |
| EfficientNet-B0 | `features.8` (final 1×1 Conv + BN + SiLU) | 1280 × 20 × 20 | Last spatial layer before global average pooling |

The defaults live in `DEFAULT_TARGET_LAYERS`. Override them with `target_layer_overrides` in [`configs/explainability.json`](../configs/explainability.json), using dotted module names such as `"layer3"`. Each cell of the 20×20 grid covers about 32×32 input pixels, so Grad-CAM **cannot localise very small structures** (for example single microaneurysms).

## 3. Important: these models are ordinal regressors

`create_model` in `src/train.py` replaces the classifier with `Linear(features, 1)`. Each model outputs one continuous **severity score**, and `apply_thresholds` maps it to grades 0–4 using the thresholds stored in the checkpoint (tuned on validation). There is no softmax and there are no true class probabilities.

The implementation therefore offers these explanation targets:

| `target_class` | Explained quantity | Meaning of warm regions |
|---|---|---|
| `None` (default) | The severity score | Increased the predicted severity |
| `c` in 0–4 | `log P̃(grade = c)` (ordinal pseudo-probability, below) | Increased the pseudo-probability of grade `c` |

Because there is only one output, `∂ log P̃_c / ∂A = f'(score) · ∂score/∂A`. The class-specific map is therefore either the *increase-severity* map (when grade `c` lies above the current score, `f' > 0`) or the *decrease-severity* map (when it lies below, `f' < 0`). A single-output model **cannot** produce five genuinely different class maps. A unit test checks this property. Models with several output logits (standard classifiers) are also supported, and there `target_class` selects the logit.

### Ordinal pseudo-probabilities

To display "probabilities for all five classes", the score is converted with a cumulative-logistic link around the stored thresholds `t_k`:

```text
P(grade > k) = sigmoid((score − t_k) / T)
P(grade = k) = P(grade > k − 1) − P(grade > k)
```

The temperature `T` is fitted by minimising negative log-likelihood on the **validation set only** (`python src/explain.py calibrate`). The calibration file stores the checkpoint's SHA-256 and is rejected if it is used with a different checkpoint. These values are **approximate**. They are not the output of a classifier and are not calibrated clinical risk estimates. Without a calibration file, probabilities are shown as unavailable.

## 4. Preprocessing consistency

`load_image_for_explanation` reuses `crop_retina`, `ben_graham` and `TEST_TRANSFORM` from `src/dataset.py`. A unit test checks that it produces exactly the same tensor as `TEST_TRANSFORM(load_image(path))`, the path used in evaluation. Heatmaps are overlaid on the image **after** `crop_retina` and **before** Ben Graham enhancement, which has the same geometry as the model input. Overlays are therefore in the *processed* image's coordinate frame. Mapping them back onto the original full-resolution photograph would require inverting the crop and pad steps, which is not implemented.

By default (`"tta": true`), heatmaps are averaged over the same four flip views used for test-time augmentation in `src/evaluate.py`, with each view's map flipped back. Grad-CAM runs in float32, whereas evaluation uses fp16 autocast on CUDA, so the Grad-CAM pass score can differ very slightly from the score in `reports/<model>_test_predictions.csv`. The notebook shows both.

## 5. How to generate explanations

Prerequisites: a trained checkpoint at `models/<model>/best_model.pth`, the processed images, and, for the analysis, `reports/<model>_test_predictions.csv` from `python src/evaluate.py --model <model>`. Nothing is retrained. Set the data location in `configs/explainability.json` (`project_root`) or with the `DR_PROJECT_ROOT` environment variable.

```bash
# 1. Fit the pseudo-probability temperature on the VALIDATION set (once per checkpoint)
python src/explain.py calibrate --model efficientnet_b0

# 2. Explain one processed image (optionally a specific grade 0-4)
python src/explain.py image --model efficientnet_b0 --image D:/DiabeticRetinopathy/data/processed/images/10_left.jpg
python src/explain.py image --model efficientnet_b0 --image <path> --target-class 2

# 3. Misclassification analysis with Grad-CAM figures
python src/explain.py analyze --model efficientnet_b0 --max-attention-images 100
```

Or open `notebooks/03_model_explainability.ipynb` and set `MODEL_NAME`.

From Python:

```python
import explainability as xai   # with src/ on sys.path

model, checkpoint = xai.load_trained_model("models/resnet18/best_model.pth")
layer = xai.get_target_layer(model, "resnet18")
explanation = xai.explain_image(model, "path/to/processed.jpg", layer,
                                xai.checkpoint_thresholds(checkpoint), temperature=None)
explanation.heatmap   # (640, 640) float32 in [0, 1]
explanation.overlay   # (640, 640, 3) uint8
```

### Outputs (all under the Git-ignored `reports/explainability/`)

| File | Content |
|---|---|
| `<model>_ordinal_calibration.json` | Temperature, validation NLL, checkpoint hash |
| `<model>_validation_predictions.csv` | Validation scores used for calibration |
| `<model>/test_analysis.csv` | Every test image with error-analysis columns |
| `<model>/summary_*.csv` | Overview counts, adjacent confusions, confusion matrix, low-confidence accuracy |
| `<model>/figures/*.png` | Per-example four-panel figures and per-category grids |
| `<model>/example_attention.csv`, `misclassified_attention.csv` | Attention statistics and "possibly misleading" flags |
| `<model>/notebook/` | Figures and tables saved by the notebook |

Console output never includes image pixels. Per-image results are written only to these local files.

## 6. Misclassification analysis

The analysis uses the **existing** evaluation file and does not re-evaluate. It joins predictions with `test.csv` by row order (the evaluation loader does not shuffle). It refuses to continue if the labels do not match row by row, or if the saved grades do not match the checkpoint thresholds.

| Category | Definition |
|---|---|
| False negative / false positive | Actual grade ≥ `referable_grade` (default 2) predicted below it, or the reverse. These are relative to dataset labels, not clinical outcomes. |
| Adjacent-grade confusion | `|predicted − actual| = 1` |
| Low confidence | Score within `low_margin` of a threshold, or highest pseudo-probability < `low_probability` |
| Possibly misleading attention | More than `outside_retina_attention` of the heatmap mass falls outside the retina, or more than `edge_attention` falls on the retina rim (where Ben Graham creates a bright ring artefact) |

All thresholds are in `configs/explainability.json`. The "possibly misleading" flag is a heuristic for **manual review**. It does not prove that an explanation or a label is wrong.

## 7. Limitations of heatmap interpretation

- Grad-CAM shows **where** influential features were, not **why**, and not whether the reasoning is clinically valid. Agreement with visible lesions does not validate the model, and disagreement does not prove an error.
- Resolution is coarse (20×20 grid), and bilinear upsampling makes maps look smoother and more precise than they are.
- The ReLU discards negative evidence, and min–max normalisation hides absolute magnitude. Two heatmaps with the same appearance can reflect very different evidence strength.
- Heatmaps depend on the chosen layer, the explained target and the TTA setting.
- Grad-CAM has known failure modes: maps can look plausible even for randomised weights, and they can be sensitive to small input changes. Treat them as a debugging aid.
- The models were trained on one dataset with label noise and class imbalance, so attention patterns may reflect dataset artefacts such as camera borders, illumination or preprocessing rims.
- Pseudo-probabilities are derived from a regression score and are approximate.
- The tests check numerical correctness on synthetic inputs and untrained networks. They do not assess explanation quality on real images.
