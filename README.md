# Diabetic Retinopathy Grading Platform

An end-to-end machine learning research platform for grading **diabetic retinopathy (DR)** severity from retinal fundus photographs across five ordinal clinical categories (`0` No DR, `1` Mild, `2` Moderate, `3` Severe, `4` Proliferative).

Beyond model training and evaluation, the repository packages the full lifecycle around the model: dataset auditing and patient-isolated splitting, reproducible retina preprocessing, Grad-CAM visual explainability and error analysis, an Apache Spark metadata audit pipeline, an installable Python SDK, a FastAPI REST service, a built-in Web UI, and a CPU-only synthetic test suite.

> **Research & educational project only.** This software is **not** a medical device and must **not** be used to diagnose patients or guide clinical treatment. Results from a single dataset are not evidence of clinical readiness, ordinal pseudo-probabilities are approximations derived from a regression score, and Grad-CAM heatmaps show model attention rather than confirmed lesions.

---

## What It Does

1. **Data Auditing & Patient-Isolated Splitting (`scripts/01_audit.py`, `scripts/02_split.py`)**
   - Validates `trainLabels.csv`, checks image existence, readability, dimensions, and byte size, and writes `reports/audited_images.csv` and `reports/audit_failures.csv`.
   - Splits the dataset into train (~64%), validation (~16%), and test (~20%) sets with `StratifiedGroupKFold`, grouping `_left` and `_right` eye photographs by patient ID so no patient spans multiple splits.
2. **Retina Preprocessing & Validation (`scripts/03_preprocess.py`, `scripts/04_validate.py`)**
   - Applies EXIF orientation, RGB conversion, black-border cropping, aspect-ratio-preserving Lanczos resizing, and square black padding to **640×640** JPEGs (quality 95), with resumable execution.
   - `scripts/04_validate.py` verifies processed image integrity, dimensions against `preprocessing_config.json` (`640×640`), label validity, split coverage, and patient disjointness.
3. **Ordinal Regression Training & Evaluation (`src/dataset.py`, `src/train.py`, `src/evaluate.py`)**
   - Applies Ben Graham local colour subtraction and circular retinal masking at load time (`src/dataset.py`).
   - Trains **ResNet18** or **EfficientNet-B0** backbones with a single continuous regression head (`SmoothL1Loss`), softened inverse-sqrt class-balanced sampling (`WeightedRandomSampler`), CUDA mixed precision (AMP), Optuna hyperparameter search, and coordinate-descent threshold tuning on the validation set to maximise **Quadratic Weighted Kappa (QWK)**.
   - Evaluates on the held-out test set using 4-flip test-time augmentation (TTA) and saves metrics, per-class classification reports, confusion matrices (PNG + CSV), and per-image test predictions.
4. **Grad-CAM Explainability & Error Analysis (`src/explain.py`, `src/explainability.py`, `src/misclassification.py`)**
   - Fits a validation temperature for approximate 5-class ordinal pseudo-probabilities (`calibrate`), generates Grad-CAM heatmaps and overlays for individual images (`image`), and inspects test-set misclassifications and off-retina attention (`analyze`).
5. **Apache Spark Metadata Audit (`scripts/05_spark_audit.py`, `spark/`)**
   - Builds a partitioned Parquet dataset manifest (`reports/spark/manifest.parquet/`) from the split and preprocessing CSVs, computes tabular distributions and data-quality flags, cross-checks results against pandas and `01_audit.py`, and tracks metadata changes via a saved baseline fingerprint.
6. **Python SDK (`sdk/`)**
   - Provides `DRClient` (`predict`, `explain`, `get_model_info`) with strict image validation, lazy PyTorch loading, and privacy-safe logging (image paths/contents/predictions are never logged).
7. **FastAPI REST API & Built-in Web UI (`api/`, `scripts/run_web.py`)**
   - Wraps `DRClient` behind `/health`, `/api/v1/model`, `/api/v1/grades`, `/api/v1/predict`, and `/api/v1/explain`, plus Swagger UI (`/docs`) and a single-page **Web UI (`GET /`)** for uploading fundus images and viewing predicted grades, severity gauges, probability bars, and Grad-CAM overlays.

---

## Architecture Overview

```text
data/raw/trainLabels.csv + data/extracted/train/*.jpeg
  ├──► scripts/01_audit.py ──► scripts/02_split.py (patient-grouped)
  │                              └──► scripts/03_preprocess.py (640x640 JPEG)
  │                                     ├──► scripts/04_validate.py
  │                                     ├──► scripts/05_spark_audit.py ──► reports/spark/
  │                                     └──► src/train.py ──► models/<model>/best_model.pth
  │                                                           ├──► src/evaluate.py ──► reports/
  │                                                           ├──► src/explain.py (Grad-CAM + calibration)
  │                                                           └──► sdk/ (DRClient)
  │                                                                  └──► api/ (FastAPI + Web UI at /)
```

---

## Recorded Benchmark Results

The evaluation summaries recorded in the local, Git-ignored `reports/` folder from prior training runs (4-flip TTA on the held-out test set) are:

| Model | Accuracy | Macro F1 | QWK (default thresholds) | QWK (validation-tuned thresholds) |
|---|---:|---:|---:|---:|
| ResNet18 | 0.7687 | 0.5080 | 0.7991 | 0.8114 |
| EfficientNet-B0 | 0.8144 | 0.5767 | 0.8215 | 0.8239 |

> These figures come from the previously recorded `reports/*_metrics.csv` and `reports/model_comparison.csv` files; they have not been re-run on machines without the raw dataset. Because class `0` dominates the dataset, accuracy alone is insufficient—review balanced accuracy, macro F1, QWK, and confusion matrices together.

---

## Setup

Use Python 3.10+ (tested on Python 3.12). First install PyTorch and torchvision for your hardware using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the project dependencies, editable SDK, and API packages:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ./sdk[inference]
python -m pip install -r api/requirements.txt
```

- **Path configuration:** All scripts, configs, and notebooks automatically default to the repository root. If your dataset or outputs live on another drive (for example `D:\DiabeticRetinopathy`), set `DR_PROJECT_ROOT` before running commands:
  - PowerShell: `$env:DR_PROJECT_ROOT = "D:\DiabeticRetinopathy"`
  - Bash: `export DR_PROJECT_ROOT=/path/to/DiabeticRetinopathy`
- **Spark requirement:** `scripts/05_spark_audit.py` requires **Java 17+** on `PATH` (or `JAVA_HOME`). On Windows without Hadoop's `winutils.exe`, Parquet I/O automatically falls back to `pyarrow`.

---

## Expected Dataset Layout

The raw fundus photographs and labels are not tracked in Git. Place them under `data/` (or `$DR_PROJECT_ROOT/data/`):

```text
data/
  raw/
    trainLabels.csv          # columns: image, level (integer 0..4)
  extracted/
    train/
      <patient>_left.jpeg    # .jpeg, .jpg, or .png
      <patient>_right.jpeg
```

Image IDs must end in `_left` or `_right` so `02_split.py` can derive patient IDs and prevent eye leakage across splits.

---

## How to Run

### 1. Data Preparation, Training & Evaluation

Run from the repository root in order:

```bash
python scripts/01_audit.py
python scripts/02_split.py
python scripts/03_preprocess.py
python scripts/04_validate.py

# Train and evaluate EfficientNet-B0 (or replace with resnet18)
python src/train.py --model efficientnet_b0
python src/evaluate.py --model efficientnet_b0 --no-show
```

Checkpoints and Optuna trial logs are written to `models/<model>/`; metrics, predictions, classification reports, and confusion matrices go to `reports/`.

### 2. Spark Metadata Audit

```bash
python scripts/05_spark_audit.py
python scripts/05_spark_audit.py --partitions 8 --shuffle-partitions 16
```

Outputs are written to `reports/spark/` (`manifest.parquet/`, `tables/*.csv`, `spark_audit_summary.json`, `spark_audit_report.md`, and `baseline_fingerprint.json`). See [docs/spark_audit.md](docs/spark_audit.md) for details.

### 3. Grad-CAM Explainability & Error Analysis

```bash
# 1. Fit ordinal pseudo-probability temperature on the validation set
python src/explain.py calibrate --model efficientnet_b0

# 2. Generate a Grad-CAM overlay for one processed image
python src/explain.py image --model efficientnet_b0 --image data/processed/images/<image_id>.jpg

# 3. Run misclassification analysis on test predictions
python src/explain.py analyze --model efficientnet_b0
```

Outputs go to `reports/explainability/`. See [docs/explainability.md](docs/explainability.md).

### 4. Python SDK

```python
from diabetic_retinopathy import DRClient

with DRClient(model_path="models/efficientnet_b0/best_model.pth") as client:
    result = client.predict("retina.png")
    print(result.grade, result.grade_name, result.score, result.confidence)

    explanation = client.explain("retina.png")
    explanation.save_overlay("overlay.png")
```

See [examples/sdk_usage.py](examples/sdk_usage.py) and [sdk/README.md](sdk/README.md).

### 5. Web UI & REST API

Launch both the interactive Web UI and the FastAPI service from the repository root:

```bash
python scripts/run_web.py
```

Or pass custom options:

```bash
python scripts/run_web.py --model models/resnet18/best_model.pth --device cpu --port 8000
```

Then open:
- **Web UI:** <http://127.0.0.1:8000/> — drag-and-drop retinal image upload, predicted grade & severity gauge, ordinal probability bars, and side-by-side Grad-CAM heatmap/overlay viewer with PNG download.
- **Swagger API Docs:** <http://127.0.0.1:8000/docs>

If no trained checkpoint is present yet, the Web UI and `/health` start in degraded mode and explain how to provide `best_model.pth`. See [api/README.md](api/README.md) for all `DR_API_*` environment variables, error schemas, and `curl` examples.

### 6. Automated Tests (No Dataset Required)

Run the CPU-only synthetic test suite on any machine without the fundus dataset:

```bash
python -m pytest -v tests/
```

---

## Repository Structure

```text
preprocessing_config.json  Target preprocessing settings (640x640 RGB JPEG)
requirements.txt           Core ML, notebook, and PySpark dependencies
configs/                   Explainability and Spark audit configuration JSONs
scripts/                   Audit, split, preprocess, validate, Spark audit, and Web UI launcher
src/                       Dataset loading, training, evaluation, Grad-CAM, and error analysis
sdk/                       Installable Python SDK (diabetic-retinopathy-sdk)
api/                       FastAPI service and built-in Web UI (api/app/static/index.html)
spark/                     PySpark Parquet manifest builder and metadata auditor
notebooks/                 EDA, model comparison, and explainability notebooks
examples/                  SDK usage script
docs/                      Project audit, roadmap, explainability, and Spark documentation
tests/                     CPU-only synthetic pytest suite (pipeline, XAI/SDK, API/UI, Spark)
data/                      Local dataset, splits, and processed images (git-ignored)
models/                    Local checkpoints and Optuna studies (git-ignored)
reports/                   Generated metrics, plots, and audit outputs (git-ignored)
```
