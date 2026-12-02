# Phase 0 — Project Audit and Architecture Assessment

> **Scope.** This is a static audit of the repository at commit `b1bdd37`. On the main branch, this commit is labelled *"Expand grading pipeline to 640px"*; the `data-mining-assessment` branch points to the same commit. The audit did not modify any code, configuration, data split, or notebook.
>
> **Educational project only.** This is not a clinically validated diagnostic system. Nothing here is a claim of diagnostic accuracy or clinical fitness.

## 0. Audit conditions and evidence limits

| Item | Status on the audit machine | Consequence |
|---|---|---|
| Source code, notebooks, config, README | Present and read in full | Static analysis only |
| Dataset (`data/`, about 88 GB, about 35,126 images) | **Not present.** `D:\DiabeticRetinopathy` does not exist on this machine. | Class counts, image sizes, duplicates and split sizes **could not be measured**. |
| Generated reports (`reports/*`) | **Not present** (Git-ignored) | The README results table **cannot be verified** here. |
| Checkpoints (`models/<name>/best_model.pth`) | **Not present** (Git-ignored) | The checkpoint contents, the image size used for training, and the thresholds could not be inspected. |
| Python environment | Python 3.15.0. `torch` is **not installed**. | No script was executed. Only a syntax check (`ast.parse`) and a notebook JSON-validity check were run, and both passed. |
| Dependency manifest | **None** (`requirements.txt`, `pyproject.toml` and `environment.yml` are absent) | The README gives an unpinned `pip install` line. |
| Tests | **None** | — |

All metric values quoted below come from the README. They are reported as the README states them and were **not reproduced** during this audit.

---

## 1. Existing architecture

```text
data/raw/trainLabels.csv + data/extracted/train/*.jpeg      (local, ignored)
        │
        ▼
scripts/01_audit.py ──► reports/audited_images.csv, audit_failures.csv
        │
        ▼
scripts/02_split.py ──► data/splits/{train,validation,test}.csv  (patient-grouped)
        │
        ▼
scripts/03_preprocess.py ──► data/processed/images/<id>.jpg (640×640)
        │                    reports/processed_metadata.csv, preprocessing_failures.csv
        │                    preprocessing_config.json  (OVERWRITTEN on every run)
        ▼
scripts/04_validate.py  (integrity checks; currently asserts 512×512 → fails)
        │
        ▼
src/dataset.py  (runtime: crop_retina → Ben Graham → augment → normalise)
        │
        ▼
src/train.py    (Optuna HPO → final training → threshold tuning on validation)
        │        └─► models/<name>/best_model.pth, optimization_results.csv
        ▼
src/evaluate.py (test set, 4-flip TTA) ──► reports/<name>_metrics.csv,
        │                                  <name>_test_predictions.csv,
        │                                  <name>_confusion_matrix.png
        ▼
notebooks/01_eda.ipynb, notebooks/02_model_comparison.ipynb
```

There is no package structure. `src/` is not an installable package, and `evaluate.py` imports from `train.py` and `dataset.py` through the script directory on `sys.path`. The scripts must be run as `python src/train.py ...`.

### 1.1 Pipeline stage → implementation map

| # | Stage | Where | What it actually does |
|---|---|---|---|
| 1 | Dataset loading (raw) | [`scripts/01_audit.py`](../scripts/01_audit.py) | Reads `trainLabels.csv` (`image`, `level`). Finds `<id>.jpeg/.jpg/.png` under `data/extracted/train`. |
| 2 | Dataset audit | [`scripts/01_audit.py`](../scripts/01_audit.py) | Fails on duplicate image IDs, rejects labels outside 0–4, checks that files exist, runs `PIL.verify()`, and records width, height, mode and byte size. |
| 3 | Split | [`scripts/02_split.py`](../scripts/02_split.py) | `patient_id` = image ID without `_left`/`_right`. An outer `StratifiedGroupKFold(5, shuffle=True, random_state=42)` takes the first fold as **test (about 20%)**. An inner split with the same settings on the remainder takes its first fold as **validation (about 16%)**, leaving **train (about 64%)**. The script asserts patient disjointness. |
| 4 | Offline preprocessing | [`scripts/03_preprocess.py`](../scripts/03_preprocess.py) `preprocess_image` | EXIF transpose → RGB → crop to the bounding box of pixels with mean intensity > 15 → `thumbnail` (Lanczos, down-scale only) → centre-pad black to 640×640 → JPEG q95. Existing valid outputs are skipped, so the step can be resumed. |
| 5 | Validation | [`scripts/04_validate.py`](../scripts/04_validate.py) | Checks unique IDs, labels, split names, image existence/size/mode, patient isolation, and that every split row is accounted for. Runs at module level and uses `assert`. |
| 6 | Runtime preprocessing | [`src/dataset.py`](../src/dataset.py) `load_image` | `cv2.imread` → RGB → `crop_retina` (crops again, pads to square, `INTER_AREA` resize to 640) → `ben_graham` (Gaussian σ = 640/50 subtraction, then pixels outside a 0.95-radius circle set to grey 128). This runs **on the CPU, per sample, every epoch**. |
| 7 | Augmentation | [`src/dataset.py`](../src/dataset.py) `TRAIN_TRANSFORM` | Horizontal flip, vertical flip, `RandomAffine(180°, scale 0.9–1.1, fill 128)`, then ImageNet normalisation. `TEST_TRANSFORM` applies normalisation only. |
| 8 | Model | [`src/train.py`](../src/train.py) `create_model` | torchvision ResNet18 or EfficientNet-B0 with ImageNet weights. The head is replaced by `Dropout → Linear(·, 1)`, so the model outputs a **single regression value** (ordinal grade). |
| 9 | Training | [`src/train.py`](../src/train.py) `train_model`, `objective`, `main` | AdamW + cosine LR + SmoothL1 loss + CUDA AMP (fp16 autocast + GradScaler). `WeightedRandomSampler` uses weights ∝ 1/√(class count). Optuna runs 6 trials × 4 epochs over LR, weight decay, dropout and batch size (`{16,32}` for ResNet18, `{8}` for EfficientNet-B0). The final model trains for 25 epochs and keeps the best epoch by validation QWK with the default thresholds. Decision thresholds are then tuned on validation with TTA by coordinate descent. |
| 10 | Checkpoint save | [`src/train.py`](../src/train.py) `train_model` / `main` | `torch.save` dict with `model_state_dict`, `qwk`, `thresholds`, `task`, `model_name`, `dropout`, `learning_rate`, `weight_decay`, `batch_size`, `epoch` and `qwk_tta_tuned`. |
| 11 | Checkpoint load | [`src/evaluate.py`](../src/evaluate.py) `main` | `torch.load(..., weights_only=False)` → `create_model(pretrained=False)` → `load_state_dict`. |
| 12 | Evaluation | [`src/evaluate.py`](../src/evaluate.py) | Test set with 4-flip TTA. Accuracy, balanced accuracy, macro P/R/F1, QWK (tuned thresholds) and QWK (default thresholds) go to CSV. The classification report is **printed only**. Count and row-normalised confusion matrices are saved as a PNG. Predictions are saved as `actual, raw, predicted` with **no image ID**. |
| 13 | EDA and comparison | [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb), [`notebooks/02_model_comparison.ipynb`](../notebooks/02_model_comparison.ipynb) | Class distribution plots, sample grid, per-split distribution, and a metric comparison table/bar chart. No cell outputs are saved in Git. |

---

## 2. Current implementation status

| Capability | Status |
|---|---|
| Label/image audit | ✅ Implemented |
| Patient-isolated stratified split | ✅ Implemented and asserted |
| Offline preprocessing (crop/resize/pad) | ✅ Implemented and resumable |
| Post-preprocessing validation | ⚠️ Implemented but **broken** (expects 512×512) |
| Dataset/augmentation | ✅ Implemented. ⚠️ Depends on a `processed_path` column that the split script does not produce (see P1). |
| Two-backbone training with AMP and HPO | ✅ Implemented |
| Validation-tuned ordinal thresholds | ✅ Implemented |
| Test evaluation (metrics, confusion matrix) | ✅ Implemented (partially persisted) |
| Training/validation curves | ❌ Not implemented. Per-epoch loss and QWK are printed only and never saved. |
| Reproducibility controls (seeds, pinned deps, split checksums) | ❌ Missing (only the split uses `random_state=42`) |
| Central configuration / portable paths | ❌ Missing (`D:\DiabeticRetinopathy` is hardcoded in 6 scripts + 2 notebooks) |
| Tests / CI | ❌ Missing |
| Single-image inference | ❌ Missing |
| Explainability | ❌ Missing |
| API / SDK / deployment | ❌ Missing |
| Model card / data card | ❌ Missing (the README has a good disclaimer) |

---

## 3. Existing dependencies

Inferred from imports, because there is no manifest and no versions are pinned:

| Package | Used in |
|---|---|
| `torch`, `torchvision` | `src/*` |
| `optuna` | `src/train.py` |
| `scikit-learn` | `scripts/02_split.py`, `src/train.py`, `src/evaluate.py` |
| `opencv-python` (`cv2`) | `src/dataset.py` |
| `Pillow` | `scripts/*`, `src/dataset.py` |
| `numpy`, `pandas` | everywhere |
| `tqdm` | `scripts/01_audit.py`, `scripts/03_preprocess.py`, `src/train.py` |
| `matplotlib`, `seaborn` | `src/evaluate.py`, notebooks |
| `jupyter` (implicit) | notebooks |

Python version is unspecified. The audit machine has Python 3.15. Before Phase 1, check whether the PyTorch/CUDA build needed for the RTX 3060 supports that version. A dedicated 3.11 or 3.12 virtual environment is the conservative choice.

---

## 4. Identified problems

Severity: **High** means it breaks reproducibility or correctness. **Medium** means it weakens the evidence or maintainability. **Low** means it is cosmetic or minor.

### 4.1 Pipeline correctness

| ID | Sev. | Problem | Evidence |
|---|---|---|---|
| P1 | **High** | **Training cannot run from the committed scripts alone.** `RetinopathyDataset` reads `df["processed_path"]` from `data/splits/*.csv`. `02_split.py` writes only the audit columns plus `patient_id` and `split`. `processed_path` is written only to `reports/processed_metadata.csv`. `git log -S processed_path` shows no committed code that has ever added it to the split CSVs. The local split files were therefore probably changed by an **undocumented manual step**, which is a reproducibility gap. `01_eda.ipynb` relies on the same column. | `src/dataset.py:88`, `scripts/02_split.py:84-86`, `scripts/03_preprocess.py:107` |
| P2 | **High** | `04_validate.py` asserts `(512, 512)`, but preprocessing produces 640×640. The README documents this as a known issue. | `scripts/04_validate.py:40`, `scripts/03_preprocess.py:19` |
| P3 | **High** | **The provenance of the reported results is unverifiable.** The README results table and the 512→640 change were added in the same commit (`b1bdd37`). The checkpoint does not record the image size, preprocessing config, code version or split hash, so it cannot be shown that the reported metrics come from the current code. | `src/train.py` checkpoint dict, `git show b1bdd37` |
| P4 | Medium | **Preprocessing is split across two implementations.** Black-border cropping is implemented twice: PIL/NumPy in `03_preprocess.py` and OpenCV in `crop_retina`. The Ben Graham step exists only at runtime. `preprocessing_config.json` describes the offline step only and omits crop threshold 15, Ben Graham σ, circle mask 0.95, grey fill 128 and normalisation. Any future inference path must run **offline preprocess → JPEG re-encode → crop_retina → ben_graham → normalise** to match training. This is the main train/inference skew risk. | `scripts/03_preprocess.py:26-39`, `src/dataset.py:18-59` |
| P5 | Medium | `03_preprocess.py` **overwrites the tracked file `preprocessing_config.json`** on every run. It is a generated artefact written into the source tree, and nothing reads it: `IMAGE_SIZE` is separately hardcoded in three files. | `scripts/03_preprocess.py:168-183`, `src/dataset.py:9` |
| P6 | Medium | `load_image` does not check `cv2.imread` for a `None` return. A corrupt or missing file raises an opaque `cv2.error` inside a DataLoader worker. | `src/dataset.py:54` |
| P7 | Low | The `ben_graham` "docstring" appears after a statement, so it is a no-op string rather than a docstring. | `src/dataset.py:40-41` |
| P8 | Low | In `03_preprocess.py`, `from PIL import Image, ImageOps` is imported twice. `thumbnail` never up-scales, so source images smaller than 640 px stay smaller and are padded. `crop_retina` then up-scales them at runtime. | `scripts/03_preprocess.py:5,24,35` |

### 4.2 Data leakage and split methodology

| ID | Sev. | Finding |
|---|---|---|
| L1 | ✅ OK | **Patient-level grouping is appropriate** for this dataset. IDs follow `<patient>_left/right`, and grouping keeps both eyes of one patient in the same split. The script asserts disjointness, and `04_validate.py` checks it again. |
| L2 | ✅ OK | **The test set is never used for model selection.** Optuna, epoch selection and threshold tuning all use validation only. No test leakage was found. |
| L3 | Medium | **Validation is reused three times**: hyperparameter search, best-epoch selection and threshold tuning. Validation QWK (including `qwk_tta_tuned`) is therefore optimistically biased and should not be reported as a generalisation estimate. Only test metrics should be used for that. |
| L4 | Medium | **Split stability depends on library versions and input order.** `StratifiedGroupKFold(shuffle=True)` results depend on the scikit-learn version and the row order of `audited_images.csv`. Re-running `02_split.py` with a different environment could **silently produce a different split**. No hash or manifest of the existing split is stored. |
| L5 | Low | Stratification uses image-level labels, while grouping is by patient. Left and right eyes can have different grades, so class balance across splits is approximate. Actual split counts must be checked from the local CSVs. |
| L6 | Medium | **Duplicate detection covers IDs only.** Byte-identical or near-duplicate images under different IDs (for example, a patient re-imaged under another ID) would not be detected and could cross split boundaries. If both `<id>.jpeg` and `<id>.png` exist, the audit silently takes the first match. Content-hash duplicate checking is missing. |
| L7 | ✅ OK | Data-dependent statistics are not computed on validation or test data. The sampler weights use train labels only, and normalisation uses fixed ImageNet statistics. |

### 4.3 Labels and class imbalance

- Labels are validated to {0,…,4} in `01_audit.py` and `04_validate.py`. The ordinal regression decoding `np.digitize(pred, thresholds)` correctly maps to 0–4, and the threshold search keeps cut-points sorted.
- The README describes the dataset as imbalanced. The actual counts are only in the local Git-ignored reports and were **not available** to this audit. Imbalance is handled by 1/√frequency oversampling and validation-tuned thresholds. There is no class-weighted loss and no per-class threshold analysis beyond the confusion matrix.
- The reported test macro F1 (0.51–0.58) is much lower than accuracy (0.77–0.81) in the README. This is consistent with weak minority-class performance, which accuracy hides. The README already states this.

### 4.4 Reproducibility

| ID | Sev. | Problem |
|---|---|---|
| R1 | High | No global seeding: `torch`, `numpy`, `random`, DataLoader workers, the `WeightedRandomSampler` generator and the Optuna `TPESampler` are all unseeded. `cudnn.benchmark = True` also adds nondeterminism. |
| R2 | High | No pinned dependencies or Python version. |
| R3 | Medium | The Optuna study is in-memory (no `storage=`), so it cannot be resumed or audited beyond `optimization_results.csv`. |
| R4 | Medium | The checkpoint lacks the preprocessing config, class names, normalisation statistics, library versions, git commit and split hash. |
| R5 | Medium | Hardcoded `PROJECT = D:\DiabeticRetinopathy` in all scripts and notebooks. Generated manifests store absolute paths (`source_path`, `processed_path`), so they are not portable. |
| R6 | Low | Both notebooks declare a `python 2.7.6` kernel in their metadata. This is cosmetic, but misleading. |

### 4.5 GPU and compute efficiency (RTX 3060, 6 GB)

- ✅ AMP fp16 is used for training and inference. Images are streamed from disk, and the whole dataset is never loaded onto the GPU. `pin_memory` and `non_blocking` transfers are used.
- ⚠️ **CPU bottleneck:** `crop_retina` and `ben_graham` are deterministic, yet they are recomputed per sample per epoch at 640². A 7×σ Gaussian blur on about 22k images per epoch, with only `NUM_WORKERS = 3`, probably leaves the GPU waiting for data. This has **not been measured**. Caching the deterministic output would require approval, because it is a preprocessing change.
- ⚠️ EfficientNet-B0 at 640² is limited to **batch 8** with BatchNorm, which gives noisy BN statistics. There is no gradient accumulation and no `channels_last`.
- ⚠️ On out-of-memory errors, `objective` prunes the trial, but the model and optimiser are not released before `empty_cache()` (the `del` comes after the loop). This can lead to further OOMs in the same process.
- `evaluate.py` imports `train.py`, which pulls in Optuna and sets global cuDNN flags during evaluation.

### 4.6 Duplicate code and hardcoding

- `PROJECT` path is in 8 places. `IMAGE_SIZE` is in 3 places, and they disagree (640/640/512). `CLASS_NAMES` is in 2 places. Split names `["train","validation","test"]` are in 3 places. Crop logic is implemented twice. Patient-isolation checks are implemented twice.
- Training settings (`N_TRIALS`, epochs, batch sizes, `NUM_WORKERS`, Optuna search ranges, `DEFAULT_THRESHOLDS`) are module constants, not configuration.

### 4.7 Safety and robustness for future serving

- `torch.load(weights_only=False)` unpickles arbitrary objects. It is acceptable for local self-produced files, but **unsafe** for an API loading externally supplied checkpoints. The reason is that the stored thresholds and QWK values are NumPy scalars.
- `04_validate.py` relies on `assert`, which is removed under `python -O`.
- No logging framework is used, only `print`. There is currently no risk of image data appearing in logs, and that must be preserved.

### 4.8 Missing tests

There are no unit, integration or regression tests. Code that is high-value and **testable without the dataset**: `extract_patient_id`, the split disjointness invariant, `preprocess_image` (synthetic image), `crop_retina`/`ben_graham` shapes and dtypes, `apply_thresholds`/`optimise_thresholds`, `create_model(pretrained=False)` output shape, and a checkpoint save/load round-trip.

---

## 5. Model evaluation assessment

| Requirement | Present? | Where / gap |
|---|---|---|
| Confusion matrix | ✅ Counts and row-normalised, saved as **PNG only** | `src/evaluate.py`. The raw matrix is not saved as CSV, and a missing class would cause division by zero in `cm_norm`. |
| Classification report | ⚠️ Printed to stdout, **not saved** | `src/evaluate.py` |
| Per-class precision / recall | ⚠️ Only in the printed report | Not saved to the metrics CSV |
| Macro F1 | ✅ Saved | `reports/<name>_metrics.csv` |
| Quadratic weighted kappa | ✅ Saved with tuned and default thresholds | The column `"Quadratic Weighted Kappa"` is the tuned-threshold value, so the name is ambiguous. |
| Balanced accuracy | ✅ Saved | — |
| Training / validation curves | ❌ **Missing** | Loss and validation QWK are printed per epoch and never saved. Validation loss is never computed. |
| Uncertainty of metrics | ❌ Missing | No bootstrap confidence intervals. The difference between ResNet18 and EfficientNet-B0 (QWK 0.8114 vs 0.8239 in the README) has **no significance or interval estimate**. |
| Error traceability | ❌ Missing | The predictions CSV lacks the image ID. Rows match `test.csv` order only implicitly (`shuffle=False`). |
| Clinically relevant binary view (e.g. referable DR ≥ 2) | ❌ Missing | Optional, for educational analysis only |
| Calibration / uncertainty of predictions | ❌ Missing | The regression output has no calibrated confidence. |

The methodology is sound: validation is used for tuning, and the test set is used once, with TTA applied consistently. The gaps are in **persisting** the results, **training curves** and **quantifying uncertainty**.

**README results (unverified):** ResNet18: accuracy 0.7687, macro F1 0.5080, QWK 0.7991 (default) / 0.8114 (tuned). EfficientNet-B0: 0.8144, 0.5767, 0.8215 / 0.8239. The README itself notes that these are not reproduced from a clean checkout. This audit could not verify them (see P3).

---

## 6. Reusable components

| Component | Location | Reuse plan |
|---|---|---|
| `extract_patient_id` | `scripts/02_split.py` | Move to a shared module and keep the behaviour unchanged. |
| `preprocess_image` | `scripts/03_preprocess.py` | The single source of truth for offline preprocessing. Inference must call it. |
| `crop_retina`, `ben_graham`, `load_image` | `src/dataset.py` | The runtime preprocessing used for training. Inference must call it **unchanged**. |
| `TRAIN_TRANSFORM`, `TEST_TRANSFORM`, `MEAN`, `STD` | `src/dataset.py` | Reuse as is |
| `RetinopathyDataset` | `src/dataset.py` | Reuse. Add a path-resolution fallback for P1. |
| `create_model` | `src/train.py` | Reuse for training, evaluation, inference and explainability. |
| `predict_raw`, `apply_thresholds`, `optimise_thresholds`, `qwk_score` | `src/train.py` | Reuse. These are the core ordinal decoding logic. |
| Metric block | `src/evaluate.py` | Extend it. Do not replace it. |
| Audit / validation checks | `scripts/01_audit.py`, `scripts/04_validate.py` | Extend with content hashing and config-driven image size. |
| Notebooks | `notebooks/` | Keep as research artefacts. Only change their paths. |

---

## 7. Missing functionality

1. Central configuration (paths, image size, preprocessing constants, training hyperparameter ranges, thresholds).
2. Dependency manifest, Python version pin, and an installable package layout.
3. A documented, scripted step that links processed paths to the split CSVs (P1).
4. Split freezing: a manifest and checksum of the existing `train/validation/test.csv`.
5. Content-hash duplicate detection.
6. Seeding and determinism controls.
7. Persisted training history and training/validation curves.
8. Richer persisted evaluation: classification report, per-class metrics, confusion matrix CSV, bootstrap CIs, and predictions with image IDs.
9. A single preprocessing + inference module with train/inference parity tests.
10. Self-describing, safely loadable checkpoints.
11. Explainability (for example Grad-CAM), with clear statements that it is not clinical validation.
12. Inference API with input validation and privacy-safe logging.
13. Python SDK client.
14. Containerised deployment (CPU and CUDA) and CI.
15. Model card and data card that state the limitations.
16. Automated tests.

---

## 8. Recommended improvements (prioritised)

1. **Freeze the assessment first.** Tag `b1bdd37` (for example `assessment-v1`) so the original submission can always be checked out. Record checksums of the existing local split CSVs **before** touching any pipeline code.
2. **Fix the reproducibility blockers without changing behaviour.** Add a config file and resolve paths from it, with the current values as defaults. Add `requirements.txt` with pins. Make `04_validate.py` read the image size from config. Add a documented step for `processed_path` that **joins** `processed_metadata.csv` onto the existing splits instead of regenerating them. Stop overwriting the tracked `preprocessing_config.json`.
3. **Add tests on synthetic data** for every reusable function listed above.
4. **Unify preprocessing for inference** by *calling* the existing functions, not reimplementing them. Prove parity with a test.
5. **Persist evaluation and training history**: curves, full reports, CIs and image-level predictions. Re-run evaluation on the existing checkpoints to reproduce the README numbers, or to record that they cannot be reproduced.
6. **Optional, approval required:** seeding/determinism, cached Ben Graham output, gradient accumulation for EfficientNet-B0. These may change results, so they need new experiments and must not be presented as improvements without them.
7. Then add explainability, the API, the SDK and deployment, in that order.

The phase-by-phase plan is in [`implementation_roadmap.md`](implementation_roadmap.md).
