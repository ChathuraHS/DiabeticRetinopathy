# Implementation Roadmap

This roadmap is based on the findings in [`project_audit.md`](project_audit.md). Each phase is self-contained, ends with tests and documentation, and **requires explicit approval before the next phase starts**.

## Guiding rules (apply to every phase)

- **Preserve the assessment.** The original submission stays reproducible from commit `b1bdd37` (proposed tag: `assessment-v1`). Existing scripts keep their CLI and default behaviour unless a change is explicitly approved.
- **Never regenerate the existing split.** `data/splits/*.csv` is treated as frozen input. New code reads the existing splits and verifies them; it never re-splits silently.
- **No unapproved changes to model behaviour.** Changes to the architecture, preprocessing, training configuration or split need separate approval and new experiments. Any metric is reported only after the run that produced it has been executed.
- **Tests must run without the 88 GB dataset.** They use small synthetic fundus-like images and `pretrained=False` models, and they run on the CPU.
- **Keep generated artefacts out of Git**: data, checkpoints, reports, caches and credentials.
- **Educational use only.** User-facing outputs (CLI, API, SDK, Grad-CAM) carry a disclaimer that this is not a medical diagnosis.

## Phase overview

| Phase | Title | Changes model results? |
|---|---|---|
| 1 | Foundation: configuration, dependencies, packaging, test harness | No |
| 2 | Data integrity and split governance | No |
| 3 | Unified preprocessing and single-image inference | No (parity-tested) |
| 4 | Training observability and reproducibility | Only if opt-in options are used; defaults stay unchanged |
| 5 | Evaluation completeness and result reproduction | No (re-runs evaluation on existing checkpoints) |
| 6 | Explainability (Grad-CAM) | No |
| 7 | Inference REST API | No |
| 8 | Python SDK | No |
| 9 | Deployment, CI, model and data cards | No |
| 10 *(optional)* | Controlled experiments (e.g. cached Ben Graham, grad accumulation, seeds) | **Yes**: new, separately reported runs |

---

## Phase 1 — Foundation

**Goal:** make the existing code runnable from any checkout location, with pinned dependencies and a test harness, without changing behaviour.

| Item | Details |
|---|---|
| **Reuse** | All existing functions as they are |
| **Modify** | `scripts/01_audit.py`, `02_split.py`, `03_preprocess.py`, `04_validate.py`, `src/train.py`, `src/evaluate.py`, `src/dataset.py`: replace hardcoded `PROJECT`, `IMAGE_SIZE` and constants with values from config. **Defaults must equal the current values.** `04_validate.py`: read the image size from config (fixes P2) and wrap the code in `main()`. `03_preprocess.py`: stop overwriting the tracked `preprocessing_config.json` and write the effective config to `reports/` instead (P5). Remove the duplicate import. Notebooks: replace only the `PROJECT` line with a config lookup. Fix the notebook kernel metadata. `README.md`: update the setup instructions. |
| **New** | `configs/default.yaml` (paths relative to the project root, preprocessing, training and evaluation constants, mirroring the current values exactly). `src/dr/config.py`, a small typed loader (dataclasses) with an environment-variable override (`DR_PROJECT_ROOT`) for the data location (e.g. `D:\DiabeticRetinopathy`). `requirements.txt` (pinned runtime). `requirements-dev.txt` (`pytest`, `ruff`). `pyproject.toml` (package metadata, pytest/ruff config, `src/` layout). `tests/conftest.py` (synthetic image fixtures). Initial tests. |
| **Dependencies** | `pyyaml`, `pytest`, `ruff` (dev). PyTorch is installed using the official selector for CUDA (RTX 3060). |
| **Tests** | Config loads, and the defaults equal the previous constants (guards against silent behaviour change). `extract_patient_id` (valid, invalid suffix, no underscore). `apply_thresholds` boundaries (0.49→0, 0.5→1, 3.5→4, negatives, >4). `optimise_thresholds` returns sorted thresholds and QWK ≥ the default. `create_model(..., pretrained=False)` output shape `(B, 1)` for both backbones on the CPU. Validator image-size check against a config value. |
| **Risks** | Python 3.15 may lack PyTorch wheels, so a 3.11/3.12 virtual environment is recommended. A config refactor can change behaviour by accident; this is mitigated by "defaults equal old constants" tests. `src/` imports currently rely on the script directory; converting to a package must keep `python src/train.py --model ...` working (thin wrapper). |

## Phase 2 — Data integrity and split governance

**Goal:** freeze and verify the existing split, resolve P1 reproducibly, and detect content duplicates.

| Item | Details |
|---|---|
| **Reuse** | `extract_patient_id`, the patient-isolation checks, `processed_metadata.csv` |
| **Modify** | `scripts/01_audit.py`: optionally record the SHA-256 of each source image, and report (not fail on) multiple extensions for one ID. `scripts/04_validate.py`: verify split checksums and the presence of `processed_path`. `src/dataset.py` `RetinopathyDataset`: clear error message if `processed_path` is missing. README. |
| **New** | `scripts/02b_attach_processed_paths.py`: **joins** `processed_path` from `reports/processed_metadata.csv` onto the existing `data/splits/*.csv` by `image`. It writes the result as new files (e.g. `data/splits/<split>_processed.csv`) or makes a backup first, and **never changes the split membership**. `scripts/05_split_manifest.py`: writes `data/splits/split_manifest.json` with per-split row counts, class counts, patient counts and SHA-256 of each CSV; `--verify` mode. `scripts/06_duplicate_check.py`: exact (SHA-256) and optional perceptual-hash duplicate report, with a cross-split duplicate flag. It writes a report only and **does not drop images**; any removal would be a separate, approved decision. `docs/data_card.md`: dataset description with class distribution taken from the actual manifest. |
| **Dependencies** | `imagehash` (optional, for perceptual hashing) |
| **Tests** | The join preserves row count, order and split membership exactly. The join fails loudly on missing IDs. Manifest round-trip and tamper detection. Duplicate detector on synthetic identical and near-identical images. Patient isolation check fails on an injected overlap. |
| **Risks** | Hashing about 88 GB is I/O-heavy (one-off; make it resumable). If duplicates crossing splits are found, they **must be reported, not silently fixed**: fixing them changes the split and invalidates the assessment results. Perceptual-hash thresholds can produce false positives. |

## Phase 3 — Unified preprocessing and single-image inference

**Goal:** one importable preprocessing path that reproduces the training input exactly, plus a CLI to predict a single image.

| Item | Details |
|---|---|
| **Reuse** | `preprocess_image` (03_preprocess), `crop_retina`, `ben_graham`, `TEST_TRANSFORM`, `create_model`, `apply_thresholds`, the TTA logic in `predict_raw` |
| **Modify** | Move `preprocess_image` into `src/dr/preprocessing.py` and import it back into `scripts/03_preprocess.py` (no behaviour change). `src/dataset.py`: import from the shared module, fix the misplaced docstring (P7), and add a clear error for unreadable images (P6). |
| **New** | `src/dr/preprocessing.py`: offline step + runtime step + `preprocess_for_model(pil_image) -> tensor`. This replicates *offline → in-memory JPEG q95 re-encode → crop_retina → ben_graham → normalise*, matching the training path. `src/dr/inference.py`: `Predictor` class (load checkpoint, predict raw score → grade, optional TTA, returns the raw score and grade with a disclaimer). `scripts/predict.py` CLI. `src/dr/checkpoint.py`: safe loader that tries `weights_only=True` first, and uses `weights_only=False` only for trusted legacy local files when an explicit flag is set. |
| **Dependencies** | None new |
| **Tests** | **Parity test**: for a synthetic image, the tensor from `preprocess_for_model` equals the tensor from `03_preprocess` → save → `RetinopathyDataset[i]` (within JPEG tolerance, ideally exact). Invalid inputs (non-image bytes, zero-size, grayscale, CMYK, huge dimensions) raise typed errors. Predictor output range and grade type. Legacy checkpoint loading works with a synthetic checkpoint shaped like the current one. |
| **Risks** | Small numeric differences between PIL and OpenCV paths or JPEG re-encoding. The parity test defines the acceptable tolerance. The model must not be presented as a diagnostic tool. Legacy checkpoints need `weights_only=False`, a pickle security risk limited to trusted local files. |

## Phase 4 — Training observability and reproducibility

**Goal:** save training history and curves, record provenance in checkpoints, and offer opt-in determinism. **Defaults reproduce the current training behaviour.**

| Item | Details |
|---|---|
| **Reuse** | `train_model`, `objective`, `create_loaders`, `optimise_thresholds` |
| **Modify** | `src/train.py`: append per-epoch `train_loss`, `val_loss` (new, computed with the same SmoothL1 loss) and `val_qwk` to `models/<name>/history.csv`. Add a curve-plotting helper. Add provenance to the checkpoint: config snapshot, git commit, split manifest hash, library versions, class names, normalisation statistics, image size. Store thresholds as plain Python floats so that `weights_only=True` works. Release memory properly on OOM. Optional `--seed`, `--deterministic` and `--optuna-storage sqlite:///...` flags (off by default). Optional gradient accumulation (`--accum-steps`, default 1). |
| **New** | `src/dr/reproducibility.py` (`seed_everything`, worker init function). `scripts/plot_training_curves.py`. |
| **Dependencies** | None new (`matplotlib` already used) |
| **Tests** | A tiny CPU training run (2 epochs, about 16 synthetic images, ResNet18 with `pretrained=False`, 64 px via config) produces `history.csv` with the expected columns and a loadable checkpoint with provenance fields. With the seed set, two runs on the CPU give identical losses. The checkpoint loads with `weights_only=True`. |
| **Risks** | Computing validation loss adds a small amount of time per epoch. Seeds and determinism can slow cuDNN and change results relative to the assessment, so they are **opt-in**. A full retraining run on the RTX 3060 is long (25 epochs × 2 models plus HPO); this phase does not require retraining unless approved. |

## Phase 5 — Evaluation completeness and result reproduction

**Goal:** save every required metric, add uncertainty, and try to reproduce the README numbers from the existing checkpoints.

| Item | Details |
|---|---|
| **Reuse** | The `src/evaluate.py` metric block, `predict_raw`, `apply_thresholds` |
| **Modify** | `src/evaluate.py`: save `classification_report` as JSON/CSV, per-class precision/recall/F1/support, the raw and normalised confusion matrix as CSV, and predictions **with `image` and `patient_id`**. Rename ambiguous columns while keeping the old names as aliases for `02_model_comparison.ipynb`. Guard against division by zero in `cm_norm`. Add a `--no-show` flag for headless runs. `notebooks/02_model_comparison.ipynb`: add CI columns. |
| **New** | `src/dr/metrics.py` (pure functions: metric bundle; patient-level bootstrap CIs for QWK, macro F1 and accuracy; optional referable-DR (grade ≥ 2) sensitivity/specificity, labelled as educational analysis). `scripts/compare_models.py` (paired bootstrap of the QWK difference between two prediction files). `docs/evaluation.md`. |
| **Dependencies** | None new |
| **Tests** | Metric functions on hand-computed toy examples (perfect, all-wrong, single-class edge cases). Bootstrap determinism with a seed. Resampling by patient, not by image. Saved files have the expected schemas. |
| **Risks** | The README numbers may **not** reproduce (P3). If they do not, report the discrepancy honestly and do not tune to match. Evaluation needs the local checkpoints and processed test images. If these are missing, only the synthetic tests can run. |

## Phase 6 — Explainability

**Goal:** Grad-CAM heatmaps for the regression output, for educational inspection.

| Item | Details |
|---|---|
| **Reuse** | `create_model`, the Phase 3 `Predictor` and preprocessing |
| **Modify** | `src/dr/inference.py`: optional `explain=True` |
| **New** | `src/dr/explainability.py`: Grad-CAM implemented directly with hooks, about 80 lines, to avoid a heavy dependency. Target layers: `layer4` for ResNet18 and `features[-1]` for EfficientNet-B0. The output is overlaid on the *preprocessed* image. `scripts/explain.py`. `docs/explainability.md`, which states that heatmaps show model attention, are **not lesion detection, not clinical validation**, and can be misleading. |
| **Dependencies** | None (alternative: `pytorch-grad-cam`, if preferred) |
| **Tests** | The heatmap has the input spatial shape and values in [0, 1]. Hooks are removed after the call (no memory growth). Works on the CPU with `pretrained=False`. Sanity check: the heatmap changes when model weights are randomised. |
| **Risks** | Grad-CAM on a single regression output is less established than for classification logits. Heatmaps at 640² with TTA add VRAM use, so generate them one image at a time. |

## Phase 7 — Inference REST API

**Goal:** a local FastAPI service that wraps the `Predictor`.

| Item | Details |
|---|---|
| **Reuse** | Phase 3 `Predictor` and preprocessing, Phase 6 explainability, config |
| **Modify** | `configs/default.yaml`: `api` section (model path, max upload size, allowed MIME types, device) |
| **New** | `api/main.py` (FastAPI app: `POST /predict`, `POST /explain`, `GET /health`, `GET /model-info`). `api/schemas.py` (Pydantic response including the disclaimer, raw score, grade and model version). `api/security.py` (size and type limits, decoding-bomb protection via `Image.MAX_IMAGE_PIXELS`, request IDs). Logging that **never records image bytes, filenames or per-request predictions**. `tests/api/`. `docs/api.md`. |
| **Dependencies** | `fastapi`, `uvicorn`, `python-multipart`, `httpx` (tests) |
| **Tests** | `TestClient` with a synthetic image and a tiny untrained model loaded through config. Rejects oversized, non-image and corrupt uploads with 4xx and a safe message. A log-capture test shows that no image data or prediction values are logged. `/health` responds when no model is loaded. |
| **Risks** | Model loading time and GPU memory contention with training. Without authentication the service is local-only, which must be documented. Uploaded images may be sensitive, so process them in memory and never save them to disk. |

## Phase 8 — Python SDK

**Goal:** a small client library for the API.

| Item | Details |
|---|---|
| **Reuse** | API schemas (shared Pydantic models or mirrored dataclasses) |
| **New** | `sdk/dr_client/` (`Client.predict(path_or_bytes)`, `Client.explain(...)`, typed results, timeouts, retries, error classes). `sdk/pyproject.toml`. `sdk/README.md`. `tests/sdk/` |
| **Dependencies** | `httpx` |
| **Tests** | Against the in-process FastAPI app (`httpx` ASGI transport): success, validation error mapping, timeout handling |
| **Risks** | Schema drift between the API and the SDK. Mitigated by tests that run both together. |

## Phase 9 — Deployment, CI and documentation

**Goal:** a reproducible container and automated checks.

| Item | Details |
|---|---|
| **Reuse** | Everything above |
| **New** | `deploy/Dockerfile.cpu`, `deploy/Dockerfile.cuda`. `deploy/docker-compose.yml` (the model is mounted as a volume, **not baked into the image or Git**). `.dockerignore`. `.github/workflows/ci.yml` (ruff + pytest on CPU, no data). `docs/model_card.md` (intended use, the README metrics labelled with how they were produced, limitations, dataset bias, not a medical device). `docs/deployment.md` |
| **Modify** | `README.md` (architecture overview and links). `.gitignore` (caches, `*.pth`, `*.db`, `mlruns/` if used) |
| **Dependencies** | Docker (local), GitHub Actions |
| **Tests** | CI runs the full synthetic test suite. Container smoke test: `/health` returns 200 on the CPU image. |
| **Risks** | CUDA image size and driver compatibility. CI cannot run GPU or real-data tests. Must not claim regulatory or security certification. |

## Phase 10 (optional) — Controlled experiments

These are only started on explicit request. Each experiment is a new, separately named run evaluated on the **same frozen test split**, compared against reproduced baselines with paired bootstrap CIs (Phase 5).

| Candidate | Expected effect | Risk |
|---|---|---|
| Cache deterministic `crop_retina` + `ben_graham` output to disk | Faster epochs (removes the CPU bottleneck) | Extra disk space; must be bit-identical to the on-the-fly path (parity test) |
| Gradient accumulation for EfficientNet-B0 (effective batch 32) | More stable optimisation | Interacts with BatchNorm; results may differ |
| Seeded, deterministic runs × multiple seeds | Variance estimate across seeds | Increases GPU time |
| `channels_last` + AMP | Throughput | Small numeric differences |

No claim of improvement is made unless these runs are actually executed.

---

## Cross-phase file map (summary)

| Existing file | Phases that modify it |
|---|---|
| `scripts/01_audit.py` | 1, 2 |
| `scripts/02_split.py` | 1 (paths only; **split logic untouched**) |
| `scripts/03_preprocess.py` | 1, 3 |
| `scripts/04_validate.py` | 1, 2 |
| `src/dataset.py` | 1, 2, 3 |
| `src/train.py` | 1, 4 |
| `src/evaluate.py` | 1, 5 |
| `notebooks/*.ipynb` | 1 (paths), 5 (comparison CIs) |
| `preprocessing_config.json` | 1 (no longer overwritten; becomes the read-only reference or moves into `configs/`) |
| `README.md` | Every phase |
| `.gitignore` | 1, 9 |
