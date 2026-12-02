# Diabetic Retinopathy API

FastAPI service around the trained model. It uses the Python SDK (`sdk/`, class `DRClient`), which in turn reuses the project's `src/` code, so there is no second prediction pipeline.

> **Educational use only. Not a medical device. Predictions are not diagnoses and must not guide clinical decisions or treatment.** The API has no authentication, so run it locally or behind your own access controls.

## Install

From the repository root, in a Python 3.10+ environment (install PyTorch first from <https://pytorch.org> for GPU support):

```bash
pip install -e ./sdk[inference]
pip install -r api/requirements.txt
```

You also need a trained checkpoint (default `models/efficientnet_b0/best_model.pth`). For approximate class probabilities and `target_class` explanations, run `python src/explain.py calibrate --model efficientnet_b0` once; without it, `probabilities` and `confidence` are `null`.

## Run

From the repository root (simplest — launches both the built-in Web UI and REST API):

```bash
python scripts/run_web.py
```

Or run directly from the **`api/`** folder (the folder that contains the `app` package):

```bash
cd api
uvicorn app.main:app --reload
```

Then open:
- **Web UI:** <http://127.0.0.1:8000/> (upload a retinal fundus image, view predicted grade, severity score, approximate probabilities, and Grad-CAM attention overlay)
- **Swagger UI:** <http://127.0.0.1:8000/docs>

PowerShell, using another checkpoint on the CPU:

```powershell
cd api
$env:DR_API_MODEL_PATH = "..\models\resnet18\best_model.pth"
$env:DR_API_DEVICE = "cpu"
uvicorn app.main:app --port 8000
```

Use `--reload` only during development. The model is loaded **once at startup**. If loading fails, the API still starts and `/health` reports `"model_loaded": false` with the reason (set `DR_API_REQUIRE_MODEL=true` to refuse to start instead). Prediction endpoints then return `503`.

## Environment variables

Prefix `DR_API_`. They can also go in `api/.env` (Git-ignored).

| Variable | Default | Meaning |
|---|---|---|
| `DR_API_MODEL_PATH` | `<repo>/models/efficientnet_b0/best_model.pth` | Checkpoint written by `src/train.py` (only load files you created) |
| `DR_API_CALIBRATION_PATH` | auto | Ordinal calibration JSON (found next to the checkpoint or in `reports/explainability/`) |
| `DR_API_BACKEND_DIR` | `<repo>/src` | Folder with the project's `src` modules |
| `DR_API_DEVICE` | `auto` | `auto` (CUDA if available, else CPU), `cpu` or `cuda` |
| `DR_API_TTA` | `true` | Average four flip views, as in evaluation (4x compute per request) |
| `DR_API_REQUIRE_MODEL` | `false` | Exit at startup if the model cannot load |
| `DR_API_RELEASE_GPU_MEMORY` | `true` | Empty the CUDA cache after each request |
| `DR_API_MAX_UPLOAD_MB` | `10` | Maximum upload size (`413` above it) |
| `DR_API_CORS_ORIGINS` | empty (CORS off) | Comma-separated allowed origins, e.g. `http://localhost:3000` |
| `DR_API_LOG_LEVEL` | `INFO` | Log level |
| `DR_API_JSON_LOGS` | `true` | JSON log lines (`false` for plain text) |

`DR_PROJECT_ROOT` (used by the SDK and `configs/explainability.json`) can point to your data folder.

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /` | Built-in single-page Web UI for uploading fundus images and inspecting predictions + Grad-CAM |
| `GET /health` | API status, whether the model is loaded, application version |
| `GET /api/v1/model` | Architecture, model version, classes, input size, preprocessing, thresholds |
| `GET /api/v1/grades` | The five dataset grades (educational labels, not clinical guidance) |
| `POST /api/v1/predict` | Upload an image (`multipart/form-data`, field `file`); grade, probabilities, confidence, model version, request ID |
| `POST /api/v1/explain` | Same upload plus Grad-CAM; optional `?target_class=0..4`. Heatmap and overlay are returned as base64 PNGs inside the JSON |

Interactive documentation: **<http://127.0.0.1:8000/docs>** (Swagger UI; open an endpoint, click *Try it out*, choose a file, *Execute*) and `/redoc`. The OpenAPI schema is at `/openapi.json`.

### Behaviour

- **Uploads:** JPEG and PNG only, identified by content (not file name or content type). Limited to `DR_API_MAX_UPLOAD_MB`. The file is written to a private temporary file, validated by the SDK (readable, at least 64 px per side, at most 100 megapixels), and deleted right after the request.
- **Errors:** always `{"error": {"code": "...", "message": "...", "request_id": "..."}}`. Statuses: `413` too large, `415` not JPEG/PNG, `422` empty, corrupted or invalid input, `503` model not loaded, `500` inference failure.
- **Request IDs:** every response has an `X-Request-ID` header (also in error bodies and `request_id` fields). Send your own (8-64 characters of `A-Z a-z 0-9 . _ -`) or one is generated.
- **Logging:** one JSON line per request with request ID, method, path, status and duration. Image contents, file names and prediction results are never logged.
- **Concurrency and GPU:** inference runs one request at a time behind a lock (the SDK client is not thread-safe and a 6 GB GPU cannot hold several 640x640 Grad-CAM passes). Other requests wait. Run a single uvicorn worker per GPU; there is no job queue because no need for one has been demonstrated. `/explain` is much slower than `/predict` and CPU-only mode is slower still.
- **Versioning:** model routes live under `/api/v1`; `/health` is unversioned.

## curl examples

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/api/v1/model
curl http://127.0.0.1:8000/api/v1/grades

curl -X POST -F "file=@retina.png" http://127.0.0.1:8000/api/v1/predict
curl -X POST -F "file=@retina.png" "http://127.0.0.1:8000/api/v1/explain?target_class=2" -o explain.json
```

## Python (requests) example

```python
import base64
import requests

base = "http://127.0.0.1:8000"

with open("retina.png", "rb") as image:
    response = requests.post(f"{base}/api/v1/predict", files={"file": image})
response.raise_for_status()
result = response.json()
print(result["grade"], result["grade_name"], result["confidence"], result["request_id"])

with open("retina.png", "rb") as image:
    response = requests.post(f"{base}/api/v1/explain", files={"file": image})
if response.ok:
    overlay = base64.b64decode(response.json()["explanation"]["overlay_png_base64"])
    open("overlay.png", "wb").write(overlay)
else:
    print(response.json()["error"])   # {"code": ..., "message": ..., "request_id": ...}
```

## Limitations

- Educational model: not clinically validated, and the SDK applies the runtime preprocessing directly to the uploaded image (training used offline-preprocessed 640x640 JPEGs), so small differences from training inputs are possible.
- Probabilities are approximate ordinal pseudo-probabilities from one regression score and need the validation calibration. Heatmaps show model attention, not confirmed lesions.
- No authentication, rate limiting or HTTPS: add them in front of the API before exposing it beyond your machine. Nothing is stored, but uploaded images are processed in memory and in a short-lived temporary file.
