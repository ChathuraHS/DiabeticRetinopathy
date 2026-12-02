"""CPU-only tests for the FastAPI REST API and built-in Web UI (no httpx required)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SDK_DIR = REPO_ROOT / "sdk"
API_DIR = REPO_ROOT / "api"
for path in (str(SDK_DIR), str(API_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


async def _asgi_request(
    app: Any,
    method: str,
    target: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Minimal ASGI HTTP caller so tests run without external HTTP client packages."""
    parsed = urlsplit(target)
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    if body and not any(k == b"content-length" for k, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": parsed.path,
        "raw_path": parsed.path.encode("ascii"),
        "query_string": parsed.query.encode("ascii"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    sent = False
    done = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await done.wait()
        return {"type": "http.disconnect"}

    status = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status, resp_headers
        if message["type"] == "http.response.start":
            status = message["status"]
            resp_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message["headers"]}
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                done.set()

    await app(scope, receive, send)
    return status, resp_headers, b"".join(chunks)


def _multipart_body(field: str, filename: str, content: bytes, content_type: str) -> tuple[bytes, dict[str, str]]:
    boundary = "----DRTestBoundary123456"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, {"content-type": f"multipart/form-data; boundary={boundary}"}


async def _run_with_lifespan(app: Any, fn: Any) -> Any:
    async with app.router.lifespan_context(app):
        return await fn(app)


def test_api_and_ui_with_loaded_model(
    synthetic_checkpoint: tuple[Path, Path],
    synthetic_fundus_image: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_path, cal_path = synthetic_checkpoint
    monkeypatch.setenv("DR_API_MODEL_PATH", str(ckpt_path))
    monkeypatch.setenv("DR_API_CALIBRATION_PATH", str(cal_path))
    monkeypatch.setenv("DR_API_DEVICE", "cpu")
    monkeypatch.setenv("DR_API_TTA", "false")

    from app.config import get_settings
    from app.main import create_app

    get_settings.cache_clear()
    app = create_app()

    async def exercise(a: Any) -> None:
        # 1. Web UI
        status, _, html = await _asgi_request(a, "GET", "/")
        assert status == 200
        assert b"Diabetic Retinopathy Grading" in html

        # 2. Health, model, grades
        status, _, body = await _asgi_request(a, "GET", "/health")
        assert status == 200
        assert json.loads(body)["model_loaded"] is True

        status, _, body = await _asgi_request(a, "GET", "/api/v1/model")
        assert status == 200
        assert json.loads(body)["architecture"] == "resnet18"

        status, _, body = await _asgi_request(a, "GET", "/api/v1/grades")
        assert status == 200
        assert len(json.loads(body)["grades"]) == 5

        # 3. Predict
        mp_body, mp_headers = _multipart_body("file", "retina.png", synthetic_fundus_image.read_bytes(), "image/png")
        status, headers, body = await _asgi_request(a, "POST", "/api/v1/predict", mp_body, mp_headers)
        assert status == 200
        pred = json.loads(body)
        assert 0 <= pred["grade"] <= 4
        assert "x-request-id" in headers

        # 4. Explain
        status, _, body = await _asgi_request(a, "POST", "/api/v1/explain", mp_body, mp_headers)
        assert status == 200
        exp = json.loads(body)
        assert len(exp["explanation"]["overlay_png_base64"]) > 100
        assert len(exp["explanation"]["heatmap_png_base64"]) > 100

        # 5. Reject non-image upload
        bad_body, bad_headers = _multipart_body("file", "bad.png", b"not-an-image", "image/png")
        status, _, body = await _asgi_request(a, "POST", "/api/v1/predict", bad_body, bad_headers)
        assert status == 415
        assert json.loads(body)["error"]["code"] == "unsupported_media_type"

    asyncio.run(_run_with_lifespan(app, exercise))
    get_settings.cache_clear()


def test_api_degraded_mode_when_model_missing(
    tmp_path: Path,
    synthetic_fundus_image: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DR_API_MODEL_PATH", str(tmp_path / "missing_model.pth"))
    monkeypatch.setenv("DR_API_DEVICE", "cpu")

    from app.config import get_settings
    from app.main import create_app

    get_settings.cache_clear()
    app = create_app()

    async def exercise(a: Any) -> None:
        status, _, body = await _asgi_request(a, "GET", "/health")
        assert status == 200
        data = json.loads(body)
        assert data["status"] == "degraded"
        assert data["model_loaded"] is False

        mp_body, mp_headers = _multipart_body("file", "retina.png", synthetic_fundus_image.read_bytes(), "image/png")
        status, _, body = await _asgi_request(a, "POST", "/api/v1/predict", mp_body, mp_headers)
        assert status == 503
        assert json.loads(body)["error"]["code"] == "model_not_loaded"

    asyncio.run(_run_with_lifespan(app, exercise))
    get_settings.cache_clear()
