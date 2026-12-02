"""Launch the FastAPI REST API and built-in Web UI from the repository root.

Usage:
    python scripts/run_web.py
    python scripts/run_web.py --port 8080 --device cpu
    python scripts/run_web.py --model models/resnet18/best_model.pth
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "api"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--model", default=None, help="Path to checkpoint (sets DR_API_MODEL_PATH)")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="Sets DR_API_DEVICE")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload during development")
    args = parser.parse_args()

    if args.model:
        os.environ["DR_API_MODEL_PATH"] = str(Path(args.model).expanduser().resolve())
    if args.device:
        os.environ["DR_API_DEVICE"] = args.device

    try:
        import uvicorn
    except ImportError as error:
        raise SystemExit(
            "uvicorn is not installed. Run: pip install -e ./sdk[inference] && pip install -r api/requirements.txt"
        ) from error

    os.chdir(API_DIR)
    sys.path.insert(0, str(API_DIR))
    print(f"Starting Web UI & API at http://{args.host}:{args.port}/ (Swagger docs at /docs)")
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
