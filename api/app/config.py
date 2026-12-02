"""Application settings, read from environment variables (prefix ``DR_API_``) or ``api/.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from . import __version__

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All configuration for the API. Every field can be set with ``DR_API_<NAME>``."""

    model_config = SettingsConfigDict(
        env_prefix="DR_API_", env_file=".env", extra="ignore", protected_namespaces=()
    )

    app_version: str = __version__

    # Model
    model_path: Path = REPO_ROOT / "models" / "efficientnet_b0" / "best_model.pth"
    calibration_path: Path | None = None  # default: found automatically next to the checkpoint
    backend_dir: Path | None = None       # default: the repository's src/ folder
    device: Literal["auto", "cpu", "cuda"] = "auto"
    tta: bool = True                      # average four flip views, as in evaluation
    require_model: bool = False           # True: refuse to start when the model cannot be loaded
    release_gpu_memory: bool = True       # empty the CUDA cache after each request

    # Uploads
    max_upload_mb: int = 10

    # CORS: comma-separated origins, for example "http://localhost:3000,https://example.org".
    # Empty (default) disables CORS.
    cors_origins: str = ""

    # Logging
    log_level: str = "INFO"
    json_logs: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance (one per process)."""
    return Settings()
