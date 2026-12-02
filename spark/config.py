"""Configuration for the Spark metadata audit (``configs/spark_audit.json``)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "spark_audit.json"


@dataclass(frozen=True)
class SparkAuditConfig:
    """Settings for the audit. Paths are resolved relative to ``project_root``.

    ``columns`` maps the names used inside this pipeline (keys) to the column
    names in your CSV files (values), so the schema is configuration, not code.
    """

    project_root: Path
    paths: dict[str, str]
    split_names: tuple[str, ...]
    columns: dict[str, str]
    valid_grades: tuple[int, ...]
    supported_extensions: tuple[str, ...]
    check_files_exist: bool
    spark: dict[str, Any]
    distributions: dict[str, Any]

    def path(self, key: str) -> Path:
        """Absolute path for an entry of ``paths``."""
        return self.project_root / self.paths[key]

    @property
    def output_dir(self) -> Path:
        return self.path("output_dir")

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "manifest.parquet"

    @property
    def baseline_path(self) -> Path:
        return self.output_dir / "baseline_fingerprint.json"

    def split_csv(self, split: str) -> Path:
        return self.path("splits_dir") / f"{split}.csv"


def load_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> SparkAuditConfig:
    """Load the JSON configuration.

    The project root comes from, in order: the ``project_root`` argument, the
    ``DR_PROJECT_ROOT`` environment variable, then the JSON file.
    ``overrides`` can change keys inside the ``spark`` section.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as file:
        raw = json.load(file)

    raw_root = project_root or os.environ.get("DR_PROJECT_ROOT") or raw["project_root"]
    root = Path(raw_root)
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    spark_settings = {**raw["spark"], **(overrides or {})}
    if int(spark_settings["manifest_partitions"]) < 1 or int(spark_settings["shuffle_partitions"]) < 1:
        raise ValueError("Partition counts must be at least 1.")

    return SparkAuditConfig(
        project_root=root,
        paths=raw["paths"],
        split_names=tuple(raw["split_names"]),
        columns=raw["columns"],
        valid_grades=tuple(raw["valid_grades"]),
        supported_extensions=tuple(e.lower() for e in raw["supported_extensions"]),
        check_files_exist=bool(raw["check_files_exist"]),
        spark=spark_settings,
        distributions=raw["distributions"],
    )
