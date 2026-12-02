"""Tests for the Apache Spark metadata audit pipeline on a synthetic dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest


def test_spark_metadata_audit_synthetic(tmp_path: Path) -> None:
    if shutil.which("java") is None:
        pytest.skip("Java runtime not available for PySpark")

    from spark.audit import compare_with_existing_audit, compute_audit, detect_changes, save_baseline
    from spark.config import load_config
    from spark.dataset_manifest import build_manifest, read_manifest, write_manifest
    from spark.reports import write_reports
    from spark.session import create_spark_session

    # Build a small consistent metadata set matching the real CSV schemas
    splits_dir = tmp_path / "data" / "splits"
    raw_dir = tmp_path / "data" / "raw"
    reports_dir = tmp_path / "reports"
    splits_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    all_rows = []
    for i, split in enumerate(("train", "train", "train", "validation", "test")):
        rows = []
        for j in range(4):
            pid = f"p{i}_{j}"
            for eye in ("left", "right"):
                img_id = f"{pid}_{eye}"
                grade = (i + j) % 5
                src_path = str(tmp_path / "data" / "extracted" / "train" / f"{img_id}.jpeg")
                row = {
                    "image": img_id,
                    "level": grade,
                    "source_path": src_path,
                    "original_width": 640,
                    "original_height": 480,
                    "original_mode": "RGB",
                    "source_size_bytes": 250000 + j * 1000,
                    "patient_id": pid,
                    "split": split,
                }
                rows.append(row)
                all_rows.append(row)
        split_df = pd.DataFrame(rows)
        mode = "w" if not (splits_dir / f"{split}.csv").exists() else "a"
        split_df.to_csv(splits_dir / f"{split}.csv", mode=mode, header=(mode == "w"), index=False)

    all_df = pd.DataFrame(all_rows)
    all_df[["image", "level"]].to_csv(raw_dir / "trainLabels.csv", index=False)
    all_df.drop(columns=["patient_id", "split"]).to_csv(reports_dir / "audited_images.csv", index=False)
    pd.DataFrame(columns=["image", "reason"]).to_csv(reports_dir / "audit_failures.csv", index=False)

    processed = pd.DataFrame(
        [
            {
                "image": r["image"],
                "processed_path": str(tmp_path / "data" / "processed" / "images" / f"{r['image']}.jpg"),
                "processed_width": 640,
                "processed_height": 640,
                "processed_size_bytes": 55000,
            }
            for r in all_rows
        ]
    )
    processed.to_csv(reports_dir / "processed_metadata.csv", index=False)
    pd.DataFrame(columns=["image", "split", "source_path", "error"]).to_csv(
        reports_dir / "preprocessing_failures.csv", index=False
    )

    cfg = load_config(project_root=tmp_path, overrides={"master": "local[2]", "shuffle_partitions": 2, "manifest_partitions": 1})
    cfg = type(cfg)(**{**cfg.__dict__, "check_files_exist": False})

    spark = create_spark_session(cfg)
    try:
        manifest_path, writer_used = write_manifest(build_manifest(spark, cfg), cfg)
        assert manifest_path.exists()
        manifest, reader_used = read_manifest(spark, cfg)
        result = compute_audit(spark, manifest, cfg)
        checks = compare_with_existing_audit(result, cfg)
    finally:
        spark.stop()

    assert result.summary["total_images"] == 40
    assert result.summary["patients_in_multiple_splits"] == 0
    assert all(c.passed for c in checks), f"Failed checks: {[c for c in checks if not c.passed]}"
    assert detect_changes(result.fingerprint, result.fingerprint) == []
    save_baseline(result.fingerprint, cfg)
    report_path = write_reports(
        cfg,
        result,
        checks,
        None,
        "baseline created",
        {
            "spark_version": "test",
            "master": "local[2]",
            "manifest_partitions": 1,
            "shuffle_partitions": 2,
            "file_existence_checked": False,
            "manifest_writer": writer_used,
            "manifest_reader": reader_used,
            "elapsed_seconds": 0.1,
        },
    )
    assert report_path.is_file()
    summary = json.loads((cfg.output_dir / "spark_audit_summary.json").read_text(encoding="utf-8"))
    assert summary["consistency_checks_passed"] is True
