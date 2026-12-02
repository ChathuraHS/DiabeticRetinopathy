"""Spark metadata audit: statistics, validation and change detection.

Everything here works on the manifest DataFrame (metadata only). Results of the
Spark aggregations are small tables, which are collected to pandas for reporting.

Validation has two parts:

* :func:`compare_with_existing_audit` recomputes the key numbers with pandas from the
  same CSV files and compares them with the Spark results, and also compares with the
  reports written by the existing ``scripts/01_audit.py``.
* :func:`detect_changes` compares a fingerprint of the metadata with a saved baseline,
  so unexpected changes to labels, splits or file contents are reported.

Nothing in this module modifies labels or split assignments.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import SparkAuditConfig
from .dataset_manifest import read_metadata_csv

PERCENTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
MAX_LISTED_ROWS = 100_000


@dataclass
class AuditResult:
    """Output of :func:`compute_audit`."""

    summary: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    fingerprint: dict[str, Any]


@dataclass
class Check:
    """One consistency check between two independent sources."""

    name: str
    spark: Any
    reference: Any
    passed: bool
    reference_source: str


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def to_pandas(frame: DataFrame) -> pd.DataFrame:
    """Collect a *small* Spark result into pandas (no pyarrow needed)."""
    rows = frame.collect()
    return pd.DataFrame([row.asDict() for row in rows], columns=frame.columns)


def _plain(value: Any) -> Any:
    """Convert Spark/NumPy values (Decimal, NaN, ...) to plain JSON-friendly Python."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _invalid_reasons(columns: set[str], config: SparkAuditConfig) -> Column:
    """Array column listing every problem found in a row (empty array = valid record)."""
    grades = list(config.valid_grades)
    conditions: dict[str, Column] = {
        "invalid_or_missing_grade": ~F.coalesce(F.col("diagnosis").isin(grades), F.lit(False)),
        "missing_image_path": F.col("image_path").isNull() | (F.trim(F.col("image_path")) == ""),
        "unsupported_extension": F.col("image_path").isNotNull()
        & ~F.coalesce(F.lower(F.regexp_extract("image_path", r"(\.[A-Za-z0-9]+)$", 1)).isin(list(config.supported_extensions)), F.lit(False)),
        "invalid_split": ~F.coalesce(F.col("split").isin(list(config.split_names)), F.lit(False)),
    }
    if "image_width" in columns and "image_height" in columns:
        conditions["invalid_dimensions"] = (
            F.col("image_width").isNull() | F.col("image_height").isNull()
            | (F.col("image_width") <= 0) | (F.col("image_height") <= 0)
        )
    if "file_size" in columns:
        conditions["invalid_file_size"] = F.col("file_size").isNull() | (F.col("file_size") <= 0)
    if "patient_id" in columns:
        conditions["missing_patient_id"] = F.col("patient_id").isNull() | (F.trim(F.col("patient_id")) == "")
    if "declared_split" in columns:
        conditions["declared_split_mismatch"] = F.col("declared_split").isNotNull() & (F.col("declared_split") != F.col("split"))
    if "source_exists" in columns:
        conditions["source_file_not_found"] = F.coalesce(~F.col("source_exists"), F.lit(False))
    if "preprocessing_status" in columns:
        conditions["preprocessing_failed"] = F.col("preprocessing_status") == "failed"
        conditions["processed_file_missing"] = F.col("preprocessing_status") == "processed_file_missing"
    return F.array_compact(F.array(*[F.when(cond, F.lit(name)) for name, cond in conditions.items()]))


def _numeric_stats(manifest: DataFrame, column: str, scale: float = 1.0) -> dict[str, Any]:
    value = F.col(column) / scale
    row = manifest.agg(
        F.min(value).alias("min"), F.max(value).alias("max"), F.mean(value).alias("mean"),
        F.stddev(value).alias("std"),
        F.percentile_approx(value, list(PERCENTILES), 10000).alias("quantiles"),
    ).first()
    stats = {"min": row["min"], "max": row["max"], "mean": row["mean"], "std": row["std"]}
    for q, v in zip(PERCENTILES, row["quantiles"] or []):
        stats[f"p{int(q * 100):02d}"] = v
    return {k: _plain(v) for k, v in stats.items()}


def _failure_report(spark: SparkSession, path: Path, config: SparkAuditConfig, reason_key: str) -> dict[str, Any] | None:
    """Count rows (and reasons) in an existing failure report CSV, or ``None`` if it is absent."""
    if not path.is_file():
        return None
    raw = spark.read.option("header", True).csv(path.as_uri())
    out: dict[str, Any] = {"total": raw.count()}
    reason_column = config.columns.get(reason_key)
    if reason_column in raw.columns:
        reasons = raw.groupBy(F.col(reason_column).alias("reason")).count().orderBy(F.desc("count")).limit(20)
        out["reasons"] = to_pandas(reasons)
    return out


# --------------------------------------------------
# Main audit
# --------------------------------------------------

def compute_audit(spark: SparkSession, manifest: DataFrame, config: SparkAuditConfig) -> AuditResult:
    """Run all metadata statistics and validity checks on the manifest.

    The manifest is cached because many small aggregations read it. Aggregations that
    need a shuffle (group by) use the small ``spark.sql.shuffle.partitions`` from the session.
    """
    manifest = manifest.cache()
    columns = set(manifest.columns)
    grades = list(config.valid_grades)
    tables: dict[str, pd.DataFrame] = {}
    summary: dict[str, Any] = {"manifest_columns": manifest.columns}

    # --- Counts, grades, splits -------------------------------------------------
    totals = manifest.agg(
        F.count(F.lit(1)).alias("total_images"),
        F.countDistinct("image_id").alias("distinct_image_ids"),
        F.countDistinct("image_path").alias("distinct_image_paths"),
        F.sum(F.when(F.col("image_path").isNull() | (F.trim("image_path") == ""), 1).otherwise(0)).alias("missing_image_paths"),
    ).first().asDict()
    summary.update({k: _plain(v) or 0 for k, v in totals.items()})
    total = summary["total_images"]

    grade_counts = to_pandas(manifest.groupBy("diagnosis").count().orderBy("diagnosis")).set_index("diagnosis")["count"]
    grade_table = pd.DataFrame({"grade": grades})
    grade_table["count"] = grade_table["grade"].map(grade_counts).fillna(0).astype(int)
    grade_table["percent"] = (100 * grade_table["count"] / total).round(3) if total else 0.0
    tables["grade_distribution"] = grade_table
    summary["images_with_other_or_missing_grade"] = int(total - grade_table["count"].sum())

    split_table = to_pandas(manifest.groupBy("split").count().orderBy("split"))
    split_table["percent"] = (100 * split_table["count"] / total).round(3) if total else 0.0
    tables["split_distribution"] = split_table

    by_split = to_pandas(manifest.groupBy("split", "diagnosis").count())
    pivot = by_split.pivot_table(index="split", columns="diagnosis", values="count", fill_value=0, aggfunc="sum")
    pivot = pivot.reindex(columns=grades, fill_value=0).astype(int)
    pivot["total"] = pivot.sum(axis=1)
    tables["grade_by_split"] = pivot.reset_index()

    if "image_format" in columns:
        tables["format_distribution"] = to_pandas(manifest.groupBy("image_format").count().orderBy(F.desc("count")))
    if "color_mode" in columns:
        tables["color_mode_distribution"] = to_pandas(manifest.groupBy("color_mode").count().orderBy(F.desc("count")))
    if "preprocessing_status" in columns:
        tables["preprocessing_status"] = to_pandas(manifest.groupBy("preprocessing_status").count().orderBy(F.desc("count")))

    # --- Duplicates and split leakage -------------------------------------------
    dup_paths = (manifest.filter(F.col("image_path").isNotNull()).groupBy("image_path")
                 .agg(F.count(F.lit(1)).alias("rows"), F.collect_set("split").alias("splits")).filter("rows > 1"))
    dup_ids = manifest.groupBy("image_id").agg(F.count(F.lit(1)).alias("rows"), F.collect_set("split").alias("splits")).filter("rows > 1")
    summary["duplicate_image_paths"] = dup_paths.count()
    summary["duplicate_image_ids"] = dup_ids.count()
    tables["duplicate_image_paths"] = to_pandas(dup_paths.orderBy(F.desc("rows")).limit(1000))
    tables["duplicate_image_ids"] = to_pandas(dup_ids.orderBy(F.desc("rows")).limit(1000))
    tables["duplicate_image_paths"]["splits"] = tables["duplicate_image_paths"]["splits"].map(lambda s: ",".join(sorted(s)))
    tables["duplicate_image_ids"]["splits"] = tables["duplicate_image_ids"]["splits"].map(lambda s: ",".join(sorted(s)))

    if "patient_id" in columns:
        overlap = (manifest.filter(F.col("patient_id").isNotNull()).groupBy("patient_id")
                   .agg(F.countDistinct("split").alias("n_splits"), F.collect_set("split").alias("splits")).filter("n_splits > 1"))
        summary["patients_in_multiple_splits"] = overlap.count()
        tables["patient_split_overlap"] = to_pandas(overlap.limit(1000))
        tables["patient_split_overlap"]["splits"] = tables["patient_split_overlap"]["splits"].map(lambda s: ",".join(sorted(s)))

    # --- Dimensions and file sizes ----------------------------------------------
    if {"image_width", "image_height"} <= columns:
        width, height = _numeric_stats(manifest, "image_width"), _numeric_stats(manifest, "image_height")
        tables["dimension_statistics"] = pd.DataFrame({"statistic": list(width), "width": list(width.values()), "height": list(height.values())})
        top = int(config.distributions["top_dimension_pairs"])
        pairs = to_pandas(manifest.groupBy("image_width", "image_height").count().orderBy(F.desc("count")).limit(top))
        pairs["percent"] = (100 * pairs["count"] / total).round(3) if total else 0.0
        tables["top_dimensions"] = pairs
        summary["image_width"], summary["image_height"] = width, height
        summary["distinct_dimension_pairs"] = manifest.select("image_width", "image_height").distinct().count()

    if "file_size" in columns:
        size_mb = _numeric_stats(manifest, "file_size", scale=1024 * 1024)
        summary["file_size_mb"] = size_mb
        tables["file_size_statistics"] = pd.DataFrame({"statistic": list(size_mb), "file_size_mb": list(size_mb.values())})
        bin_mb = float(config.distributions["file_size_bin_mb"])
        bin_bytes = bin_mb * 1024 * 1024
        histogram = to_pandas(
            manifest.filter(F.col("file_size") > 0)
            .groupBy(F.floor(F.col("file_size") / bin_bytes).alias("bin")).count().orderBy("bin")
        )
        histogram["from_mb"] = histogram["bin"] * bin_mb
        histogram["to_mb"] = (histogram["bin"] + 1) * bin_mb
        tables["file_size_histogram"] = histogram[["from_mb", "to_mb", "count"]]

    # --- Invalid records ---------------------------------------------------------
    flagged = manifest.withColumn("reasons", _invalid_reasons(columns, config)).filter(F.size("reasons") > 0)
    summary["invalid_records"] = flagged.count()
    reason_counts = to_pandas(flagged.select(F.explode("reasons").alias("reason")).groupBy("reason").count().orderBy(F.desc("count")))
    tables["invalid_reason_counts"] = reason_counts
    listed = [c for c in ("image_id", "split", "diagnosis", "image_path") if c in columns]
    invalid = to_pandas(flagged.select(*listed, F.concat_ws("; ", "reasons").alias("reasons")).limit(MAX_LISTED_ROWS))
    tables["invalid_records"] = invalid
    summary["missing_files_on_disk"] = (
        int(manifest.filter(~F.coalesce(F.col("source_exists"), F.lit(True))).count()) if "source_exists" in columns else None
    )

    # --- Existing audit reports (read, not re-run) --------------------------------
    audit_failures = _failure_report(spark, config.path("audit_failures_csv"), config, "failure_reason")
    preprocessing_failures = _failure_report(spark, config.path("preprocessing_failures_csv"), config, "failure_error")
    summary["audit_failures_in_existing_report"] = audit_failures["total"] if audit_failures else None
    summary["preprocessing_failures_in_existing_report"] = preprocessing_failures["total"] if preprocessing_failures else None
    if audit_failures and "reasons" in audit_failures:
        tables["existing_audit_failure_reasons"] = audit_failures["reasons"]

    # --- Labels file cross-check ---------------------------------------------------
    labels_csv = config.path("labels_csv")
    if labels_csv.is_file():
        labels = read_metadata_csv(spark, labels_csv, config, ("image_id", "diagnosis"), required=("image_id", "diagnosis"))
        joined = manifest.select("image_id", F.col("diagnosis").alias("manifest_grade")).join(F.broadcast(labels), "image_id", "left")
        summary["labels_csv_rows"] = labels.count()
        summary["label_mismatches_vs_labels_csv"] = joined.filter(F.col("manifest_grade") != F.col("diagnosis")).count()
        summary["manifest_images_not_in_labels_csv"] = joined.filter(F.col("diagnosis").isNull()).count()
    else:
        summary["labels_csv_rows"] = summary["label_mismatches_vs_labels_csv"] = summary["manifest_images_not_in_labels_csv"] = None

    # --- Fingerprint for change detection --------------------------------------------
    content_hash = manifest.agg(F.sum(F.xxhash64("image_id", "diagnosis", "split").cast("decimal(38,0)"))).first()[0]
    fingerprint = {
        "total_images": total,
        "grade_counts": {str(int(r.grade)): int(r["count"]) for _, r in grade_table.iterrows()},
        "split_counts": {r.split: int(r["count"]) for _, r in split_table.iterrows()},
        "grade_by_split": {r["split"]: {str(g): int(r[g]) for g in grades} for _, r in pivot.reset_index().iterrows()},
        "content_hash": str(_plain(content_hash)),
        "split_file_sha256": {name: _file_sha256(config.split_csv(name)) for name in config.split_names},
        "manifest_columns": manifest.columns,
    }
    manifest.unpersist()
    return AuditResult(summary=summary, tables=tables, fingerprint=fingerprint)


# --------------------------------------------------
# Consistency with the existing (pandas) audit
# --------------------------------------------------

def pandas_reference(config: SparkAuditConfig) -> dict[str, Any]:
    """Recompute key numbers with pandas from the split CSVs (an independent engine)."""
    c = config.columns
    frames = []
    for name in config.split_names:
        frame = pd.read_csv(config.split_csv(name))
        frame["_split"] = name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)

    reference: dict[str, Any] = {
        "total_images": len(data),
        "distinct_image_ids": data[c["image_id"]].nunique(),
        "duplicate_image_ids": int((data[c["image_id"]].value_counts() > 1).sum()),
        "duplicate_image_paths": int((data[c["image_path"]].dropna().value_counts() > 1).sum()),
        "grade_counts": data[c["diagnosis"]].value_counts().to_dict(),
        "split_counts": data["_split"].value_counts().to_dict(),
    }
    if c["patient_id"] in data.columns:
        reference["patients_in_multiple_splits"] = int((data.groupby(c["patient_id"])["_split"].nunique() > 1).sum())
    for key, column in (("image_width", c["image_width"]), ("image_height", c["image_height"]), ("file_size_mb", c["file_size"])):
        if column in data.columns:
            series = data[column] / (1024 * 1024) if key == "file_size_mb" else data[column]
            reference[key] = {"min": series.min(), "max": series.max(), "mean": series.mean()}
    return reference


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def compare_with_existing_audit(result: AuditResult, config: SparkAuditConfig) -> list[Check]:
    """Compare Spark results with pandas and with the existing audit's report files."""
    summary, reference = result.summary, pandas_reference(config)
    checks: list[Check] = []

    def add(name: str, spark_value: Any, reference_value: Any, source: str, close: bool = False) -> None:
        passed = _close(spark_value, reference_value) if close else spark_value == reference_value
        checks.append(Check(name, _plain(spark_value), _plain(reference_value), bool(passed), source))

    for key in ("total_images", "distinct_image_ids", "duplicate_image_ids", "duplicate_image_paths", "patients_in_multiple_splits"):
        if key in reference and key in summary:
            add(key, summary[key], reference[key], "pandas on split CSVs")

    grade_table = result.tables["grade_distribution"].set_index("grade")["count"]
    for grade, count in grade_table.items():
        add(f"images_with_grade_{grade}", int(count), int(reference["grade_counts"].get(grade, 0)), "pandas on split CSVs")
    for split, count in result.tables["split_distribution"].set_index("split")["count"].items():
        add(f"images_in_{split}", int(count), int(reference["split_counts"].get(split, 0)), "pandas on split CSVs")

    for key in ("image_width", "image_height", "file_size_mb"):
        if key in reference and key in summary:
            for stat in ("min", "max", "mean"):
                add(f"{key}_{stat}", summary[key][stat], reference[key][stat], "pandas on split CSVs", close=True)

    # The existing scripts/01_audit.py wrote these reports; the splits must cover exactly its valid images.
    audited_csv = config.path("audited_csv")
    if audited_csv.is_file():
        audited = pd.read_csv(audited_csv)
        add("total_images_vs_existing_audit_valid_images", summary["total_images"], len(audited), "reports/audited_images.csv")
        level = config.columns["diagnosis"]
        existing_counts = audited[level].value_counts().to_dict()
        for grade, count in grade_table.items():
            add(f"images_with_grade_{grade}_vs_existing_audit", int(count), int(existing_counts.get(grade, 0)), "reports/audited_images.csv")
        failures = summary.get("audit_failures_in_existing_report")
        if summary.get("labels_csv_rows") is not None and failures is not None:
            add("labels_csv_rows_vs_audited_plus_failed", summary["labels_csv_rows"], len(audited) + failures, "labels CSV, audit reports")
    if summary.get("label_mismatches_vs_labels_csv") is not None:
        add("labels_unchanged_vs_labels_csv", summary["label_mismatches_vs_labels_csv"], 0, "data/raw/trainLabels.csv")
    return checks


# --------------------------------------------------
# Change detection
# --------------------------------------------------

def load_baseline(config: SparkAuditConfig) -> dict[str, Any] | None:
    if not config.baseline_path.is_file():
        return None
    return json.loads(config.baseline_path.read_text(encoding="utf-8"))


def save_baseline(fingerprint: dict[str, Any], config: SparkAuditConfig) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.baseline_path.write_text(json.dumps(fingerprint, indent=2, default=_plain), encoding="utf-8")
    return config.baseline_path


def detect_changes(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Describe every difference between the current fingerprint and the saved baseline."""
    changes: list[str] = []
    for key in ("total_images", "grade_counts", "split_counts", "grade_by_split", "content_hash", "manifest_columns"):
        if current.get(key) != baseline.get(key):
            changes.append(f"{key} changed: baseline={baseline.get(key)} current={current.get(key)}")
    for split, digest in current["split_file_sha256"].items():
        old = baseline.get("split_file_sha256", {}).get(split)
        if digest != old:
            changes.append(f"split file '{split}.csv' changed (SHA-256 differs from baseline)")
    return changes


def checks_to_dicts(checks: list[Check]) -> list[dict[str, Any]]:
    return [asdict(check) for check in checks]
