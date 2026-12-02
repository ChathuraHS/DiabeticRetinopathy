"""Write the Spark audit reports (CSV tables, JSON summary and a Markdown report)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .audit import AuditResult, Check, checks_to_dicts, _plain
from .config import SparkAuditConfig

NOTES = (
    "Educational project. These are dataset *metadata* statistics only; they say nothing about model quality "
    "or clinical validity. Image format is taken from the file extension. Labels and splits are copied "
    "unchanged from the existing split files."
)


def _markdown_table(frame: pd.DataFrame, max_rows: int = 25) -> str:
    if frame.empty:
        return "_none_\n"
    shown = frame.head(max_rows)
    header = "| " + " | ".join(str(c) for c in shown.columns) + " |"
    divider = "|" + "|".join("---" for _ in shown.columns) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(round(v, 4) if isinstance(v, float) else v) for v in row) + " |"
            for row in shown.itertuples(index=False)]
    extra = f"\n_Showing {max_rows} of {len(frame)} rows._\n" if len(frame) > max_rows else "\n"
    return "\n".join([header, divider, *rows]) + extra


def write_reports(
    config: SparkAuditConfig,
    result: AuditResult,
    checks: list[Check],
    changes: list[str] | None,
    baseline_status: str,
    run_info: dict[str, Any],
) -> Path:
    """Save tables to ``<output_dir>/tables``, ``spark_audit_summary.json`` and ``spark_audit_report.md``."""
    output = config.output_dir
    table_dir = output / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    for name, table in result.tables.items():
        table.to_csv(table_dir / f"{name}.csv", index=False)

    failed = [c for c in checks if not c.passed]
    document = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run_info,
        "summary": result.summary,
        "consistency_checks": checks_to_dicts(checks),
        "consistency_checks_passed": not failed,
        "baseline_status": baseline_status,
        "changes_since_baseline": changes,
        "notes": NOTES,
    }
    (output / "spark_audit_summary.json").write_text(json.dumps(document, indent=2, default=_plain), encoding="utf-8")

    s = result.summary
    lines = [
        "# Spark dataset metadata audit", "", f"> {NOTES}", "",
        f"- Generated: {document['created_utc']}",
        f"- Spark {run_info['spark_version']} ({run_info['master']}), {run_info['manifest_partitions']} manifest partitions, "
        f"{run_info['shuffle_partitions']} shuffle partitions, {run_info['elapsed_seconds']} s",
        f"- Manifest: `{config.manifest_path}`", "",
        "## Overview", "",
        f"- Total images: **{s['total_images']}** ({s['distinct_image_ids']} distinct IDs, {s['distinct_image_paths']} distinct paths)",
        f"- Missing image paths: {s['missing_image_paths']}; files not found on disk: {s['missing_files_on_disk']}",
        f"- Duplicate paths: {s['duplicate_image_paths']}; duplicate image IDs: {s['duplicate_image_ids']}; "
        f"patients in several splits: {s.get('patients_in_multiple_splits', 'n/a')}",
        f"- Invalid records: **{s['invalid_records']}**",
        f"- Existing report counts: audit failures = {s['audit_failures_in_existing_report']}, "
        f"preprocessing failures = {s['preprocessing_failures_in_existing_report']}", "",
    ]
    for title, key in (("Grade distribution", "grade_distribution"), ("Split distribution", "split_distribution"),
                       ("Grade by split", "grade_by_split"), ("Image dimensions (statistics)", "dimension_statistics"),
                       ("Most common dimensions", "top_dimensions"), ("File size (MB, statistics)", "file_size_statistics"),
                       ("Preprocessing status", "preprocessing_status"), ("Invalid record reasons", "invalid_reason_counts")):
        if key in result.tables:
            lines += [f"## {title}", "", _markdown_table(result.tables[key])]
    lines += [f"## Consistency with the existing audit ({'all passed' if not failed else f'{len(failed)} FAILED'})", "",
              _markdown_table(pd.DataFrame([{"check": c.name, "spark": c.spark, "reference": c.reference,
                                             "result": "pass" if c.passed else "FAIL", "source": c.reference_source}
                                            for c in checks]), max_rows=200)]
    lines += ["## Change detection", "", f"Baseline: **{baseline_status}**", ""]
    lines += [f"- {c}" for c in changes] if changes else ["No changes compared with the baseline." if changes is not None else "No comparison was made."]
    (output / "spark_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output / "spark_audit_report.md"
