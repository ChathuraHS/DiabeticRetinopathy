"""Spark audit of the dataset metadata (does not touch images, labels or splits).

Run from the repository root:

    python scripts/05_spark_audit.py
    python scripts/05_spark_audit.py --partitions 8 --skip-file-checks
    python scripts/05_spark_audit.py --update-baseline

Steps: build the manifest with Spark, save it as Parquet, read it back, compute the
statistics, compare them with a pandas recomputation and the existing audit reports,
compare with the saved baseline, and write reports to ``reports/spark/``.

Exit code: 0 on success, 1 if a consistency check fails (or with --fail-on-change
when metadata changed since the baseline).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spark.audit import (  # noqa: E402
    compare_with_existing_audit, compute_audit, detect_changes, load_baseline, save_baseline,
)
from spark.config import load_config  # noqa: E402
from spark.dataset_manifest import build_manifest, read_manifest, write_manifest  # noqa: E402
from spark.reports import write_reports  # noqa: E402
from spark.session import create_spark_session  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Config JSON (default: configs/spark_audit.json)")
    parser.add_argument("--project-root", default=None, help="Data/project root (overrides DR_PROJECT_ROOT and the config)")
    parser.add_argument("--master", default=None, help="Spark master, e.g. local[4] (default from config: local[*])")
    parser.add_argument("--partitions", type=int, default=None, help="Manifest partitions (output files per split)")
    parser.add_argument("--shuffle-partitions", type=int, default=None, help="spark.sql.shuffle.partitions")
    parser.add_argument("--skip-file-checks", action="store_true", help="Do not test whether image files exist on disk")
    parser.add_argument("--update-baseline", action="store_true", help="Save the current fingerprint as the new baseline")
    parser.add_argument("--fail-on-change", action="store_true", help="Exit with 1 when metadata changed since the baseline")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    overrides = {}
    if args.master:
        overrides["master"] = args.master
    if args.partitions:
        overrides["manifest_partitions"] = args.partitions
    if args.shuffle_partitions:
        overrides["shuffle_partitions"] = args.shuffle_partitions
    config = load_config(args.config, args.project_root, overrides)
    if args.skip_file_checks:
        config = type(config)(**{**config.__dict__, "check_files_exist": False})

    started = time.perf_counter()
    spark = create_spark_session(config)
    try:
        print(f"Spark {spark.version} | project root: {config.project_root}")

        print("1/5 Building manifest from the existing split and preprocessing metadata ...")
        manifest_path, writer_used = write_manifest(build_manifest(spark, config), config)
        print(f"    Saved Parquet manifest ({writer_used}): {manifest_path}")

        print("2/5 Reading the manifest back from Parquet and computing statistics ...")
        manifest, reader_used = read_manifest(spark, config)
        print(f"    Read Parquet manifest ({reader_used})")
        result = compute_audit(spark, manifest, config)

        print("3/5 Comparing with pandas and the existing audit reports ...")
        checks = compare_with_existing_audit(result, config)
        failed = [c for c in checks if not c.passed]

        print("4/5 Checking for metadata changes against the baseline ...")
        baseline = load_baseline(config)
        if baseline is None or args.update_baseline:
            save_baseline(result.fingerprint, config)
            status, changes = ("baseline updated" if baseline else "baseline created (first run)"), None
        else:
            changes = detect_changes(result.fingerprint, baseline)
            status = "changes detected" if changes else "unchanged"

        print("5/5 Writing reports ...")
        run_info = {
            "spark_version": spark.version, "master": config.spark["master"],
            "manifest_partitions": config.spark["manifest_partitions"],
            "shuffle_partitions": config.spark["shuffle_partitions"],
            "file_existence_checked": config.check_files_exist, "manifest_writer": writer_used, "manifest_reader": reader_used,
            "elapsed_seconds": round(time.perf_counter() - started, 1),
        }
        report = write_reports(config, result, checks, changes, status, run_info)
    finally:
        spark.stop()

    s = result.summary
    print(f"\nImages: {s['total_images']} | invalid records: {s['invalid_records']} | "
          f"duplicate paths: {s['duplicate_image_paths']} | missing paths: {s['missing_image_paths']}")
    print(f"Consistency checks: {len(checks) - len(failed)}/{len(checks)} passed")
    for check in failed:
        print(f"  FAILED {check.name}: spark={check.spark} reference={check.reference} ({check.reference_source})")
    print(f"Baseline: {status}")
    for change in changes or []:
        print(f"  CHANGED {change}")
    print(f"Report: {report}")
    return 1 if failed or (args.fail_on_change and changes) else 0


if __name__ == "__main__":
    sys.exit(main())
