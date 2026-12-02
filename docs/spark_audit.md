# Spark Metadata Audit

`scripts/05_spark_audit.py` uses Apache Spark (PySpark) to build a dataset **manifest** and audit the dataset **metadata** at scale. It is separate from the ML pipeline: it never changes labels, split assignments, images, preprocessing or training.

> Educational project. The audit describes dataset metadata only; it says nothing about model quality or clinical validity.

## What Spark does here, and what it does not

Spark reads the CSV files that the existing scripts already produce (`data/splits/*.csv`, `reports/audited_images.csv`, `reports/processed_metadata.csv`, the two failure reports and `data/raw/trainLabels.csv`), builds one table with one row per image, saves it as Parquet and computes statistics and validity checks with DataFrame operations.

Spark is used for metadata and **not** for CNN training because the two workloads are different:

- Metadata is tabular: filter, group, join and count. That is what Spark's distributed DataFrames are designed for, and the same code would run unchanged on millions of rows or a cluster.
- Training needs random access to image pixels, GPU tensors, augmentation and gradient updates, which PyTorch's `DataLoader` and CUDA already handle well. Spark has no place in that loop, and no image pixels are ever loaded into Spark.
- For about 35,000 rows, **pandas would be as fast or faster**. Spark's start-up cost dominates. The point is to demonstrate a scalable pipeline, not to claim a speed-up.

## Pipeline

```text
data/splits/{train,validation,test}.csv ─┐
reports/processed_metadata.csv ──────────┤  build_manifest (Spark)   →  manifest.parquet (split=<name>/part-N.parquet)
reports/preprocessing_failures.csv ──────┘                                   │ read back
                                                                              ▼
                                              compute_audit (Spark)  →  tables, summary, fingerprint
                                                                              │
              pandas recomputation + reports/audited_images.csv ─ compare ───┤
              baseline_fingerprint.json ─ detect changes ─────────────────────┤
                                                                              ▼
                                                  reports/spark/ (CSV tables, JSON, Markdown report)
```

| File | Role |
|---|---|
| `configs/spark_audit.json` | Paths, **column-name mapping**, valid grades, extensions, Spark and partition settings |
| `spark/config.py` | Loads the config; `DR_PROJECT_ROOT` or `--project-root` sets the data folder |
| `spark/session.py` | Local SparkSession (small shuffle partitions, adaptive execution, UI off, UTC) |
| `spark/dataset_manifest.py` | Reads CSVs, builds, writes and reads the manifest |
| `spark/audit.py` | Statistics, invalid records, validation against pandas and existing reports, change detection |
| `spark/reports.py` | Writes CSV tables, `spark_audit_summary.json` and `spark_audit_report.md` |

### Manifest fields

Only fields that exist in the source files are included: `image_id`, `patient_id`, `diagnosis` (label), `split` (from the split file's name), `declared_split` (if the CSV has a `split` column), `image_path`, `image_format` (from the **file extension**, not the file content), `image_width`, `image_height`, `color_mode`, `file_size`, `source_exists` and `processed_exists` (optional file-system checks), `processed_path`, `processed_width`, `processed_height`, `processed_size_bytes` and `preprocessing_status` (`processed`, `failed`, `not_processed`, `processed_file_missing`). The schema is not hard-coded: change `columns` in the config to match your CSV headers. Missing optional columns or files are skipped; missing required columns (`image_id`, `diagnosis`, `image_path`) raise a clear error.

## Spark concepts used

- **DataFrame operations:** `select`/`cast` (typed columns), `union` of the three split files, `withColumn`, `groupBy().count()` for grade and split distributions and the grade-by-split table, `agg` with `min/max/mean/stddev/percentile_approx` for dimension and file-size statistics, `floor` plus `groupBy` for the file-size histogram, `collect_set`/`countDistinct` for duplicate paths, duplicate IDs and patients that appear in more than one split, and an array of reason codes per row for invalid records.
- **Joins:** the processed-metadata and failure tables are joined with `broadcast`, so each partition gets a copy and the main table is not shuffled.
- **Partitioning:** the manifest has `manifest_partitions` partitions (the number of Parquet files per split). Lowering the count uses `coalesce` (no shuffle). Raising it uses `repartition` (a full shuffle). `spark.sql.shuffle.partitions` is set to 8 instead of Spark's default 200, because 200 tiny tasks would only add overhead for a table this small. Adaptive query execution is enabled so Spark can merge small partitions further. Every group-by still needs one shuffle; that cannot be avoided.
- **Parquet:** a compressed, columnar file format that keeps column types. The manifest is written partitioned by `split` (`split=train/`, ...), so a reader that needs one split reads one folder, and a reader that needs two columns reads only those columns. It is the intermediate store between building the manifest and auditing it.
- **ANSI mode is off**, so a malformed number becomes NULL and is reported as an invalid record instead of stopping the job.
- **Fingerprint:** an order-independent hash (`sum(xxhash64(image_id, diagnosis, split))`) computed in Spark, plus counts and SHA-256 hashes of the split files.

## Validation

1. **Spark against pandas.** Total, distinct IDs, duplicate IDs and paths, patient/split overlap, grade and split counts, and min/max/mean of width, height and file size are recomputed with pandas from the same split CSVs and compared.
2. **Against the existing audit.** The split totals and grade counts are compared with `reports/audited_images.csv` (written by `scripts/01_audit.py`), and `trainLabels.csv` rows must equal audited images plus audit failures. Every label in the manifest is also compared with `trainLabels.csv`, which detects changed labels.
3. **Changes over time.** The first run saves `reports/spark/baseline_fingerprint.json`. Later runs report any change in counts, label/split content, columns or split-file hashes. Use `--update-baseline` to accept an intended change, and `--fail-on-change` to make a change fail the run.

The script exits with code 1 if a consistency check fails. Original CSV files are only read.

## Run it

Requirements: Java 17 or newer, and `pip install -r requirements.txt` (adds `pyspark` and `pyarrow`). From the repository root:

```bash
python scripts/05_spark_audit.py
python scripts/05_spark_audit.py --partitions 8 --shuffle-partitions 16   # tune partition counts
python scripts/05_spark_audit.py --master "local[4]" --skip-file-checks   # 4 cores; skip the disk checks
python scripts/05_spark_audit.py --update-baseline                          # accept current metadata
python scripts/05_spark_audit.py --project-root D:/DiabeticRetinopathy
```

Run the earlier pipeline stages first (`01_audit.py`, `02_split.py`, `03_preprocess.py`), which produce the input files. Output goes to `reports/spark/` (Git-ignored): `manifest.parquet/`, `tables/*.csv`, `spark_audit_summary.json`, `spark_audit_report.md` and `baseline_fingerprint.json`.

### Windows note

Spark's own local Parquet reader and writer need Hadoop's Windows helper files (`winutils.exe` and `hadoop.dll`, via `HADOOP_HOME`). If they are missing, the pipeline automatically writes and reads the same Parquet layout with pyarrow, and still processes everything else with Spark. The console output and `spark_audit_summary.json` record which was used (`manifest_writer`, `manifest_reader`). On Linux, macOS, WSL or Docker, or on Windows with `HADOOP_HOME` set, Spark's native Parquet I/O is used. A Hadoop warning about `winutils.exe` is harmless.

## Limitations

- `image_format` comes from the extension, and dimensions and file sizes come from the existing audit reports; the Spark job does not open images, so it cannot find corrupt files by itself. It reports the failures that `01_audit.py` and `03_preprocess.py` already recorded.
- Tested on a synthetic dataset with the real CSV schemas (600 images, with injected faults). It has not been run on the real 35,126-image dataset, which is not on the development machine.
- Local mode only. A cluster would need the input files on shared storage and absolute image paths that resolve on every worker (the file-existence checks run on the workers).
