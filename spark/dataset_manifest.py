"""Build the dataset manifest with Spark DataFrames.

The manifest has one row per image. It is built *only* from metadata that already
exists in the project (split CSVs and the audit/preprocessing reports). No image
files are opened and no pixels are loaded; the only file-system access is an
optional "does this path exist?" check.

Fields (included only when the source files provide them):

    image_id, patient_id, diagnosis, split, declared_split, image_path, image_format,
    image_width, image_height, color_mode, file_size, source_exists, processed_path,
    processed_width, processed_height, processed_size_bytes, processed_exists,
    preprocessing_status

``image_format`` is taken from the file extension, because reading the real format
would require opening every image.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from py4j.protocol import Py4JJavaError
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, IntegerType, LongType, StringType, StructField, StructType

from .config import SparkAuditConfig

REQUIRED_COLUMNS = ("image_id", "diagnosis", "image_path")

# Pipeline column -> Spark type used when reading the CSV text.
COLUMN_TYPES = {
    "image_id": "string", "diagnosis": "int", "patient_id": "string", "image_path": "string",
    "image_width": "int", "image_height": "int", "color_mode": "string", "file_size": "long",
    "declared_split": "string", "processed_path": "string", "processed_width": "int",
    "processed_height": "int", "processed_size_bytes": "long",
}

MANIFEST_COLUMN_ORDER = (
    "image_id", "patient_id", "diagnosis", "split", "declared_split", "image_path", "image_format",
    "image_width", "image_height", "color_mode", "file_size", "source_exists", "processed_path",
    "processed_width", "processed_height", "processed_size_bytes", "processed_exists",
    "preprocessing_status",
)


class ManifestError(ValueError):
    """The input files cannot be turned into a valid manifest."""


def read_metadata_csv(
    spark: SparkSession, path: Path, config: SparkAuditConfig, wanted: tuple[str, ...], required: tuple[str, ...] = ()
) -> DataFrame:
    """Read a CSV and return only the ``wanted`` columns, renamed to pipeline names.

    Everything is read as text first and then cast, so a malformed value becomes NULL
    (reported later as an invalid record) instead of failing the read. Columns that
    are not in the file are skipped unless listed in ``required``.

    Raises:
        FileNotFoundError: the file does not exist.
        ManifestError: a required column is missing.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    raw = spark.read.option("header", True).csv(path.as_uri())

    selected, missing = [], []
    for name in wanted:
        actual = config.columns.get(name)
        if actual in raw.columns:
            column = F.trim(F.col(actual)) if COLUMN_TYPES[name] == "string" else F.col(actual)
            selected.append(column.cast(COLUMN_TYPES[name]).alias(name))
        elif name in required:
            missing.append(f"{name} (column '{actual}')")
    if missing:
        raise ManifestError(f"{path.name} is missing required columns: {', '.join(missing)}. Found: {raw.columns}")
    return raw.select(*selected)


def _split_tables(spark: SparkSession, config: SparkAuditConfig) -> DataFrame:
    """Union the train/validation/test CSVs. The split comes from the *file name*."""
    wanted = ("image_id", "diagnosis", "patient_id", "image_path", "image_width", "image_height",
              "color_mode", "file_size", "declared_split")
    frames = [
        read_metadata_csv(spark, config.split_csv(name), config, wanted, REQUIRED_COLUMNS).withColumn("split", F.lit(name))
        for name in config.split_names
    ]
    combined = frames[0]
    for frame in frames[1:]:
        combined = combined.unionByName(frame, allowMissingColumns=True)
    return combined


def _extension_format(path_column: str) -> F.Column:
    extension = F.lower(F.regexp_extract(F.col(path_column), r"\.([A-Za-z0-9]+)$", 1))
    return F.when(extension == "", F.lit(None)).otherwise(extension)


def build_manifest(spark: SparkSession, config: SparkAuditConfig) -> DataFrame:
    """Create the manifest DataFrame from the existing split and preprocessing files.

    Split and label values are copied unchanged from the split files; nothing is
    re-split or relabelled.
    """
    manifest = _split_tables(spark, config).withColumn("image_format", _extension_format("image_path"))

    file_exists = F.udf(lambda p: None if p is None else os.path.isfile(p), BooleanType())

    metadata_csv = config.path("processed_metadata_csv")
    failures_csv = config.path("preprocessing_failures_csv")
    have_processed, have_failures = metadata_csv.is_file(), failures_csv.is_file()

    if config.check_files_exist:
        manifest = manifest.withColumn("source_exists", file_exists(F.col("image_path")))

    if have_processed:
        processed = read_metadata_csv(
            spark, metadata_csv, config,
            ("image_id", "processed_path", "processed_width", "processed_height", "processed_size_bytes"),
            required=("image_id", "processed_path"),
        )
        if processed.groupBy("image_id").count().filter("count > 1").limit(1).count() > 0:
            raise ManifestError("The processed metadata contains duplicate image IDs; refusing to join.")
        # The processed table is much smaller than the manifest would be at scale, so broadcast it:
        # every partition gets a copy and the large side is not shuffled.
        manifest = manifest.join(F.broadcast(processed), on="image_id", how="left")
        if config.check_files_exist:
            manifest = manifest.withColumn("processed_exists", file_exists(F.col("processed_path")))

    if have_failures:
        failed = read_metadata_csv(spark, failures_csv, config, ("image_id",), required=("image_id",))
        failed = failed.distinct().withColumn("_preprocessing_failed", F.lit(True))
        manifest = manifest.join(F.broadcast(failed), on="image_id", how="left")

    if have_processed or have_failures:
        status = F.lit("not_processed")
        if have_processed:
            status = F.when(F.col("processed_path").isNotNull(), F.lit("processed")).otherwise(status)
            if config.check_files_exist:
                status = F.when(F.col("processed_exists") == False, F.lit("processed_file_missing")).otherwise(status)  # noqa: E712
        if have_failures:
            status = F.when(F.col("_preprocessing_failed"), F.lit("failed")).otherwise(status)
        manifest = manifest.withColumn("preprocessing_status", status).drop("_preprocessing_failed")
    # Without either file we cannot know the status, so the column is left out instead of guessed.

    ordered = [name for name in MANIFEST_COLUMN_ORDER if name in manifest.columns]
    return manifest.select(*ordered)


def write_manifest(manifest: DataFrame, config: SparkAuditConfig) -> tuple[Path, str]:
    """Write the manifest as Parquet, partitioned by split. Returns ``(path, writer_used)``.

    ``manifest_partitions`` controls the number of output files per split. Reducing the
    partition count uses ``coalesce`` (no shuffle); increasing it needs ``repartition``
    (a full shuffle), which is only worth it for much larger tables.

    On Windows, Spark's Parquet writer needs Hadoop's ``winutils.exe`` (set ``HADOOP_HOME``).
    If Hadoop cannot write locally, the (metadata-only, small) manifest is written with
    pyarrow in the same ``split=<name>/part-N.parquet`` layout, and Spark reads it back as usual.
    """
    target = int(config.spark["manifest_partitions"])
    current = manifest.rdd.getNumPartitions()
    sized = manifest.coalesce(target) if target <= current else manifest.repartition(target)

    writer = sized.write.mode("overwrite")
    if config.spark.get("partition_manifest_by_split", True):
        writer = writer.partitionBy("split")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        writer.parquet(config.manifest_path.as_uri())
        return config.manifest_path, "spark"
    except Py4JJavaError as error:
        if "HADOOP_HOME" not in str(error) and "winutils" not in str(error):
            raise
    _write_manifest_with_pyarrow(manifest, config, target)
    return config.manifest_path, "pyarrow (Hadoop winutils not available)"


def _write_manifest_with_pyarrow(manifest: DataFrame, config: SparkAuditConfig, files_per_split: int) -> None:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    nullable = {"int": "Int32", "bigint": "Int64", "boolean": "boolean"}
    rows = manifest.collect()
    frame = pd.DataFrame([row.asDict() for row in rows], columns=manifest.columns)
    for field in manifest.schema.fields:
        dtype = nullable.get(field.dataType.simpleString())
        if dtype:
            frame[field.name] = frame[field.name].astype(dtype)

    if config.manifest_path.exists():
        shutil.rmtree(config.manifest_path)
    for split, part in frame.groupby("split", sort=True):
        folder = config.manifest_path / f"split={split}"
        folder.mkdir(parents=True)
        part = part.drop(columns="split")
        for index, rows_idx in enumerate(np.array_split(np.arange(len(part)), min(files_per_split, max(len(part), 1)))):
            chunk = part.iloc[rows_idx]
            pq.write_table(pa.Table.from_pandas(chunk, preserve_index=False), folder / f"part-{index:05d}.parquet", compression="snappy")


def read_manifest(spark: SparkSession, config: SparkAuditConfig) -> tuple[DataFrame, str]:
    """Read the manifest back from Parquet. Returns ``(DataFrame, reader_used)``.

    Parquet is columnar, so Spark reads only the columns later steps use. Without Hadoop's
    Windows native libraries Spark cannot read local Parquet; then pyarrow reads the files
    and the rows are distributed as a Spark DataFrame with an explicit schema.
    """
    if not config.manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {config.manifest_path}. Run the audit first.")
    try:
        return spark.read.parquet(config.manifest_path.as_uri()), "spark"
    except Py4JJavaError as error:
        if not any(word in str(error) for word in ("HADOOP_HOME", "winutils", "NativeIO")):
            raise
    return _read_manifest_with_pyarrow(spark, config), "pyarrow (Hadoop native libraries not available)"


def _read_manifest_with_pyarrow(spark: SparkSession, config: SparkAuditConfig) -> DataFrame:
    import pyarrow as pa
    import pyarrow.dataset as ds

    spark_types = {pa.int32(): IntegerType(), pa.int64(): LongType(), pa.bool_(): BooleanType()}
    table = ds.dataset(str(config.manifest_path), format="parquet", partitioning="hive").to_table()
    fields = []
    for field in table.schema:
        # The split comes from the split=<name> directory and is read as a dictionary type.
        spark_type = StringType() if field.name == "split" or pa.types.is_string(field.type) or pa.types.is_dictionary(field.type) \
            else spark_types.get(field.type, StringType())
        fields.append(StructField(field.name, spark_type, True))
    rows = [tuple(row[name] for name in table.column_names) for row in table.to_pylist()]
    rdd = spark.sparkContext.parallelize(rows, int(config.spark["manifest_partitions"]))
    return spark.createDataFrame(rdd, StructType(fields))
