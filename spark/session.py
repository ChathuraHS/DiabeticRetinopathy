"""Create a local Spark session for metadata processing."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession

from .config import SparkAuditConfig


def _prepare_environment() -> None:
    """Small fixes so local Spark starts reliably (mostly for Windows)."""
    # Spark's Python workers must use the same interpreter as this process.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    # A JAVA_HOME that points to a missing folder stops Spark from finding Java. Fall back to PATH.
    java_home = os.environ.get("JAVA_HOME")
    if java_home and not (Path(java_home) / "bin").exists():
        os.environ.pop("JAVA_HOME")


def create_spark_session(config: SparkAuditConfig) -> SparkSession:
    """Start (or reuse) a local Spark session configured for small metadata tables.

    * ``spark.sql.shuffle.partitions`` is lowered from Spark's default of 200: a
      35,000-row metadata table does not need 200 tiny shuffle tasks.
    * Adaptive query execution (AQE) is on, so Spark can merge small partitions further.
    * ANSI mode is off, so a malformed value becomes NULL (and is reported as an
      invalid record) instead of stopping the whole job.
    * The UI is disabled and the time zone fixed to UTC for reproducible output.
    """
    _prepare_environment()
    settings = config.spark
    warehouse = Path(tempfile.gettempdir()) / "dr_spark_warehouse"
    spark = (
        SparkSession.builder.master(settings["master"])
        .appName(settings["app_name"])
        .config("spark.driver.memory", settings["driver_memory"])
        .config("spark.sql.shuffle.partitions", int(settings["shuffle_partitions"]))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.warehouse.dir", warehouse.as_uri())
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
