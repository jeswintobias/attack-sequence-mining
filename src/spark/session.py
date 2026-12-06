"""Spark session and data-lake layout (DEC-30).

The lake is a directory of Parquet datasets under data/lake (git-ignored; the
pipeline rebuilds it from the raw files):

  bronze/  sources converted as they are, one row per raw record
  silver/  cleaned and typed: sequences after DEC-01/DEC-03, typed alerts
  gold/    model-ready and analytical outputs: examples, transitions, patterns

Spark runs in local mode on all cores. The settings below are fixed so that
every run is reproducible and comparable:

* UTC session time zone, so dates never shift with the machine's locale;
* ANSI mode off, so a malformed value becomes NULL and is counted, matching
  pandas' `errors="coerce"`, instead of aborting a 2.7 GB job on one bad line;
* case-sensitive column names, because Wazuh payloads contain keys that differ
  only in case;
* 16 shuffle partitions instead of 200: the default is sized for clusters and
  only adds scheduling overhead on one machine.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAKE = Path(os.environ.get("ATTACKCAST_LAKE", ROOT / "data" / "lake"))
RESULTS = ROOT / "results" / "spark"


def layer(name: str) -> Path:
    if name not in ("bronze", "silver", "gold"):
        raise ValueError(name)
    return LAKE / name


def spark_session(app: str = "attackcast", cores: str = "*", memory: str = "6g"):
    """A local SparkSession with the project's fixed settings."""
    # Workers must run this interpreter, with this environment's packages.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    # PySpark warns that pandas 3 is not fully supported. The pipeline never
    # passes pandas objects to Spark (no toPandas, no pandas UDFs), so the
    # warning does not apply; it is silenced to keep run logs readable.
    warnings.filterwarnings("ignore", message="PySpark does not yet fully support pandas")
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName(app)
        .master(f"local[{cores}]")
        .config("spark.driver.memory", memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.caseSensitive", "true")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.parquet.compression.codec", "zstd")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def directory_size(path: Path) -> int:
    """Bytes on disk under a path (a Parquet dataset is a directory of files)."""
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
