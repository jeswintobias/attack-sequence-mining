"""Publish the lake's results into PostgreSQL (DEC-30).

Loads, in one transaction:
* first and last sighting dates onto every `sequence` row, matched by seq_hash;
* Spark's frequent itemsets and sequential patterns, replacing earlier ones;
* a `pipeline_run` row recording the stage summary and Spark version.

The results are small (thousands of rows), so they are collected to the driver
and written with SQLAlchemy, reusing the checked-load pattern of src/db/load.py,
rather than through Spark's JDBC writer, which would need a driver jar on the
JVM classpath for no gain at this size. Every count is verified before commit.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from sqlalchemy import text
from sqlalchemy.engine import Engine

from db.load import LoadError
from db.migrate import migrate
from spark.session import layer


def run(spark: SparkSession, engine: Engine, summary: dict) -> dict:
    started = datetime.now(timezone.utc)
    migrate(engine)
    dates = [r.asDict() for r in spark.read.parquet(str(layer("silver") / "sequences"))
             .select("seq_hash", "first_seen", "last_seen").where(F.col("techniques").isNotNull())
             .collect()]
    itemsets = [r.asDict() for r in spark.read.parquet(str(layer("gold") / "itemsets")).collect()]
    patterns = [r.asDict() for r in spark.read.parquet(str(layer("gold") / "patterns")).collect()]

    with engine.begin() as conn:
        stored = conn.execute(text("SELECT count(*) FROM sequence")).scalar_one()
        if stored != len(dates):
            raise LoadError(f"PostgreSQL holds {stored} sequences, the lake {len(dates)}; "
                            "run python src/db/load.py first")
        conn.execute(text("DROP TABLE IF EXISTS staging_dates"))
        conn.execute(text("CREATE TEMP TABLE staging_dates (seq_hash char(64) PRIMARY KEY, "
                          "first_seen date, last_seen date) ON COMMIT DROP"))
        conn.execute(text("INSERT INTO staging_dates VALUES (:seq_hash, :first_seen, :last_seen)"),
                     dates)
        updated = conn.execute(text(
            "UPDATE sequence s SET first_seen = d.first_seen, last_seen = d.last_seen "
            "FROM staging_dates d WHERE d.seq_hash = s.seq_hash")).rowcount
        if updated != len(dates):
            raise LoadError(f"{updated} sequences matched by hash, {len(dates)} expected")

        finished = datetime.now(timezone.utc)
        run_id = conn.execute(text(
            "INSERT INTO pipeline_run (stage, started_at, finished_at, spark_version, summary) "
            "VALUES ('publish', :started, :finished, :version, CAST(:summary AS jsonb)) RETURNING id"),
            {"started": started, "finished": finished, "version": spark.version,
             "summary": json.dumps(summary, default=str)}).scalar_one()
        conn.execute(text("DELETE FROM frequent_itemset"))
        conn.execute(text("DELETE FROM sequential_pattern"))
        conn.execute(text("INSERT INTO frequent_itemset (min_support, items, sightings, run_id) "
                          "VALUES (:min_support, :items, :sightings, :run)"),
                     [{**row, "run": run_id} for row in itemsets])
        conn.execute(text("INSERT INTO sequential_pattern (min_support, pattern, sightings, run_id) "
                          "VALUES (:min_support, :pattern, :sightings, :run)"),
                     [{**row, "run": run_id} for row in patterns])
        counts = conn.execute(text(
            "SELECT (SELECT count(*) FROM frequent_itemset), (SELECT count(*) FROM sequential_pattern), "
            "(SELECT count(*) FROM sequence WHERE first_seen IS NOT NULL)")).one()
        if (counts[0], counts[1]) != (len(itemsets), len(patterns)):
            raise LoadError(f"stored {counts[0]} itemsets and {counts[1]} patterns, "
                            f"expected {len(itemsets)} and {len(patterns)}")
    return {"run_id": run_id, "dated_sequences": counts[2], "itemsets": counts[0],
            "patterns": counts[1]}
