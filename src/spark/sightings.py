"""Sightings: raw CSV -> bronze -> silver sequences -> gold examples and transitions.

The same transformations as src/core/preprocessing.py, expressed as Spark
column operations so they scale past one machine's memory:

  bronze/sightings    one row per raw sighting: the technique list parsed in
                      order, the date parsed, partitioned by year
  silver/sequences    sub-techniques collapsed to parents (DEC-01), repeats
                      removed keeping first occurrences (DEC-03), length >= 4,
                      identical sequences counted, with first and last sighting
                      dates and the fixed 60/20/20 split label (DEC-02)
  gold/examples       (prefix, next) training examples, prefixes of length 2..n-1
  gold/transitions    consecutive technique pairs over the development splits

tests/test_spark.py checks that silver/sequences is exactly the set of
sequences, occurrence counts and splits in data/processed, and that the gold
tables equal what the pandas code and the shipped model produce.
"""

from __future__ import annotations

import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from spark.session import ROOT, directory_size, layer

RAW_CSV = ROOT / "data" / "sightings_v2_public.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS = ("train", "val", "test")
MIN_LENGTH = 4
VALID_YEARS = (2000, 2026)     # preprocessing.py flags dates outside this range

# Technique ids in the order written. The raw column is a Python list literal of
# ids such as 'T1055.012'; matching ids is equivalent to ast.literal_eval here
# and needs no Python in the executors. Any number of sub-technique digits is
# accepted because the raw file holds two malformed ids (T1574.12, T1087.01, in
# 5 single-technique rows); bronze keeps them exactly as written.
TECHNIQUE_ID = "T[0-9]{4}(?:[.][0-9]+)?"


def _technique_array(column: str):
    return F.expr(f"regexp_extract_all({column}, '{TECHNIQUE_ID}', 0)")


def _sequence_hash(techniques):
    """The same identity as src/db/load.py: SHA-256 of the ids joined by '>'."""
    return F.sha2(F.array_join(techniques, ">"), 256)


def bronze_sightings(spark: SparkSession) -> DataFrame:
    raw = spark.read.option("header", True).option("escape", '"').csv(str(RAW_CSV))
    raw = raw.toDF("tid", "sighting_date")  # the first header carries a byte-order mark

    # pandas' %y rule: 00-68 are 2000-2068, 69-99 are 1969-1999. Spark's own
    # 'yy' pattern would read every two-digit year as 20xx.
    month, day, yy = (F.split("sighting_date", "/")[i].cast("int") for i in range(3))
    year = F.when(yy <= 68, yy + 2000).otherwise(yy + 1900)
    sighted_on = F.make_date(year, month, day)
    return raw.select(
        "tid",
        "sighting_date",
        _technique_array("tid").alias("techniques"),
        sighted_on.alias("sighted_on"),
        F.year(sighted_on).alias("year"),
        F.year(sighted_on).between(*VALID_YEARS).alias("date_in_range"),
    )


def processed_splits(spark: SparkSession) -> DataFrame:
    """The fixed split assignment (DEC-02), keyed by sequence hash.

    The split was drawn once with a fixed seed in pandas; it is read here, not
    redrawn, so every model and table keeps using the same partition.
    """
    frames = []
    for split in SPLITS:
        frame = spark.read.option("header", True).csv(str(PROCESSED_DIR / f"{split}_sequences.csv"))
        frames.append(frame.select(
            _sequence_hash(_technique_array("sequence")).alias("seq_hash"),
            F.col("dup_count").cast("int").alias("processed_occurrences"),
            F.lit(split).alias("split")))
    return frames[0].unionByName(frames[1]).unionByName(frames[2])


def silver_sequences(bronze: DataFrame, splits: DataFrame) -> DataFrame:
    parents = F.transform("techniques", lambda t: F.split(t, "[.]")[0])
    cleaned = bronze.select(
        F.array_distinct(parents).alias("techniques"),        # keeps first occurrences, in order
        F.when(F.col("date_in_range"), F.col("sighted_on")).alias("sighted_on"),
    ).where(F.size("techniques") >= MIN_LENGTH)
    sequences = cleaned.groupBy("techniques").agg(
        F.count("*").cast("int").alias("occurrences"),
        F.min("sighted_on").alias("first_seen"),
        F.max("sighted_on").alias("last_seen"),
        F.count_if(F.col("sighted_on").isNull()).cast("int").alias("undated_sightings"),
    )
    return (sequences
            .withColumn("seq_hash", _sequence_hash(F.col("techniques")))
            .withColumn("length", F.size("techniques"))
            .join(splits, "seq_hash", "full_outer"))


def gold_examples(silver: DataFrame) -> DataFrame:
    """Every prefix of length 2..n-1 with the technique that followed it."""
    return (silver
            .select("seq_hash", "split", "techniques", "occurrences",
                    F.explode(F.sequence(F.lit(2), F.col("length") - 1)).alias("prefix_len"))
            .select("seq_hash", "split",
                    F.expr("slice(techniques, 1, prefix_len)").alias("prefix"),
                    F.expr("element_at(techniques, prefix_len + 1)").alias("next"),
                    "prefix_len",
                    F.col("occurrences").alias("dup_count")))


def gold_transitions(silver: DataFrame) -> DataFrame:
    """Consecutive pairs over the development splits only (DEC-26), with the same
    three measures as PostgreSQL's transition_counts view."""
    pairs = (silver.where(F.col("split").isin("train", "val"))
             .select("techniques", "occurrences",
                     F.posexplode(F.expr("slice(techniques, 1, size(techniques) - 1)"))
                     .alias("position", "prev"))
             .withColumn("next", F.expr("element_at(techniques, position + 2)")))
    return pairs.groupBy("prev", "next").agg(
        F.count("*").cast("int").alias("sequences"),
        F.sum("occurrences").cast("int").alias("sightings"),
        F.sum(F.when(F.col("position") >= 1, F.col("occurrences")).otherwise(0))
        .cast("int").alias("evidence_sightings"),
    )


def run(spark: SparkSession) -> dict:
    timings = {}
    started = time.perf_counter()
    bronze_path = layer("bronze") / "sightings"
    bronze_sightings(spark).write.mode("overwrite").partitionBy("year").parquet(str(bronze_path))
    timings["bronze_s"] = time.perf_counter() - started

    bronze = spark.read.parquet(str(bronze_path))
    stats = bronze.agg(
        F.count("*").alias("rows"),
        F.sum(F.size("techniques")).alias("mentions"),
        F.count_if(F.col("sighted_on").isNull()).alias("unparseable_dates"),
        F.count_if(~F.col("date_in_range")).alias("out_of_range_dates"),
    ).first().asDict()

    started = time.perf_counter()
    silver_path = layer("silver") / "sequences"
    silver_sequences(bronze, processed_splits(spark)).coalesce(1) \
        .write.mode("overwrite").parquet(str(silver_path))
    timings["silver_s"] = time.perf_counter() - started
    silver = spark.read.parquet(str(silver_path))
    check = silver.agg(
        F.count("*").alias("sequences"),
        F.count_if(F.col("split").isNull()).alias("not_in_processed"),
        F.count_if(F.col("techniques").isNull()).alias("processed_not_found"),
        F.count_if(F.col("occurrences") != F.col("processed_occurrences")).alias("occurrence_mismatch"),
        F.sum("occurrences").alias("occurrences"),
        F.count_if(F.col("first_seen").isNull()).alias("undated_sequences"),
    ).first().asDict()

    started = time.perf_counter()
    gold_examples(silver).write.mode("overwrite").parquet(str(layer("gold") / "examples"))
    gold_transitions(silver).coalesce(1).write.mode("overwrite").parquet(
        str(layer("gold") / "transitions"))
    timings["gold_s"] = time.perf_counter() - started
    examples = spark.read.parquet(str(layer("gold") / "examples")).count()
    transitions = spark.read.parquet(str(layer("gold") / "transitions")).count()

    return {
        "raw_csv_bytes": RAW_CSV.stat().st_size,
        "bronze_parquet_bytes": directory_size(bronze_path),
        **{f"raw_{k}": v for k, v in stats.items()},
        **{f"silver_{k}": v for k, v in check.items()},
        "gold_examples": examples,
        "gold_transition_pairs": transitions,
        **{k: round(v, 2) for k, v in timings.items()},
    }
