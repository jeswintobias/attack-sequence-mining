"""Alert logs to Parquet: AIT-ADS Wazuh alerts and CPTC-2018 Suricata alerts.

These are the project's genuinely large inputs: 2.7 GB of AIT-ADS JSON lines
across eight scenarios and six gzipped CPTC exports. Neither feeds the shipped
model (DEC-22 retired AIT-ADS for prediction; CPTC is cross-dataset evidence,
DEC-23/DEC-25); converting them is the data-engineering half of Phase 2, and
reproducing the earlier pandas measurements from the Parquet copies is the check
that nothing was lost on the way.

  silver/ait_alerts    typed Wazuh alerts, partitioned by scenario
  silver/cptc_alerts   typed Suricata alerts, partitioned by team
  gold/ait_alert_volume, gold/ait_technique_counts, gold/cptc_alert_volume

Each source is read with an explicit schema: only the fields the project uses
are kept, schema inference over 2.7 GB is avoided, and a malformed record
becomes a flagged row instead of a failed job.
"""

from __future__ import annotations

import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (ArrayType, IntegerType, LongType, StringType, StructField,
                               StructType)

from spark.session import ROOT, directory_size, layer

AIT_DIR = ROOT / "data" / "ait_ads"
CPTC_DIR = ROOT / "data" / "cptc_2018"
TECHNIQUE_ID = "^T[0-9]{4}([.][0-9]{3})?$"


def _struct(**fields) -> StructType:
    return StructType([StructField(name, kind) for name, kind in fields.items()])


WAZUH_SCHEMA = StructType([
    StructField("@timestamp", StringType()),
    StructField("agent", _struct(name=StringType(), ip=StringType(), id=StringType())),
    StructField("predecoder", _struct(hostname=StringType(), program_name=StringType())),
    StructField("decoder", _struct(name=StringType())),
    StructField("rule", StructType([
        StructField("id", StringType()),
        StructField("level", IntegerType()),
        StructField("description", StringType()),
        StructField("groups", ArrayType(StringType())),
        StructField("mitre", _struct(id=ArrayType(StringType()), tactic=ArrayType(StringType()),
                                     technique=ArrayType(StringType()))),
    ])),
    StructField("location", StringType()),
    StructField("full_log", StringType()),
    StructField("id", StringType()),
    StructField("_corrupt_record", StringType()),
])

SURICATA_SCHEMA = StructType([
    StructField("timestamp", StringType()),
    StructField("flow_id", LongType()),
    StructField("event_type", StringType()),
    StructField("src_ip", StringType()),
    StructField("src_port", IntegerType()),
    StructField("dest_ip", StringType()),
    StructField("dest_port", IntegerType()),
    StructField("proto", StringType()),
    StructField("app_proto", StringType()),
    StructField("alert", _struct(action=StringType(), gid=LongType(), signature_id=LongType(),
                                 rev=LongType(), signature=StringType(), category=StringType(),
                                 severity=IntegerType())),
])


def silver_ait(spark: SparkSession) -> DataFrame:
    paths = sorted(str(p) for p in AIT_DIR.glob("*_wazuh.json"))
    raw = (spark.read.schema(WAZUH_SCHEMA)
           .option("mode", "PERMISSIVE")
           .option("columnNameOfCorruptRecord", "_corrupt_record")
           .json(paths))
    ids = F.filter(F.coalesce("rule.mitre.id", F.array()), lambda t: t.rlike(TECHNIQUE_ID))
    return raw.select(
        F.regexp_extract(F.col("_metadata.file_path"), r"([a-z]+)_wazuh\.json$", 1).alias("scenario"),
        F.col("@timestamp").cast("timestamp").alias("alerted_at"),
        F.col("agent.name").alias("agent"),
        F.col("predecoder.hostname").alias("host"),
        F.col("predecoder.program_name").alias("program"),
        F.col("decoder.name").alias("decoder"),
        F.col("rule.id").alias("rule_id"),
        F.col("rule.level").alias("rule_level"),
        F.col("rule.description").alias("rule_description"),
        F.col("rule.groups").alias("rule_groups"),
        ids.alias("mitre_ids"),
        F.array_distinct(F.transform(ids, lambda t: F.split(t, "[.]")[0])).alias("techniques"),
        F.col("rule.mitre.tactic").alias("tactics"),
        "location",
        "full_log",
        F.col("_corrupt_record").isNotNull().alias("malformed"),
    )


def silver_cptc(spark: SparkSession) -> DataFrame:
    """Each file is one JSON array of Splunk records whose `_raw` field holds the
    Suricata alert as a JSON string. Kept as read_team_alerts() keeps them: a
    non-empty `_raw` that parses and names a signature."""
    paths = sorted(str(p) for p in CPTC_DIR.glob("suricata_alert_t*.json.gz"))
    records = (spark.read.option("multiLine", True)
               .schema(_struct(_raw=StringType())).json(paths)
               .select(F.regexp_extract(F.col("_metadata.file_path"),
                                        r"suricata_alert_(t[0-9]+)\.json\.gz$", 1).alias("team"),
                       F.from_json("_raw", SURICATA_SCHEMA).alias("a")))
    return (records.where(F.length("a.alert.signature") > 0)
            .select("team",
                    F.to_timestamp("a.timestamp", "yyyy-MM-dd'T'HH:mm:ss.SSSSSSZ").alias("alerted_at"),
                    F.col("a.event_type").alias("event_type"),
                    F.col("a.src_ip").alias("src_ip"), F.col("a.src_port").alias("src_port"),
                    F.col("a.dest_ip").alias("dest_ip"), F.col("a.dest_port").alias("dest_port"),
                    F.col("a.proto").alias("proto"), F.col("a.app_proto").alias("app_proto"),
                    F.col("a.alert.signature_id").alias("signature_id"),
                    F.col("a.alert.signature").alias("signature"),
                    F.col("a.alert.category").alias("category"),
                    F.col("a.alert.severity").alias("severity")))


def run(spark: SparkSession) -> dict:
    summary = {}
    if list(AIT_DIR.glob("*_wazuh.json")):
        started = time.perf_counter()
        path = layer("silver") / "ait_alerts"
        silver_ait(spark).write.mode("overwrite").partitionBy("scenario").parquet(str(path))
        summary["ait_convert_s"] = round(time.perf_counter() - started, 1)
        alerts = spark.read.parquet(str(path))
        volume = (alerts.groupBy("scenario").agg(
            F.count("*").alias("alerts"),
            F.count_if(F.size("techniques") > 0).alias("attack_tagged"),
            F.size(F.array_distinct(F.flatten(F.collect_list("techniques")))).alias("distinct_techniques"),
            F.count_if("malformed").alias("malformed"))
            .withColumn("tagged_pct", F.round(100 * F.col("attack_tagged") / F.col("alerts"), 3))
            .orderBy("scenario"))
        volume.coalesce(1).write.mode("overwrite").parquet(str(layer("gold") / "ait_alert_volume"))
        # Counted per id, as the feasibility scan counted them (DEC-22).
        (alerts.select(F.explode("mitre_ids").alias("id"))
         .groupBy(F.split("id", "[.]")[0].alias("technique")).agg(F.count("*").alias("alerts"))
         .coalesce(1).write.mode("overwrite").parquet(str(layer("gold") / "ait_technique_counts")))
        totals = volume.agg(F.sum("alerts"), F.sum("attack_tagged"), F.sum("malformed")).first()
        summary.update({
            "ait_json_bytes": sum(p.stat().st_size for p in AIT_DIR.glob("*_wazuh.json")),
            "ait_parquet_bytes": directory_size(path),
            "ait_alerts": totals[0], "ait_attack_tagged": totals[1], "ait_malformed": totals[2],
        })

    if list(CPTC_DIR.glob("suricata_alert_t*.json.gz")):
        started = time.perf_counter()
        path = layer("silver") / "cptc_alerts"
        silver_cptc(spark).write.mode("overwrite").partitionBy("team").parquet(str(path))
        summary["cptc_convert_s"] = round(time.perf_counter() - started, 1)
        alerts = spark.read.parquet(str(path))
        (alerts.groupBy("team").agg(F.count("*").alias("alerts"),
                                    F.countDistinct("signature").alias("signatures"))
         .orderBy("team").coalesce(1).write.mode("overwrite")
         .parquet(str(layer("gold") / "cptc_alert_volume")))
        summary.update({
            "cptc_gzip_bytes": sum(p.stat().st_size for p in CPTC_DIR.glob("suricata_alert_t*.json.gz")),
            "cptc_parquet_bytes": directory_size(path),
            "cptc_alerts": alerts.count(),
        })
    return summary
