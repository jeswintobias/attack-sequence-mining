"""Pattern mining with Spark MLlib, checked against the project's own results.

Two algorithms, each run at the settings the earlier pandas work used and
compared item for item with an independent reference:

* FP-Growth (`pyspark.ml.fpm.FPGrowth`) on training itemsets, at supports 0.01,
  0.03 and 0.05 with itemsets up to length 4 (DEC-07), against mlxtend;
* PrefixSpan (`pyspark.ml.fpm.PrefixSpan`) on training sequences, at 1% support
  with patterns up to length 4, against our own implementation in
  src/mining/prefixspan.py (DEC-08), itself verified against the pip package
  (DEC-09).

Both earlier runs weighted each unique sequence by the raw sightings that
reduced to it (`dup_count`). Spark's miners take no weights, so each sequence
is expanded into that many identical rows, which gives the same support counts.

Spark derives its absolute threshold as ceil(minSupport x n). The references use
an absolute count, so Spark is given minSupport = (count - 0.5) / n, which makes
the two thresholds exactly equal instead of equal up to floating-point rounding.

Spark's association rules always have a single-item consequent; mlxtend also
produces multi-item consequents. Rules are therefore compared on single-item
consequents only, and the total mlxtend count is reported alongside.
"""

from __future__ import annotations

import ast
import math
import sys
import time

import pandas as pd
from pyspark.ml.fpm import FPGrowth, PrefixSpan
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from spark.session import RESULTS, ROOT, layer

for p in [str(ROOT / "src"), str(ROOT / "src" / "mining"), str(ROOT / "src" / "core")]:
    if p not in sys.path:
        sys.path.insert(0, p)

FP_SUPPORTS = (0.01, 0.03, 0.05)
FP_MAX_LEN = 4
MIN_CONFIDENCE = 0.5
PS_SUPPORT = 0.01
PS_MAX_LEN = 4


def spark_threshold(count: int, total: int) -> float:
    """The minSupport for which Spark's ceil(minSupport x total) equals `count`."""
    return (count - 0.5) / total


def fraction_to_count(fraction: float, total: int) -> int:
    """Smallest count c with c / total >= fraction, as mlxtend applies min_support."""
    count = max(1, math.ceil(fraction * total))
    while count > 1 and (count - 1) / total >= fraction:
        count -= 1
    while count / total < fraction:
        count += 1
    return count


# ------------------------------------------------------------------ inputs
def train_rows(spark: SparkSession) -> DataFrame:
    """Training sequences from the lake, one row per raw sighting."""
    silver = spark.read.parquet(str(layer("silver") / "sequences"))
    return (silver.where(F.col("split") == "train")
            .select("techniques", F.explode(F.sequence(F.lit(1), F.col("occurrences"))))
            .select("techniques"))


def reference_train() -> tuple[list[tuple], list[int]]:
    """The same sequences read independently, from the processed CSV with pandas."""
    frame = pd.read_csv(ROOT / "data" / "processed" / "train_sequences.csv")
    return ([tuple(ast.literal_eval(s)) for s in frame["sequence"]],
            frame["dup_count"].astype(int).tolist())


# ------------------------------------------------------------------ FP-Growth
def spark_fpgrowth(rows: DataFrame, count: int, total: int):
    model = FPGrowth(itemsCol="items", minSupport=spark_threshold(count, total),
                     minConfidence=MIN_CONFIDENCE).fit(rows.select(F.col("techniques").alias("items")))
    itemsets = {frozenset(r["items"]): int(r["freq"])
                for r in model.freqItemsets.where(F.size("items") <= FP_MAX_LEN).collect()}
    rules = {(frozenset(r["antecedent"]), r["consequent"][0]): float(r["confidence"])
             for r in model.associationRules
             .where(F.size("antecedent") + F.size("consequent") <= FP_MAX_LEN).collect()}
    return itemsets, rules


def mlxtend_fpgrowth(sequences, weights, fraction: float):
    from mlxtend.frequent_patterns import association_rules, fpgrowth
    from mlxtend.preprocessing import TransactionEncoder

    transactions = [sorted(set(s)) for s, w in zip(sequences, weights) for _ in range(w)]
    encoder = TransactionEncoder()
    encoded = pd.DataFrame(encoder.fit(transactions).transform(transactions),
                           columns=encoder.columns_)
    found = fpgrowth(encoded, min_support=fraction, use_colnames=True, max_len=FP_MAX_LEN)
    itemsets = {frozenset(i): int(round(s * len(transactions)))
                for i, s in zip(found["itemsets"], found["support"])}
    rules = association_rules(found, metric="confidence", min_threshold=MIN_CONFIDENCE,
                              num_itemsets=len(transactions))
    single = rules[rules["consequents"].map(len) == 1]
    return itemsets, {(frozenset(a), next(iter(c))): float(conf)
                      for a, c, conf in zip(single["antecedents"], single["consequents"],
                                            single["confidence"])}, len(rules)


# ------------------------------------------------------------------ PrefixSpan
def spark_prefixspan(rows: DataFrame, count: int, total: int, max_len: int = PS_MAX_LEN):
    sequences = rows.select(F.transform("techniques", lambda t: F.array(t)).alias("sequence"))
    found = PrefixSpan(minSupport=spark_threshold(count, total), maxPatternLength=max_len,
                       maxLocalProjDBSize=32_000_000).findFrequentSequentialPatterns(sequences)
    return {tuple(step[0] for step in r["sequence"]): int(r["freq"]) for r in found.collect()}


def our_prefixspan(sequences, weights, count: int, max_len: int = PS_MAX_LEN):
    from prefixspan import prefixspan_mine

    return {tuple(p): int(s) for s, p in
            prefixspan_mine(list(sequences), min_support=count, max_len=max_len, weights=weights)}


# ------------------------------------------------------------------ run
def _compare(name, setting, ours: dict, theirs: dict, spark_s, ref_s, reference: str, tol=0.0):
    same_keys = set(ours) == set(theirs)
    same_values = same_keys and all(abs(ours[k] - theirs[k]) <= tol for k in ours)
    return {"comparison": name, "setting": setting, "spark": len(ours), "reference": len(theirs),
            "reference_impl": reference, "identical": bool(same_values),
            "only_spark": len(set(ours) - set(theirs)), "only_reference": len(set(theirs) - set(ours)),
            "spark_s": round(spark_s, 2), "reference_s": round(ref_s, 2)}


def run(spark: SparkSession, save: bool = True) -> pd.DataFrame:
    """Mine with Spark, compare with the references, and write gold tables. With
    `save`, the comparison table also goes to results/spark/mining_comparison.csv."""
    rows = train_rows(spark).cache()
    total = rows.count()
    sequences, weights = reference_train()
    if total != sum(weights):
        raise RuntimeError(f"lake has {total} training sightings, the CSV {sum(weights)}")

    records, saved = [], {"itemsets": [], "patterns": []}
    for fraction in FP_SUPPORTS:
        count = fraction_to_count(fraction, total)
        started = time.perf_counter()
        sp_items, sp_rules = spark_fpgrowth(rows, count, total)
        spark_s = time.perf_counter() - started
        started = time.perf_counter()
        ml_items, ml_rules, ml_all_rules = mlxtend_fpgrowth(sequences, weights, fraction)
        ref_s = time.perf_counter() - started
        records.append(_compare("FP-Growth itemsets", f"support {fraction}", sp_items, ml_items,
                                spark_s, ref_s, "mlxtend"))
        records.append({**_compare("FP-Growth rules, single consequent", f"support {fraction}",
                                   sp_rules, ml_rules, spark_s, ref_s, "mlxtend", tol=1e-9),
                        "reference_all_rules": ml_all_rules})
        saved["itemsets"] += [{"min_support": fraction, "items": sorted(i), "length": len(i),
                               "sightings": n} for i, n in sp_items.items()]

    count = int(total * PS_SUPPORT)        # as export_prefixspan_patterns.py sets it
    started = time.perf_counter()
    sp_patterns = spark_prefixspan(rows, count, total)
    spark_s = time.perf_counter() - started
    started = time.perf_counter()
    our_patterns = our_prefixspan(sequences, weights, count)
    ref_s = time.perf_counter() - started
    records.append(_compare("PrefixSpan patterns", f"support {count}/{total}, max length {PS_MAX_LEN}",
                            sp_patterns, our_patterns, spark_s, ref_s, "ours (src/mining)"))
    saved["patterns"] = [{"min_support": PS_SUPPORT, "pattern": list(p), "length": len(p),
                          "sightings": n} for p, n in sp_patterns.items()]
    rows.unpersist()

    for name, items in saved.items():
        spark.createDataFrame(items).coalesce(1).write.mode("overwrite").parquet(
            str(layer("gold") / name))
    comparison = pd.DataFrame(records)
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(RESULTS / "mining_comparison.csv", index=False)
    return comparison
