"""How PrefixSpan's runtime grows with the data: our Python implementation
against Spark MLlib in local mode, on identical inputs (DEC-30).

Run from the repository root, with nothing else heavy running:
  python src/spark/benchmark.py

Input: the training sequences expanded to one row per raw sighting (4,291
rows), then copied k times. Copying keeps every support fraction, so at every
size the expected answer is the 1x pattern set with each count multiplied by k;
every timed run is checked against it, so the benchmark is also a correctness
test at scale.

Three timings per size, each the fastest of three runs, timing the mining only
(Spark's input is cached and counted first; ours is already in memory):
  ours, one row per sighting     the same work Spark is given
  Spark, local mode, all cores   pyspark.ml.fpm.PrefixSpan
  ours, unique sequences         how the project runs it: 1,633 unique
                                 sequences weighted by count, so the work does
                                 not grow with k at all

Then Spark alone at the largest size on 1, 2, 4, 8 and 10 cores.
Results: results/spark/prefixspan_scaling.csv and prefixspan_scaling.png.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in [str(ROOT / "src"), str(ROOT / "src" / "core")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
from pyspark.sql import functions as F

from spark.mining import PS_SUPPORT, our_prefixspan, reference_train, spark_prefixspan
from spark.session import RESULTS, layer, spark_session

MULTIPLIERS = (1, 5, 10, 25, 50, 100, 200)
CORE_COUNTS = (1, 2, 4, 8, 10)
REPEATS = 3


def fastest(fn, repeats: int = REPEATS):
    best, result = float("inf"), None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - started)
    return best, result


def spark_rows(spark, k: int):
    silver = spark.read.parquet(str(layer("silver") / "sequences"))
    rows = (silver.where(F.col("split") == "train")
            .select("techniques", F.explode(F.sequence(F.lit(1), F.col("occurrences") * k)))
            .select("techniques")
            .repartition(spark.sparkContext.defaultParallelism)
            .cache())
    return rows, rows.count()


def main():
    sequences, weights = reference_train()
    expanded = [s for s, w in zip(sequences, weights) for _ in range(w)]
    base_count = int(len(expanded) * PS_SUPPORT)
    expected = our_prefixspan(sequences, weights, base_count)
    print(f"{len(expanded):,} training sightings, threshold {base_count}, "
          f"{len(expected):,} patterns at 1x")

    records = []

    def record(k, n, impl, cores, seconds, found):
        correct = found == {p: c * k for p, c in expected.items()}
        records.append({"multiplier": k, "rows": n, "implementation": impl, "cores": cores,
                        "seconds": round(seconds, 3), "patterns": len(found), "correct": correct})
        print(f"  {k:>4}x {n:>9,} rows  {impl:<24} {cores:>2} cores  {seconds:8.2f}s  "
              f"{'ok' if correct else 'WRONG'}", flush=True)

    spark = spark_session(app="benchmark")
    cores = spark.sparkContext.defaultParallelism
    warm, _ = spark_rows(spark, 1)
    spark_prefixspan(warm, base_count, len(expanded))  # JIT and class loading, not timed
    warm.unpersist()
    for k in MULTIPLIERS:
        n, count = len(expanded) * k, base_count * k
        rows = expanded * k
        seconds, found = fastest(lambda: our_prefixspan(rows, [1] * n, count))
        record(k, n, "ours, one row per sighting", 1, seconds, found)
        frame, spark_n = spark_rows(spark, k)
        assert spark_n == n
        seconds, found = fastest(lambda: spark_prefixspan(frame, count, n))
        record(k, n, "Spark MLlib", cores, seconds, found)
        frame.unpersist()
        seconds, found = fastest(lambda: our_prefixspan(sequences, [w * k for w in weights], count))
        record(k, n, "ours, unique sequences", 1, seconds, found)
    spark.stop()

    k = MULTIPLIERS[-1]
    n, count = len(expanded) * k, base_count * k
    for c in CORE_COUNTS:
        spark = spark_session(app=f"benchmark-{c}", cores=str(c))
        frame, _ = spark_rows(spark, k)
        spark_prefixspan(frame, count, n)  # warm-up per session
        seconds, found = fastest(lambda: spark_prefixspan(frame, count, n))
        record(k, n, "Spark MLlib, core sweep", c, seconds, found)
        spark.stop()

    table = pd.DataFrame(records)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "prefixspan_scaling.csv", index=False)
    plot(table)
    print(f"\nAll runs correct: {bool(table['correct'].all())}. "
          f"Saved to {RESULTS / 'prefixspan_scaling.csv'}")


def machine() -> str:
    """The CPU, so the core sweep can be read: on Apple silicon the cores are not alike."""
    import platform
    import subprocess

    try:
        read = lambda key: subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                                          check=True).stdout.strip()
        return (f"{read('machdep.cpu.brand_string')}, {read('hw.perflevel0.physicalcpu')} "
                f"performance + {read('hw.perflevel1.physicalcpu')} efficiency cores")
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or "this machine"


def plot(table: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    series = {"ours, one row per sighting": "#eb6834", "Spark MLlib": "#2a78d6",
              "ours, unique sequences": "#1baf7a"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=200,
                                      gridspec_kw={"width_ratios": [1.6, 1]})

    for name, colour in series.items():
        rows = table[table["implementation"] == name].sort_values("rows")
        left.plot(rows["rows"], rows["seconds"], color=colour, linewidth=2, marker="o",
                  markersize=4.5, markeredgecolor="white", markeredgewidth=1, label=name)
        last = rows.iloc[-1]
        label = f"{last['seconds']:.2f}s" if last["seconds"] < 1 else f"{last['seconds']:.1f}s"
        left.annotate(label, (last["rows"], last["seconds"]),
                      xytext=(5, 0), textcoords="offset points", va="center", color=ink, fontsize=8)
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel("training rows mined (one per sighting, copied k times)")
    left.set_ylabel("seconds, fastest of 3")
    left.set_title("PrefixSpan runtime as the data grows", loc="left", fontsize=10, color=ink)
    left.legend(frameon=False, fontsize=8, loc="upper left")

    sweep = table[table["implementation"] == "Spark MLlib, core sweep"].sort_values("cores")
    speedup = sweep["seconds"].iloc[0] / sweep["seconds"]
    right.plot(sweep["cores"], sweep["cores"], color="#c3c2b7", linewidth=1.2, linestyle="--",
               label="ideal (linear)")
    right.plot(sweep["cores"], speedup, color="#2a78d6", linewidth=2, marker="o", markersize=4.5,
               markeredgecolor="white", markeredgewidth=1, label="Spark MLlib")
    right.annotate(f"{speedup.iloc[-1]:.1f}x", (sweep["cores"].iloc[-1], speedup.iloc[-1]),
                   xytext=(5, 0), textcoords="offset points", va="center", color=ink, fontsize=8)
    right.set_xlabel(f"cores (local mode; {machine()})")
    right.set_ylabel(f"speed-up over 1 core, {int(sweep['rows'].iloc[0]):,} rows")
    right.set_title("Spark across cores", loc="left", fontsize=10, color=ink)
    right.legend(frameon=False, fontsize=8, loc="upper left")

    for axis in (left, right):
        axis.grid(True, color=grid, linewidth=0.6)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "prefixspan_scaling.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
