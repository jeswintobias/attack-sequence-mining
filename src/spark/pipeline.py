"""Run AttackCast's Spark pipeline (DEC-30).

From the repository root (needs Java 17+ and `pip install -r requirements-research.txt`):
  python src/spark/pipeline.py               # every stage, in order
  python src/spark/pipeline.py sightings     # one or more stages by name

Stages:
  sightings  raw CSV -> bronze -> silver sequences -> gold examples, transitions
  alerts     AIT-ADS and CPTC-2018 alert logs -> silver and gold Parquet
  mining     Spark FP-Growth and PrefixSpan, compared with mlxtend and ours
  publish    dates, itemsets and patterns into PostgreSQL (needs DATABASE_URL)

Each stage's summary is merged into results/spark/pipeline_summary.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in [str(ROOT / "src"), str(ROOT / "src" / "core")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from spark.session import LAKE, RESULTS, spark_session

STAGES = ("sightings", "alerts", "mining", "publish")


def main(argv: list[str]) -> None:
    stages = argv or list(STAGES)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"Unknown stage(s) {sorted(unknown)}; choose from {', '.join(STAGES)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "pipeline_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    spark = spark_session()
    print(f"Spark {spark.version}, {spark.sparkContext.defaultParallelism} cores, lake at {LAKE}")
    try:
        for stage in (s for s in STAGES if s in stages):
            started = time.perf_counter()
            print(f"\n== {stage}")
            if stage == "sightings":
                from spark import sightings
                result = sightings.run(spark)
            elif stage == "alerts":
                from spark import alerts
                result = alerts.run(spark)
            elif stage == "mining":
                from spark import mining
                table = mining.run(spark)
                print(table[["comparison", "setting", "spark", "reference", "identical",
                             "spark_s", "reference_s"]].to_string(index=False))
                result = {"comparisons": len(table), "all_identical": bool(table["identical"].all())}
            else:
                from db.engine import is_postgres, make_engine
                from spark import publish
                engine = make_engine()
                if not is_postgres(engine):
                    raise SystemExit("publish needs DATABASE_URL pointing at PostgreSQL")
                result = publish.run(spark, engine, {k: summary.get(k) for k in STAGES})
                engine.dispose()
            result["stage_s"] = round(time.perf_counter() - started, 1)
            summary[stage] = result
            for key, value in result.items():
                numeric = isinstance(value, int) and not isinstance(value, bool)
                print(f"  {key}: {value:,}" if numeric else f"  {key}: {value}")
            summary_path.write_text(json.dumps(summary, indent=1, default=str) + "\n")
    finally:
        spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
