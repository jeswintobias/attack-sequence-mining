"""Tests for the Spark pipeline (DEC-30).

Run from the repository root (Java 17+ and requirements-research.txt):
  python tests/test_spark.py

The sightings and mining stages run into a temporary lake, so data/lake is
untouched. Every check compares Spark with something it never saw:

* the original pandas preprocessing (src/core/preprocessing.py) run on the raw CSV;
* the processed CSVs and the pickled examples the shipped model was trained on;
* the shipped model's transition table (artifacts/markov.joblib);
* the committed mining results (DEC-07, DEC-08) and the AIT-ADS feasibility
  measurements (DEC-22).

The alert checks read the project lake built by `python src/spark/pipeline.py
alerts` (converting 2.7 GB on every test run would only slow the suite) and are
skipped when it has not been built. With DATABASE_URL set, Spark's tables are
also compared with PostgreSQL and published into a temporary database.
"""

from __future__ import annotations

import ast
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "mining")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib
import pandas as pd

FAILURES: list[str] = []
PROJECT_LAKE = ROOT / "data" / "lake"


def check(condition: bool, message: str):
    if condition:
        print(f"  PASS  {message}")
    else:
        print(f"  FAIL  {message}")
        FAILURES.append(message)


def processed() -> pd.DataFrame:
    frames = []
    for split in ("train", "val", "test"):
        frame = pd.read_csv(ROOT / "data" / "processed" / f"{split}_sequences.csv")
        frame["techniques"] = frame["sequence"].map(lambda s: tuple(ast.literal_eval(s)))
        frame["split"] = split
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_bronze(spark, layer):
    print("\nbronze: parsing the raw CSV")
    from preprocessing import load_and_audit_sightings
    from spark.sightings import RAW_CSV

    raw = load_and_audit_sightings(RAW_CSV)
    bronze = spark.read.parquet(str(layer("bronze") / "sightings"))
    check(bronze.count() == len(raw), f"{len(raw):,} rows, as pandas reads them")

    parsed = {r["tid"]: tuple(r["techniques"])
              for r in bronze.select("tid", "techniques").distinct().collect()}
    expected = {tid: tuple(ast.literal_eval(tid)) for tid in raw["tid"].unique()}
    check(parsed == expected,
          f"every one of {len(expected):,} distinct technique lists parses as ast.literal_eval does")

    dates = {r["sighting_date"]: r["sighted_on"]
             for r in bronze.select("sighting_date", "sighted_on").distinct().collect()}
    pandas_dates = dict(zip(raw["sighting_date"], raw["date_parsed"].dt.date))
    check(dates == pandas_dates,
          f"every one of {len(pandas_dates):,} distinct dates parses as pandas' %m/%d/%y does "
          "(including '69' as 1969)")
    flagged = int(((raw["date_parsed"].dt.year < 2000) | (raw["date_parsed"].dt.year > 2026)).sum())
    spark_flagged = bronze.where("NOT date_in_range").count()
    check(spark_flagged == flagged == 14, f"{flagged} out-of-range dates flagged, as pandas flags")
    return raw


def test_silver(spark, layer, raw, source):
    print("\nsilver: sequences")
    from preprocessing import extract_sequences_from_sightings

    silver = spark.read.parquet(str(layer("silver") / "sequences")).collect()
    spark_counts = {tuple(r["techniques"]): r["occurrences"] for r in silver if r["techniques"]}
    _, pandas_counts = extract_sequences_from_sightings(raw, collapse_subtechniques=True,
                                                        min_length=4)
    check(spark_counts == {k: int(v) for k, v in pandas_counts.items()},
          f"{len(spark_counts):,} sequences and counts equal preprocessing.py run on the raw file")
    by_key = {tuple(r["techniques"]): r for r in silver}
    check(all(by_key[t]["split"] == s and by_key[t]["occurrences"] == d
              for t, s, d in zip(source["techniques"], source["split"], source["dup_count"]))
          and len(by_key) == len(source),
          "every sequence carries its processed split and dup_count; none missing or extra")
    from db.load import seq_hash
    check(all(r["seq_hash"] == seq_hash(r["techniques"]) for r in silver),
          "Spark's sha2 identity equals the PostgreSQL loader's")

    # First and last in-range sighting dates, recomputed in pandas.
    in_range = raw["date_parsed"].where(raw["date_parsed"].dt.year.between(2000, 2026))
    cleaned = raw["tid_parsed"].map(
        lambda ids: tuple(dict.fromkeys(t.split(".")[0] for t in ids)))
    frame = pd.DataFrame({"techniques": cleaned, "date": in_range})
    frame = frame[frame["techniques"].map(len) >= 4]
    day = lambda value: None if pd.isna(value) else value.date()
    spans = {}
    for techniques, dates in zip(frame["techniques"], frame["date"]):
        spans.setdefault(techniques, []).append(dates)
    expected_spans = {t: (day(min(d for d in v if not pd.isna(d))) if any(not pd.isna(d) for d in v)
                          else None,
                          day(max(d for d in v if not pd.isna(d))) if any(not pd.isna(d) for d in v)
                          else None)
                      for t, v in spans.items()}
    check(all((by_key[t]["first_seen"], by_key[t]["last_seen"]) == expected_spans[t]
              for t in spark_counts) and set(expected_spans) == set(spark_counts),
          "first and last sighting dates equal a pandas recomputation")


def test_gold(spark, layer, source):
    print("\ngold: examples and transitions")
    from preprocessing import generate_prefix_examples

    rows = spark.read.parquet(str(layer("gold") / "examples")).collect()
    spark_examples = Counter((tuple(r["prefix"]), r["next"], r["split"], r["dup_count"]) for r in rows)
    expected = Counter()
    for split, group in source.groupby("split"):
        weights = dict(zip(group["techniques"], group["dup_count"]))
        for e in generate_prefix_examples(list(group["techniques"])).itertuples():
            expected[(tuple(e.prefix), e.next, split, int(weights[e.full_seq]))] += 1
    check(spark_examples == expected and len(rows) == 13_937,
          f"{len(rows):,} examples equal preprocessing.generate_prefix_examples")

    pickles = list((ROOT / "data" / "processed").glob("*_examples.pkl"))
    if {p.name for p in pickles} >= {"train_examples.pkl", "val_examples.pkl", "test_examples.pkl"}:
        trained = Counter()
        for split in ("train", "val", "test"):
            frame = pd.read_pickle(ROOT / "data" / "processed" / f"{split}_examples.pkl")
            trained.update((tuple(p), n, split, int(d))
                           for p, n, d in zip(frame["prefix"], frame["next"], frame["dup_count"]))
        check(spark_examples == trained,
              "the examples equal the pickles the shipped model was trained on")
    else:
        print("  SKIP  example pickles not present (they are research caches, not in git)")

    transitions = {(r["prev"], r["next"]): r for r in
                   spark.read.parquet(str(layer("gold") / "transitions")).collect()}
    order1 = joblib.load(ROOT / "artifacts" / "markov.joblib")["order1"]
    shipped = {(a, b): int(c) for a, nexts in order1.items() for b, c in nexts.items()}
    evidence = {k: r["evidence_sightings"] for k, r in transitions.items() if r["evidence_sightings"]}
    check(evidence == shipped,
          f"evidence counts equal the shipped model's transition table ({len(shipped):,} pairs)")
    return transitions


def test_mining(spark):
    print("\nmining: Spark MLlib against the references")
    from spark import mining

    table = mining.run(spark, save=False)
    for row in table.itertuples():
        check(row.identical, f"{row.comparison}, {row.setting}: {row.spark:,} found, "
                             f"identical to {row.reference_impl}")
    committed = pd.read_csv(ROOT / "results" / "association_rules" / "fpgrowth_rule_counts.csv")
    itemsets = table[table["comparison"] == "FP-Growth itemsets"]
    check(list(itemsets["spark"]) == list(committed["n_frequent_itemsets"]),
          f"itemset counts equal the committed DEC-07 results {list(committed['n_frequent_itemsets'])}")

    from spark.session import layer
    patterns = spark.read.parquet(str(layer("gold") / "patterns")).collect()
    ranked = sorted(((r["sightings"], " ".join(r["pattern"])) for r in patterns if r["length"] >= 2),
                    key=lambda x: (-x[0], x[1]))[:30]
    top = pd.read_csv(ROOT / "results" / "prefixspan" / "prefixspan_patterns.csv")
    check(ranked == list(zip(top["support"], top["pattern"])),
          "the top 30 sequential patterns equal the committed DEC-08 export")


def test_alerts(spark):
    print("\nalerts: Parquet copies against the earlier measurements")
    gold = PROJECT_LAKE / "gold"
    if (gold / "ait_alert_volume").exists():
        volume = {r["scenario"]: r for r in spark.read.parquet(str(gold / "ait_alert_volume")).collect()}
        earlier = pd.read_csv(ROOT / "results" / "ait" / "alert_volume.csv")
        check(all(volume[r.scenario]["alerts"] == r.alerts
                  and volume[r.scenario]["attack_tagged"] == r.attack_tagged
                  and volume[r.scenario]["distinct_techniques"] == r.distinct_techniques
                  for r in earlier.itertuples()) and len(volume) == len(earlier),
              f"AIT-ADS: alerts, ATT&CK-tagged alerts and techniques per scenario equal DEC-22 "
              f"({sum(earlier['alerts']):,} alerts)")
        counts = {r["technique"]: r["alerts"] for r in
                  spark.read.parquet(str(gold / "ait_technique_counts")).collect()}
        overlap = pd.read_csv(ROOT / "results" / "ait" / "technique_overlap.csv")
        check(counts == dict(zip(overlap["technique"], overlap["ait_alert_count"])),
              f"AIT-ADS: per-technique counts equal DEC-22 ({len(counts)} techniques)")
    else:
        print("  SKIP  AIT-ADS lake not built (python src/spark/pipeline.py alerts)")

    if (gold / "cptc_alert_volume").exists():
        from cptc_loader import TEAMS, read_team_alerts
        volume = {r["team"]: r["alerts"] for r in
                  spark.read.parquet(str(gold / "cptc_alert_volume")).collect()}
        expected = {team: len(read_team_alerts(team)) for team in TEAMS}
        check(volume == expected,
              f"CPTC-2018: alerts per team equal cptc_loader.read_team_alerts "
              f"({sum(expected.values()):,} alerts)")
    else:
        print("  SKIP  CPTC lake not built (python src/spark/pipeline.py alerts)")


def test_postgres(spark, transitions):
    print("\nPostgreSQL: the lake against the database, then publication")
    from sqlalchemy import text

    from db.engine import make_engine, temporary_database
    from db.load import load_all
    from spark import publish
    from spark.session import layer

    with temporary_database(os.environ["DATABASE_URL"]) as url:
        engine = make_engine(url)
        try:
            load_all(engine)
            with engine.connect() as conn:
                view = {(r.prev, r.next): (r.sequences, r.sightings, r.evidence_sightings)
                        for r in conn.execute(text("SELECT * FROM transition_counts"))}
            lake = {k: (r["sequences"], r["sightings"], r["evidence_sightings"])
                    for k, r in transitions.items()}
            check(view == lake, f"Spark's transitions equal PostgreSQL's view on all "
                                f"{len(view):,} pairs and all three measures")

            first = publish.run(spark, engine, {"test": True})
            second = publish.run(spark, engine, {"test": True})
            silver = {r["seq_hash"]: (r["first_seen"], r["last_seen"]) for r in
                      spark.read.parquet(str(layer("silver") / "sequences")).collect()}
            with engine.connect() as conn:
                stored = {r.seq_hash: (r.first_seen, r.last_seen) for r in
                          conn.execute(text("SELECT seq_hash, first_seen, last_seen FROM sequence"))}
                runs = conn.execute(text("SELECT count(*) FROM pipeline_run")).scalar_one()
                with_t1059 = conn.execute(text(
                    "SELECT count(*) FROM sequential_pattern WHERE pattern @> ARRAY['T1059']")).scalar_one()
            check(stored == silver, f"dates published for all {len(stored):,} sequences")
            check(first["itemsets"] == second["itemsets"] and first["patterns"] == second["patterns"]
                  and runs == 2,
                  f"republishing replaces the {first['itemsets']:,} itemsets and "
                  f"{first['patterns']:,} patterns, and records both runs")
            check(with_t1059 > 0, f"patterns are searchable by technique ({with_t1059} contain T1059)")
        finally:
            engine.dispose()


def main():
    print("=" * 70)
    print("ATTACKCAST SPARK PIPELINE TESTS")
    print("=" * 70)
    with tempfile.TemporaryDirectory() as lake:
        os.environ["ATTACKCAST_LAKE"] = lake
        from spark import sightings
        from spark.session import layer, spark_session

        spark = spark_session(app="tests")
        try:
            sightings.run(spark)
            source = processed()
            raw = test_bronze(spark, layer)
            test_silver(spark, layer, raw, source)
            transitions = test_gold(spark, layer, source)
            test_mining(spark)
            test_alerts(spark)
            if os.environ.get("DATABASE_URL"):
                test_postgres(spark, transitions)
            else:
                print("\n  SKIP  PostgreSQL checks: set DATABASE_URL (docker compose up -d db)")
        finally:
            spark.stop()

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED:")
        for message in FAILURES:
            print(f"  - {message}")
        sys.exit(1)
    print("ALL SPARK PIPELINE TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
