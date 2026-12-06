"""Tests for the PostgreSQL store (DEC-29).

Run from the repository root with a PostgreSQL server available:
  docker compose up -d db
  DATABASE_URL=postgresql+psycopg://attackcast:attackcast-dev@127.0.0.1:5432/attackcast \\
      python tests/test_db.py

Everything runs in a temporary database created on that server and dropped
afterwards; the database DATABASE_URL names is never touched. Without
DATABASE_URL the suite reports itself skipped.

The load-bearing checks compare the database with sources it never saw: the
processed CSV files, recomputed here in pandas, and the transition table inside
the shipped model artifact. If the SQL disagrees with either, the store cannot
be trusted to back the app's evidence.
"""

from __future__ import annotations

import ast
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib
import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from db.engine import make_engine, temporary_database
from db.load import PROCESSED_DIR, SPLITS, load_all, seq_hash
from db.migrate import migrate, migration_files

FAILURES: list[str] = []


def check(condition: bool, message: str):
    if condition:
        print(f"  PASS  {message}")
    else:
        print(f"  FAIL  {message}")
        FAILURES.append(message)


def source_sequences() -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        frame = pd.read_csv(PROCESSED_DIR / f"{split}_sequences.csv")
        frame["techniques"] = frame["sequence"].map(ast.literal_eval)
        frame["split"] = split
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_migrations(engine):
    print("\nmigrations")
    applied = migrate(engine)
    check(applied == [p.stem for p in migration_files()],
          f"a fresh database takes every migration in order ({', '.join(applied)})")
    check(migrate(engine) == [], "a second run applies nothing")


def test_load(engine, source):
    print("\nloading")
    first = load_all(engine)
    seq = first["sequences"]
    check(seq["inserted"] == len(source) == 2721, f"all {len(source):,} sequences loaded")
    for split in SPLITS:
        n = int((source["split"] == split).sum())
        check(seq[f"split_{split}"] == n, f"split {split}: {n:,} sequences")
    second = load_all(engine)
    check(second["sequences"]["inserted"] == 0 and second["migrations"] == [],
          "a rerun inserts nothing (idempotent)")

    ref = first["reference"]
    check(ref["tactic"] == 14, "14 ATT&CK tactics")
    with engine.connect() as conn:
        status = dict(conn.execute(text("SELECT id, status FROM technique")).all())
        replaced = conn.execute(text("SELECT replaced_by FROM technique WHERE id = 'T1562'")
                                ).scalar_one()
        order = list(conn.execute(text("SELECT name FROM tactic ORDER BY kill_chain_order")
                                  ).scalars())
    check(status["T1562"] == "revoked" and replaced == "T1685",
          "T1562 is revoked and points to T1685")
    legacy = sorted(t for t, s in status.items() if s == "not_in_release")
    check(legacy == ["T1366", "T1367", "T1368", "T1369", "T1406"],
          f"legacy ids are marked not_in_release ({', '.join(legacy)})")
    check(order[0] == "Reconnaissance" and order[-1] == "Impact", "tactics in kill-chain order")


def test_integrity(engine, source):
    print("\nintegrity")
    with engine.connect() as conn:
        occurrences = conn.execute(text("SELECT sum(occurrences) FROM sequence")).scalar_one()
        mismatched = conn.execute(text("""
            SELECT count(*) FROM sequence s
            JOIN (SELECT sequence_id, array_agg(technique_id ORDER BY position) AS steps,
                         max(position) AS last
                  FROM sequence_step GROUP BY sequence_id) g ON g.sequence_id = s.id
            WHERE g.steps <> s.techniques OR g.last <> s.length - 1
        """)).scalar_one()
        missing_steps = conn.execute(text(
            "SELECT count(*) FROM sequence s WHERE NOT EXISTS "
            "(SELECT 1 FROM sequence_step t WHERE t.sequence_id = s.id)")).scalar_one()
        hashes = dict(conn.execute(text("SELECT seq_hash, split FROM sequence")).all())
    check(occurrences == int(source["dup_count"].sum()),
          f"occurrence counts sum to the source ({occurrences:,} raw rows)")
    check(mismatched == 0 and missing_steps == 0,
          "every sequence's steps rebuild its array exactly, positions 0..length-1")
    expected = {seq_hash(t): s for t, s in zip(source["techniques"], source["split"])}
    check(hashes == expected, "seq_hash and split match a recomputation from the CSVs")

    with engine.connect() as conn:
        first_id = conn.execute(text("SELECT min(id) FROM sequence")).scalar_one()
    for label, sql, params in [
        ("a step naming an unknown technique",
         "INSERT INTO sequence_step VALUES (:id, 99, 'T9999')", {"id": first_id}),
        ("a technique repeated within a sequence (DEC-03)",
         "INSERT INTO sequence_step SELECT sequence_id, 99, technique_id FROM sequence_step "
         "WHERE sequence_id = :id AND position = 0", {"id": first_id}),
        ("a duplicate sequence",
         "INSERT INTO sequence (source, techniques, split, seq_hash) "
         "SELECT source, techniques, split, seq_hash FROM sequence WHERE id = :id",
         {"id": first_id}),
        ("a one-technique sequence",
         "INSERT INTO sequence (source, techniques, seq_hash) "
         "VALUES ('sightings_v2', ARRAY['T1059'], repeat('0', 64))", {}),
    ]:
        with engine.connect() as conn:  # each attempt in its own transaction, rolled back
            try:
                conn.execute(text(sql), params)
                refused = False
            except IntegrityError:
                refused = True
            conn.rollback()
        check(refused, f"the schema refuses {label}")


def test_search(engine, source):
    print("\ncontainment search")
    contains = int(source["techniques"].map(lambda t: "T1059" in t).sum())
    with engine.connect() as conn:
        found = conn.execute(text(
            "SELECT count(*) FROM sequence WHERE techniques @> ARRAY['T1059']")).scalar_one()
        conn.execute(text("SET enable_seqscan = off"))
        plan = "\n".join(conn.execute(text(
            "EXPLAIN SELECT id FROM sequence WHERE techniques @> ARRAY['T1059']")).scalars())
        conn.execute(text("RESET enable_seqscan"))
    check(found == contains, f"{found:,} sequences contain T1059, as in the CSVs")
    check("sequence_techniques" in plan, "the GIN index can answer containment queries")


def test_transitions(engine, source):
    print("\ntransition table")
    development = source[source["split"].isin(["train", "val"])]
    pairs, weighted, evidence = Counter(), Counter(), Counter()
    for techniques, dup in zip(development["techniques"], development["dup_count"]):
        for i in range(len(techniques) - 1):
            pair = (techniques[i], techniques[i + 1])
            pairs[pair] += 1
            weighted[pair] += int(dup)
            if i >= 1:
                evidence[pair] += int(dup)

    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT prev, next, sequences, sightings, evidence_sightings FROM transition_counts"
        )).all()
    view = {(r.prev, r.next): r for r in rows}
    check(set(view) == set(pairs), f"{len(view):,} pairs, the same set as pandas finds")
    check(all(view[p].sequences == pairs[p] and view[p].sightings == weighted[p] for p in pairs),
          "sequence and sighting counts match pandas for every pair")

    test_only = source[source["split"] == "test"]
    with_test = sum(int(d) * (len(t) - 1) for t, d in zip(test_only["techniques"],
                                                           test_only["dup_count"]))
    total = sum(r.sightings for r in rows)
    check(total == sum(weighted.values()) and with_test > 0,
          f"the sealed test split contributes nothing ({with_test:,} sightings excluded)")

    # The shipped model's first-order table, built by artifacts.py from training examples.
    order1 = joblib.load(ROOT / "artifacts" / "markov.joblib")["order1"]
    shipped = {(a, b): c for a, nexts in order1.items() for b, c in nexts.items()}
    stored = {p: r.evidence_sightings for p, r in view.items() if r.evidence_sightings}
    check(stored == {p: int(c) for p, c in shipped.items()},
          f"evidence counts reproduce the shipped model's table exactly ({len(shipped):,} pairs)")
    check(stored.get(("T1059", "T1132")) == 205,
          "T1059 -> T1132 happened next in 205 incidents, as the app reports")

    with engine.begin() as conn:
        conn.execute(text("REFRESH MATERIALIZED VIEW CONCURRENTLY transition_counts"))
    check(True, "the table refreshes CONCURRENTLY, so readers are never blocked")


def main():
    print("=" * 70)
    print("ATTACKCAST DATABASE TESTS")
    print("=" * 70)
    server = os.environ.get("DATABASE_URL")
    if not server:
        print("SKIPPED: set DATABASE_URL to a PostgreSQL server (docker compose up -d db)")
        return
    source = source_sequences()
    with temporary_database(server) as url:
        engine = make_engine(url)
        try:
            test_migrations(engine)
            test_load(engine, source)
            test_integrity(engine, source)
            test_search(engine, source)
            test_transitions(engine, source)
        finally:
            engine.dispose()

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED:")
        for message in FAILURES:
            print(f"  - {message}")
        sys.exit(1)
    print("ALL DATABASE TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
