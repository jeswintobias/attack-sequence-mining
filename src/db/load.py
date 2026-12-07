"""Load ATT&CK reference data and the sightings sequences into PostgreSQL (DEC-29).

Run from the repository root:
  DATABASE_URL=postgresql+psycopg://... python src/db/load.py

Applies pending migrations, then loads everything in one transaction:

* reference tables (techniques, tactics, mitigations, detection strategies) are
  replaced from data/reference;
* sequences are inserted from data/processed/{train,val,test}_sequences.csv,
  skipping any already present (same `seq_hash`), so a rerun inserts nothing;
* the transition table is refreshed.

Before committing, every count is checked against the source files and any
sequence whose stored split or occurrence count disagrees with the files is
reported. A failed check rolls the whole load back rather than leaving a
half-filled database. Every source is in the repository, so this runs from a
fresh clone.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in [str(ROOT / "src"), str(ROOT / "src" / "core")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from db.engine import is_postgres, make_engine
from db.migrate import migrate
from tactic_map import TACTIC_ORDER

REFERENCE_DIR = ROOT / "data" / "reference"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS = ("train", "val", "test")


class LoadError(RuntimeError):
    """The database would not match the source files; nothing was committed."""


def seq_hash(techniques: Sequence[str]) -> str:
    """SHA-256 of the technique ids joined by '>', the sequence's identity."""
    return hashlib.sha256(">".join(techniques).encode("utf-8")).hexdigest()


def _split_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(";") if part.strip()]


# ------------------------------------------------------------------ sources
def read_sequences() -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        frame = pd.read_csv(PROCESSED_DIR / f"{split}_sequences.csv")
        frame["techniques"] = frame["sequence"].map(ast.literal_eval)
        frame["split"] = split
        frames.append(frame[["techniques", "dup_count", "split"]])
    sequences = pd.concat(frames, ignore_index=True)
    sequences["seq_hash"] = sequences["techniques"].map(seq_hash)
    if sequences["seq_hash"].duplicated().any():
        raise LoadError("A sequence appears more than once across the processed splits")
    return sequences


def read_reference() -> dict:
    read = lambda name: pd.read_csv(REFERENCE_DIR / name, dtype=str, keep_default_na=False)
    return {
        "meta": json.loads((REFERENCE_DIR / "attack_response_meta.json").read_text()),
        "names": read("attack_technique_names.csv"),
        "tactics": read("attack_technique_tactics.csv"),
        "mitigations": read("attack_mitigations.csv"),
        "detections": read("attack_detections.csv"),
    }


def technique_rows(reference: dict, vocabulary: set[str]) -> list[dict]:
    """Every technique id the project meets, with its status in the current release.

    * revoked: MITRE replaced it; its guidance rows are inherited (`relation =
      replacement`) and `replaced_by` names the replacement;
    * current: the release attaches a mitigation or detection strategy to it;
    * not_in_release: used by the sightings data but absent from the release
      (legacy ids such as T1366-T1369 and T1406).
    """
    mitigations, detections = reference["mitigations"], reference["detections"]
    replaced_by: dict[str, str] = {}
    for frame in (mitigations, detections):
        rows = frame[frame["relation"] == "replacement"]
        for technique, via in zip(rows["technique"], rows["via"]):
            if replaced_by.setdefault(technique, via) != via:
                raise LoadError(f"{technique} has two different replacements")
    known = set(mitigations["technique"]) | set(detections["technique"])
    names = dict(zip(reference["names"]["technique"], reference["names"]["name"]))
    ids = (set(names) | known | set(replaced_by.values()) | vocabulary
           | set(reference["tactics"]["technique"]))
    rows = []
    for technique in sorted(ids):
        status = ("revoked" if technique in replaced_by
                  else "current" if technique in known else "not_in_release")
        rows.append({"id": technique, "name": names.get(technique) or None, "status": status,
                     "replaced_by": replaced_by.get(technique)})
    return rows


# ------------------------------------------------------------------ loading
def load_reference(conn: Connection, reference: dict, vocabulary: set[str]) -> dict[str, int]:
    """Replace the reference tables. Techniques are upserted, never deleted, because
    sequence steps reference them."""
    for table in ("technique_tactic", "technique_mitigation", "technique_detection",
                  "mitigation", "detection_strategy", "tactic", "attack_release"):
        conn.execute(text(f"DELETE FROM {table}"))

    meta = reference["meta"]
    conn.execute(text("INSERT INTO attack_release (name, url, read_on) "
                      "VALUES (:name, :url, :read_on)"),
                 {"name": meta["source"], "url": meta["url"], "read_on": meta["read_on"]})

    tactics = reference["tactics"][["tactic_id", "tactic"]].drop_duplicates()
    order = {name: index for index, name in enumerate(TACTIC_ORDER)}
    unknown = set(tactics["tactic"]) - set(order)
    if unknown:
        raise LoadError(f"Tactics outside the kill-chain order: {sorted(unknown)}")
    conn.execute(text("INSERT INTO tactic (id, name, kill_chain_order) VALUES (:id, :name, :o)"),
                 [{"id": i, "name": n, "o": order[n]} for i, n in zip(tactics["tactic_id"],
                                                                      tactics["tactic"])])

    # Current techniques first, so every revoked row's replacement already exists.
    upsert = text(
        "INSERT INTO technique (id, name, status, replaced_by) "
        "VALUES (:id, :name, :status, :replaced_by) "
        "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, status = EXCLUDED.status, "
        "replaced_by = EXCLUDED.replaced_by")
    techniques = technique_rows(reference, vocabulary)
    conn.execute(upsert, [row for row in techniques if row["status"] != "revoked"])
    conn.execute(upsert, [row for row in techniques if row["status"] == "revoked"])

    pairs = reference["tactics"][["technique", "tactic_id"]].drop_duplicates()
    conn.execute(text("INSERT INTO technique_tactic VALUES (:technique, :tactic_id)"),
                 pairs.to_dict("records"))

    mitigations = reference["mitigations"]
    conn.execute(text("INSERT INTO mitigation (id, name) VALUES (:mitigation_id, :mitigation)"),
                 mitigations[["mitigation_id", "mitigation"]].drop_duplicates().to_dict("records"))
    conn.execute(text(
        "INSERT INTO technique_mitigation VALUES "
        "(:technique, :mitigation_id, :guidance, :relation, :via)"),
        mitigations[["technique", "mitigation_id", "guidance", "relation", "via"]]
        .to_dict("records"))

    detections = reference["detections"]
    conn.execute(text("INSERT INTO detection_strategy (id, name) VALUES (:strategy_id, :strategy)"),
                 detections[["strategy_id", "strategy"]].drop_duplicates().to_dict("records"))
    conn.execute(text(
        "INSERT INTO technique_detection VALUES "
        "(:technique, :strategy_id, :components, :sources, :relation, :via)"),
        [{"technique": r.technique, "strategy_id": r.strategy_id,
          "components": _split_list(r.data_components), "sources": _split_list(r.log_sources),
          "relation": r.relation, "via": r.via} for r in detections.itertuples()])

    counts = {table: conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()
              for table in ("tactic", "technique", "technique_tactic", "mitigation",
                            "technique_mitigation", "detection_strategy", "technique_detection")}
    expected = {"tactic": len(tactics), "technique_tactic": len(pairs),
                "technique_mitigation": len(mitigations), "technique_detection": len(detections)}
    for table, n in expected.items():
        if counts[table] != n:
            raise LoadError(f"{table}: {counts[table]} rows loaded, {n} in the source")
    return counts


def load_sequences(conn: Connection, sequences: pd.DataFrame) -> dict[str, int]:
    """Insert new sequences and derive their steps from the array, in one statement."""
    before = conn.execute(text("SELECT count(*) FROM sequence")).scalar_one()
    conn.execute(text("DROP TABLE IF EXISTS staging_sequence"))
    conn.execute(text(
        "CREATE TEMP TABLE staging_sequence (techniques text[] NOT NULL, "
        "occurrences integer NOT NULL, split text NOT NULL, seq_hash char(64) NOT NULL) "
        "ON COMMIT DROP"))
    conn.execute(text("INSERT INTO staging_sequence VALUES "
                      "(:techniques, :occurrences, :split, :seq_hash)"),
                 [{"techniques": list(r.techniques), "occurrences": int(r.dup_count),
                   "split": r.split, "seq_hash": r.seq_hash} for r in sequences.itertuples()])
    conn.execute(text("""
        WITH inserted AS (
            INSERT INTO sequence (source, techniques, occurrences, split, seq_hash)
            SELECT 'sightings_v2', techniques, occurrences, split, seq_hash
            FROM staging_sequence
            ON CONFLICT (seq_hash) DO NOTHING
            RETURNING id, techniques
        )
        INSERT INTO sequence_step (sequence_id, position, technique_id)
        SELECT inserted.id, (step.ordinality - 1)::smallint, step.technique
        FROM inserted
        CROSS JOIN LATERAL unnest(inserted.techniques) WITH ORDINALITY AS step(technique, ordinality)
    """))

    # Sequences already present must still agree with the files.
    disagreeing = conn.execute(text("""
        SELECT count(*) FROM staging_sequence g JOIN sequence s USING (seq_hash)
        WHERE s.split IS DISTINCT FROM g.split OR s.occurrences <> g.occurrences
           OR s.techniques <> g.techniques
    """)).scalar_one()
    if disagreeing:
        raise LoadError(f"{disagreeing} stored sequences disagree with the processed files")

    by_split = dict(conn.execute(text(
        "SELECT split, count(*) FROM sequence WHERE source = 'sightings_v2' GROUP BY split")).all())
    for split, n in sequences["split"].value_counts().items():
        if by_split.get(split) != n:
            raise LoadError(f"split {split}: {by_split.get(split)} stored, {n} in the files")
    steps, lengths = conn.execute(text(
        "SELECT (SELECT count(*) FROM sequence_step), "
        "(SELECT coalesce(sum(length), 0) FROM sequence)")).one()
    if steps != lengths:
        raise LoadError(f"{steps} steps stored for {lengths} sequence positions")
    after = conn.execute(text("SELECT count(*) FROM sequence")).scalar_one()
    return {"inserted": after - before, "total": after, "steps": steps,
            **{f"split_{split}": by_split.get(split, 0) for split in SPLITS}}


def load_all(engine: Engine) -> dict:
    if not is_postgres(engine):
        raise LoadError("The loader targets PostgreSQL; set DATABASE_URL (see README)")
    applied = migrate(engine)
    sequences = read_sequences()
    vocabulary = set().union(*sequences["techniques"].map(set))
    with engine.begin() as conn:
        reference = load_reference(conn, read_reference(), vocabulary)
        loaded = load_sequences(conn, sequences)
        conn.execute(text("REFRESH MATERIALIZED VIEW transition_counts"))
        pairs = conn.execute(text("SELECT count(*) FROM transition_counts")).scalar_one()
    return {"migrations": applied, "reference": reference, "sequences": loaded,
            "transition_pairs": pairs}


def configure_web_role(engine, password):
    """Provision the Compose API login after the privileged seed job migrates."""
    from psycopg import sql

    if not password or password == os.environ.get("ATTACKCAST_DB_PASSWORD"):
        raise LoadError("Use a separate password for the web role")
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(7428102)"))
        if not conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = 'attackcast_web'")).scalar():
            conn.execute(text("CREATE ROLE attackcast_web LOGIN"))
        with conn.connection.driver_connection.cursor() as cursor:
            cursor.execute(sql.SQL("ALTER ROLE attackcast_web PASSWORD {}").format(sql.Literal(password)))
        conn.execute(text("GRANT USAGE ON SCHEMA public TO attackcast_web"))
        conn.execute(text("GRANT SELECT, INSERT (email,name,password_hash,created_at) ON users TO attackcast_web"))
        conn.execute(text("GRANT USAGE ON SEQUENCE users_id_seq TO attackcast_web"))
        conn.execute(text("GRANT SELECT, INSERT, DELETE, UPDATE (last_seen) ON sessions TO attackcast_web"))
        conn.execute(text("GRANT SELECT, INSERT ON sequence_submission TO attackcast_web"))


def main():
    try:
        engine = make_engine()
        summary = load_all(engine)
        if "ATTACKCAST_RUNTIME_PASSWORD" in os.environ:
            configure_web_role(engine, os.environ["ATTACKCAST_RUNTIME_PASSWORD"])
    except LoadError as error:
        raise SystemExit(f"Load refused, nothing committed: {error}") from None
    applied = summary["migrations"]
    print(f"Migrations applied: {', '.join(applied) if applied else 'none (schema current)'}")
    ref = summary["reference"]
    print(f"Reference: {ref['technique']} techniques, {ref['tactic']} tactics, "
          f"{ref['mitigation']} mitigations ({ref['technique_mitigation']} links), "
          f"{ref['detection_strategy']} detection strategies ({ref['technique_detection']} links)")
    seq = summary["sequences"]
    print(f"Sequences: {seq['total']:,} stored ({seq['inserted']:,} new) -- train "
          f"{seq['split_train']:,}, val {seq['split_val']:,}, test {seq['split_test']:,}; "
          f"{seq['steps']:,} steps")
    print(f"Transition pairs (development splits): {summary['transition_pairs']:,}")


if __name__ == "__main__":
    main()
