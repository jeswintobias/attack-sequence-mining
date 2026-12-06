"""Apply AttackCast's PostgreSQL schema migrations (DEC-29).

Run from the repository root:
  DATABASE_URL=postgresql+psycopg://... python src/db/migrate.py

Migrations are plain SQL files in src/db/migrations, named NNNN_description.sql
and applied in order, each exactly once, inside one transaction. Applied
versions are recorded in `schema_migrations`. An advisory lock serialises
concurrent runs (the seed job and the API can start together). A migration is
never edited after it has been applied anywhere; changes go in a new file.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in [str(ROOT / "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from sqlalchemy import text
from sqlalchemy.engine import Engine

from db.engine import is_postgres, make_engine

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
LOCK_KEY = 7_428_101  # arbitrary but fixed: identifies "AttackCast migrations"


def migration_files() -> list[Path]:
    return sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9][0-9]_*.sql"))


def migrate(engine: Engine) -> list[str]:
    """Apply every pending migration; return the versions applied this time."""
    if not is_postgres(engine):
        raise ValueError("Migrations target PostgreSQL; set DATABASE_URL")
    applied = []
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": LOCK_KEY})
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version text PRIMARY KEY,"
            " applied_at timestamptz NOT NULL DEFAULT now())"))
        done = set(conn.execute(text("SELECT version FROM schema_migrations")).scalars())
        for path in migration_files():
            if path.stem in done:
                continue
            # The driver cursor runs a whole file (many statements) in this transaction.
            cursor = conn.connection.cursor()
            cursor.execute(path.read_text())
            cursor.close()
            conn.execute(text("INSERT INTO schema_migrations (version) VALUES (:version)"),
                         {"version": path.stem})
            applied.append(path.stem)
    return applied


def main():
    engine = make_engine()
    applied = migrate(engine)
    print("Applied: " + (", ".join(applied) if applied else "nothing; schema is current"))


if __name__ == "__main__":
    main()
