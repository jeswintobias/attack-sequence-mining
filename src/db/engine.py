"""Database connections for AttackCast (DEC-29).

`DATABASE_URL` selects PostgreSQL, the operational store for accounts, ATT&CK
reference data and attack sequences. Without it the app falls back to a SQLite
file that holds accounts only, so forecasting still runs from a fresh clone
with no database server; features that need sequences or reviews require
PostgreSQL.

  DATABASE_URL=postgresql+psycopg://user:password@host:5432/attackcast
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine, make_url

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE = ROOT / "data" / "app" / "attackcast.db"


def database_url() -> str:
    """`DATABASE_URL` if set, else the SQLite fallback (`ATTACKCAST_DB` overrides its path)."""
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        # Accept the common postgres:// spellings and pin the psycopg 3 driver.
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                url = "postgresql+psycopg://" + url[len(prefix):]
        return url
    return f"sqlite:///{Path(os.environ.get('ATTACKCAST_DB', DEFAULT_SQLITE))}"


def make_engine(url: str | None = None) -> Engine:
    url = make_url(url or database_url())
    if url.get_backend_name() == "sqlite":
        Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"timeout": 10})

        @event.listens_for(engine, "connect")
        def _pragmas(dbapi_connection, _record):
            dbapi_connection.execute("PRAGMA foreign_keys=ON")
            dbapi_connection.execute("PRAGMA journal_mode=WAL")

        return engine
    # A small pool: one API process, synchronous endpoints in a thread pool.
    return create_engine(url, pool_size=5, max_overflow=5, pool_pre_ping=True)


def is_postgres(engine: Engine) -> bool:
    return engine.dialect.name == "postgresql"


@contextmanager
def temporary_database(server_url: str) -> Iterator[str]:
    """A uniquely named, empty database on the same server, dropped afterwards.

    For tests: they never touch the database `server_url` names, only a sibling
    created for the run.
    """
    url = make_url(server_url)
    name = f"attackcast_test_{secrets.token_hex(4)}"
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield url.set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()
