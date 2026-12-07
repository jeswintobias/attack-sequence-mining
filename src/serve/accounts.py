"""Local accounts and sessions for AttackCast (DEC-28).

Accounts live on the AttackCast server and nowhere else: in PostgreSQL when
`DATABASE_URL` is set (DEC-29), otherwise in a SQLite file, so the app still
runs from a fresh clone with nothing to configure. There is no third-party
identity provider and no email sending.

Administration, from the repository root:
  python src/serve/accounts.py list
  python src/serve/accounts.py set-role <email> <analyst|reviewer|admin>
  python src/serve/accounts.py reset-password <email>

Security choices
----------------
* Passwords are hashed with scrypt from the standard library at the OWASP
  Password Storage Cheat Sheet minimum (N=2**17, r=8, p=1), with a random
  16-byte salt. The parameters are stored with each hash so they can be raised
  later without invalidating existing accounts. Passwords are NFKC-normalised
  first, as NIST SP 800-63B recommends, so the same password typed on two
  keyboards hashes the same way.
* Password rules are length-based (12 to 128 characters) with a short list of
  obvious patterns refused. There are no composition rules (no forced symbol or
  digit), following NIST SP 800-63B.
* Sign-in failures return one message whether the email exists or not, and an
  unknown email still pays for a hash, so timing does not reveal accounts.
* Sessions are random 256-bit tokens in an HttpOnly, SameSite=Lax cookie. Only
  the SHA-256 of a token is stored, so a copy of the database cannot be replayed
  as a live session. Sessions end after 12 idle hours or 7 days, whichever is
  first.
* Repeated failures are throttled per email and per client address, in memory.
  That resets on restart, which is acceptable for a single-process research
  tool and is stated as a limitation.
"""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import re
import secrets
import sys
import threading
import time
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from db.engine import is_postgres, make_engine

SESSION_COOKIE = "attackcast_session"
IDLE_TIMEOUT = timedelta(hours=12)
ABSOLUTE_TIMEOUT = timedelta(days=7)
TOUCH_INTERVAL = timedelta(minutes=5)

MIN_PASSWORD = 12
MAX_PASSWORD = 128
MAX_EMAIL = 254
MAX_NAME = 80
ROLES = ("analyst", "reviewer", "admin")

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**17, 8, 1
SCRYPT_MAXMEM = 256 * 1024 * 1024

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
COMMON_FRAGMENTS = ("password", "passw0rd", "qwerty", "attackcast", "letmein", "iloveyou")


# ------------------------------------------------------------------ passwords
def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    normalised = unicodedata.normalize("NFKC", password).encode("utf-8")
    return hashlib.scrypt(normalised, salt=salt, n=n, r=r, p=p,
                          maxmem=SCRYPT_MAXMEM, dklen=32)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    candidate = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
    return hmac.compare_digest(candidate, base64.b64decode(digest))


_DUMMY_HASH: str | None = None


def _dummy_hash() -> str:
    """A real hash to verify against when the email is unknown, so an unknown
    account costs the same time as a wrong password."""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
    return _DUMMY_HASH


def password_problems(password: str, email: str = "") -> list[str]:
    """Reasons a new password is refused; empty when it is acceptable.

    The frontend mirrors these rules for live feedback, but this function is the
    authority: the server never trusts the client's check.
    """
    problems = []
    if len(password) < MIN_PASSWORD:
        problems.append(f"Use at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        problems.append(f"Use at most {MAX_PASSWORD} characters.")
    lowered = password.lower()
    local = email.strip().lower().split("@")[0]
    if len(local) >= 3 and local in lowered:
        problems.append("Leave your email name out of the password.")
    if (any(fragment in lowered for fragment in COMMON_FRAGMENTS)
            or len(set(password)) < 4 or password.isdigit()):
        problems.append("Avoid common patterns such as 'password', 'qwerty', "
                        "only digits, or one repeated character.")
    return problems


def normalise_email(email: str) -> str:
    return email.strip().lower()


# ------------------------------------------------------------------ store
class AccountError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Account:
    id: int
    email: str
    name: str
    role: str
    created_at: str

    def public(self) -> dict:
        return {"id": self.id, "email": self.email, "name": self.name,
                "role": self.role, "created_at": self.created_at}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _moment(value) -> datetime:
    """A stored timestamp as an aware datetime: PostgreSQL returns datetimes,
    SQLite returns the ISO strings it was given."""
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _iso(moment) -> str:
    return _moment(moment).isoformat(timespec="seconds")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# PostgreSQL gets the same tables from src/db/migrations/0001_accounts.sql. The
# API tests run against both backends, which keeps the two definitions in step.
SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'analyst'
                  CHECK (role IN ('analyst', 'reviewer', 'admin')),
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    last_seen  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_by_user ON sessions(user_id);
"""


class AccountStore:
    """Users and sessions, on PostgreSQL or the SQLite fallback.

    Queries are plain SQL with named parameters that both backends accept. On
    PostgreSQL the schema comes from the migrations, which the API applies at
    startup; on SQLite the store creates its own two tables.
    """

    def __init__(self, engine: Engine):
        self.engine = engine
        self.backend = engine.dialect.name
        if is_postgres(engine):
            with engine.connect() as conn:
                ready = conn.execute(text("SELECT to_regclass('users') IS NOT NULL")).scalar_one()
            if not ready:
                raise RuntimeError("The accounts tables are missing; run python src/db/migrate.py")
        else:
            with engine.begin() as conn:
                cursor = conn.connection.cursor()
                cursor.executescript(SQLITE_SCHEMA)
                cursor.close()

    def timestamp(self, moment: datetime):
        """A parameter value for a timestamp column on this backend."""
        return moment if is_postgres(self.engine) else _iso(moment)

    @staticmethod
    def _account(row) -> Account:
        return Account(int(row["id"]), row["email"], row["name"], row["role"],
                       _iso(row["created_at"]))

    def _one(self, sql: str, **params):
        with self.engine.connect() as conn:
            return conn.execute(text(sql), params).mappings().first()

    # -- accounts
    def create_account(self, name: str, email: str, password: str) -> Account:
        name, email = " ".join(name.split()), normalise_email(email)
        if not name:
            raise AccountError(422, "Enter your name.")
        if len(name) > MAX_NAME:
            raise AccountError(422, f"Keep your name under {MAX_NAME} characters.")
        if len(email) > MAX_EMAIL or not _EMAIL.match(email):
            raise AccountError(422, "Enter an email like name@example.com.")
        problems = password_problems(password, email)
        if problems:
            raise AccountError(422, " ".join(problems))
        password_hash = hash_password(password)
        try:
            with self.engine.begin() as conn:
                row = conn.execute(text(
                    "INSERT INTO users (email, name, password_hash, created_at) "
                    "VALUES (:email, :name, :password_hash, :created_at) RETURNING *"),
                    {"email": email, "name": name, "password_hash": password_hash,
                     "created_at": self.timestamp(_now())}).mappings().one()
        except IntegrityError:
            raise AccountError(409, "An account with this email already exists.") from None
        return self._account(row)

    def authenticate(self, email: str, password: str) -> Account | None:
        row = self._one("SELECT * FROM users WHERE email = :email", email=normalise_email(email))
        if row is None:
            verify_password(password, _dummy_hash())
            return None
        return self._account(row) if verify_password(password, row["password_hash"]) else None

    def accounts(self) -> list[Account]:
        with self.engine.connect() as conn:
            rows = conn.execute(text("SELECT * FROM users ORDER BY id")).mappings().all()
        return [self._account(row) for row in rows]

    def set_role(self, email: str, role: str) -> Account:
        if role not in ROLES:
            raise AccountError(422, f"Role must be one of {', '.join(ROLES)}.")
        with self.engine.begin() as conn:
            row = conn.execute(text("UPDATE users SET role = :role WHERE email = :email "
                                    "RETURNING *"),
                               {"role": role, "email": normalise_email(email)}).mappings().first()
        if row is None:
            raise AccountError(404, f"No account for {email}.")
        return self._account(row)

    def set_password(self, email: str, password: str) -> Account:
        """Replace a password and end every session of that account."""
        problems = password_problems(password, email)
        if problems:
            raise AccountError(422, " ".join(problems))
        with self.engine.begin() as conn:
            row = conn.execute(text("UPDATE users SET password_hash = :hash WHERE email = :email "
                                    "RETURNING *"),
                               {"hash": hash_password(password),
                                "email": normalise_email(email)}).mappings().first()
            if row is None:
                raise AccountError(404, f"No account for {email}.")
            conn.execute(text("DELETE FROM sessions WHERE user_id = :id"), {"id": row["id"]})
        return self._account(row)

    # -- sessions
    def start_session(self, account: Account) -> str:
        token = secrets.token_urlsafe(32)
        now = self.timestamp(_now())
        with self.engine.begin() as conn:
            conn.execute(text("INSERT INTO sessions (token_hash, user_id, created_at, last_seen) "
                              "VALUES (:token_hash, :user_id, :now, :now)"),
                         {"token_hash": _token_hash(token), "user_id": account.id, "now": now})
        return token

    def session_account(self, token: str | None) -> Account | None:
        """The account behind a session token, or None if it is unknown or expired.

        Expired sessions are deleted on sight. `last_seen` is written at most
        every few minutes, so reading a session is not a write per request.
        """
        if not token:
            return None
        key = _token_hash(token)
        now = _now()
        with self.engine.begin() as conn:
            row = conn.execute(text(
                "SELECT u.*, s.created_at AS s_created, s.last_seen AS s_seen "
                "FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = :key"), {"key": key}).mappings().first()
            if row is None:
                return None
            created, seen = _moment(row["s_created"]), _moment(row["s_seen"])
            if now - seen > IDLE_TIMEOUT or now - created > ABSOLUTE_TIMEOUT:
                conn.execute(text("DELETE FROM sessions WHERE token_hash = :key"), {"key": key})
                return None
            if now - seen > TOUCH_INTERVAL:
                conn.execute(text("UPDATE sessions SET last_seen = :now WHERE token_hash = :key"),
                             {"now": self.timestamp(now), "key": key})
        return self._account(row)

    def end_session(self, token: str | None) -> None:
        if token:
            with self.engine.begin() as conn:
                conn.execute(text("DELETE FROM sessions WHERE token_hash = :key"),
                             {"key": _token_hash(token)})


# ------------------------------------------------------------------ throttling
class LoginThrottle:
    """Sliding-window limit on failed sign-ins, per key (email or client address)."""

    def __init__(self, limits: dict[str, int] | None = None, window: float = 15 * 60):
        self.limits = limits or {"email": 5, "client": 30}
        self.window = window
        self._failures: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._next_cleanup = 0.0

    def reserve(self, keys: dict[str, str]) -> int:
        """Atomically reserve one attempt for all keys, or return a retry delay."""
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            if now >= self._next_cleanup:
                self._failures = defaultdict(deque, {
                    key: times for key, times in self._failures.items()
                    if times and times[-1] > cutoff
                })
                self._next_cleanup = now + self.window
            for kind, key in keys.items():
                times = self._failures.get(f"{kind}:{key}")
                if not times:
                    continue
                while times and times[0] <= cutoff:
                    times.popleft()
                if len(times) >= self.limits[kind]:
                    return max(1, int(times[0] - cutoff) + 1)
            for kind, key in keys.items():
                self._failures[f"{kind}:{key}"].append(now)
        return 0

    def clear(self, kind: str, key: str) -> None:
        with self._lock:
            self._failures.pop(f"{kind}:{key}", None)


# ------------------------------------------------------------------ command line
def main(argv: list[str]) -> None:
    usage = __doc__.split("Security choices")[0].strip()
    if not argv:
        raise SystemExit(usage)
    engine = make_engine()
    if is_postgres(engine):
        from db.migrate import migrate
        migrate(engine)
    store = AccountStore(engine)
    command, args = argv[0], argv[1:]
    try:
        if command == "list" and not args:
            accounts = store.accounts()
            if not accounts:
                print(f"No accounts yet ({store.backend})")
            for account in accounts:
                print(f"{account.id:>4}  {account.role:<8}  "
                      f"{account.email:<32}  {account.name}")
        elif command == "set-role" and len(args) == 2:
            account = store.set_role(*args)
            print(f"{account.email} is now {account.role}")
        elif command == "reset-password" and len(args) == 1:
            password = getpass.getpass("New password: ")
            if getpass.getpass("Repeat it: ") != password:
                raise SystemExit("The two passwords differ; nothing changed.")
            account = store.set_password(args[0], password)
            print(f"Password reset for {account.email}; their sessions were ended.")
        else:
            raise SystemExit(usage)
    except AccountError as error:
        raise SystemExit(error.message) from None


if __name__ == "__main__":
    main(sys.argv[1:])
