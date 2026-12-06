-- Accounts and sessions (DEC-28), moved from SQLite into PostgreSQL (DEC-29).
-- Same columns as the SQLite fallback in src/serve/accounts.py; the API tests
-- run against both backends to keep them in step.

CREATE TABLE users (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email         text NOT NULL UNIQUE CHECK (email = lower(email)),
    name          text NOT NULL CHECK (length(name) BETWEEN 1 AND 80),
    password_hash text NOT NULL,
    role          text NOT NULL DEFAULT 'analyst'
                  CHECK (role IN ('analyst', 'reviewer', 'admin')),
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- Only the SHA-256 of a session token is stored (DEC-28).
CREATE TABLE sessions (
    token_hash char(64) PRIMARY KEY,
    user_id    bigint NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    last_seen  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX sessions_by_user ON sessions (user_id);
