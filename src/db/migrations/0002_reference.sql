-- MITRE ATT&CK reference data (DEC-27, DEC-29), keyed by parent technique id
-- (DEC-01). Loaded from data/reference by src/db/load.py; a reload replaces it.

-- Which release the reference tables hold.
CREATE TABLE attack_release (
    name    text PRIMARY KEY,            -- e.g. 'MITRE ATT&CK Enterprise v20.0'
    url     text NOT NULL,
    read_on date NOT NULL
);

CREATE TABLE tactic (
    id               text PRIMARY KEY CHECK (id ~ '^TA[0-9]{4}$'),
    name             text NOT NULL UNIQUE,
    kill_chain_order smallint NOT NULL UNIQUE CHECK (kill_chain_order BETWEEN 0 AND 13)
);

-- Every technique id the project meets: current ones, revoked ones that the
-- sightings data still uses (T1562 became T1685 in v20), and legacy ids that the
-- current release does not contain at all.
CREATE TABLE technique (
    id          text PRIMARY KEY CHECK (id ~ '^T[0-9]{4}$'),
    name        text,
    status      text NOT NULL CHECK (status IN ('current', 'revoked', 'not_in_release')),
    replaced_by text REFERENCES technique (id),
    CHECK ((status = 'revoked') = (replaced_by IS NOT NULL))
);

CREATE TABLE technique_tactic (
    technique_id text NOT NULL REFERENCES technique (id),
    tactic_id    text NOT NULL REFERENCES tactic (id),
    PRIMARY KEY (technique_id, tactic_id)
);
CREATE INDEX technique_tactic_by_tactic ON technique_tactic (tactic_id);

CREATE TABLE mitigation (
    id   text PRIMARY KEY CHECK (id ~ '^M[0-9]{4}$'),
    name text NOT NULL
);

-- `guidance` is MITRE's technique-specific text. `relation` and `via` say where
-- a row comes from: the technique itself, a sub-technique rolled up, or the
-- technique that replaced a revoked one.
CREATE TABLE technique_mitigation (
    technique_id  text NOT NULL REFERENCES technique (id),
    mitigation_id text NOT NULL REFERENCES mitigation (id),
    guidance      text NOT NULL,
    relation      text NOT NULL CHECK (relation IN ('own', 'sub-technique', 'replacement')),
    via           text NOT NULL DEFAULT '',
    PRIMARY KEY (technique_id, mitigation_id)
);
CREATE INDEX technique_mitigation_by_mitigation ON technique_mitigation (mitigation_id);

CREATE TABLE detection_strategy (
    id   text PRIMARY KEY CHECK (id ~ '^DET[0-9]{4}$'),
    name text NOT NULL
);

CREATE TABLE technique_detection (
    technique_id    text NOT NULL REFERENCES technique (id),
    strategy_id     text NOT NULL REFERENCES detection_strategy (id),
    data_components text[] NOT NULL,
    log_sources     text[] NOT NULL,
    relation        text NOT NULL CHECK (relation IN ('own', 'sub-technique', 'replacement')),
    via             text NOT NULL DEFAULT '',
    PRIMARY KEY (technique_id, strategy_id)
);
-- "Which techniques does Process Creation telemetry help detect?"
CREATE INDEX technique_detection_components ON technique_detection USING gin (data_components);
