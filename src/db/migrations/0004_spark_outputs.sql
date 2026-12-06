-- Outputs of the Spark pipeline (DEC-30), published by src/spark/publish.py.

-- When each sequence was sighted, from the raw file (the processed CSVs carry
-- no dates). NULL when every sighting of it had an implausible date (before
-- 2000 or after 2026, the range preprocessing.py flags).
ALTER TABLE sequence
    ADD COLUMN first_seen date,
    ADD COLUMN last_seen  date,
    ADD CONSTRAINT sequence_seen_in_order CHECK (first_seen <= last_seen);
CREATE INDEX sequence_by_first_seen ON sequence (first_seen);

-- One row per published pipeline stage: what ran, when, and what it produced.
CREATE TABLE pipeline_run (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stage         text NOT NULL,
    started_at    timestamptz NOT NULL,
    finished_at   timestamptz NOT NULL CHECK (finished_at >= started_at),
    spark_version text NOT NULL,
    summary       jsonb NOT NULL
);

-- Spark MLlib results over the training split, at the settings of DEC-07 and
-- DEC-08, replaced on each publish. `sightings` is the weighted support.
CREATE TABLE frequent_itemset (
    min_support numeric(4, 3) NOT NULL,
    items       text[] NOT NULL,
    length      smallint GENERATED ALWAYS AS (cardinality(items)) STORED,
    sightings   integer NOT NULL CHECK (sightings > 0),
    run_id      bigint NOT NULL REFERENCES pipeline_run (id),
    PRIMARY KEY (min_support, items)
);

CREATE TABLE sequential_pattern (
    min_support numeric(4, 3) NOT NULL,
    pattern     text[] NOT NULL,
    length      smallint GENERATED ALWAYS AS (cardinality(pattern)) STORED,
    sightings   integer NOT NULL CHECK (sightings > 0),
    run_id      bigint NOT NULL REFERENCES pipeline_run (id),
    PRIMARY KEY (min_support, pattern)
);
-- "Frequent patterns that include T1059"
CREATE INDEX sequential_pattern_items ON sequential_pattern USING gin (pattern);
