-- Attack sequences (DEC-29): the sightings corpus now; analyst submissions
-- join this table in a later migration (Phase 3).
--
-- A sequence is stored twice, on purpose and in one transaction:
--   * `sequence.techniques`, an array, for containment search through a GIN
--     index ("every sequence that contains T1059");
--   * `sequence_step`, one row per technique, for referential integrity (an
--     array element cannot carry a foreign key) and for per-position queries.
-- The loader derives the steps from the array in SQL, and the database tests
-- check that the two always agree.

CREATE TABLE sequence (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source      text NOT NULL CHECK (source IN ('sightings_v2')),
    techniques  text[] NOT NULL CHECK (cardinality(techniques) >= 2),
    length      smallint GENERATED ALWAYS AS (cardinality(techniques)) STORED,
    -- Raw sightings rows that reduced to this sequence after DEC-01/DEC-03.
    occurrences integer NOT NULL DEFAULT 1 CHECK (occurrences >= 1),
    -- The original 60/20/20 split (DEC-02). 'test' is the sealed split (DEC-26).
    split       text CHECK (split IN ('train', 'val', 'test')),
    -- SHA-256 of the ids joined by '>'. Unique, so a duplicate is caught on
    -- insert, and a later submission can be checked against the sealed test split.
    seq_hash    char(64) NOT NULL UNIQUE,
    loaded_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX sequence_techniques ON sequence USING gin (techniques);
CREATE INDEX sequence_by_split ON sequence (split);

CREATE TABLE sequence_step (
    sequence_id  bigint NOT NULL REFERENCES sequence (id) ON DELETE CASCADE,
    position     smallint NOT NULL CHECK (position >= 0),
    technique_id text NOT NULL REFERENCES technique (id),
    PRIMARY KEY (sequence_id, position),
    UNIQUE (sequence_id, technique_id)        -- a technique appears once (DEC-03)
);
CREATE INDEX sequence_step_by_technique ON sequence_step (technique_id, position);

-- What followed what, over the development splits only: the sealed test split
-- never contributes (DEC-26).
--   sequences          distinct sequences with this consecutive pair
--   sightings          the same, weighted by raw occurrences
--   evidence_sightings weighted, counting only pairs whose first technique is
--                      at position 1 or later: training prefixes have at least
--                      two techniques, so the opening pair is never a
--                      prediction target. This is the table behind the app's
--                      "happened next in N past incidents" evidence.
CREATE MATERIALIZED VIEW transition_counts AS
SELECT p.technique_id                                              AS prev,
       n.technique_id                                              AS next,
       count(*)::integer                                           AS sequences,
       sum(s.occurrences)::integer                                 AS sightings,
       coalesce(sum(s.occurrences) FILTER (WHERE p.position >= 1), 0)::integer
                                                                   AS evidence_sightings
FROM sequence s
JOIN sequence_step p ON p.sequence_id = s.id
JOIN sequence_step n ON n.sequence_id = s.id AND n.position = p.position + 1
WHERE s.split IN ('train', 'val')
GROUP BY p.technique_id, n.technique_id;

-- Unique, so the view can be refreshed CONCURRENTLY while the app reads it.
CREATE UNIQUE INDEX transition_counts_pair ON transition_counts (prev, next);
