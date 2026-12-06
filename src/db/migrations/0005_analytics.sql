-- Compute reporting aggregates in PostgreSQL after the sequence load.
CREATE VIEW development_sequence_summary AS
SELECT split,
       length AS sequence_length,
       grouping(split, length) AS grouping_level,
       count(*) AS distinct_sequences,
       sum(occurrences) AS sightings
FROM sequence
WHERE split IN ('train', 'val')
GROUP BY GROUPING SETS ((split, length), (split), ());
