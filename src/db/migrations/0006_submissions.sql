CREATE TABLE IF NOT EXISTS sequence_submission (
    id          varchar(36) PRIMARY KEY,
    user_id     bigint NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    observed    text NOT NULL,
    next_technique text,
    evidence    text,
    created_at  text NOT NULL,
    status      text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'approved', 'rejected'))
);
CREATE INDEX IF NOT EXISTS submission_by_owner ON sequence_submission (user_id, created_at DESC);
