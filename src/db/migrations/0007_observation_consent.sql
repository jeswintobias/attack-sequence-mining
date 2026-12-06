ALTER TABLE sequence_submission ADD COLUMN training_opt_in boolean NOT NULL DEFAULT false;
ALTER TABLE sequence_submission DROP COLUMN status;
