-- 0022_gapfill_request_attempts -- bounded retries for a gap-fill request.
--
-- One row per (snapshot, field) stays: a consumed/failed request is re-queued
-- in place while its durable attempt count is below the registry bound
-- (gapfill.yaml: budgets.max_attempts_per_field). Without the count a later
-- gap-fill run that found the same gap again got the terminal row back from
-- ON CONFLICT DO NOTHING and reported a queued request that did not exist.
--
-- Existing rows were queued exactly once: backfill 1 (the column default).

ALTER TABLE gapfill_requests
    ADD COLUMN IF NOT EXISTS attempts integer NOT NULL DEFAULT 1;

ALTER TABLE gapfill_requests
    DROP CONSTRAINT IF EXISTS gapfill_requests_attempts_check;
ALTER TABLE gapfill_requests
    ADD CONSTRAINT gapfill_requests_attempts_check CHECK (attempts >= 1);
