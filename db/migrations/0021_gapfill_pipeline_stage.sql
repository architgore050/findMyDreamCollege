-- 0021_gapfill_pipeline_stage -- allow the gap-fill stage in the run ledger.
--
-- Forward-only: 0013 is applied and never edited. The set stays identical to
-- `PipelineRunCreate.stage` in `fmd/db/repositories.py` (asserted by a test),
-- and the old values stay allowed: this only widens the accepted set.

ALTER TABLE pipeline_runs DROP CONSTRAINT IF EXISTS pipeline_runs_stage_check;
ALTER TABLE pipeline_runs
    ADD CONSTRAINT pipeline_runs_stage_check
    CHECK (stage IN (
        'crawl', 'acquire', 'extract', 'verify', 'score', 'programmes',
        'coverage', 'golden', 'failures', 'metrics', 'worker', 'ingest',
        'extract_batched', 'gapfill'
    ));
