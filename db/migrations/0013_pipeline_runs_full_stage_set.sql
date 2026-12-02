-- 0013_pipeline_runs_full_stage_set — allow every stage the platform records.
--
-- Forward-only: 0001–0012 are applied and never edited.
--
-- The run ledger (`pipeline_runs`) is written by every stage the orchestrator
-- can execute. Migration 0004 allowed crawl/extract/score/worker/ingest and
-- 0012 added extract_batched, but the `acquire` stage (and the report/gate
-- stages verify, programmes, coverage, golden, failures, metrics) still failed
-- to persist:
--
--   could not persist run <id>: new row for relation "pipeline_runs"
--   violates check constraint "pipeline_runs_stage_check"
--
-- Recreate the constraint with the full stage set declared in
-- `config/pipeline.yaml` plus the worker/ingest/extract_batched ledger stages.
-- The set is kept identical to `PipelineRunCreate.stage` in
-- `fmd/db/repositories.py` (asserted by a test). The old values stay allowed;
-- this only widens the accepted set, so it is safe to re-run.

ALTER TABLE pipeline_runs DROP CONSTRAINT IF EXISTS pipeline_runs_stage_check;
ALTER TABLE pipeline_runs
    ADD CONSTRAINT pipeline_runs_stage_check
    CHECK (stage IN (
        'crawl', 'acquire', 'extract', 'verify', 'score', 'programmes',
        'coverage', 'golden', 'failures', 'metrics', 'worker', 'ingest',
        'extract_batched'
    ));