-- 0014_pipeline_run_quality.sql — durable logs-manager quality stats (docs 21/22).
--
-- Forward-only: 0001–0013 are applied and never edited.
--
-- The logs manager (``fmd.orchestrate.logs_manager``) computes and persists the
-- per-run aggregate quality signals the phase-improvement loop requires:
-- not-cached count + exact reason, T3 count + anomaly reasons, UNKNOWN count,
-- per-tier counts, pages, failures, VRAM peak, pages/s, phase-1 (crawl)
-- insights, and an incident-artifact index. The same data is written as JSONL
-- under the run directory (``<run_dir>/logs/quality-stats.json`` +
-- ``incidents/<incident_id>.json``); this table is the optional, queryable
-- mirror so ``fmd pipeline insights`` and SQL clients can read it without the
-- run directory on disk.
--
-- One row per run_id (idempotent upsert): recomputing a run's stats replaces
-- the row instead of duplicating it. stats/insights/incidents are JSONB because
-- they are additive, schema-versioned reports, never evidence.

CREATE TABLE IF NOT EXISTS pipeline_run_quality (
    run_id          TEXT PRIMARY KEY,
    schema_version  INTEGER     NOT NULL DEFAULT 1,
    stats_json      JSONB       NOT NULL DEFAULT '{}'::jsonb,
    insights_json   JSONB       NOT NULL DEFAULT '[]'::jsonb,
    incidents_json  JSONB       NOT NULL DEFAULT '[]'::jsonb,
    computed_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS pipeline_run_quality_computed_idx
    ON pipeline_run_quality (computed_at DESC);