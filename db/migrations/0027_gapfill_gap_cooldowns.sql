-- 0027_gapfill_gap_cooldowns.sql — bounded planning cooldown per gap.
--
-- Forward-only: 0001–0026 are applied and never edited.
--
-- Why
-- ---
-- A gap whose planner stalled (`planner_stalled`: it kept repeating a query or
-- URL the state already forbade) produced nothing durable. Without a durable
-- record the exact same gap was re-planned on the next cycle, and the next:
-- one drained run spent 136 LLM calls (69% of its calls) on 15 gaps with zero
-- output. `gapfill_requests` cannot hold this: a stalled plan never produced a
-- request, and a terminal `failed` row would burn the gap forever after one
-- transient stall.
--
-- `gapfill_gap_cooldowns` is the bounded middle ground, keyed exactly like the
-- request queue (one row per snapshot + field):
--
--   * `attempts` counts recorded stalls, `next_retry_at` carries the
--     exponential backoff and `max_attempts` bounds it;
--   * the gap collector excludes a pair while its backoff has not elapsed and
--     keeps excluding it once the attempts are spent (terminal), so a stalled
--     gap is retried later, a bounded number of times, instead of every cycle;
--   * a due row below the bound is collected normally; a later success leaves
--     the row dormant (the pair is no longer a gap) and a later stall resumes
--     the same backoff.

CREATE TABLE IF NOT EXISTS gapfill_gap_cooldowns (
    snapshot_id   bigint NOT NULL REFERENCES snapshots (id) ON DELETE CASCADE,
    field         text NOT NULL,
    attempts      integer NOT NULL DEFAULT 1 CHECK (attempts >= 1),
    max_attempts  integer NOT NULL CHECK (max_attempts > 0),
    next_retry_at timestamptz NOT NULL DEFAULT now(),
    last_reason   text,
    updated_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (snapshot_id, field)
);

-- The collector asks "which pairs are parked right now?" every cycle.
CREATE INDEX IF NOT EXISTS gapfill_gap_cooldowns_due_idx
    ON gapfill_gap_cooldowns (next_retry_at);
