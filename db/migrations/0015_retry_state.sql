-- 0015_retry_state.sql — bounded, scheduled retries instead of permanent parks.
--
-- Forward-only: 0001–0014 are applied and never edited.
--
-- Why
-- ---
-- A failed acquisition or a failed chunk window used to end in a permanent
-- `documents.plan_state = 'needs_review'`: a human-only queue with no automatic
-- retry. A transient host condition (CUDA OOM, page budget, OCR runner crash)
-- therefore parked a document forever, and a partial extraction (one failed
-- window out of two) was treated as done by `SnapshotsRepo.list_extractable`
-- because *an* extraction row existed at the tool version.
--
-- `retry_state` is the durable retry ledger. One row per (subject, stage):
--
--   * subject_kind 'document' + stage 'acquire'  → acquisition failure
--   * subject_kind 'document' + stage 'plan'     → planner abstention
--   * subject_kind 'snapshot' + stage 'extract'  → failed/uncovered chunk windows
--
-- `attempts` is incremented on every failure, `next_retry_at` carries the
-- exponential backoff and `max_attempts` bounds the loop, so a permanently
-- failing subject stops being retried instead of looping forever. A row is
-- deleted on success. The queue SQL only skips subjects whose row is not due or
-- is exhausted; a human review action clears the rows for its document, so a
-- person always gets a fresh budget and their decision is never overwritten.
--
-- `subject_id` is deliberately not a foreign key: one table serves documents
-- and snapshots (same polymorphic shape as review_audit, 0008), and the ledger
-- must stay readable even if a subject row is later removed.
--
-- Un-park
-- -------
-- `acquisition_deferred_large_scan` has no code producer anymore: the rows were
-- parked by a retired large-scan deferral and can never be retried by the
-- current code. Put them back in the queue (`linked` when the entity link
-- exists, `planned` otherwise so the planning pass decides them) with a reason
-- that records the requeue. A document a human already reviewed is left
-- exactly as the human decided.

CREATE TABLE IF NOT EXISTS retry_state (
    subject_kind    text NOT NULL CHECK (subject_kind IN ('document', 'snapshot')),
    subject_id      bigint NOT NULL,
    stage           text NOT NULL CHECK (stage IN ('acquire', 'extract', 'plan')),
    attempts        integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts    integer NOT NULL CHECK (max_attempts > 0),
    next_retry_at   timestamptz NOT NULL DEFAULT now(),
    last_reason     text,
    last_attempt_at timestamptz,
    updated_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (subject_kind, subject_id, stage)
);

-- The queue gate reads "is this subject's row due / exhausted?" per stage.
CREATE INDEX IF NOT EXISTS retry_state_due_idx
    ON retry_state (stage, next_retry_at);

UPDATE documents d
SET plan_state = CASE
        WHEN d.entity_id IS NOT NULL AND d.extraction_family IS NOT NULL THEN 'linked'
        ELSE 'planned'
    END,
    plan_reason = 'requeued:acquisition_deferred_large_scan'
WHERE d.plan_state = 'needs_review'
  AND d.plan_reason = 'acquisition_deferred_large_scan'
  AND NOT EXISTS (
      SELECT 1 FROM review_audit r
      WHERE r.kind = 'document' AND r.subject_id = d.id
  );
