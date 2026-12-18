-- 0031_gapfill_missing_parse_repair.sql -- re-open requests failed by the old parse routing.
--
-- Forward-only: 0001-0030 are applied and never edited.
--
-- Why
-- ---
-- A missing parse is acquire's condition, but before the routing fix a focused
-- re-extraction that hit it settled the gap-fill request `failed` with
-- `failure_reason = 'missing_parse_cache'`. That was not an answer: the row
-- stayed terminal even after acquire converted the document, and gap-fill's
-- failed-pair exclusion never planned the gap again (drained13aa: 23 such rows,
-- never retried).
--
-- The code now keeps the request pending and records the condition on the
-- document's acquire retry row. This migration repairs rows written before
-- that: they go back to pending with one honest attempt (the `attempts >= 1`
-- constraint is the floor; the attempts they had were spent on a stage that
-- never did the work - the same rationale as 0029). A row whose document is
-- parked in acquire backoff is refused by the drain gate until the backoff
-- elapses, so re-opening cannot spin.

UPDATE gapfill_requests
SET status = 'pending',
    attempts = 1,
    failure_reason = NULL,
    consumed_by_extraction_id = NULL,
    consumed_at = NULL
WHERE status = 'failed'
  AND failure_reason = 'missing_parse_cache';
