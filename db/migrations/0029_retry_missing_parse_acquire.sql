-- 0029_retry_missing_parse_acquire.sql -- a missing parse is acquire's retry.
--
-- Forward-only: 0001-0028 are applied and never edited.
--
-- Why
-- ---
-- `missing_parse_cache` was recorded as an EXTRACT retry on the snapshot, but
-- the parse is made by acquire. Both queues select through
-- `SnapshotsRepo.list_extractable`, which gates on the extract row too, so the
-- row blocked the only stage that could convert the document: drained13t had
-- 22 snapshots in extract backoff (attempts 2-3/5, hours to the next retry)
-- that acquire could never pick up.
--
-- The code now records this condition on the document's acquire row and
-- clears the snapshot's extract row when it finds one (extract still owns
-- chunk-window retries). This migration repairs rows written before that:
-- they are deleted, not copied, because the attempts were spent on a stage
-- that never did the work; acquire starts from its own honest budget.

DELETE FROM retry_state
WHERE subject_kind = 'snapshot'
  AND stage = 'extract'
  AND last_reason = 'missing_parse_cache';
