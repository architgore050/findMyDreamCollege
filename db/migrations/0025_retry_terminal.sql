-- 0025_retry_terminal.sql — a settled content verdict stays in the ledger.
--
-- Forward-only: 0001–0024 are applied and never edited.
--
-- Why
-- ---
-- A terminal planning verdict (not_mlt_relevant, no_mlt_programme,
-- no_plausible_family, ambiguous_family, a parked reason) is a decision about
-- the document's content, not a host condition. The plan pass used to DELETE
-- the retry row when it settled one, and the retry queue treats "no row" as
-- "never retried = due now": every cycle re-selected the same settled
-- documents and re-read their bytes, spending the retry budget on answers that
-- cannot change.
--
-- `terminal` keeps the settled verdict in the ledger instead. The retry queue
-- excludes terminal rows; `--force` is the only automatic way back, and a new
-- recorded failure re-arms the row (terminal = false). A human review action
-- still deletes the rows, and success still settles them.
--
-- The column defaults to false, so acquire / extract rows keep their exact
-- backoff semantics.

ALTER TABLE retry_state
    ADD COLUMN IF NOT EXISTS terminal boolean NOT NULL DEFAULT false;
