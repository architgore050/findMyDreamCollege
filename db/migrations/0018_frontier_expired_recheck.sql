-- 0018 frontier expired-row marker.
--
-- A 404/410 parks its frontier row as `done` with a future `next_allowed_at`
-- (the re-check stamp). Without a marker, `revive_due` cannot tell that row
-- apart from a normally completed fetch (whose next_allowed_at is in the
-- past), so the dead URL was never retried even when it came back.
--
-- `expired_at` is that marker: set (with the re-check stamp) when a fetch
-- expires a row, cleared when `revive_due` wakes it. NULL means "not expired"
-- for every pre-existing row, so this is forward-only and additive.

ALTER TABLE crawl_frontier
    ADD COLUMN IF NOT EXISTS expired_at timestamptz;

CREATE INDEX IF NOT EXISTS crawl_frontier_expired_recheck_idx
    ON crawl_frontier (next_allowed_at)
    WHERE state = 'done' AND expired_at IS NOT NULL;
