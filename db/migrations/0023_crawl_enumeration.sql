-- 0023 crawl enumeration cursors.
--
-- The institution-site sweep is a depth-bounded BFS over every discovered
-- domain. It is long (thousands of pages), so a crawl stage must be bounded and
-- resumable: the per-domain BFS state (priority queue, visited pages, documents
-- seen, pages read) is persisted here after every walked page, and the next
-- cycle continues from it instead of re-fetching the same listing pages.
--
-- The frontier itself is the durable record of discovered refs (enqueue is an
-- idempotent upsert by URL), so a cursor never has to replay a ref: it only
-- decides which pages are still worth walking.
--
-- ``state``:
--   pending     - a row exists but no page has been walked yet
--   in_progress - the walk is partial and must be resumed
--   done        - the domain's walk is complete (queue empty, per-domain cap or
--                 yield stop); the institution-domain row may be marked planned
--
-- ``cursor`` is adapter-owned JSON: opaque to the database and the crawler, so
-- a cursor schema change is an adapter concern, not a migration.

CREATE TABLE IF NOT EXISTS crawl_enumeration (
    source_id   text NOT NULL,
    seed_url    text NOT NULL,
    state       text NOT NULL DEFAULT 'pending'
                CHECK (state IN ('pending', 'in_progress', 'done')),
    pages_read  integer NOT NULL DEFAULT 0 CHECK (pages_read >= 0),
    cursor      jsonb NOT NULL DEFAULT '{}'::jsonb,
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source_id, seed_url)
);

-- The drain criterion and the resume lookup both ask "is anything incomplete
-- for this source?": a partial index keeps that cheap as done rows accumulate.
CREATE INDEX IF NOT EXISTS crawl_enumeration_incomplete_idx
    ON crawl_enumeration (source_id) WHERE state <> 'done';
