-- 0028 institution domain retry bookkeeping.
--
-- A domain that kept failing (404, robots disallow, unreachable) was
-- re-admitted every cycle: a walk that had read a page once stayed ``queued``
-- forever while every later attempt failed, so the same blocked domains
-- occupied the admission batch and enumeration never converged. The queue now
-- records bounded attempts and a cooldown:
--
--   * ``attempts`` counts failed crawl turns since the last turn that made
--     progress (a successful or advancing turn resets it);
--   * ``retry_after`` is the cooldown stamp: a queued domain is not admitted
--     before it elapses, and a transient failure (robots, unreachable,
--     blocked) comes back afterwards; a 404/410 is terminal at once;
--   * after ``params.max_domain_attempts`` failed turns the domain is parked
--     as ``skipped`` with the recorded reason instead of cycling forever;
--   * ``resume_pending`` marks a queued domain whose BFS cursor is incomplete,
--     so admission resumes it before starting a fresh domain
--     (``max_pages_per_domain`` still bounds one domain's walk).
--
-- The backfill sets ``resume_pending`` for domains whose durable cursor is
-- still in progress: without it the existing backlog would not resume first.
-- Seed URLs are compared by host (scheme, path and case aside), the same rule
-- ``CrawlEnumerationRepo.has_incomplete`` uses.

ALTER TABLE institution_domains
    ADD COLUMN IF NOT EXISTS attempts       integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS retry_after    timestamptz,
    ADD COLUMN IF NOT EXISTS resume_pending boolean NOT NULL DEFAULT false;

ALTER TABLE institution_domains
    DROP CONSTRAINT IF EXISTS institution_domains_attempts_check;
ALTER TABLE institution_domains
    ADD CONSTRAINT institution_domains_attempts_check CHECK (attempts >= 0);

-- The admission query reads "queued and not cooling"; the drain probe reads
-- "anything admissible". Both are served by this partial index.
CREATE INDEX IF NOT EXISTS institution_domains_retry_idx
    ON institution_domains (state, retry_after)
    WHERE state = 'queued';

UPDATE institution_domains d
SET resume_pending = true
WHERE d.state = 'queued'
  AND EXISTS (
      SELECT 1 FROM crawl_enumeration ce
      WHERE ce.state <> 'done'
        AND lower(rtrim(split_part(ce.seed_url, '/', 3), '.'))
          = lower(rtrim(split_part(d.seed_url, '/', 3), '.'))
  );
