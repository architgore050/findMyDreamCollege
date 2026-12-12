-- 0016 accreditation source capture.
--
-- Two durable facts the accreditation cluster needs:
--
-- 1. ``institution_domains`` is a one-shot queue: once a domain is
--    ``planned`` it is never looked at again, even when the per-domain crawl
--    caps change or the site's accreditation pages age out. Recrawl
--    bookkeeping makes "planned" mean "crawled under this cap set at this
--    time" so the ingest stage can requeue a domain on cadence or after a cap
--    change. ``caps_version`` is an opaque registry string (the source's
--    declared cap fingerprint), never a code constant.
-- 2. ``entities`` had no AISHE code, the one identifier shared by the UGC
--    inventory, AISHE reports and NAAC results PDFs. Without it a NAAC grade
--    can never be joined to the institution it accredits. The column is a
--    nullable join key: absent means unknown, never guessed.

ALTER TABLE institution_domains
    ADD COLUMN IF NOT EXISTS last_crawled_at timestamptz,
    ADD COLUMN IF NOT EXISTS caps_version    text;

-- A planned domain is recrawlable when its caps are stale or its crawl is old.
CREATE INDEX IF NOT EXISTS institution_domains_recrawl_idx
    ON institution_domains (state, last_crawled_at)
    WHERE state = 'planned';

ALTER TABLE entities
    ADD COLUMN IF NOT EXISTS aishe_code text;

-- Not unique: two entity rows can legitimately carry the same printed code
-- until ER merges them, and a duplicate must be visible, not rejected.
CREATE INDEX IF NOT EXISTS entities_aishe_idx
    ON entities (aishe_code)
    WHERE aishe_code IS NOT NULL;
