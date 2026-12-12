-- 0017 AISHE join expression index.
--
-- The exact AISHE join compares normalised codes on both sides:
--   upper(regexp_replace(aishe_code, '[^A-Za-z0-9]', '', 'g')) = 'U0523'
-- so the plain ``aishe_code`` index from 0016 cannot serve it. Both functions
-- are immutable, so the exact expression the join uses is indexed here and the
-- lookup stays an index probe as the entity table grows. The partial predicate
-- matches the query's ``aishe_code IS NOT NULL``.

CREATE INDEX IF NOT EXISTS entities_aishe_normalised_idx
    ON entities (upper(regexp_replace(aishe_code, '[^A-Za-z0-9]', '', 'g')))
    WHERE aishe_code IS NOT NULL;
