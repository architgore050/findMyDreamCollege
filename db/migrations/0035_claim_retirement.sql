-- 0035_claim_retirement.sql - retirement marker for claims retired
-- without a same-predicate successor (extract phase-7, derivation v10).
--
-- supersede_previous now points a retired predecessor only at a claim of
-- the SAME predicate minted by the superseding extraction; with no such
-- successor the pointer stays NULL. NULL alone cannot retire a claim:
-- every active-claim query keys on superseded_by IS NULL, so a NULL
-- pointer would leave the stale claim live. retired_at is that marker:
-- a claim is active iff superseded_by IS NULL AND retired_at IS NULL.
-- superseded_by itself was already nullable (0001), so no constraint
-- change is needed there; this column is additive and nullable, and
-- rows written before this migration keep retired_at NULL (active).

ALTER TABLE claims
    ADD COLUMN IF NOT EXISTS retired_at timestamptz;
