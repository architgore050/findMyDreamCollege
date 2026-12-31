-- 0037_cost_items_food_topup_method.sql - the cost registry gained a
-- `food_topup` category (config/cost_rules.yaml: hostel-mess top-up living
-- component) after 0001_init.sql froze the category CHECK at twelve values,
-- so a published food_topup item could not be stored at all. Widen the CHECK
-- to the full registry set.
--
-- Also add `method`: cost_items carried no provenance method, so the API
-- hardcoded method="extracted" for every row. The column records the method
-- the row was materialised with; existing rows backfill from their source
-- claim, and rows without a source claim stay NULL (the API then reports
-- the method as unknown rather than inventing one).

DO $$
DECLARE
    r record;
BEGIN
    FOR r IN
        SELECT conname
        FROM pg_constraint
        WHERE conrelid = 'cost_items'::regclass
          AND pg_get_constraintdef(oid) LIKE '%category%'
    LOOP
        EXECUTE 'ALTER TABLE cost_items DROP CONSTRAINT ' || quote_ident(r.conname);
    END LOOP;
END $$;

ALTER TABLE cost_items
    ADD CONSTRAINT cost_items_category_check
    CHECK (category IN ('tuition', 'hostel', 'mess', 'rent', 'utilities',
                         'food', 'food_topup', 'transport', 'equipment',
                         'exam_fee', 'visa', 'insurance', 'misc'));

ALTER TABLE cost_items ADD COLUMN IF NOT EXISTS method text;

UPDATE cost_items ci
SET method = c.method
FROM claims c
WHERE c.id = ci.source_claim_id
  AND ci.method IS NULL;
