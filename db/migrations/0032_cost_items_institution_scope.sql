-- 0032_cost_items_institution_scope.sql - a sourced fee can belong to an
-- institution when the document states it applies institution-wide and no
-- programme exists to price.
--
-- Until now cost_items.programme_id was NOT NULL, so an institution-level fee
-- had no row shape and was dropped with a no_programme reason. The row now
-- carries exactly one scope: a programme (as before) or the institution entity
-- it was extracted for. The source claim stays the identity of the tuple.

ALTER TABLE cost_items ALTER COLUMN programme_id DROP NOT NULL;
ALTER TABLE cost_items
    ADD COLUMN IF NOT EXISTS entity_id bigint REFERENCES entities (id) ON DELETE CASCADE;

ALTER TABLE cost_items
    ADD CONSTRAINT cost_items_scope_check
    CHECK (programme_id IS NOT NULL OR entity_id IS NOT NULL);

CREATE INDEX IF NOT EXISTS cost_items_entity_idx ON cost_items (entity_id);
