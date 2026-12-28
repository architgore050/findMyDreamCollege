-- 0033_extraction_schema_stamp.sql - producer stamp on extractions
-- (extract contract section 4).
--
-- Rows already carried tool/tool_version/model/prompt_version, but no
-- extraction schema identity: the family FieldSpecs are code
-- (fmd/extract/schemas/), so a spec change without a prompt bump was
-- invisible in stored rows and downstream reuse-vs-refresh decisions could
-- not tell whether an old extraction was produced by current code.
--
-- schema_name is the family (e.g. fee_structure); schema_version is a
-- content digest of that family's FieldSpecs (FamilyDocument.schema_version),
-- so it changes if and only if the specs change. Both columns stay NULL on
-- rows written before this migration (and on deterministic ingest rows that
-- have no family schema): an honest unknown, never a backfilled guess. The
-- pair check forbids a half-stamp.

ALTER TABLE extractions
    ADD COLUMN IF NOT EXISTS schema_name text;
ALTER TABLE extractions
    ADD COLUMN IF NOT EXISTS schema_version text;
ALTER TABLE extractions
    ADD CONSTRAINT extractions_schema_stamp_pair_check
    CHECK ((schema_name IS NULL) = (schema_version IS NULL));
