-- 0026_programme_credential_levels.sql — evidence-based credential vocabulary.
--
-- Forward-only: 0001–0025 are applied and never edited.
--
-- The credential is classified from the printed programme name (never a
-- silent default):
--
--   postgraduate  Master's / M.Sc. / M.Phil / Ph.D. / PG-diploma evidence.
--                 Such programmes are OUT of scope for this bachelor's-level
--                 product (config/programmes.yaml excludes them) but their
--                 rows are kept for audit / the review queue, so the column
--                 must be able to say what they are.
--   unknown       no credential word in the name. The row is flagged
--                 `credential_level_defaulted` and held out of scoring until
--                 a human decides; UNKNOWN is a value, not a guess of `degree`.
--
-- Existing rows keep their stored value; the constraint only widens.

ALTER TABLE programmes
    DROP CONSTRAINT IF EXISTS programmes_credential_level_check;

ALTER TABLE programmes
    ADD CONSTRAINT programmes_credential_level_check
    CHECK (credential_level IN ('degree', 'diploma', 'lateral_entry',
                                'certificate', 'postgraduate', 'unknown'));
