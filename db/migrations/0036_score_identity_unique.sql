-- 0036_score_identity_unique.sql - one row per score identity, atomically
-- persisted with its insight set (CR-59 / ARCH-14).
--
-- Score identity is (entity_id, claims_hash, scorer_version,
-- weights_version) plus the predicate-registry version and profile hash a
-- score was computed under (CR-31). The last two live only in
-- result_json (migration 0034), so the unique index reads them from there
-- with COALESCE(..., ''): a predicate-registry-only bump or a different
-- profile legitimately produces a NEW row for the same claims_hash, while
-- an exact re-persist of the same identity cannot duplicate. Pre-0034 rows
-- have result_json NULL and coalesce to '' on both fields, so they dedupe
-- against each other (they are superseded by the rescore the widened
-- skip-check in the score stage forces for NULL result_json).
--
-- Pre-existing databases (e.g. the drained scratch DB) already contain
-- duplicate groups written by forced reruns: 2 identity groups of 15 and
-- 22 rows in the audit snapshot. This migration keeps the LATEST row
-- (max id) per identity group and deletes the rest; their insight_sets
-- rows follow via ON DELETE CASCADE. Keeping the latest preserves the
-- row every reader already resolves (latest_for_entity orders by
-- computed_at DESC, id DESC) and drops only exact re-writes of the same
-- identity. insight_sets likewise keeps the latest row per scores_id.
-- Deleting these duplicates is the one deliberate exception to
-- append-only scores: the duplicates are byte-identical re-persists of
-- one identity, not distinct evidence, and no reader can distinguish
-- them. The audit trail of what was deleted is this comment plus the
-- migration version in schema_migrations.

DELETE FROM scores s
WHERE EXISTS (
    SELECT 1 FROM scores newer
    WHERE newer.entity_id = s.entity_id
      AND newer.claims_hash = s.claims_hash
      AND newer.scorer_version = s.scorer_version
      AND newer.weights_version = s.weights_version
      AND COALESCE(newer.result_json->>'predicate_registry_version', '')
          = COALESCE(s.result_json->>'predicate_registry_version', '')
      AND COALESCE(newer.result_json->>'profile_hash', '')
          = COALESCE(s.result_json->>'profile_hash', '')
      AND newer.id > s.id
);

DELETE FROM insight_sets i
WHERE EXISTS (
    SELECT 1 FROM insight_sets newer
    WHERE newer.scores_id = i.scores_id
      AND newer.id > i.id
);

CREATE UNIQUE INDEX IF NOT EXISTS scores_identity_uidx
    ON scores (
        entity_id,
        claims_hash,
        scorer_version,
        weights_version,
        (COALESCE(result_json->>'predicate_registry_version', '')),
        (COALESCE(result_json->>'profile_hash', ''))
    );

CREATE UNIQUE INDEX IF NOT EXISTS insight_sets_scores_uidx
    ON insight_sets (scores_id);
