-- 0034_score_result_json.sql - persist the full ScoreResult payload.
--
-- scores.sub_scores_json holds only the seven sub-scores; the rest of
-- ScoreResult.as_dict() (composite bound and independent/comonotonic
-- bounds, components_used/unknown, partial, gaming_flags, assumptions,
-- unknown/alias predicates, predicate_registry_version, excluded claims,
-- profile_hash) was computed and silently dropped by to_score_create().
-- result_json carries the full payload for every new score row. The
-- column is nullable: rows written before this migration keep NULL and
-- stay readable through the flat columns.
--
-- sub_scores_json keeps its existing shape (the mapping the API serves);
-- this is an additive column, not a reshape of that mapping.

ALTER TABLE scores
    ADD COLUMN IF NOT EXISTS result_json jsonb;
