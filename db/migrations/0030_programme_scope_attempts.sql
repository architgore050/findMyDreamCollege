-- 0030 programme scope classifier attempts.
--
-- The semantic equivalence classifier memoises its answer per cache key
-- (normalised name, institution type, definition version, prompt version) in
-- programme_scope_decisions. `uncertain` is an answer, not a retry token:
-- re-asking the identical question every cycle is the endless retry observed
-- in drained13aa (one prompt asked 26 times, `uncertain` every time, never a
-- cache hit because cached-uncertain rows were deliberately re-asked).
--
-- `attempts` is the model-call ordinal for a name across cache-key versions:
-- a definition/prompt version bump is the only justified re-ask, and after
-- `config/programmes.yaml` classifier.max_attempts the decision is parked
-- terminally (`semantic_uncertain_attempts_exhausted`) for a human instead of
-- retrying under the next version too. Existing rows were one attempt each.
--
-- The name index serves the two cross-version reads: the human-decision
-- lookup and the spent-attempt count.

ALTER TABLE programme_scope_decisions
    ADD COLUMN IF NOT EXISTS attempts integer NOT NULL DEFAULT 1;

ALTER TABLE programme_scope_decisions
    DROP CONSTRAINT IF EXISTS programme_scope_decisions_attempts_check;
ALTER TABLE programme_scope_decisions
    ADD CONSTRAINT programme_scope_decisions_attempts_check CHECK (attempts >= 1);

CREATE INDEX IF NOT EXISTS programme_scope_decisions_name_idx
    ON programme_scope_decisions (normalised_name, institution_type);
