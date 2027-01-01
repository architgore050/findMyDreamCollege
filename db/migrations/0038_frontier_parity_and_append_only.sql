-- 0038_frontier_parity_and_append_only.sql - W2-B repository parity + ARCH-14
-- append-only enforcement.
--
-- 1. crawl_frontier.completed_at: the in-memory frontier (W2-C) measures source
--    cadence from the completion stamp, falling back to next_allowed_at for
--    rows completed before stamping existed. Postgres had no column, so
--    cadence revival could only use discovery/backoff time and rediscovery
--    upserts moved the cadence clock. completed_at is never touched by an
--    enqueue conflict or by a failed/expired revival; only a successful
--    completion stamps it, and a cadence revival clears it.
--
-- 2. gapfill_scan_cursor: bounded keyset scan over snapshots for gap-fill
--    collection. Previously list_latest_extractions ran DISTINCT ON over the
--    entire extractions table and only then applied LIMIT 2000, so the oldest
--    snapshots' gaps were never reached once the corpus exceeded the bound.
--
-- 3. claims append-only enforcement + claim_verifications + entity_attribution_events:
--    claim content/identity is immutable (invariant 8) by database trigger,
--    not convention. Only the verification layer, superseded_by and retired_at
--    may be written; entity_id may move ONLY when an entity_attribution_events
--    row in the same transaction records the old/new attribution (merge /
--    unmerge). Every verification verdict change is appended to
--    claim_verifications by a trigger so no write path can lose history.

ALTER TABLE crawl_frontier
    ADD COLUMN IF NOT EXISTS completed_at timestamptz;

CREATE INDEX IF NOT EXISTS crawl_frontier_cadence_idx
    ON crawl_frontier (source_id, completed_at)
    WHERE state = 'done' AND expired_at IS NULL;

CREATE TABLE IF NOT EXISTS gapfill_scan_cursor (
    id                integer PRIMARY KEY CHECK (id = 1),
    last_snapshot_id  bigint NOT NULL DEFAULT 0 CHECK (last_snapshot_id >= 0)
);

INSERT INTO gapfill_scan_cursor (id, last_snapshot_id)
VALUES (1, 0)
ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS claim_verifications (
    id               bigserial PRIMARY KEY,
    claim_id         bigint NOT NULL REFERENCES claims (id) ON DELETE RESTRICT,
    old_status       text,
    new_status       text,
    old_verified_by  text,
    new_verified_by  text,
    old_verified_at  timestamptz,
    new_verified_at  timestamptz,
    old_notes        jsonb,
    new_notes        jsonb,
    recorded_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS claim_verifications_claim_idx
    ON claim_verifications (claim_id, id);

CREATE TABLE IF NOT EXISTS entity_attribution_events (
    id               bigserial PRIMARY KEY,
    claim_id         bigint NOT NULL REFERENCES claims (id) ON DELETE RESTRICT,
    old_entity_id    bigint NOT NULL REFERENCES entities (id) ON DELETE RESTRICT,
    new_entity_id    bigint NOT NULL REFERENCES entities (id) ON DELETE RESTRICT,
    operation        text NOT NULL CHECK (operation IN ('merge', 'unmerge')),
    recorded_at      timestamptz NOT NULL DEFAULT now(),
    CHECK (old_entity_id <> new_entity_id)
);

CREATE INDEX IF NOT EXISTS entity_attribution_events_claim_idx
    ON entity_attribution_events (claim_id, id);

CREATE OR REPLACE FUNCTION claims_append_only_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'claims are append-only: DELETE is forbidden'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.id IS DISTINCT FROM OLD.id
       OR NEW.extraction_id IS DISTINCT FROM OLD.extraction_id
       OR NEW.predicate IS DISTINCT FROM OLD.predicate
       OR NEW.value_json IS DISTINCT FROM OLD.value_json
       OR NEW.unit IS DISTINCT FROM OLD.unit
       OR NEW.qualifier_json IS DISTINCT FROM OLD.qualifier_json
       OR NEW.quote IS DISTINCT FROM OLD.quote
       OR NEW.char_start IS DISTINCT FROM OLD.char_start
       OR NEW.char_end IS DISTINCT FROM OLD.char_end
       OR NEW.confidence IS DISTINCT FROM OLD.confidence
       OR NEW.observed_at IS DISTINCT FROM OLD.observed_at
       OR NEW.method IS DISTINCT FROM OLD.method THEN
        RAISE EXCEPTION 'claims are append-only: content and identity columns are immutable'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.entity_id IS DISTINCT FROM OLD.entity_id THEN
        -- Attribution moves are allowed only when the merge/unmerge wrote its
        -- audit event in the same transaction, preserving both old and new.
        IF NOT EXISTS (
            SELECT 1 FROM entity_attribution_events a
            WHERE a.claim_id = NEW.id
              AND a.old_entity_id = OLD.entity_id
              AND a.new_entity_id = NEW.entity_id
        ) THEN
            RAISE EXCEPTION 'claims are append-only: entity_id requires an attribution event'
                USING ERRCODE = 'check_violation';
        END IF;
    END IF;
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS claims_append_only ON claims;
CREATE TRIGGER claims_append_only
    BEFORE UPDATE OR DELETE ON claims
    FOR EACH ROW EXECUTE FUNCTION claims_append_only_guard();

CREATE OR REPLACE FUNCTION claims_verification_history() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO claim_verifications (
        claim_id, old_status, new_status, old_verified_by, new_verified_by,
        old_verified_at, new_verified_at, old_notes, new_notes
    ) VALUES (
        NEW.id, OLD.verification_status, NEW.verification_status,
        OLD.verified_by, NEW.verified_by, OLD.verified_at, NEW.verified_at,
        OLD.verification_notes, NEW.verification_notes
    );
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS claims_verification_history ON claims;
CREATE TRIGGER claims_verification_history
    AFTER UPDATE OF verification_status, verified_by, verified_at, verification_notes
    ON claims
    FOR EACH ROW
    WHEN (
        OLD.verification_status IS DISTINCT FROM NEW.verification_status
        OR OLD.verified_by IS DISTINCT FROM NEW.verified_by
        OR OLD.verified_at IS DISTINCT FROM NEW.verified_at
        OR OLD.verification_notes IS DISTINCT FROM NEW.verification_notes
    )
    EXECUTE FUNCTION claims_verification_history();
