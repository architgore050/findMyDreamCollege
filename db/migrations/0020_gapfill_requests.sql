-- Gap-fill re-extraction queue (gap-fill stage).
--
-- A bounded gap-fill run never writes a claim value. When it finds that the
-- answer to an UNKNOWN field is inside a document we already hold, it records
-- a targeted re-extraction request here: the question plus a page/section hint.
-- The extract stage consumes pending rows and runs the normal
-- extract -> validate -> claim path on the same snapshot with that focus, so
-- every resulting claim still resolves through its verbatim span.
--
-- One request per (snapshot, field) ever: a field that keeps abstaining after a
-- focused re-extraction must not loop forever across pipeline runs.

CREATE TABLE IF NOT EXISTS gapfill_requests (
    id                          bigserial PRIMARY KEY,
    gap_id                      text NOT NULL,
    snapshot_id                 bigint NOT NULL REFERENCES snapshots (id) ON DELETE CASCADE,
    extraction_id               bigint NOT NULL REFERENCES extractions (id) ON DELETE CASCADE,
    document_id                 bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    entity_id                   bigint REFERENCES entities (id) ON DELETE CASCADE,
    family                      text NOT NULL,
    field                       text NOT NULL,
    predicate                   text,
    question                    text NOT NULL,
    hint                        text,
    status                      text NOT NULL DEFAULT 'pending'
                                CHECK (status IN ('pending', 'consumed', 'failed', 'superseded')),
    consumed_by_extraction_id   bigint REFERENCES extractions (id) ON DELETE SET NULL,
    failure_reason              text,
    created_at                  timestamptz NOT NULL DEFAULT now(),
    consumed_at                 timestamptz,
    UNIQUE (gap_id),
    UNIQUE (snapshot_id, field)
);

CREATE INDEX IF NOT EXISTS gapfill_requests_pending_idx
    ON gapfill_requests (status, id);
CREATE INDEX IF NOT EXISTS gapfill_requests_snapshot_idx
    ON gapfill_requests (snapshot_id);
