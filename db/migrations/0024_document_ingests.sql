-- 0024_document_ingests.sql — idempotent inventory ingest markers.
--
-- Forward-only: 0001–0023 are applied and never edited.
--
-- Why
-- ---
-- The ingest stage re-read, re-parsed and re-matched the same inventory
-- documents every cycle: after the first pass every entity already existed,
-- yet the payload was parsed again and every record went through the ER
-- upsert. That is pure repeated work, and its summary (inventory_documents=50,
-- entities_matched=…) hid the fact that nothing new could come out of it.
--
-- `document_ingests` is the resume marker. One row per (document, extractor)
-- records the extractor version and the snapshot sha256 of the last *complete*
-- ingest:
--
--   * same sha + same extractor version  → the document is skipped
--     (`skipped_already_ingested`), never re-parsed;
--   * a new snapshot (different sha)     → re-ingest: the bytes changed;
--   * a new extractor version           → re-ingest: the parser changed.
--
-- A marker is written only after the whole document was ingested. A rejected
-- payload, an unreadable snapshot or a missing claim repository leaves no row,
-- so the next run retries instead of remembering a failure as done.

CREATE TABLE IF NOT EXISTS document_ingests (
    document_id       bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    extractor         text NOT NULL,
    extractor_version text NOT NULL,
    snapshot_sha256   text NOT NULL,
    ingested_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, extractor)
);

CREATE INDEX IF NOT EXISTS document_ingests_snapshot_idx
    ON document_ingests (snapshot_sha256);
