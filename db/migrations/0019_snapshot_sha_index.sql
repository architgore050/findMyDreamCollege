-- 0019_snapshot_sha_index.sql — exact bytes are a cross-URL identity.
--
-- The crawler now asks "is this sha256 already stored under another URL?"
-- before creating a snapshot (exact-bytes dedupe at store time). Without this
-- index that lookup scans every snapshot, so the identity check would get
-- slower with exactly the data it is meant to dedupe.
--
-- Forward-only: 0001–0018 are applied and never edited.

CREATE INDEX IF NOT EXISTS snapshots_sha256_idx ON snapshots (sha256);
