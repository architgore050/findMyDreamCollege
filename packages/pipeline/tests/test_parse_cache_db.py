"""W10 DB tests for the parse-cache lookup table (migration 0011).

Skipped loudly when DATABASE_URL is unset or Postgres is unreachable — the
same contract as the other repository tests (``conftest.pg_url``).
"""

from __future__ import annotations

import pytest

from fmd.acquire.parse_cache import ParseCache, parse_key, parse_policy_digest
from fmd.acquire.tiers import AcquirePolicy
from fmd.config import load_registry
from fmd.db.repositories import DocumentParsePut, DocumentParsesRepo
from fmd.store import SnapshotStore

pytestmark = pytest.mark.usefixtures("pg_database")

REPO_CONFIG = __import__("pathlib").Path(__file__).resolve().parents[3] / "config"


def _put(repo: DocumentParsesRepo, key: str, *, pages: int = 3) -> DocumentParsePut:
    put = DocumentParsePut(
        key_digest=key,
        snapshot_sha256="a" * 64,
        tier="T1",
        policy_digest=parse_policy_digest(load_registry(REPO_CONFIG, env={}).acquire),
        schema_version=1,
        object_sha256="b" * 64,
        pages=pages,
        parser="docling",
        parser_version="2.31.0",
    )
    repo.put(put)
    return put


def test_document_parses_roundtrip(pg_database) -> None:
    repo = DocumentParsesRepo(pg_database)
    key = parse_key("a" * 64, "T1", "p" * 64)
    put = _put(repo, key, pages=7)

    row = repo.get(key)
    assert row is not None
    assert row.snapshot_sha256 == "a" * 64
    assert row.tier == "T1"
    assert row.policy_digest == put.policy_digest
    assert row.schema_version == 1
    assert row.object_sha256 == "b" * 64
    assert row.pages == 7
    assert row.parser == "docling"
    assert row.parser_version == "2.31.0"
    assert row.created_at is not None
    assert repo.get("c" * 64) is None
    assert repo.count() >= 1


def test_document_parses_put_is_idempotent_on_key(pg_database) -> None:
    # The schema is shared across the file's tests (session fixture), so the
    # idempotency claim is relative: two puts on one key add exactly one row.
    repo = DocumentParsesRepo(pg_database)
    before = repo.count()
    key = parse_key("d" * 64, "T1", "e" * 64)
    _put(repo, key, pages=3)
    _put(repo, key, pages=5)

    row = repo.get(key)
    assert row is not None
    assert row.pages == 5
    assert repo.count() == before + 1


def test_migration_0011_is_applied_and_forward_only(pg_database) -> None:
    from fmd.db.migrations import applied_migrations

    applied = applied_migrations(pg_database)
    assert "0011_document_parses" in applied


def test_parse_cache_over_the_real_store(pg_database, tmp_path) -> None:
    """The full cache stack against Postgres: store → row → reconstruct."""
    registry = load_registry(REPO_CONFIG, env={})
    policy = AcquirePolicy.load(acquire=registry.acquire)
    store = SnapshotStore(tmp_path / "snapshots")
    repo = DocumentParsesRepo(pg_database)
    cache = ParseCache(repo, store)

    from test_w10_support import PDF_BYTES, CountingT0, CountingT1, report_doc

    from fmd.acquire.parse_cache import acquire_document

    digest = store.put(PDF_BYTES)
    t1 = CountingT1()
    doc, miss = acquire_document(
        PDF_BYTES,
        content_type="application/pdf",
        policy=policy,
        cache=cache,
        snapshot_sha256=digest,
        t0=CountingT0(),
        t1=t1,
    )
    assert doc.tier == "T1"
    assert miss.info["stored"] is True
    assert t1.calls == 1

    doc2, hit = acquire_document(
        PDF_BYTES,
        content_type="application/pdf",
        policy=policy,
        cache=cache,
        snapshot_sha256=digest,
        t0=CountingT0(),
        t1=t1,
    )
    assert t1.calls == 1
    assert hit.as_dict()["mode"] == "cache"
    assert doc2.text == report_doc().text


def test_tool_version_bump_and_pre_version_row_over_postgres(
    pg_database, tmp_path, monkeypatch
) -> None:
    """Over the real table: same version hits (incl. a fresh cache instance,
    i.e. a restart), a docling-version bump reconverts T1 only, and a row
    written under the pre-version digest misses cleanly."""
    import hashlib
    import json

    from test_w10_support import PDF_BYTES, CountingT0, CountingT1, report_doc

    import fmd.acquire.parse_cache as parse_cache_module
    from fmd.acquire.parse_cache import (
        MISS_NO_ENTRY,
        _plain,
        acquire_document,
        serialize_parse,
    )

    versions = {"docling": "1.0.0", "pdftext": "0.7.0", "rapidocr": "3.10.0"}
    monkeypatch.setattr(
        parse_cache_module, "_distribution_version", lambda dist: versions.get(dist)
    )

    registry = load_registry(REPO_CONFIG, env={})
    policy = AcquirePolicy.load(acquire=registry.acquire)
    pdftext_digest_before = parse_policy_digest(registry.acquire, tier="T0")
    store = SnapshotStore(tmp_path / "snapshots")
    repo = DocumentParsesRepo(pg_database)
    cache = ParseCache(repo, store)

    data = b"%PDF-1.4\n% tool-version db test bytes\n"
    digest = store.put(data)
    t1 = CountingT1()
    _doc, miss = acquire_document(
        data,
        content_type="application/pdf",
        policy=policy,
        cache=cache,
        snapshot_sha256=digest,
        t0=CountingT0(),
        t1=t1,
    )
    assert miss.info["stored"] is True and t1.calls == 1

    # Restart-equivalent: fresh registry/policy/cache → same digest, hit.
    policy2 = AcquirePolicy.load(acquire=load_registry(REPO_CONFIG, env={}).acquire)
    assert parse_policy_digest(policy2.acquire, tier="T1") == parse_policy_digest(
        policy.acquire, tier="T1"
    )
    found, hit = ParseCache(repo, store).lookup(digest, policy2)
    assert found is not None and hit.as_dict()["mode"] == "cache"

    # Bump only docling: T1 reconverts under a new key; T0 digest untouched.
    versions["docling"] = "2.0.0"
    assert parse_policy_digest(registry.acquire, tier="T0") == pdftext_digest_before
    _doc2, miss2 = acquire_document(
        data,
        content_type="application/pdf",
        policy=policy,
        cache=cache,
        snapshot_sha256=digest,
        t0=CountingT0(),
        t1=t1,
    )
    assert t1.calls == 2 and miss2.reason == MISS_NO_ENTRY

    # A row under the pre-version (no tool_version) digest misses cleanly.
    projection: dict[str, object] = {}
    for name in ("tiers", "outline", "anomaly"):
        value = getattr(registry.acquire, name, None)
        if value is not None:
            projection[name] = _plain(value)
    t1_cfg = registry.acquire.backends["T1"]
    projection["backends.T1"] = {
        key: _plain(getattr(t1_cfg, key, None)) for key in ("tool", "model", "granularity")
    }
    old_digest = hashlib.sha256(
        json.dumps(projection, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    old_data = PDF_BYTES + b"pre-version-row"
    old_snapshot = store.put(old_data)
    old_key = parse_key(old_snapshot, "T1", old_digest)
    report = report_doc()
    repo.put(
        DocumentParsePut(
            key_digest=old_key,
            snapshot_sha256=old_snapshot,
            tier="T1",
            policy_digest=old_digest,
            schema_version=1,
            object_sha256=store.put(serialize_parse(report)),
            pages=3,
            parser="docling",
            parser_version=report.tool_version,
        )
    )
    found_old, miss_old = cache.lookup(old_snapshot, policy)
    assert found_old is None and miss_old.reason == MISS_NO_ENTRY
