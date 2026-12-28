"""Parse-cache tool-version pinning: a converter upgrade invalidates exactly
its own tier.

T0 (pdftext) and T1 (Docling) carry the configured tool's installed
distribution version in their policy digest; T2 already pins the RapidOCR
engine version in its key ``engine_fingerprint``. These tests patch
``_distribution_version`` (the single metadata read) to simulate upgrades —
no converter is imported and no network is touched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from test_w10_support import (
    PDF_BYTES,
    CountingT0,
    CountingT1,
    FakeParsesRepo,
    report_doc,
    t0_clean_doc,
)

import fmd.acquire.parse_cache as parse_cache_module
from fmd.acquire.canonical import PageGeometry, TextBlock, build_canonical
from fmd.acquire.parse_cache import (
    MISS_NO_ENTRY,
    ParseCache,
    _plain,
    acquire_document,
    parse_key,
    parse_policy_digest,
    serialize_parse,
    t2_engine_fingerprint,
    tier_tool_version,
)
from fmd.acquire.tiers import AcquirePolicy
from fmd.acquire.types import ExtractedDoc, PageSpan
from fmd.config import load_registry
from fmd.db.repositories import DocumentParsePut
from fmd.store import SnapshotStore

REPO_CONFIG = Path(__file__).resolve().parents[3] / "config"


def _policy() -> AcquirePolicy:
    return AcquirePolicy.load(acquire=load_registry(REPO_CONFIG, env={}).acquire)


class _Versions:
    """Mutable stand-in for installed distribution versions."""

    def __init__(self) -> None:
        self.map = {"docling": "1.0.0", "pdftext": "0.7.0", "rapidocr": "3.10.0"}

    def __call__(self, distribution: str) -> str | None:
        return self.map.get(distribution)


def _pinned(monkeypatch) -> _Versions:
    versions = _Versions()
    monkeypatch.setattr(parse_cache_module, "_distribution_version", versions)
    return versions


def _cache(tmp_path: Path, tier: str = "T1") -> tuple[ParseCache, SnapshotStore, FakeParsesRepo]:
    store = SnapshotStore(tmp_path / "snapshots")
    repo = FakeParsesRepo()
    return ParseCache(repo, store, tier=tier), store, repo


class _CountingCleanT0:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, data: bytes) -> ExtractedDoc:
        self.calls += 1
        return t0_clean_doc()


def _acquire_t1(cache: ParseCache, digest: str, t1: CountingT1):
    return acquire_document(
        PDF_BYTES,
        content_type="application/pdf",
        policy=_policy(),
        cache=cache,
        snapshot_sha256=digest,
        # The support CountingT0 plans T1 (fee-table text layer), as in
        # test_parse_cache._live.
        t0=CountingT0(),
        t1=t1,
    )


def _acquire_t0(cache: ParseCache, digest: str, t0: _CountingCleanT0):
    return acquire_document(
        PDF_BYTES,
        content_type="application/pdf",
        policy=_policy(),
        t0_cache=cache,
        snapshot_sha256=digest,
        t0=t0,
        t1=CountingT1(),
    )


def _t2_doc() -> ExtractedDoc:
    """A minimal complete T2 parse whose meta matches the pinned fingerprint."""
    fp = t2_engine_fingerprint(_policy().acquire)
    assert fp is not None, "the committed registry must pin a cacheable T2 engine"
    block = TextBlock(
        page_no=1,
        text="Scanned fee table\nTuition 50000",
        bbox=(10.0, 10.0, 500.0, 400.0),
        granularity="block",
        block_id=0,
    )
    canonical = build_canonical(
        [block],
        [
            PageGeometry(
                page_no=1,
                width=595.0,
                height=842.0,
                bbox=(0.0, 0.0, 595.0, 842.0),
                char_start=0,
                char_end=0,
            )
        ],
    )
    return ExtractedDoc(
        text=canonical.text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        tables=[],
        tier="T2",
        tool=str(fp["engine"]),
        tool_version=str(fp["engine_version"]),
        canonical=canonical,
        pages=canonical.pages,
        blocks=(block,),
        bbox_granularity="block",
        engine_meta={
            "engine": fp["engine"],
            "engine_version": fp["engine_version"],
            "model_ids": dict(fp["model_ids"]),
        },
    )


def test_tier_tool_version_reads_the_configured_tool_distribution(monkeypatch) -> None:
    versions = _pinned(monkeypatch)
    acquire = _policy().acquire
    assert tier_tool_version(acquire, "T0") == versions.map["pdftext"]
    assert tier_tool_version(acquire, "T1") == versions.map["docling"]
    assert tier_tool_version(acquire, "T2") == versions.map["rapidocr"]
    # Unknown tier / missing backend pin nothing rather than guessing.
    assert tier_tool_version(acquire, "T9") is None


def test_digest_is_tier_scoped_and_stable_for_the_same_version(monkeypatch) -> None:
    versions = _pinned(monkeypatch)
    acquire = _policy().acquire
    # Same inputs (fresh registry objects, as after a restart) → same digests.
    for tier in ("T0", "T1", "T2"):
        assert parse_policy_digest(acquire, tier=tier) == parse_policy_digest(
            load_registry(REPO_CONFIG, env={}).acquire, tier=tier
        )

    before = {tier: parse_policy_digest(acquire, tier=tier) for tier in ("T0", "T1", "T2")}
    versions.map["docling"] = "2.0.0"  # T1 converter upgrade
    assert parse_policy_digest(acquire, tier="T1") != before["T1"]
    assert parse_policy_digest(acquire, tier="T0") == before["T0"]
    assert parse_policy_digest(acquire, tier="T2") == before["T2"]

    versions.map["pdftext"] = "0.8.0"  # T0 converter upgrade
    assert parse_policy_digest(acquire, tier="T0") != before["T0"]


def test_same_version_hits_and_bumped_t1_version_reconverts_only_t1(tmp_path, monkeypatch) -> None:
    versions = _pinned(monkeypatch)
    policy = _policy()

    # --- T1: same version hits with zero converter calls. ---
    t1_cache, t1_store, t1_repo = _cache(tmp_path / "t1", tier="T1")
    t1_digest = t1_store.put(PDF_BYTES)
    t1 = CountingT1()
    _doc, miss = _acquire_t1(t1_cache, t1_digest, t1)
    assert miss.info["stored"] is True and t1.calls == 1
    _doc2, hit = _acquire_t1(t1_cache, t1_digest, t1)
    assert hit.as_dict()["mode"] == "cache" and t1.calls == 1

    # --- T0 and T2 entries captured under the same versions. ---
    t0_cache, t0_store, _t0_repo = _cache(tmp_path / "t0", tier="T0")
    t0_digest = t0_store.put(PDF_BYTES)
    t0 = _CountingCleanT0()
    _acquire_t0(t0_cache, t0_digest, t0)
    assert t0.calls == 1

    t2_cache, t2_store, _t2_repo = _cache(tmp_path / "t2", tier="T2")
    t2_digest = t2_store.put(PDF_BYTES)
    t2_doc = _t2_doc()
    stored = t2_cache.store_parse(t2_digest, t2_doc, policy)
    assert stored.as_dict()["mode"] == "cache"
    doc, t2_hit = t2_cache.lookup(t2_digest, policy)
    assert doc is not None and t2_hit.as_dict()["mode"] == "cache"

    # --- Bump ONLY the T1 (docling) version. ---
    versions.map["docling"] = "2.0.0"

    # T1 misses cleanly and reconverts under the new key.
    _doc3, miss3 = _acquire_t1(t1_cache, t1_digest, t1)
    assert t1.calls == 2
    assert miss3.as_dict()["mode"] == "live"
    assert miss3.reason == MISS_NO_ENTRY
    assert t1_repo.count() == 2  # the new version stored its own entry

    # T0 still hits without invoking its parser.
    _doc4, hit4 = _acquire_t0(t0_cache, t0_digest, t0)
    assert hit4.as_dict()["mode"] == "cache" and t0.calls == 1

    # T2 still hits: its key pins the (unchanged) rapidocr fingerprint.
    doc5, hit5 = t2_cache.lookup(t2_digest, policy)
    assert doc5 is not None and hit5.as_dict()["mode"] == "cache"

    # Restoring the old version hits the original entry again.
    versions.map["docling"] = "1.0.0"
    _doc6, hit6 = _acquire_t1(t1_cache, t1_digest, t1)
    assert hit6.as_dict()["mode"] == "cache" and t1.calls == 2


def _pre_version_t1_digest(acquire) -> str:
    """The T1 policy digest as computed before tool versions were pinned."""
    projection: dict[str, object] = {}
    for name in ("tiers", "outline", "anomaly"):
        value = getattr(acquire, name, None)
        if value is not None:
            projection[name] = _plain(value)
    t1 = acquire.backends["T1"]
    projection["backends.T1"] = {
        key: _plain(getattr(t1, key, None)) for key in ("tool", "model", "granularity")
    }
    payload = json.dumps(projection, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_row_under_the_pre_version_key_misses_cleanly_and_reconverts(tmp_path, monkeypatch) -> None:
    """A row written before tool-version pinning is unreachable, never served
    and never an error: lookup misses, live conversion follows."""
    _pinned(monkeypatch)
    policy = _policy()
    cache, store, repo = _cache(tmp_path, tier="T1")
    digest = store.put(PDF_BYTES)

    # Seed exactly what an older build would have left behind.
    doc = report_doc()
    object_sha = store.put(serialize_parse(doc))
    old_digest = _pre_version_t1_digest(policy.acquire)
    assert old_digest != parse_policy_digest(policy.acquire, tier="T1")
    old_key = parse_key(digest, "T1", old_digest)
    repo.put(
        DocumentParsePut(
            key_digest=old_key,
            snapshot_sha256=digest,
            tier="T1",
            policy_digest=old_digest,
            schema_version=1,
            object_sha256=object_sha,
            pages=3,
            parser="docling",
            parser_version=doc.tool_version,
        )
    )

    # Lookup under the current (version-pinned) key: a clean miss.
    found, miss = cache.lookup(digest, policy)
    assert found is None
    assert miss.reason == MISS_NO_ENTRY

    # ...and the full acquire seam reconverts instead of crashing or serving it.
    t1 = CountingT1()
    live_doc, live_miss = _acquire_t1(cache, digest, t1)
    assert t1.calls == 1
    assert live_doc is not None and live_doc.tier == "T1"
    assert live_miss.as_dict()["mode"] == "live"
    assert live_miss.info["stored"] is True
