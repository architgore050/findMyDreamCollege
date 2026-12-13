"""T0 parse cache: the deterministic pdftext text-layer parse is replayable.

Offline: fake T0 documents, in-memory repo, real ``SnapshotStore`` on tmp_path.
T0 is a complete parse of the bytes (same key discipline as T1/T2), so the
second acquisition of the same snapshot must invoke no parser at all.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from test_w10_support import (
    PDF_BYTES,
    CountingT1,
    FakeParsesRepo,
    report_doc,
    t0_clean_doc,
)

from fmd.acquire.parse_cache import (
    CACHED_TIERS,
    MISS_NOT_PDF,
    ParseCache,
    acquire_document,
    parse_key,
    parse_policy_digest,
)
from fmd.acquire.tiers import AcquirePolicy
from fmd.config import load_registry
from fmd.store import SnapshotStore

REPO_CONFIG = Path(__file__).resolve().parents[3] / "config"


class CountingT0:
    """Fake T0 that returns a clean text layer (plans T0: no escalation)."""

    def __init__(self, doc_factory=t0_clean_doc) -> None:
        self.calls = 0
        self.doc_factory = doc_factory

    def __call__(self, data: bytes):
        self.calls += 1
        return self.doc_factory()


def _policy() -> AcquirePolicy:
    return AcquirePolicy.load(acquire=load_registry(REPO_CONFIG, env={}).acquire)


def _cache(tmp_path: Path, tier: str = "T0") -> tuple[ParseCache, SnapshotStore, FakeParsesRepo]:
    store = SnapshotStore(tmp_path / "snapshots")
    repo = FakeParsesRepo()
    return ParseCache(repo, store, tier=tier), store, repo


def _acquire(cache, digest, policy, *, t0, t1=None):
    return acquire_document(
        PDF_BYTES,
        content_type="application/pdf",
        policy=policy,
        t0_cache=cache,
        snapshot_sha256=digest,
        t0=t0,
        t1=t1 or CountingT1(),
    )


def test_t0_parse_is_stored_and_replayed_without_conversion(tmp_path) -> None:
    cache, store, repo = _cache(tmp_path)
    policy = _policy()
    digest = store.put(PDF_BYTES)
    t0 = CountingT0()

    doc, miss = _acquire(cache, digest, policy, t0=t0)
    assert doc is not None and doc.tier == "T0"
    assert miss.info["stored"] is True
    assert repo.count() == 1

    doc2, hit = _acquire(cache, digest, policy, t0=t0)
    assert t0.calls == 1, "a T0 cache hit must invoke no parser"
    assert hit.as_dict()["mode"] == "cache"
    assert doc2 is not None
    assert doc2.text == doc.text
    assert doc2.page_map == doc.page_map
    assert doc2.blocks == doc.blocks


def test_non_pdf_t0_parse_is_stored_and_replayed(tmp_path) -> None:
    """A text/HTML decode is a complete T0 parse too.

    Without it, a document converted in an acquisition window could never be
    extracted by the cache-only pass that follows: the work was thrown away.
    """
    cache, store, repo = _cache(tmp_path)
    policy = _policy()
    html = b"<html><body><h1>NAAC</h1><p>Grade A+</p></body></html>"
    digest = store.put(html)

    doc, miss = acquire_document(
        html,
        content_type="text/html; charset=utf-8",
        policy=policy,
        t0_cache=cache,
        snapshot_sha256=digest,
    )
    assert doc is not None and doc.tier == "T0"
    assert "NAAC" in doc.text and "<h1>" not in doc.text
    assert miss.info["stored"] is True
    assert repo.count() == 1

    doc2, hit = acquire_document(
        html,
        content_type="text/html; charset=utf-8",
        policy=policy,
        t0_cache=cache,
        snapshot_sha256=digest,
        allow_convert=False,
    )
    assert hit.as_dict()["mode"] == "cache"
    assert doc2 is not None and doc2.text == doc.text


def test_t0_policy_change_invalidates_and_reconverts(tmp_path) -> None:
    cache, store, _repo = _cache(tmp_path)
    digest = store.put(PDF_BYTES)
    t0 = CountingT0()
    _acquire(cache, digest, _policy(), t0=t0)

    # Outline thresholds shape canonical text, so they are in the T0 digest.
    copied = tmp_path / "config"
    shutil.copytree(REPO_CONFIG, copied)
    acquire_yaml = copied / "acquire.yaml"
    acquire_yaml.write_text(
        acquire_yaml.read_text(encoding="utf-8").replace(
            "heading_max_chars: 120", "heading_max_chars: 90"
        ),
        encoding="utf-8",
    )
    changed = AcquirePolicy.load(acquire=load_registry(copied, env={}).acquire)
    assert parse_policy_digest(changed.acquire, tier="T0") != parse_policy_digest(
        _policy().acquire, tier="T0"
    )
    _doc, miss = _acquire(cache, digest, changed, t0=t0)
    assert t0.calls == 2
    assert miss.as_dict()["mode"] == "live"


def test_t3_is_never_cached(tmp_path) -> None:
    """The human queue never yields a complete parse: nothing to cache."""
    assert "T3" not in CACHED_TIERS
    cache, _store, repo = _cache(tmp_path)
    t3 = replace(t0_clean_doc(), tier="T3", needs_review=True, review_reason="human_queue")
    refusal = cache.store_parse("a" * 64, t3, _policy())
    assert refusal.reason == MISS_NOT_PDF
    assert repo.count() == 0


def test_t0_cache_refuses_a_t1_parse(tmp_path) -> None:
    """Tier-scoped keys: a T1 parse must never land under the T0 key."""
    cache, _store, repo = _cache(tmp_path)
    refusal = cache.store_parse("b" * 64, report_doc(), _policy())
    assert refusal.reason == MISS_NOT_PDF
    assert "does not match cache tier" in (refusal.detail or "")
    assert repo.count() == 0


def test_t0_digest_covers_the_pdftext_backend_identity() -> None:
    acquire = _policy().acquire
    changed = acquire.model_copy(deep=True)
    changed.backends["T0"] = changed.backends["T0"].model_copy(update={"tool": "other-parser"})
    assert parse_policy_digest(changed, tier="T0") != parse_policy_digest(acquire, tier="T0")
    # Tier-scoped: a T0 backend change never invalidates T1 keys.
    assert parse_policy_digest(changed, tier="T1") == parse_policy_digest(acquire, tier="T1")


def test_t0_key_is_tier_scoped() -> None:
    digest = "c" * 64
    acquire = _policy().acquire
    assert parse_key(digest, "T0", parse_policy_digest(acquire, tier="T0")) != parse_key(
        digest, "T1", parse_policy_digest(acquire, tier="T1")
    )


@pytest.mark.parametrize("tier", ["T0", "T1", "T2"])
def test_cached_tiers_are_the_complete_parse_tiers(tier: str) -> None:
    assert tier in CACHED_TIERS
