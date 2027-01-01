"""``RunSummary.effective`` / ``zero_effective_work`` are per-stage, never crawl-only.

Regression for the phase-3 batched extract run
``48a23a0ae7894a1fa1cbe02fde3d67f1``: 5 documents extracted and 6 claims
verified, yet the summary reported ``effective=0`` and
``zero_effective_work=true`` because ``effective`` only summed crawl fetch keys.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from fmd.orchestrate.ledger import RunSummary

#: The counts the phase-3 run recorded (docs 5, claims 6, verified 6).
PHASE3_EXTRACT_COUNTS = {
    "cache_hits": 2,
    "cache_store_skipped": 3,
    "claims": 6,
    "converted": 3,
    "cycles": 1,
    "extracted": 5,
    "llm_calls": 11,
    "not_applicable": 76,
    "not_cached:not_pdf": 3,
    "pages": 5,
    "pages_converted": 5,
    "parsed": 8,
    "rejected_claims": 4,
    "selected": 3,
    "unknown": 36,
    "unplanned": 246,
    "unverified": 0,
    "verification_rejected": 0,
    "verified": 6,
    "verifier_calls": 6,
    "verifier_repairs": 0,
}


def _summary(stage: str, counts: dict[str, int], **metadata: object) -> RunSummary:
    summary = RunSummary(
        run_id=f"test-{stage}",
        stage=stage,
        started_at=datetime(2026, 12, 7, tzinfo=UTC),
        metadata=dict(metadata),
    )
    for key, value in counts.items():
        summary.bump(key, value)
    return summary


@pytest.mark.parametrize("stage", ["extract", "extract_batched"])
def test_phase3_extract_run_is_not_zero_effective_work(stage: str) -> None:
    summary = _summary(stage, PHASE3_EXTRACT_COUNTS)

    # Extracted documents are the work unit, not crawl fetch keys.
    assert summary.effective == 5
    assert summary.zero_effective_work is False
    payload = json.loads(summary.as_json())
    assert payload["effective"] == 5
    assert payload["zero_effective_work"] is False
    assert payload["counts"]["claims"] == 6


def test_extract_that_extracted_nothing_is_zero_effective_work() -> None:
    summary = _summary("extract_batched", {"abstained": 3, "unplanned": 10})

    assert summary.effective == 0
    assert summary.zero_effective_work is True


def test_extract_bookkeeping_is_not_work() -> None:
    """A queue-only extract (planned/selected, nothing extracted) is a no-op."""
    summary = _summary("extract_batched", {"planned": 5, "selected": 5, "skipped": 5})

    assert summary.effective == 0
    assert summary.zero_effective_work is True


def test_crawl_effective_counts_each_distinct_page_that_preserves_evidence_once() -> None:
    """A stored or revalidated page counts once; fetch/dedupe/reject never count.

    ``fetched`` is the same page as ``stored``/``deduped``: summing both
    double-counts one page (v11: attempted=30 fetched=29 stored=28 reported
    effective=58). Only ``stored`` (new snapshot) and ``not_modified``
    (conditional revalidation of an existing snapshot) preserve usable
    evidence; a duplicate adds none.
    """
    recrawl = _summary("crawl", {"planned": 1, "enqueued": 1, "already_done": 1, "no_due": 1})
    assert recrawl.effective == 0
    assert recrawl.zero_effective_work is True

    one_page = _summary("crawl", {"attempted": 1, "fetched": 1, "stored": 1})
    assert one_page.effective == 1
    assert one_page.zero_effective_work is False
    assert json.loads(one_page.as_json())["effective"] == 1

    # The e2e-small-v11 shape: 30 attempts, 29 fetched, 28 stored, 1 deduped.
    e2e = _summary(
        "crawl",
        {"attempted": 30, "fetched": 29, "stored": 28, "deduped": 1, "rejected": 0},
    )
    assert e2e.effective == 28 <= e2e.counts["stored"]


def test_crawl_404_only_reports_zero_effective_work() -> None:
    """404/410 rejections are terminal outcomes with no usable evidence."""
    terminal = _summary("crawl", {"attempted": 1, "fetched": 0, "stored": 0, "rejected": 1})

    assert terminal.effective == 0
    assert terminal.zero_effective_work is True
    assert json.loads(terminal.as_json())["effective"] == 0


def test_crawl_dedupe_and_bookkeeping_are_not_effective_work() -> None:
    """Duplicates, abstentions, failures and planning never make a run green."""
    dedupe_only = _summary(
        "crawl",
        {
            "planned": 2,
            "enqueued": 2,
            "attempted": 2,
            "fetched": 2,
            "deduped": 2,
            "abstained": 1,
            "failed": 1,
            "deferred_by_cap": 5,
        },
    )
    assert dedupe_only.effective == 0
    assert dedupe_only.zero_effective_work is True

    revalidated = _summary("crawl", {"attempted": 4, "fetched": 3, "not_modified": 3, "deduped": 1})
    assert revalidated.effective == 3
    assert revalidated.zero_effective_work is False


def test_planning_pass_counts_extractable_decisions_not_fetches() -> None:
    """`planned` is the extractable decision: a deferral has its own counter."""
    summary = _summary(
        "crawl",
        {"planned": 1, "linked": 1, "awaiting_text": 1},
        stage_detail="planning_pass",
    )

    assert summary.effective == 1
    assert summary.zero_effective_work is False

    abstained_only = _summary(
        "crawl",
        {"still_abstained": 2},
        stage_detail="planning_pass",
    )
    assert abstained_only.effective == 0
    assert abstained_only.zero_effective_work is True


@pytest.mark.parametrize(
    ("stage", "counts", "expected"),
    [
        ("acquire", {"selected": 2, "parsed": 2}, 2),
        ("verify", {"considered": 3, "verified": 3, "verifier_calls": 3}, 3),
        ("programmes", {"claims": 5, "programmes": 2, "written": 2}, 2),
        # An idempotent rerun evaluated 4 programmes and skipped all 4: real work.
        ("score", {"programmes": 4, "written": 0, "skipped": 4}, 4),
        ("ingest", {"records": 5, "domains_queued": 5}, 5),
    ],
)
def test_each_stage_uses_its_own_work_counter(
    stage: str, counts: dict[str, int], expected: int
) -> None:
    summary = _summary(stage, counts)

    assert summary.effective == expected
    assert summary.zero_effective_work is False


@pytest.mark.parametrize(
    ("stage", "key"),
    [
        ("acquire", "parsed"),
        ("extract", "extracted"),
        ("gapfill", "gaps_processed"),
        ("verify", "verified"),
        ("score", "programmes"),
    ],
)
def test_summary_emits_an_explicit_zero_for_an_unrecorded_work_counter(
    stage: str, key: str
) -> None:
    """An omitted counter is UNKNOWN to the gates; a zero must be explicit."""
    summary = _summary(stage, {})

    payload = json.loads(summary.as_json())

    assert payload["counts"][key] == 0


def test_unknown_stage_is_unknown_not_zero() -> None:
    """A stage with no work definition is UNKNOWN, never a fabricated no-op."""
    summary = _summary("some_future_stage", {"things": 3})

    assert summary.effective is None
    assert summary.zero_effective_work is False
    payload = json.loads(summary.as_json())
    assert payload["effective"] is None
    assert payload["zero_effective_work"] is False
