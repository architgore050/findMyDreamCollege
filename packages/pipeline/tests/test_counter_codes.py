"""Counter keys are stable short codes — never prose (drained13ad P3-4).

Stage counts are the logging-quality signal, and they were embedding whole
paragraphs: ``cost_item_skipped.claim_rejected.The expected type is
'money+period', which requires both a printed currency and a printed period
...`` and ``needs_review_reason:page 106: page_truncated — measured 0,
threshold 80 ...``. These tests pin the one code vocabulary at every layer
that produces a counter key — the anomaly report's reasons, the cost-item
skip reasons, the extraction-outcome reasons, and the ledger boundary —
and that collapsing prose buckets to codes never loses a count.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from fmd.acquire.guards import AnomalyReport, GuardTrip
from fmd.ingest.cost_items import extraction_skip_counts, plan_cost_items, skip_counts
from fmd.orchestrate.ledger import MAX_COUNTER_KEY_LENGTH, RunSummary, counter_code

#: The two evidence keys from the drained13ad deep analysis, verbatim shapes.
EVIDENCE_COST_KEY = (
    "cost_item_skipped.claim_rejected.The expected type is 'money+period', "
    "which requires both a printed currency and a printed period to price "
    "the amount; refusing to guess either component"
)
EVIDENCE_PAGE_KEY = (
    "needs_review_reason:page 106: page_truncated — measured 0, threshold 80 "
    "(page carries almost no kept text: detector boxes were dropped or the "
    "tail of the document is empty)"
)


def _summary() -> RunSummary:
    return RunSummary(
        run_id="test-counter-codes",
        stage="acquire",
        started_at=datetime(2026, 12, 28, tzinfo=UTC),
    )


def _assert_code_keys(counts: dict[str, int]) -> None:
    for key in counts:
        assert " " not in key, key
        assert len(key) <= MAX_COUNTER_KEY_LENGTH, key
        assert counter_code(key) == key, key


def test_counter_code_repairs_the_evidence_keys() -> None:
    assert counter_code(EVIDENCE_COST_KEY) == "cost_item_skipped.claim_rejected"
    assert counter_code(EVIDENCE_PAGE_KEY) == "needs_review_reason:page_truncated"
    assert (
        counter_code(
            "needs_review_reason:page 3 block 1: repetition_loop — measured 71, "
            "threshold 3 (repeated unit 71x covering 1.00 of the block)"
        )
        == "needs_review_reason:repetition_loop"
    )


def test_counter_code_passes_well_formed_keys_through_unchanged() -> None:
    for key in (
        "parsed",
        "plan.phase_b.blocked.entity_undetected",
        "not_cached:not_pdf",
        "t3_reason:tier_escalation",
        "fetch_failed.http_404",
        "role.evidence",
        "fee_extraction_skipped.rejected.missing_period",
        "legacy_font_probe:legacy_font_only",
        "quarantined_guard:page_truncated",
    ):
        assert counter_code(key) == key


def test_bump_records_only_codes_and_totals_still_balance() -> None:
    summary = _summary()
    summary.bump(EVIDENCE_COST_KEY, 2)
    summary.bump(
        "cost_item_skipped.claim_rejected.The span prints a bare number with "
        "no currency anywhere near it, so it cannot be priced",
        1,
    )
    summary.bump(EVIDENCE_PAGE_KEY, 1)
    summary.bump(EVIDENCE_PAGE_KEY.replace("page 106", "page 107"), 1)
    summary.bump("needs_review", 2)

    _assert_code_keys(summary.counts)
    assert summary.counts["cost_item_skipped.claim_rejected"] == 3
    assert summary.counts["needs_review_reason:page_truncated"] == 2
    # Collapsing prose to codes renames buckets; it never drops a count.
    assert sum(summary.counts.values()) == 7


def test_anomaly_report_reasons_are_guard_codes_not_prose() -> None:
    trips = (
        GuardTrip(
            guard="page_truncated",
            measured=0,
            threshold=80,
            granularity="page",
            reason=(
                "page 106: page_truncated — measured 0, threshold 80 "
                "(page carries almost no kept text)"
            ),
            page_no=106,
        ),
        GuardTrip(
            guard="page_truncated",
            measured=0,
            threshold=80,
            granularity="page",
            reason=(
                "page 107: page_truncated — measured 0, threshold 80 "
                "(page carries almost no kept text)"
            ),
            page_no=107,
        ),
        GuardTrip(
            guard="repetition_loop",
            measured=71,
            threshold=3,
            granularity="block",
            reason="page 3 block 1: repetition_loop — measured 71, threshold 3",
            page_no=3,
            block_index=1,
        ),
    )

    report = AnomalyReport(page_trips=trips)

    # Codes only, de-duplicated in trip order...
    assert report.reasons == ("page_truncated", "repetition_loop")
    # ...while the prose stays on the trips for the outcome record.
    assert "page 106" in report.trips[0].reason

    summary = _summary()
    for reason in report.reasons:
        summary.bump(f"needs_review_reason:{reason}")
    _assert_code_keys(summary.counts)
    assert summary.counts == {
        "needs_review_reason:page_truncated": 1,
        "needs_review_reason:repetition_loop": 1,
    }


def _claim(claim_id: int, **overrides: object) -> dict:
    claim: dict = {
        "id": claim_id,
        "extraction_id": 1,
        "entity_id": 10,
        "predicate": "fee.tuition",
        "value": 85000,
        "unit": "INR",
        "qualifier": {"period": "per_year"},
        "confidence": 0.9,
        "observed_at": None,
        "method": "extracted",
        "superseded_by": None,
        "quote": f"quote {claim_id}",
        "verification_status": "supported",
        "verification_notes": None,
        "document_role": "evidence",
    }
    claim.update(overrides)
    return claim


def _programmes(institution_id: int):
    if institution_id == 10:
        return [SimpleNamespace(id=1)]
    return []


def test_cost_item_skip_reasons_are_codes_and_counts_balance() -> None:
    prose = (
        "The expected type is 'money+period', which requires both a printed "
        "currency and a printed period; the span prices neither"
    )
    claims = [
        _claim(
            1,
            verification_status="rejected",
            verification_notes={"reason": prose},
        ),
        _claim(2, qualifier={"period": "per_semester"}, value=40000),
        _claim(3, qualifier={}),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)
    counts = skip_counts(plan.skipped)

    assert counts == {
        "claim_rejected": 1,
        "missing_period": 1,
        "period_not_representable": 1,
    }
    # Every examined claim is still accounted for exactly once.
    assert sum(counts.values()) == len(plan.skipped) == plan.claims
    _assert_code_keys(counts)

    # The prose is not lost: it rides in the skip record's detail.
    rejected = next(item for item in plan.skipped if item["reason"] == "claim_rejected")
    assert rejected["detail"] == prose
    semester = next(item for item in plan.skipped if item["reason"] == "period_not_representable")
    assert "per_semester" in semester["detail"]

    # The stage-summary shape (cli.py) therefore records codes only.
    summary = _summary()
    summary.bump("cost_item_skipped", sum(counts.values()))
    for reason, count in counts.items():
        summary.bump(f"cost_item_skipped.{reason}", count)
    _assert_code_keys(summary.counts)
    assert summary.counts["cost_item_skipped"] == 3


def test_extraction_skip_counts_collapse_prose_details_to_codes() -> None:
    items = [
        {"outcome": "rejected", "detail": "missing_period: no period anywhere", "count": 2},
        {
            "outcome": "rejected",
            "detail": (
                "The expected type is 'money+period', which requires both a "
                "printed currency and a printed period"
            ),
            "count": 3,
        },
        {"outcome": "ambiguous", "detail": "quote occurs twice in the text", "count": 1},
    ]

    counts = extraction_skip_counts(items)

    assert counts == {"ambiguous": 1, "rejected": 3, "rejected.missing_period": 2}
    assert sum(counts.values()) == sum(int(item["count"]) for item in items)
    _assert_code_keys(counts)
