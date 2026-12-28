"""Gap collection from extraction outcomes (offline, no DB)."""

from __future__ import annotations

from typing import Any

from fmd.gapfill.collect import collect_gaps, gaps_from_extraction


def _row(extraction_id: int = 10, **overrides: Any) -> dict[str, Any]:
    outcomes = [
        {
            "field": "naac_grade",
            "predicate": "accreditation.naac_grade",
            "outcome": "resolved",
            "quote": "A+",
            "window": 0,
        },
        {
            "field": "naac_grade",
            "predicate": "accreditation.naac_grade",
            "outcome": "abstained",
            "abstain": {"reason_code": "not_in_source", "reason_text": "not printed"},
            "window": 1,
        },
        {
            "field": "fee",
            "predicate": "fee.tuition",
            "outcome": "abstained",
            "abstain": {"reason_code": "not_requested"},
            "window": 0,
        },
        {
            "field": "seats",
            "predicate": "admissions.seats",
            "outcome": "unresolved",
            "detail": "no seat table",
            "window": 0,
            "char_start": 100,
            "char_end": 120,
        },
    ]
    row = {
        "snapshot_id": 1,
        "extraction_id": extraction_id,
        "document_id": 2,
        "entity_id": 3,
        "entity_name": "Example College",
        "url": "https://example.ac.in/naac.pdf",
        "domain": "example.ac.in",
        "kind": "naac_grade_sheet",
        "structure_json": {"family": "accreditation", "outcomes": outcomes},
    }
    row.update(overrides)
    return row


def test_resolved_fields_are_not_gaps_and_repeated_fields_collapse() -> None:
    gaps = gaps_from_extraction(_row(), outcomes=["abstained", "unresolved"])

    assert [gap.field for gap in gaps] == ["fee", "seats"]
    fee = gaps[0]
    assert fee.reason_code == "not_requested"
    seats = gaps[1]
    assert seats.reason_code is None
    assert seats.reason_text == "no seat table"
    assert (seats.char_start, seats.char_end) == (100, 120)
    assert seats.family == "accreditation"
    assert seats.entity_name == "Example College"


def test_skip_reason_codes_are_honoured() -> None:
    gaps = gaps_from_extraction(
        _row(), outcomes=["abstained", "unresolved"], skip_reason_codes=["not_requested"]
    )

    assert [gap.field for gap in gaps] == ["seats"]


def test_an_image_only_fee_table_is_a_gapfill_gap() -> None:
    """A fee table the text layer could not read is a gap, not a terminal skip.

    The existing gap-fill collector already covers the fee family: an
    unreadable (image-only) table is ``unresolved``/``not_visible`` and can earn
    a focused re-extraction, while a read document that simply does not print
    the fee stays terminal (``not_in_source``).
    """
    row = _row(
        structure_json={
            "family": "fee_structure",
            "outcomes": [
                {
                    "field": "tuition_amount",
                    "predicate": "fee.tuition",
                    "outcome": "unresolved",
                    "detail": "the fee table is an image",
                    "window": 0,
                },
                {
                    "field": "hostel_amount",
                    "predicate": "fee.hostel",
                    "outcome": "abstained",
                    "abstain": {"reason_code": "not_visible", "reason_text": "scanned table"},
                    "window": 0,
                },
                {
                    "field": "mess_amount",
                    "predicate": "fee.mess",
                    "outcome": "abstained",
                    "abstain": {"reason_code": "not_in_source"},
                    "window": 0,
                },
            ],
        }
    )

    gaps = gaps_from_extraction(
        row,
        outcomes=["abstained", "unresolved"],
        skip_reason_codes=["not_requested", "not_in_source"],
    )

    assert [gap.predicate for gap in gaps] == ["fee.tuition", "fee.hostel"]
    assert gaps[1].reason_code == "not_visible"


def test_terminal_reason_codes_are_dropped_but_real_source_gaps_stay() -> None:
    """not_requested/not_in_source are terminal; not_visible is still a gap."""
    outcomes = [
        {
            "field": "naac_grade",
            "outcome": "abstained",
            "abstain": {"reason_code": "not_in_source"},
        },
        {"field": "fee", "outcome": "abstained", "abstain": {"reason_code": "not_requested"}},
        {"field": "seats", "outcome": "abstained", "abstain": {"reason_code": "not_visible"}},
        {"field": "placement", "outcome": "unresolved"},
    ]
    row = _row(structure_json={"family": "accreditation", "outcomes": outcomes})

    gaps = gaps_from_extraction(
        row,
        outcomes=["abstained", "unresolved"],
        skip_reason_codes=["not_requested", "not_in_source"],
    )

    assert [gap.field for gap in gaps] == ["seats", "placement"]


def test_outcome_kinds_are_registry_driven() -> None:
    assert [gap.field for gap in gaps_from_extraction(_row(), outcomes=["unresolved"])] == ["seats"]


def test_extraction_without_a_family_or_outcomes_is_not_a_gap() -> None:
    assert gaps_from_extraction(_row(structure_json={"outcomes": []}), outcomes=["abstained"]) == []
    assert (
        gaps_from_extraction(
            _row(structure_json={"outcomes": [{"field": "x", "outcome": "abstained"}]}),
            outcomes=["abstained"],
        )
        == []
    )


def test_gap_id_is_stable_and_distinct_per_field() -> None:
    first = gaps_from_extraction(_row(), outcomes=["abstained", "unresolved"])
    second = gaps_from_extraction(_row(), outcomes=["abstained", "unresolved"])

    assert [gap.gap_id for gap in first] == [gap.gap_id for gap in second]
    assert len({gap.gap_id for gap in first}) == len(first)


def test_collect_gaps_is_newest_first_and_bounded() -> None:
    old = _row(extraction_id=1)
    new = _row(extraction_id=2)

    gaps = collect_gaps([old, new], limit=2, outcomes=["abstained", "unresolved"])

    assert [gap.extraction_id for gap in gaps] == [2, 2]
    assert len(collect_gaps([old, new], limit=0, outcomes=["abstained"])) == 0


def test_excluded_pairs_are_not_collected_and_do_not_consume_the_limit() -> None:
    """A terminal (snapshot, field) pair is skipped before the limit applies.

    The exhausted pair must not hide the live gap behind it: with limit=1 the
    collector still returns ``seats``, not an empty run.
    """
    row = _row()

    assert [
        gap.field for gap in collect_gaps([row], limit=1, outcomes=["abstained", "unresolved"])
    ] == ["fee"]
    assert [
        gap.field
        for gap in collect_gaps(
            [row],
            limit=1,
            outcomes=["abstained", "unresolved"],
            excluded={(1, "fee")},
        )
    ] == ["seats"]
    assert (
        collect_gaps(
            [row],
            limit=5,
            outcomes=["abstained", "unresolved"],
            excluded={(1, "fee"), (1, "seats")},
        )
        == []
    )


def test_due_cooldown_pair_is_collected_first_once_and_flagged() -> None:
    """An elapsed cooldown requeues ahead of normal gaps, exactly once.

    The due pair sits in the older extraction behind newer normal gaps: with
    limit=1 only the newest-first scan would have taken the normal gap, so
    deterministic requeue means the due pair wins the single slot.
    """
    old = _row(extraction_id=1, snapshot_id=1)
    new = _row(extraction_id=2, snapshot_id=2)

    gaps = collect_gaps(
        [old, new],
        limit=1,
        outcomes=["abstained", "unresolved"],
        due={(1, "seats")},
    )

    assert [(gap.snapshot_id, gap.field, gap.cooldown_due) for gap in gaps] == [(1, "seats", True)]

    gaps = collect_gaps(
        [old, new],
        limit=5,
        outcomes=["abstained", "unresolved"],
        due={(1, "seats")},
    )

    assert gaps[0].field == "seats" and gaps[0].cooldown_due is True
    assert [(gap.snapshot_id, gap.field) for gap in gaps].count((1, "seats")) == 1
    # Normal gaps are unaffected apart from following the due pair.
    assert [gap.cooldown_due for gap in gaps[1:]] == [False] * (len(gaps) - 1)
    assert {(gap.snapshot_id, gap.field) for gap in gaps} == {
        (1, "fee"),
        (1, "seats"),
        (2, "fee"),
        (2, "seats"),
    }


def test_not_yet_due_and_excluded_pairs_win_over_due() -> None:
    """Pending/failed/not-yet-due exclusions are untouched by the due path."""
    row = _row()

    gaps = collect_gaps(
        [row],
        limit=5,
        outcomes=["abstained", "unresolved"],
        excluded={(1, "seats")},
    )
    assert [gap.field for gap in gaps] == ["fee"]

    # Excluded still wins even if a caller also marks the pair due.
    gaps = collect_gaps(
        [row],
        limit=5,
        outcomes=["abstained", "unresolved"],
        excluded={(1, "seats")},
        due={(1, "seats"), (1, "fee")},
    )
    assert [(gap.field, gap.cooldown_due) for gap in gaps] == [("fee", True)]


def test_an_ambiguous_rejection_is_a_gap_only_when_configured() -> None:
    outcomes = [
        {
            "field": "tuition_amount",
            "predicate": "fee.tuition",
            "outcome": "ambiguous",
            "detail": "quote matches more than one normalised occurrence",
            "window": 3,
        }
    ]
    row = _row(structure_json={"family": "fee_structure", "outcomes": outcomes})

    assert gaps_from_extraction(row, outcomes=["abstained", "unresolved"]) == []

    gaps = gaps_from_extraction(row, outcomes=["abstained", "unresolved", "ambiguous"])
    assert [gap.field for gap in gaps] == ["tuition_amount"]
    assert gaps[0].predicate == "fee.tuition"
    assert gaps[0].outcome == "ambiguous"
    assert gaps[0].window == 3
    assert gaps[0].reason_code is None
    assert "normalised occurrence" in (gaps[0].reason_text or "")
