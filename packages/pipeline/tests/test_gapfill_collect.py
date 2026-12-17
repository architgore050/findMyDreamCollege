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
