"""Fee claims -> cost_items: complete tuples only, every refusal by reason.

A cost row is a sourced tuple (amount + currency + period, + academic year
when printed), never a number with an assumed unit. These tests pin the pure
planner and the write path with fake repos, so they run offline.
"""

from __future__ import annotations

from types import SimpleNamespace

from fmd.ingest.cost_items import (
    extraction_skip_counts,
    materialise_cost_items,
    outcome_reason,
    plan_cost_items,
    skip_counts,
)


def claim(
    claim_id: int,
    predicate: str,
    value,
    *,
    unit: str | None = None,
    period: str | None = None,
    academic_year: str | None = None,
    extraction_id: int = 1,
    entity_id: int = 10,
    status: str = "supported",
    method: str = "extracted",
    document_role: str = "evidence",
    superseded_by: int | None = None,
    verification_notes: dict | None = None,
    confidence: float = 0.9,
) -> dict:
    qualifier: dict = {}
    if period is not None:
        qualifier["period"] = period
    if academic_year is not None:
        qualifier["academic_year"] = academic_year
    return {
        "id": claim_id,
        "extraction_id": extraction_id,
        "entity_id": entity_id,
        "predicate": predicate,
        "value": value,
        "unit": unit,
        "qualifier": qualifier,
        "confidence": confidence,
        "observed_at": None,
        "method": method,
        "superseded_by": superseded_by,
        "quote": f"quote {claim_id}",
        "verification_status": status,
        "verification_notes": verification_notes,
        "document_role": document_role,
    }


PROGRAMMES = {
    10: [SimpleNamespace(id=1, name="B.Sc. MLT", normalised_name="b.sc. mlt")],
}


class FakeCosts:
    """Duck-typed CostItemsRepo over an in-memory row list."""

    def __init__(self) -> None:
        self.rows: list[SimpleNamespace] = []
        self._next_id = 1
        self.replace_calls = 0
        self.delete_calls = 0

    def list_for_source(self, source_claim_id: int) -> list[SimpleNamespace]:
        return [row for row in self.rows if row.source_claim_id == source_claim_id]

    def replace_for_source(self, source_claim_id: int, items) -> int:
        self.replace_calls += 1
        self.rows = [row for row in self.rows if row.source_claim_id != source_claim_id]
        for item in items:
            self.rows.append(SimpleNamespace(id=self._next_id, **item.model_dump()))
            self._next_id += 1
        return len(items)

    def delete_for_source(self, source_claim_id: int) -> int:
        self.delete_calls += 1
        before = len(self.rows)
        self.rows = [row for row in self.rows if row.source_claim_id != source_claim_id]
        return before - len(self.rows)


def _programmes(institution_id: int):
    return PROGRAMMES.get(institution_id, [])


# ---------------------------------------------------------------- complete tuple


def test_complete_fee_tuple_materialises_a_cost_item() -> None:
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR", period="per_year"),
        claim(2, "fee.academic_year", "2024-25"),
        claim(3, "fee.period", "per annum"),
        claim(4, "fee.currency", "rupees"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.skipped == ()
    assert plan.context_claims == 3
    assert len(plan.drafts) == 1
    draft = plan.drafts[0]
    assert draft.programme_id == 1
    assert (draft.category, draft.amount, draft.currency, draft.period) == (
        "tuition",
        85000,
        "INR",
        "per_year",
    )
    assert draft.source_claim_id == 1
    assert "academic_year=2024-25" in (draft.basis or "")


def test_academic_year_context_is_carried_when_the_amount_does_not_repeat_it() -> None:
    claims = [
        claim(1, "fee.hostel", 30000, unit="INR", period="per_month"),
        claim(2, "fee.academic_year", "2025-26"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert "academic_year=2025-26" in (plan.drafts[0].basis or "")


def test_complete_tuple_is_written_once_and_a_rerun_is_unchanged() -> None:
    costs = FakeCosts()
    claims = [claim(1, "fee.tuition", 85000, unit="INR", period="per_year")]

    first = materialise_cost_items(costs, claims, programmes_for=_programmes)
    second = materialise_cost_items(costs, claims, programmes_for=_programmes)

    assert (first.created, first.written) == (1, 1)
    assert (second.unchanged, second.written) == (1, 0)
    assert len(costs.rows) == 1
    assert costs.replace_calls == 1


# ---------------------------------------------------------------- partial tuple


def test_partial_tuple_is_not_materialised() -> None:
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR"),  # no period
        claim(2, "fee.hostel", 30000, period="per_year"),  # no currency
        claim(3, "fee.mess", None, unit="INR", period="per_year"),  # no amount
    ]

    costs = FakeCosts()
    result = materialise_cost_items(costs, claims, programmes_for=_programmes)

    assert result.entries == ()
    assert costs.rows == []
    assert skip_counts(result.skipped) == {
        "invalid_amount": 1,
        "missing_currency": 1,
        "missing_period": 1,
    }


def test_semester_fee_is_refused_instead_of_annualised() -> None:
    claims = [claim(1, "fee.tuition", 40000, unit="INR", period="per_semester")]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "period_not_representable.per_semester"


def test_printed_total_is_not_materialised_beside_its_components() -> None:
    claims = [claim(1, "fee.total_first_year", 150000, unit="INR", period="per_year")]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "aggregate_total_refused"


# ---------------------------------------------------------------- refusals + reasons


def test_rejected_claim_records_its_reason() -> None:
    claims = [
        claim(
            1,
            "fee.tuition",
            85000,
            unit="INR",
            period="per_year",
            status="rejected",
            verification_notes={"reason": "verifier_wrong_field_after_repair"},
        )
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "claim_rejected.verifier_wrong_field_after_repair"
    assert plan.skipped[0]["claim_id"] == 1


def test_superseded_and_modelled_claims_are_counted_not_materialised() -> None:
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR", period="per_year", superseded_by=9),
        claim(2, "fee.tuition", 90000, unit="INR", period="per_year", method="modelled"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert skip_counts(plan.skipped) == {"claim_modelled": 1, "claim_superseded": 1}


def test_a_fee_without_a_programme_is_refused_with_a_reason() -> None:
    claims = [claim(1, "fee.tuition", 85000, unit="INR", period="per_year", entity_id=99)]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "no_programme"


def test_several_programmes_make_one_amount_ambiguous() -> None:
    """One fee amount cannot be attributed to two programmes; it is refused."""
    claims = [claim(1, "fee.tuition", 85000, unit="INR", period="per_year")]
    two = [
        SimpleNamespace(id=1, name="B.Sc. MLT", normalised_name="b.sc. mlt"),
        SimpleNamespace(id=2, name="MBBS", normalised_name="mbbs"),
    ]

    plan = plan_cost_items(claims, programmes_for=lambda _: two)

    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "ambiguous_programme"


def test_a_claim_that_loses_its_support_has_its_row_removed() -> None:
    costs = FakeCosts()
    supported = [claim(1, "fee.tuition", 85000, unit="INR", period="per_year")]
    materialise_cost_items(costs, supported, programmes_for=_programmes)

    rejected = [
        claim(
            1,
            "fee.tuition",
            85000,
            unit="INR",
            period="per_year",
            status="rejected",
            verification_notes={"reason": "verifier_contradicted"},
        )
    ]
    result = materialise_cost_items(costs, rejected, programmes_for=_programmes)

    assert result.removed == 1
    assert costs.rows == []
    assert costs.delete_calls == 1


def test_extraction_outcomes_keep_the_stage_reason() -> None:
    assert outcome_reason("rejected", "missing_period: no period anywhere") == (
        "rejected.missing_period"
    )
    assert outcome_reason("ambiguous", "quote occurs twice") == "ambiguous"
    assert extraction_skip_counts(
        [
            {"outcome": "rejected", "detail": "unparseable_unit: no currency", "count": 3},
            {"outcome": "rejected", "detail": "unparseable_unit: another row", "count": 2},
            {"outcome": "ambiguous", "detail": "quote occurs twice", "count": 1},
        ]
    ) == {"ambiguous": 1, "rejected.unparseable_unit": 5}
