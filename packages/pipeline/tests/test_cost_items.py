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
    quote: str | None = None,
    programme_name: str | None = None,
    row_label: str | None = None,
) -> dict:
    qualifier: dict = {}
    if period is not None:
        qualifier["period"] = period
    if academic_year is not None:
        qualifier["academic_year"] = academic_year
    if programme_name is not None:
        qualifier["programme_name"] = programme_name
    if row_label is not None:
        qualifier["row"] = {"row_label": row_label}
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
        "quote": quote if quote is not None else f"quote {claim_id}",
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


def test_draft_method_copies_source_claim_method() -> None:
    """The cost row's method is its source claim's method, never hardcoded.

    Mirrors migration 0037's backfill (``method = source claim's method``)
    and the API fallback (row method, else source claim's): a derived
    amount claim yields a derived cost row, an extracted one an extracted
    row.
    """
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR", period="per_year", method="derived"),
        claim(2, "fee.hostel", 30000, unit="INR", period="per_year", method="extracted"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)
    by_claim = {draft.source_claim_id: draft for draft in plan.drafts}
    assert by_claim[1].method == "derived"
    assert by_claim[1].to_create().method == "derived"
    assert by_claim[2].method == "extracted"
    assert by_claim[2].to_create().method == "extracted"

    costs = FakeCosts()
    result = materialise_cost_items(costs, claims, programmes_for=_programmes)
    assert result.written == 2
    assert {row.source_claim_id: row.method for row in costs.rows} == {
        1: "derived",
        2: "extracted",
    }
    rerun = materialise_cost_items(costs, claims, programmes_for=_programmes)
    assert (rerun.unchanged, rerun.written) == (2, 0)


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
    # The counter code is stable; the printed period is evidence detail.
    assert plan.skipped[0]["reason"] == "period_not_representable"
    assert "per_semester" in plan.skipped[0]["detail"]


def test_printed_total_is_refused_beside_a_component() -> None:
    claims = [
        claim(1, "fee.tuition", 120000, unit="INR", period="per_year"),
        claim(2, "fee.total_first_year", 150000, unit="INR", period="per_year"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert [draft.predicate for draft in plan.drafts] == ["fee.tuition"]
    assert skip_counts(plan.skipped) == {"aggregate_total_refused": 1}


def test_a_lone_printed_total_materialises_under_its_aggregate_basis() -> None:
    """A total with no component is the only price evidence: keep it, named."""
    claims = [claim(1, "fee.total_first_year", 150000, unit="INR", period="per_year")]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert len(plan.drafts) == 1
    draft = plan.drafts[0]
    assert (draft.category, draft.amount, draft.predicate) == (
        "misc",
        150000,
        "fee.total_first_year",
    )
    assert "aggregate=total_first_year" in (draft.basis or "")


def test_conflicting_printed_totals_are_refused_not_picked() -> None:
    claims = [
        claim(1, "fee.total_first_year", 150000, unit="INR", period="per_year"),
        claim(2, "fee.total_first_year", 180000, unit="INR", period="per_year"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert skip_counts(plan.skipped) == {"aggregate_ambiguous": 2}


# ---------------------------------------------------------------- document pairing


def test_amount_without_its_own_period_borrows_the_document_period() -> None:
    """A table prints the period once; the amount claim records the join."""
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR"),
        claim(2, "fee.period", "per annum"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert len(plan.drafts) == 1
    draft = plan.drafts[0]
    assert (draft.amount, draft.period) == (85000, "per_year")
    assert "period_source=fee.period@document" in (draft.basis or "")


def test_two_document_periods_cannot_say_which_prices_the_amount() -> None:
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR"),
        claim(2, "fee.period", "per annum"),
        claim(3, "fee.period", "per semester"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert skip_counts(plan.skipped) == {"ambiguous_period_context": 1}


def test_amount_without_period_anywhere_still_refuses() -> None:
    claims = [claim(1, "fee.tuition", 85000, unit="INR")]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert skip_counts(plan.skipped) == {"missing_period": 1}


def test_amount_without_currency_borrows_the_document_currency() -> None:
    claims = [
        claim(1, "fee.tuition", 85000, period="per_year"),
        claim(2, "fee.currency", "rupees"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert len(plan.drafts) == 1
    assert plan.drafts[0].currency == "INR"
    assert "currency_source=fee.currency@document" in (plan.drafts[0].basis or "")


def test_amounts_in_another_document_do_not_lend_a_period() -> None:
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR", extraction_id=1),
        claim(2, "fee.period", "per annum", extraction_id=2),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert skip_counts(plan.skipped) == {"missing_period": 1}


# ---------------------------------------------------------------- institution scope


def test_institution_scoped_fee_without_a_programme_keeps_an_institution_row() -> None:
    claims = [
        claim(
            1,
            "fee.tuition",
            85000,
            unit="INR",
            period="per_year",
            entity_id=99,
            quote="Tuition fee for all programmes: INR 85000 per year",
        )
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert len(plan.drafts) == 1
    draft = plan.drafts[0]
    assert (draft.programme_id, draft.entity_id) == (None, 99)


def test_fee_without_a_programme_and_without_scope_wording_is_refused() -> None:
    claims = [claim(1, "fee.tuition", 85000, unit="INR", period="per_year", entity_id=99)]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    assert plan.drafts == ()
    assert skip_counts(plan.skipped) == {"no_programme": 1}


# ---------------------------------------------------------------- balance


def test_every_fee_claim_lands_in_exactly_one_bucket() -> None:
    claims = [
        claim(1, "fee.tuition", 85000, unit="INR", period="per_year"),
        claim(2, "fee.hostel", 30000, unit="INR"),  # missing period
        claim(3, "fee.period", "per annum"),
        claim(4, "fee.currency", "INR"),
        claim(5, "exam.fee", 800, unit="INR", period="one_time"),
        claim(6, "fee.tuition", 90000, unit="INR", period="per_year", superseded_by=1),
        claim(7, "fee.total_first_year", 150000, unit="INR", period="per_year"),
    ]

    plan = plan_cost_items(claims, programmes_for=_programmes)

    drafted = {draft.source_claim_id for draft in plan.drafts}
    skipped = [item["claim_id"] for item in plan.skipped]
    assert plan.claims == plan.context_claims + len(plan.skipped) + plan.claimed
    assert plan.claimed == len(drafted) == 2
    assert len(skipped) == len(set(skipped))
    assert not (drafted & set(skipped))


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
    # Code only in the reason; the verifier's reason rides in the detail.
    assert plan.skipped[0]["reason"] == "claim_rejected"
    assert plan.skipped[0]["detail"] == "verifier_wrong_field_after_repair"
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


def test_tuple_defect_wins_over_attribution_reasons() -> None:
    """Precedence pinned: amount/currency/period before attribution.

    A per-semester fee at an institution with no programme reports
    period_not_representable, never masked behind no_programme; likewise a
    currency-less fee at a multi-programme institution reports its own defect.
    """
    semester = [
        claim(
            1,
            "fee.tuition",
            40000,
            unit="INR",
            period="per_semester",
            entity_id=99,
        )
    ]
    plan = plan_cost_items(semester, programmes_for=lambda _: [])
    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "period_not_representable"
    assert "per_semester" in plan.skipped[0]["detail"]

    two = [
        SimpleNamespace(id=1, name="B.Sc. MLT", normalised_name="bsc mlt"),
        SimpleNamespace(id=2, name="MBBS", normalised_name="mbbs"),
    ]
    no_currency = [claim(1, "fee.tuition", 85000, period="per_year")]
    plan = plan_cost_items(no_currency, programmes_for=lambda _: two)
    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "missing_currency"


_FOUR_PROGRAMMES = [
    SimpleNamespace(id=11, name="B.Sc. Nursing", normalised_name="b sc nursing"),
    SimpleNamespace(
        id=12, name="Bachelor of Medical Laboratory Science", normalised_name="bsc mls"
    ),
    SimpleNamespace(id=13, name="MBBS", normalised_name="mbbs"),
    SimpleNamespace(id=14, name="B.Sc. Microbiology", normalised_name="b sc microbiology"),
]


def test_named_programme_in_quote_attaches_to_the_matching_row() -> None:
    """2250 shape: the quote literally names one of four programmes."""
    claims = [
        claim(
            1,
            "fee.tuition",
            85000,
            unit="INR",
            period="per_year",
            quote="Fee for Bachelor of Medical Laboratory Science: INR 85000 per year",
        )
    ]
    plan = plan_cost_items(claims, programmes_for=lambda _: _FOUR_PROGRAMMES)
    assert len(plan.drafts) == 1
    draft = plan.drafts[0]
    assert draft.programme_id == 12
    assert draft.source_claim_id == 1
    assert "programme_named=bsc mls" in (draft.basis or "")


_GLUED_PROGRAMMES = [
    SimpleNamespace(id=11, name="B.Sc. Nursing", normalised_name="b sc nursing"),
    SimpleNamespace(
        id=21,
        name="Bachelorof Medical Laboratory Science",
        normalised_name="bachelorof medical laboratory science",
    ),
    SimpleNamespace(id=13, name="MBBS", normalised_name="mbbs"),
    SimpleNamespace(id=14, name="B.Sc. Microbiology", normalised_name="b sc microbiology"),
]


def test_glued_token_quote_attaches_to_the_matching_row() -> None:
    """2250 shape: the source name print glues ``Bachelorof`` while the fee
    quote prints ``Bachelor of`` — joined-token equality attaches (still the
    unique candidate, still ``programme_named`` basis, never fuzzy)."""
    claims = [
        claim(
            1,
            "fee.tuition",
            2000,
            unit="INR",
            period="per_year",
            quote="Bachelor of Medical Laboratory Science + 2,000.00 per year",
        )
    ]
    plan = plan_cost_items(claims, programmes_for=lambda _: _GLUED_PROGRAMMES)
    assert len(plan.drafts) == 1
    draft = plan.drafts[0]
    assert draft.programme_id == 21
    assert draft.source_claim_id == 1
    assert "programme_named=bachelorof medical laboratory science" in (draft.basis or "")


def test_glued_token_match_stays_ambiguous_with_two_joined_candidates() -> None:
    """Two rows whose joined forms both match the quote refuse: joined
    equality never picks between candidates (unique-candidate rule)."""
    candidates = [
        *_GLUED_PROGRAMMES,
        SimpleNamespace(
            id=22,
            name="Bachelor of Medical Laboratory Science",
            normalised_name="bsc mls",
        ),
    ]
    claims = [
        claim(
            1,
            "fee.tuition",
            2000,
            unit="INR",
            period="per_year",
            quote="Bachelor of Medical Laboratory Science + 2,000.00 per year",
        )
    ]
    plan = plan_cost_items(claims, programmes_for=lambda _: candidates)
    assert plan.drafts == ()
    assert plan.skipped[0]["reason"] == "ambiguous_programme"


def test_named_programme_in_row_label_attaches_to_the_matching_row() -> None:
    claims = [
        claim(
            1,
            "fee.tuition",
            85000,
            unit="INR",
            period="per_year",
            row_label="Bachelor of Medical Laboratory Science",
        )
    ]
    plan = plan_cost_items(claims, programmes_for=lambda _: _FOUR_PROGRAMMES)
    assert len(plan.drafts) == 1
    assert plan.drafts[0].programme_id == 12
    assert plan.drafts[0].source_claim_id == 1


def test_unnamed_or_fuzzy_fee_stays_ambiguous_with_several_programmes() -> None:
    """No exact name (or only a partial phrase) never attaches."""
    for quote in (
        "Tuition fee: INR 85000 per year",
        "Medical Laboratory fee: INR 85000 per year",
    ):
        claims = [claim(1, "fee.tuition", 85000, unit="INR", period="per_year", quote=quote)]
        plan = plan_cost_items(claims, programmes_for=lambda _: _FOUR_PROGRAMMES)
        assert plan.drafts == (), quote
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
