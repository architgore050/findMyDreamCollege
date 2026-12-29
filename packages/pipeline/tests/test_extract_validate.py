"""Quote-first validation: deterministic spans, derived values, semantic guards."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fmd.acquire.canonical import TextBlock, build_canonical, outline_to_sections
from fmd.acquire.types import PageSpan
from fmd.extract.schemas import (
    FAMILIES,
    Accreditation,
    Curriculum,
    ExtractedField,
    FeeStructure,
    PlacementReport,
    SeatMatrix,
)
from fmd.extract.validate import (
    Bands,
    Rejection,
    parse_number,
    resolve_quote,
    validate_document,
)

TEXT = (
    "BSc Medical Laboratory Technology\n"
    "Placement Report 2024-25\n"
    "Eligible students: 120\n"
    "Students placed: 96\n"
    "Placement rate: 80%\n"
    "Median salary: INR 420000 per annum\n"
    "Internships are included in the placement count.\n"
)
OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)


def field(
    quote: str | None, *, confidence: float | None = 0.9, context: str | None = None
) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=confidence, context=context)


def placement(**overrides) -> PlacementReport:
    values = {
        "cohort_year": field("2024-25"),
        "eligible_count": field("Eligible students: 120"),
        "placed_count": field("Students placed: 96"),
        "placement_rate": field("Placement rate: 80%"),
        "median_salary": field("Median salary: INR 420000 per annum"),
        "highest_package": None,
        "internship_counted_as_employment": None,
        "outcome_basis": None,
    }
    values.update(overrides)
    return PlacementReport(**values)


def validate(document, text: str = TEXT):
    return validate_document(
        document,
        text,
        extraction_id=7,
        entity_id=11,
        observed_at=OBSERVED,
    )


def outcome_for(result, name: str):
    return next(item for item in result.outcomes if item.field == name)


# ------------------------------------------------------------------ exact resolution


def test_valid_document_derives_values_and_spans_from_quotes() -> None:
    result = validate(
        placement(outcome_basis=field("Internships are included in the placement count."))
    )

    assert result.rejections == []
    predicates = {claim.predicate for claim in result.claims}
    assert predicates == {
        "placement.cohort_year",
        "placement.eligible_count",
        "placement.placed_count",
        "placement.rate",
        "salary.median",
        "placement.basis",
    }
    rate = next(claim for claim in result.claims if claim.predicate == "placement.rate")
    assert rate.value == pytest.approx(0.8)
    assert rate.unit == "ratio"
    assert rate.qualifier["denominator"] == 120
    salary = next(claim for claim in result.claims if claim.predicate == "salary.median")
    assert salary.value == 420000
    assert salary.unit == "INR"
    assert salary.qualifier["period"] == "per_year"
    assert salary.qualifier["as_of"] == "2026-11-16"
    for claim in result.claims:
        assert TEXT[claim.char_start : claim.char_end] == claim.quote
        assert claim.method == "extracted"
    assert outcome_for(result, "placed_count").outcome == "resolved"


def test_exact_match_is_unique_and_offsets_are_computed_not_supplied() -> None:
    resolution = resolve_quote(TEXT, "Students placed: 96")

    assert resolution.status == "resolved"
    assert resolution.match is not None
    assert resolution.match.mode == "exact"
    assert TEXT[resolution.match.start : resolution.match.end] == "Students placed: 96"


def test_null_fields_emit_nothing_and_are_not_rejections() -> None:
    result = validate(PlacementReport())

    assert result.claims == []
    assert result.rejections == []
    assert result.rewrites == []
    assert {item.outcome for item in result.outcomes} == {"abstained"}


def test_confidence_defaults_when_the_model_omits_it() -> None:
    result = validate(placement(cohort_year=field("2024-25", confidence=None)))

    claim = next(item for item in result.claims if item.predicate == "placement.cohort_year")
    assert claim.confidence == pytest.approx(0.5)


# ------------------------------------------------------------------ normalisation


def test_whitespace_variant_resolves_via_normalisation() -> None:
    text = TEXT.replace("Placement rate: 80%", "Placement rate:  80%")
    result = validate(placement(), text)

    rate = next(item for item in result.claims if item.predicate == "placement.rate")
    assert rate.quote == "Placement rate:  80%"
    assert text[rate.char_start : rate.char_end] == rate.quote
    assert rate.confidence == pytest.approx(0.9 * 0.95)
    rewrite = next(item for item in result.rewrites if item.field == "placement_rate")
    assert rewrite.original_quote == "Placement rate: 80%"
    assert rewrite.corrected_quote == "Placement rate:  80%"


def test_nfkc_variant_resolves_to_the_source_span() -> None:
    text = TEXT.replace("Placement rate: 80%", "Placement rate: ８０％")
    result = validate(placement(), text)

    rate = next(item for item in result.claims if item.predicate == "placement.rate")
    assert rate.value == pytest.approx(0.8)
    assert rate.quote == "Placement rate: ８０％"
    assert text[rate.char_start : rate.char_end] == rate.quote


def test_devanagari_digits_and_rupee_spellings_resolve_and_parse() -> None:
    text = "ट्यूशन शुल्क: ₹ १,५०,००० प्रति वर्ष\n"
    document = FeeStructure(tuition_amount=field("शुल्क: Rs. 1,50,000 प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 150000
    assert claim.unit == "INR"
    assert claim.quote == "शुल्क: ₹ १,५०,००० प्रति वर्ष"
    assert text[claim.char_start : claim.char_end] == claim.quote


def test_indian_digit_grouping_is_removed_before_matching() -> None:
    text = "Total first year: ₹1,50,000\n"
    document = FeeStructure(total_first_year=field("Total first year: INR 150000"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 150000
    assert claim.quote == "Total first year: ₹1,50,000"


# ------------------------------------------------------------------ legacy-font Indic


def test_legacy_font_bracket_glyphs_canonicalise_to_parentheses() -> None:
    from fmd.extract.validate import canonicalise

    assert canonicalise("\u00bc")[0] == "("
    assert canonicalise("\u00bd")[0] == ")"


def test_legacy_font_bracket_quote_resolves_to_the_verbatim_span() -> None:
    """KRUTI-DEV prints ( ) as ¼ ½; the model will quote the ASCII form."""
    text = "Tuition fee: 1,000.00 \u00bcv{kjs ,d gtkj :Ik;s\u00bd per year\n"

    resolution = resolve_quote(text, "Tuition fee: 1,000.00 (v{kjs ,d gtkj :Ik;s) per year")

    assert resolution.status == "resolved"
    assert resolution.match is not None
    assert resolution.match.mode == "normalised"
    # The matched quote is document text, never the model's rewritten form.
    assert resolution.match.quote == text.strip()


def test_legacy_font_bracket_quote_keeps_the_verbatim_span_as_the_value() -> None:
    text = "Basis: fee 1,000.00 \u00bcv{kjs ,d gtkj :Ik;s\u00bd per year\n"
    document = PlacementReport(
        outcome_basis=field("Basis: fee 1,000.00 (v{kjs ,d gtkj :Ik;s) per year")
    )

    result = validate(document, text)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "placement.basis")
    assert claim.quote == "Basis: fee 1,000.00 \u00bcv{kjs ,d gtkj :Ik;s\u00bd per year"
    assert text[claim.char_start : claim.char_end] == claim.quote


# ------------------------------------------------------------------ ambiguity / repair


def test_duplicate_quote_is_ambiguous_and_never_first_match() -> None:
    text = "Students placed: 96\nStudents placed: 96\n"
    result = validate(placement(placed_count=field("Students placed: 96")), text)

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "placed_count")
    assert rejection.reason == "ambiguous_span"
    assert outcome_for(result, "placed_count").outcome == "ambiguous"


def test_one_repair_pass_recovers_an_edge_decorated_quote() -> None:
    result = validate(placement(cohort_year=field("(2024-25)")))

    claim = next(item for item in result.claims if item.predicate == "placement.cohort_year")
    assert claim.value == "2024-25"
    outcome = outcome_for(result, "cohort_year")
    assert outcome.outcome == "resolved"
    assert outcome.repaired is True
    assert claim.confidence == pytest.approx(0.9 * 0.95)


def test_unresolvable_quote_abstains_after_repair() -> None:
    result = validate(placement(placed_count=field("Students placed: 97")))

    assert "placement.placed_count" not in {claim.predicate for claim in result.claims}
    rejection = next(item for item in result.rejections if item.field == "placed_count")
    assert rejection.reason == "unresolved_span"
    assert outcome_for(result, "placed_count").outcome == "unresolved"


# ------------------------------------------------------------------ semantic guards


def test_salary_without_a_printed_period_is_rejected() -> None:
    text = "Median salary: INR 420000\n"
    document = PlacementReport(median_salary=field("Median salary: INR 420000"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "median_salary")
    assert rejection.reason == "missing_period"
    assert outcome_for(result, "median_salary").outcome == "rejected"


def test_placed_greater_than_eligible_is_rejected_by_guard() -> None:
    text = "Eligible students: 120\nStudents placed: 130\n"
    document = PlacementReport(
        eligible_count=field("Eligible students: 120"),
        placed_count=field("Students placed: 130"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "placed_count")
    assert rejection.reason == "guard_violation"
    assert rejection.guard == "placed_exceeds_eligible"
    assert outcome_for(result, "placed_count").outcome == "rejected_guard:placed_exceeds_eligible"
    assert "placement.placed_count" not in {claim.predicate for claim in result.claims}


def test_placement_rate_above_100_percent_is_rejected() -> None:
    text = "Eligible students: 120\nPlacement rate: 120%\n"
    document = PlacementReport(
        eligible_count=field("Eligible students: 120"),
        placement_rate=field("Placement rate: 120%"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "placement_rate")
    assert rejection.guard == "placement_rate_above_100"
    outcome = outcome_for(result, "placement_rate")
    assert outcome.outcome == "rejected_guard:placement_rate_above_100"


def test_rate_inconsistent_with_printed_counts_is_rejected() -> None:
    text = "Eligible students: 120\nStudents placed: 96\nPlacement rate: 50%\n"
    document = PlacementReport(
        eligible_count=field("Eligible students: 120"),
        placed_count=field("Students placed: 96"),
        placement_rate=field("Placement rate: 50%"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "placement_rate")
    assert rejection.guard == "rate_inconsistent_with_counts"


def test_seat_quotas_cannot_exceed_sanctioned_intake() -> None:
    from fmd.extract.schemas import SeatMatrix

    text = "Sanctioned intake: 60\nGovernment quota: 50\nManagement quota: 20\n"
    document = SeatMatrix(
        intake=field("Sanctioned intake: 60"),
        government_quota=field("Government quota: 50"),
        management_quota=field("Management quota: 20"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert {rejection.guard for rejection in result.rejections} == {
        "quotas_exceed_sanctioned_intake"
    }


def test_aggregate_seats_also_bound_row_counts_when_no_intake_row_is_extracted() -> None:
    """A document-stated total still bounds a row's admitted count.

    `seats.total` is the aggregate scope (a printed Total row); it is a weaker
    bound than the row's own intake, but it is still an upper bound — the guard
    must not vanish just because the matrix has no per-row intake column.
    """
    from fmd.extract.schemas import SeatMatrix

    text = "Total: 136\nAdmitted: 200\n"
    document = SeatMatrix(
        aggregate_seats=field("Total: 136"),
        admitted=field("Admitted: 200"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "admitted")
    assert rejection.guard == "admitted_exceeds_sanctioned_intake"


def test_rate_without_denominator_is_rejected() -> None:
    result = validate(placement(eligible_count=None))

    rejection = next(item for item in result.rejections if item.predicate == "placement.rate")
    assert rejection.reason == "missing_denominator"


def test_money_without_a_printed_currency_is_rejected() -> None:
    text = "Median salary: 420000 per annum\n"
    document = PlacementReport(median_salary=field("Median salary: 420000 per annum"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "median_salary")
    assert rejection.reason == "unparseable_unit"


def test_out_of_band_value_is_rejected() -> None:
    text = "Eligible students: 120000\n"
    document = PlacementReport(eligible_count=field("Eligible students: 120000"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "eligible_count")
    assert rejection.reason == "out_of_band"
    assert "plausibility band" in rejection.detail


# ------------------------------------------------- NIRF-style shared headers


NIRF_SALARY_TEXT = (
    "Demo Institute of Health Sciences\n"
    "Median salary of placed graduates (Amount in Rs.)\n"
    "300000 per annum\n"
    "Placement report\n"
    "per annum 234000\n"
)


def test_shared_header_currency_and_repeated_period_still_produce_a_salary() -> None:
    """The measured NIRF loss: a bare amount under one header, a repeated period.

    The model quotes the value cell (``300000``) and the shared period phrase
    (``per annum``, printed once per programme table). The period's location does
    not change its value, so an ambiguous occurrence resolves as
    ``value_neutral`` instead of being rejected; the currency is borrowed from
    the printed ``(Amount in Rs.)`` caption.
    """
    document = PlacementReport(
        salary_period=ExtractedField(quote="per annum", context="Placement report", confidence=0.8),
        median_salary=field("300000"),
    )

    result = validate_document(
        document,
        NIRF_SALARY_TEXT,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(NIRF_SALARY_TEXT))],
    )

    assert result.rejections == []
    values = {claim.predicate: claim for claim in result.claims}
    salary = values["salary.median"]
    assert salary.value == 300000
    assert salary.unit == "INR"
    assert salary.qualifier["period"] == "per_year"
    assert salary.qualifier["period_source"] == "placement.salary_period"
    assert salary.qualifier["currency_source"] == "caption"
    period = values["placement.salary_period"]
    assert period.qualifier["disambiguation"] == "value_neutral"


NIRF_LPA_TEXT = (
    "University of Delhi\n"
    "Placement detail\n"
    "Name of the Company No of students recruited Median salary offered (LPA)\n"
    "Deloitte 34 9.5\n"
    "Wipro 37 9.7\n"
)


def test_lpa_in_the_shared_caption_supplies_magnitude_and_period() -> None:
    """``(LPA)`` is a printed declaration: INR, lakhs, per year - never a default."""
    document = PlacementReport(median_salary=field("9.5"))

    result = validate_document(
        document,
        NIRF_LPA_TEXT,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(NIRF_LPA_TEXT))],
    )

    assert result.rejections == []
    salary = next(claim for claim in result.claims if claim.predicate == "salary.median")
    assert salary.value == 950000
    assert salary.unit == "INR"
    assert salary.qualifier["period"] == "per_year"
    assert salary.qualifier["magnitude"] == 100000
    assert salary.qualifier["magnitude_text"] == "LPA"


# ------------------------------------------------------------------ serialisation


def test_rejections_and_outcomes_serialise_for_the_review_console() -> None:
    result = validate(placement(placed_count=field("Students placed: 999")))

    rejection = result.rejections[0]
    assert isinstance(rejection, Rejection)
    payload = rejection.as_dict()
    assert payload["reason"] == "unresolved_span"
    assert payload["field"] == "placed_count"
    assert payload["predicate"] == "placement.placed_count"
    assert result.rejection_summary() == {"unresolved_span": 1}
    counts = result.outcome_counts()
    assert counts["unresolved"] == 1
    assert counts["resolved"] == 4


def test_fee_money_claims_carry_period_and_currency() -> None:
    text = "Tuition fee: INR 85000 per year\nTotal first year: Rs. 1,50,000\n"
    document = FeeStructure(
        tuition_amount=field("Tuition fee: INR 85000 per year"),
        total_first_year=field("Total first year: Rs. 1,50,000"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    values = {claim.predicate: claim for claim in result.claims}
    assert values["fee.tuition"].value == 85000
    assert values["fee.tuition"].qualifier["period"] == "per_year"
    assert values["fee.total_first_year"].value == 150000
    assert values["fee.total_first_year"].unit == "INR"


def test_money_currency_is_borrowed_from_the_resolved_row_quote() -> None:
    """A bare value cell inherits the currency its own row prints once."""
    from fmd.extract.schemas.base import FieldSpec
    from fmd.extract.validate import _derive

    spec = FieldSpec(
        "fee.tuition",
        unit_required=True,
        unit_kind="money",
        period_required=True,
        period_source="fee_period",
    )

    derived = _derive(
        spec,
        "thirty thousand per annum",
        row_text="rupees thirty thousand per annum for government college(s)",
    )

    assert (derived.value, derived.unit, derived.period) == (30000, "INR", "per_year")
    assert derived.currency_from == "row"


def test_two_currencies_in_one_row_are_never_borrowed() -> None:
    from fmd.extract.schemas.base import FieldSpec
    from fmd.extract.validate import _derive

    spec = FieldSpec("fee.tuition", unit_required=True, unit_kind="money")

    derived = _derive(
        spec,
        "thirty thousand per annum",
        row_text="rupees thirty thousand or USD forty thousand per annum",
    )

    assert derived.reason == "unparseable_unit"


def test_repeated_document_currency_resolves_as_value_neutral() -> None:
    """One currency printed twice on a page is one value, not an ambiguity."""
    text = "Fee structure\nTuition: rupees 85000 per year\nHostel: rupees 30000 per year\n"
    pages = [PageSpan(page=1, char_start=0, char_end=len(text))]
    document = FeeStructure(
        currency=field("rupees"),
        tuition_amount=field("rupees 85000 per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, pages=pages
    )

    currency = next(claim for claim in result.claims if claim.predicate == "fee.currency")
    assert currency.value == "INR"
    assert currency.qualifier["disambiguation"] == "value_neutral"


def test_repeated_document_academic_year_resolves_as_value_neutral() -> None:
    text = "Fee structure 2026-27\nTuition: 85000 per year for 2026-27\n"
    pages = [PageSpan(page=1, char_start=0, char_end=len(text))]
    document = FeeStructure(
        academic_year=field("2026-27"),
        tuition_amount=field("85000 per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, pages=pages
    )

    year = next(claim for claim in result.claims if claim.predicate == "fee.academic_year")
    assert year.value == "2026-27"
    assert year.qualifier["disambiguation"] == "value_neutral"


# ------------------------------------------------------------------ wave-2 money guards


def test_fee_money_without_any_period_is_rejected() -> None:
    text = "Tuition fee: INR 85000\n"
    document = FeeStructure(tuition_amount=field("Tuition fee: INR 85000"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "tuition_amount")
    assert rejection.reason == "missing_period"
    assert "fee_period" in rejection.detail


def test_fee_period_sibling_supplies_the_period_with_provenance() -> None:
    text = "Tuition fee: INR 85000\nAll fees are charged per semester.\n"
    document = FeeStructure(
        fee_period=field("All fees are charged per semester"),
        tuition_amount=field("Tuition fee: INR 85000"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    tuition = next(claim for claim in result.claims if claim.predicate == "fee.tuition")
    assert tuition.qualifier["period"] == "per_semester"
    assert tuition.qualifier["period_source"] == "fee.period"
    assert tuition.qualifier["fee_period"] == "semester"


def test_fee_period_sibling_cannot_be_mapped_still_rejects() -> None:
    text = "Tuition fee: INR 85000\nThe fee schedule is revised from time to time.\n"
    document = FeeStructure(
        fee_period=field("The fee schedule is revised from time to time"),
        tuition_amount=field("Tuition fee: INR 85000"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "tuition_amount")
    assert rejection.reason == "missing_period"


def test_mess_and_other_fees_extract_with_their_own_period() -> None:
    text = "Mess charge: Rs. 2,400 per month\nTransport fee: Rs. 6,000 per year\n"
    document = FeeStructure(
        mess_amount=field("Mess charge: Rs. 2,400 per month"),
        other_amount=field("Transport fee: Rs. 6,000 per year"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    values = {claim.predicate: claim for claim in result.claims}
    assert values["fee.mess"].value == 2400
    assert values["fee.mess"].qualifier["period"] == "per_month"
    assert values["fee.other"].value == 6000
    assert values["fee.other"].qualifier["period"] == "per_year"


def test_salary_period_sibling_supplies_the_period_with_provenance() -> None:
    text = "Median salary: INR 35000\nSalaries are quoted per month.\n"
    document = PlacementReport(
        salary_period=field("Salaries are quoted per month"),
        median_salary=field("Median salary: INR 35000"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    salary = next(claim for claim in result.claims if claim.predicate == "salary.median")
    assert salary.value == 35000
    assert salary.qualifier["period"] == "per_month"
    assert salary.qualifier["period_source"] == "placement.salary_period"


def test_admitted_exceeding_sanctioned_intake_is_rejected() -> None:
    from fmd.extract.schemas import SeatMatrix

    text = "Sanctioned intake: 40\nAdmitted: 55\n"
    document = SeatMatrix(
        intake=field("Sanctioned intake: 40"),
        admitted=field("Admitted: 55"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    rejection = next(item for item in result.rejections if item.field == "admitted")
    assert rejection.guard == "admitted_exceeds_sanctioned_intake"
    assert outcome_for(result, "admitted").outcome == (
        "rejected_guard:admitted_exceeds_sanctioned_intake"
    )


def test_admitted_within_sanctioned_intake_and_duration_extract() -> None:
    from fmd.extract.schemas import SeatMatrix

    text = "Sanctioned intake: 40\nAdmitted: 38\nDuration (months): 24\n"
    document = SeatMatrix(
        intake=field("Sanctioned intake: 40"),
        admitted=field("Admitted: 38"),
        duration_months=field("Duration (months): 24"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    values = {claim.predicate: claim for claim in result.claims}
    assert values["seats.admitted"].value == 38
    assert values["seats.duration_months"].value == 24
    assert values["seats.duration_months"].unit == "months"


def test_parse_number_handles_printed_formats_but_refuses_magnitudes() -> None:
    assert parse_number("1,800 hours") == 1800
    assert parse_number("₹85,000") == 85000
    assert parse_number("80%") == 80
    assert parse_number(42) == 42
    assert parse_number("1.5 lakh") is None
    assert parse_number("not a number") is None
    assert parse_number(True) is None


# ---------------------------------------------------- duration unit contract


def _curriculum(**overrides):
    from fmd.extract.schemas import Curriculum

    return Curriculum(**overrides)


def test_duration_in_years_converts_to_months_and_records_the_printed_unit() -> None:
    text = "B.Sc. Medical Laboratory Technology\nDuration: 4 years\n"
    result = validate(
        _curriculum(duration_months=field("Duration: 4 years")),
        text,
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "curriculum.duration_months")
    assert claim.value == 48
    assert claim.unit == "months"
    assert claim.qualifier["printed_unit"] == "years"
    assert claim.qualifier["unit_conversion"] == "years*12=months"


def test_duration_with_a_mismatched_unit_is_rejected_not_relabelled() -> None:
    text = "B.Sc. Medical Laboratory Technology\nDuration: 6 semesters\n"
    result = validate(
        _curriculum(duration_months=field("Duration: 6 semesters")),
        text,
    )

    rejection = next(item for item in result.rejections if item.field == "duration_months")
    assert rejection.reason == "unparseable_unit"
    assert not any(item.predicate == "curriculum.duration_months" for item in result.claims)


def test_duration_with_years_and_months_sums_to_the_total() -> None:
    # Extract phase-1: "1 year 6 months" is a printed total of 18 months, not
    # an ambiguous mixed unit — the composite grammar sums the components.
    # (Genuinely ambiguous composites like "3 years & 6 months internship"
    # still refuse the total; see test_extract_phase1_money_duration.)
    text = "B.Sc. Medical Laboratory Technology\nDuration: 1 year 6 months\n"
    result = validate(
        _curriculum(duration_months=field("Duration: 1 year 6 months")),
        text,
    )

    claim = next(item for item in result.claims if item.predicate == "curriculum.duration_months")
    assert claim.value == 18
    assert claim.qualifier["duration_basis"] == (
        "composite_sum: years and months components sum to the total"
    )


def test_hours_field_refuses_a_months_span() -> None:
    text = "B.Sc. Medical Laboratory Technology\nClinical internship: 6 months\n"
    result = validate(
        _curriculum(internship_hours=field("Clinical internship: 6 months")),
        text,
    )

    rejection = next(item for item in result.rejections if item.field == "internship_hours")
    assert rejection.reason == "unparseable_unit"


def test_duration_in_printed_months_stays_months() -> None:
    text = "B.Sc. Medical Laboratory Technology\nDuration (months): 24\n"
    result = validate(
        _curriculum(duration_months=field("Duration (months): 24")),
        text,
    )

    claim = next(item for item in result.claims if item.predicate == "curriculum.duration_months")
    assert claim.value == 24
    assert claim.unit == "months"
    assert claim.qualifier["printed_unit"] == "months"
    assert "unit_conversion" not in claim.qualifier


def test_hindi_duration_word_is_read_as_its_printed_unit() -> None:
    # वर्ष = year: a Devanagari span must convert, never be read as 4 months.
    text = "बी.एससी. मेडिकल लेबोरेटरी टेक्नोलॉजी\nअवधि: 4 वर्ष\n"
    result = validate(
        _curriculum(duration_months=field("अवधि: 4 वर्ष")),
        text,
    )

    claim = next(item for item in result.claims if item.predicate == "curriculum.duration_months")
    assert claim.value == 48
    assert claim.qualifier["printed_unit"] == "years"


def test_bands_come_from_yaml_not_python() -> None:
    bands = Bands.load()
    assert "INR" in bands.currencies
    assert "count" in bands.units
    assert bands.band("placement.rate").maximum == 1


# ------------------------------------------------------------------ W7 resolution scope


def test_document_scoped_claims_record_the_scope_and_the_page() -> None:
    pages = [PageSpan(page=1, char_start=0, char_end=len(TEXT))]
    result = validate_document(
        placement(),
        TEXT,
        extraction_id=7,
        entity_id=11,
        observed_at=OBSERVED,
        pages=pages,
    )

    assert result.rejections == []
    for claim in result.claims:
        assert claim.qualifier["resolution_scope"] == "document"
        assert claim.qualifier["disambiguation"] == "unique"
        assert claim.qualifier["scope_page_no"] == 1
    outcome = outcome_for(result, "eligible_count")
    assert outcome.scope == "document"
    assert outcome.char_start is not None
    assert TEXT[outcome.char_start : outcome.char_end] == outcome.quote


def test_claims_record_the_page_their_span_sits_on() -> None:
    text = TEXT + "Highest package: INR 600000 per annum\n"
    pages = [
        PageSpan(page=1, char_start=0, char_end=len(TEXT)),
        PageSpan(page=2, char_start=len(TEXT), char_end=len(text)),
    ]
    result = validate_document(
        placement(highest_package=field("Highest package: INR 600000 per annum")),
        text,
        extraction_id=7,
        entity_id=11,
        observed_at=OBSERVED,
        pages=pages,
    )

    assert result.rejections == []
    by_page = {claim.predicate: claim.qualifier["scope_page_no"] for claim in result.claims}
    assert by_page["placement.eligible_count"] == 1
    assert by_page["salary.highest_package"] == 2


def test_repaired_claims_still_record_their_scope_and_page() -> None:
    pages = [PageSpan(page=1, char_start=0, char_end=len(TEXT))]
    result = validate_document(
        placement(cohort_year=field("(2024-25)")),
        TEXT,
        extraction_id=7,
        entity_id=11,
        observed_at=OBSERVED,
        pages=pages,
    )

    claim = next(claim for claim in result.claims if claim.predicate == "placement.cohort_year")
    assert claim.qualifier["resolution_scope"] == "document"
    assert claim.qualifier["scope_page_no"] == 1
    assert outcome_for(result, "cohort_year").repaired is True


def test_ambiguous_quotes_still_reject_when_no_scope_geometry_is_supplied() -> None:
    text = "Students placed: 96\nStudents placed: 96\n"
    result = validate(placement(placed_count=field("Students placed: 96")), text)

    rejection = next(item for item in result.rejections if item.field == "placed_count")
    assert rejection.reason == "ambiguous_span"
    assert "no row context was supplied" in rejection.detail


def test_section_scoped_claim_records_heading_and_section_span() -> None:
    text = (
        "LAB AUDIT 2025-26\n"
        "Lab audit: 87 samples cleared.\n"
        "STUDENT AFFAIRS\n"
        "Lab audit: 87 samples cleared.\n"
        "Lab audit: 87 samples cleared.\n"
    )
    canonical = build_canonical([TextBlock(page_no=1, text=line) for line in text.splitlines()])
    document = SeatMatrix(
        programme_name=ExtractedField(quote="Lab audit: 87 samples cleared.", confidence=0.9)
    )

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(text))],
        sections=canonical.sections,
    )

    assert len(result.claims) == 1
    claim = result.claims[0]
    qualifier = claim.qualifier
    assert qualifier["resolution_scope"] == "section"
    assert qualifier["disambiguation"] == "unique_section"
    assert qualifier["section_heading"] == "LAB AUDIT 2025-26"
    assert qualifier["scope_page_no"] == 1
    section_text = text[qualifier["scope_char_start"] : qualifier["scope_char_end"]]
    assert section_text.startswith("LAB AUDIT 2025-26")
    assert section_text.count("Lab audit: 87 samples cleared.") == 1
    # Provenance stays absolute: the span indexes the canonical document text.
    assert text[claim.char_start : claim.char_end] == "Lab audit: 87 samples cleared."
    assert outcome_for(result, "programme_name").scope == "section"


# ------------------------------------------------------------------ W8 section tree


def _outline_canonical(lines: list[str]):
    canonical = build_canonical([TextBlock(page_no=1, text=line) for line in lines])
    return canonical, outline_to_sections(canonical.outline)


def test_section_scoped_claim_records_outline_breadcrumb_and_source() -> None:
    text = (
        "4. Fees\n"
        "4.2 Hostel\n"
        "Hostel rent is Rs. 24,000 per semester.\n"
        "5. Placements\n"
        "Hostel rent is Rs. 24,000 per semester.\n"
        "Hostel rent is Rs. 24,000 per semester.\n"
    )
    canonical, bounds = _outline_canonical(text.splitlines())
    document = SeatMatrix(
        programme_name=ExtractedField(quote="Hostel rent is Rs. 24,000 per semester.")
    )

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(text))],
        sections=bounds,
        section_source="outline",
    )

    assert len(result.claims) == 1
    qualifier = result.claims[0].qualifier
    # Document-wide ambiguity (3 occurrences) plus one page (the page rung
    # fails: the page holds 3) leave the section rung. The occurrence inside
    # "4.2 Hostel" is attributed to the *narrowest* containing node, so the
    # fees chapter's own range never swallows it, and the placements section
    # holds two occurrences, so it cannot qualify either.
    assert qualifier["resolution_scope"] == "section"
    assert qualifier["section_heading"] == "4.2 Hostel"
    assert qualifier["section_path"] == ["4. Fees", "4.2 Hostel"]
    assert qualifier["section_source"] == "outline"
    scope = text[qualifier["scope_char_start"] : qualifier["scope_char_end"]]
    assert scope.startswith("4.2 Hostel")
    assert scope.count("Hostel rent is Rs. 24,000 per semester.") == 1
    assert "5. Placements" not in scope
    # Provenance stays absolute.
    assert text[result.claims[0].char_start : result.claims[0].char_end] == (
        "Hostel rent is Rs. 24,000 per semester."
    )


def test_value_neutral_text_across_two_sections_resolves_as_value_neutral() -> None:
    """A text value that cannot depend on location is not thrown away.

    Two sections each hold the phrase once: the ladder has no unique scope,
    but every occurrence parses to the same text value. One occurrence is
    chosen deterministically and the choice is recorded as ``value_neutral``;
    the span still points at a verbatim occurrence.
    """
    text = (
        "4. Fees\n"
        "Hostel rent is Rs. 24,000 per semester.\n"
        "5. Placements\n"
        "Hostel rent is Rs. 24,000 per semester.\n"
    )
    canonical, bounds = _outline_canonical(text.splitlines())
    document = SeatMatrix(
        programme_name=ExtractedField(quote="Hostel rent is Rs. 24,000 per semester.")
    )

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        sections=bounds,
        section_source="outline",
    )

    assert len(result.claims) == 1
    claim = result.claims[0]
    # The text parser strips the span's trailing period; the quote keeps it.
    assert claim.value == "Hostel rent is Rs. 24,000 per semester"
    assert claim.qualifier["disambiguation"] == "value_neutral"
    assert claim.qualifier["resolution_scope"] == "section"
    # The chosen section is one of the two holding the phrase, never a guess:
    # it is the earliest of the equally narrow qualifying sections.
    assert claim.qualifier["section_heading"] == "4. Fees"
    assert text[claim.char_start : claim.char_end] == claim.quote


def test_value_neutral_does_not_rescue_numeric_fields() -> None:
    """The same digits can mean different things: a count keeps rejecting."""
    first = "Intake seats 20\n"
    second = "Intake seats 20\n"
    text = first + second
    pages = [
        PageSpan(page=1, char_start=0, char_end=len(first)),
        PageSpan(page=2, char_start=len(first), char_end=len(text)),
    ]

    result = validate_document(
        SeatMatrix(intake=ExtractedField(quote="Intake seats 20")),
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=pages,
    )

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "intake")
    assert rejection.reason == "ambiguous_span"
    assert "2 pages hold exactly one occurrence" in rejection.detail


def test_value_neutral_text_resolves_when_two_pages_hold_it_once_each() -> None:
    first = "INSTITUTE OF MEDICAL SCIENCES\nGeneral notes.\n"
    second = "INSTITUTE OF MEDICAL SCIENCES\nMore notes.\n"
    text = first + second
    pages = [
        PageSpan(page=1, char_start=0, char_end=len(first)),
        PageSpan(page=2, char_start=len(first), char_end=len(text)),
    ]

    result = validate_document(
        SeatMatrix(
            programme_name=ExtractedField(quote="INSTITUTE OF MEDICAL SCIENCES", confidence=0.9)
        ),
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=pages,
    )

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == "INSTITUTE OF MEDICAL SCIENCES"
    assert claim.qualifier["disambiguation"] == "value_neutral"
    assert claim.qualifier["resolution_scope"] == "page"
    assert claim.qualifier["scope_page_no"] == 1
    assert text[claim.char_start : claim.char_end] == "INSTITUTE OF MEDICAL SCIENCES"
    outcome = outcome_for(result, "programme_name")
    assert outcome.disambiguation == "value_neutral"


def test_occurrence_outside_every_outline_section_is_invisible_to_the_rung() -> None:
    # Both occurrences sit in the preamble, before the first heading: they have
    # no section identity, so the section rung sees no candidate at all and the
    # claim stays UNKNOWN (attributing them would be a guess).
    text = (
        "Hostel rent is Rs. 24,000 per semester.\n"
        "Hostel rent is Rs. 24,000 per semester.\n"
        "4. Fees\n"
        "Fee schedule intro.\n"
        "5. Placements\n"
        "Placement reporting is separate.\n"
    )
    _canonical, bounds = _outline_canonical(text.splitlines())
    document = SeatMatrix(
        programme_name=ExtractedField(quote="Hostel rent is Rs. 24,000 per semester.")
    )

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        sections=bounds,
        section_source="outline",
    )
    rejection = next(item for item in result.rejections if item.field == "programme_name")
    assert rejection.reason == "ambiguous_span"
    assert "no section holds exactly one occurrence" in rejection.detail


def test_heuristic_sections_report_their_source_when_no_tree_exists() -> None:
    text = (
        "LAB AUDIT 2025-26\n"
        "Lab audit: 87 samples cleared.\n"
        "STUDENT AFFAIRS\n"
        "Lab audit: 87 samples cleared.\n"
        "Lab audit: 87 samples cleared.\n"
    )
    canonical = build_canonical([TextBlock(page_no=1, text=line) for line in text.splitlines()])
    document = SeatMatrix(
        programme_name=ExtractedField(quote="Lab audit: 87 samples cleared.", confidence=0.9)
    )

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(text))],
        sections=canonical.sections,
        section_source="heuristic",
    )

    claim = result.claims[0]
    assert claim.qualifier["resolution_scope"] == "section"
    assert claim.qualifier["section_source"] == "heuristic"
    assert "section_path" not in claim.qualifier


# ------------------------------------------------------------------ money unit defects
# Every case is offline. A currency is only ever read from something the
# document prints (span, column header, caption, sibling) and a magnitude is
# only applied when it is unambiguous, with the multiplier recorded.


def test_rupee_word_is_a_currency_token() -> None:
    text = "Tuition fee: 85000 rupees per year\n"
    document = FeeStructure(tuition_amount=field("Tuition fee: 85000 rupees per year"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 85000
    assert claim.unit == "INR"
    assert claim.qualifier["period"] == "per_year"


def test_rupee_word_sibling_supplies_the_currency_with_provenance() -> None:
    text = "Tuition fee: 85000 per year\nAll fees are in Indian rupees.\n"
    document = FeeStructure(
        currency=field("All fees are in Indian rupees"),
        tuition_amount=field("Tuition fee: 85000 per year"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "sibling:fee.currency"


def test_currency_is_borrowed_from_the_table_column_header() -> None:
    tables = [
        {
            "rows": [["Fee Head", "Amount (INR)"], ["Tuition fee", "85000"]],
            "page": 1,
            "cells": [
                {"row": 1, "text": "85000", "header_text": "Amount (INR)", "ambiguous": False}
            ],
            "column_header_uncertain": False,
        }
    ]
    text = "Fee Head\nAmount (INR)\nTuition fee\n85000\nAll fees are charged per year.\n"
    document = FeeStructure(
        fee_period=field("All fees are charged per year"),
        tuition_amount=field("85000"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.value == 85000
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "column_header"
    assert claim.qualifier["row"]["column_header"] == "Amount (INR)"


def test_currency_is_borrowed_from_a_same_page_caption() -> None:
    text = "FEE STRUCTURE\nAmount in Rs.\nTuition: 85000 per year\n"
    document = FeeStructure(tuition_amount=field("Tuition: 85000 per year"))

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(text))],
    )

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "caption"


def test_single_document_token_on_another_page_is_borrowed() -> None:
    """Derivation v10 semantics (supersedes the page-scope-only pin): the
    span's page prints no token, but the document contains exactly one
    distinct currency token (USD, page 1), so the bare amount borrows it
    document-wide with basis ``document_single_token`` recorded. The
    same-page caption rule itself is unchanged (the test above)."""
    first = "Fee schedule\nAmount in USD.\n"
    second = "Tuition: 85000 per year\n"
    text = first + second
    document = FeeStructure(tuition_amount=field("Tuition: 85000 per year"))

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[
            PageSpan(page=1, char_start=0, char_end=len(first)),
            PageSpan(page=2, char_start=len(first), char_end=len(text)),
        ],
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.value == 85000
    assert claim.unit == "USD"
    assert claim.qualifier["currency_source"] == "document_single_token"
    assert claim.qualifier["period"] == "per_year"


def test_two_document_tokens_never_supply_bare_amounts_across_pages() -> None:
    """Multi-currency documents still refuse: Rs on page 1 and USD on
    page 2 means the document-wide borrow for the bare page-3 amount has
    no unique token to lend."""
    first = "Fee schedule\nAmount in Rs.\n"
    second = "Scholarships in USD.\n"
    third = "Tuition: 85000 per year\n"
    text = first + second + third
    document = FeeStructure(tuition_amount=field("Tuition: 85000 per year"))

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[
            PageSpan(page=1, char_start=0, char_end=len(first)),
            PageSpan(page=2, char_start=len(first), char_end=len(first) + len(second)),
            PageSpan(page=3, char_start=len(first) + len(second), char_end=len(text)),
        ],
    )

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "tuition_amount")
    assert rejection.reason == "unparseable_unit"


def test_multiple_distinct_money_amounts_are_rejected_not_first() -> None:
    text = "Tuition fee: INR 30,000 and hostel INR 50,000 per year\n"
    document = FeeStructure(
        tuition_amount=field("Tuition fee: INR 30,000 and hostel INR 50,000 per year")
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "tuition_amount")
    assert rejection.reason == "ambiguous_money"
    assert "30000" in rejection.detail and "50000" in rejection.detail


def test_lpa_is_lakhs_per_annum_not_six_rupees() -> None:
    text = "Median package: 6 LPA\n"
    document = PlacementReport(median_salary=field("Median package: 6 LPA"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 600000
    assert claim.unit == "INR"
    assert claim.qualifier["period"] == "per_year"
    assert claim.qualifier["magnitude"] == 100000
    assert claim.qualifier["magnitude_text"] == "LPA"
    assert claim.qualifier["currency_source"] == "lpa"


def test_number_words_with_a_magnitude_are_scaled_and_recorded() -> None:
    text = "Median salary: INR thirty thousand per annum\n"
    document = PlacementReport(median_salary=field("Median salary: INR thirty thousand per annum"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 30000
    assert claim.unit == "INR"
    assert claim.qualifier["magnitude"] == 1000
    assert claim.qualifier["magnitude_text"] == "thousand"


def test_devanagari_lakh_and_crore_magnitudes_scale_exactly() -> None:
    """Doc450 latent defect: ``01 लाख`` parsed as 1 INR because the
    magnitude vocabulary was English-only. लाख = 100000, करोड़ = 10000000,
    recorded on the claim like the English words."""
    text = "वेतन: रुपये 01 लाख प्रति वर्ष\n"
    document = PlacementReport(median_salary=field("वेतन: रुपये 01 लाख प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 100000
    assert claim.unit == "INR"
    assert claim.qualifier["magnitude"] == 100000
    assert claim.qualifier["magnitude_text"] == "लाख"

    text = "Package: INR 2 करोड़ per annum\n"
    document = PlacementReport(median_salary=field("Package: INR 2 करोड़ per annum"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 20000000
    assert claim.qualifier["magnitude"] == 10000000
    assert claim.qualifier["magnitude_text"] == "करोड़"


def test_lakh_without_a_currency_token_still_refuses_coded() -> None:
    """A magnitude is not a currency: ``01 लाख`` with no currency token
    anywhere refuses coded, never infers INR from the magnitude."""
    text = "शुल्क: 01 लाख प्रति वर्ष\n"
    document = FeeStructure(tuition_amount=field("शुल्क: 01 लाख प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "tuition_amount")
    assert rejection.reason == "unparseable_unit"
    assert "no currency" in rejection.detail


def test_a_currency_anchored_four_digit_year_is_a_fee_not_a_year() -> None:
    text = "Tuition fee: INR 2024 per year\n"
    document = FeeStructure(tuition_amount=field("Tuition fee: INR 2024 per year"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    assert result.claims[0].value == 2024


def test_a_row_serial_number_is_not_a_second_money_amount() -> None:
    text = "1. Tuition fee INR 85000 per year\n"
    document = FeeStructure(tuition_amount=field("1. Tuition fee INR 85000 per year"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    assert result.claims[0].value == 85000


def test_a_money_range_is_rejected_as_two_amounts() -> None:
    text = "Median package: 3-5 LPA\n"
    document = PlacementReport(median_salary=field("Median package: 3-5 LPA"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "median_salary")
    assert rejection.reason == "ambiguous_money"


def test_multiple_magnitude_words_are_rejected_not_combined() -> None:
    text = "Median salary: INR one lac fifty thousand per annum\n"
    document = PlacementReport(
        median_salary=field("Median salary: INR one lac fifty thousand per annum")
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "median_salary")
    assert rejection.reason == "unparseable_value"
    assert "magnitude" in rejection.detail


def test_value_neutral_requires_every_occurrence_to_parse_alike() -> None:
    """Same quote, different printed forms: the derived text differs, so reject.

    ``Fee: INR 500`` canonically matches both ``Fee: ₹500`` and
    ``Fee: Rs. 500``, but the spans print different text - the value is not
    occurrence-independent and the claim must stay UNKNOWN.
    """
    first = "Fee: \u20b9500\n"
    second = "Fee: Rs. 500\n"
    text = first + second
    pages = [
        PageSpan(page=1, char_start=0, char_end=len(first)),
        PageSpan(page=2, char_start=len(first), char_end=len(text)),
    ]

    result = validate_document(
        SeatMatrix(programme_name=ExtractedField(quote="Fee: INR 500")),
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=pages,
    )

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "programme_name")
    assert rejection.reason == "ambiguous_span"


# --------------------------------------- word-number durations, counts and units
# The scale-50 run rejected "three completed years" and "one year's rotatory
# internship" as unparseable: the parser only read digits. A number word is now
# parsed when it is unambiguous, converted to the field's unit deterministically,
# and the printed words/unit/conversion are recorded on the qualifier.


def test_word_number_years_convert_to_months_and_record_the_conversion() -> None:
    document = Curriculum(duration_months=field("three completed years"))

    result = validate(document, "Duration: three completed years\n")

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 36
    assert claim.unit == "months"
    assert claim.qualifier["number_words"] == "three"
    assert claim.qualifier["printed_unit"] == "years"
    assert claim.qualifier["unit_conversion"] == "years*12=months"


def test_a_printed_year_unit_on_a_digit_duration_converts_to_months() -> None:
    document = Curriculum(duration_months=field("3 years"))

    result = validate(document, "Duration: 3 years\n")

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 36
    assert claim.qualifier["unit_conversion"] == "years*12=months"


def test_word_number_internship_year_is_twelve_months() -> None:
    document = Curriculum(internship_months=field("one year's rotatory internship"))

    result = validate(document, "Internship: one year's rotatory internship\n")

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 12
    assert claim.qualifier["number_words"] == "one"
    assert claim.qualifier["printed_unit"] == "years"
    assert claim.qualifier["unit_conversion"] == "years*12=months"


def test_two_number_word_groups_are_rejected_not_summed() -> None:
    document = Curriculum(duration_months=field("two to three years"))

    result = validate(document, "Duration: two to three years\n")

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "duration_months")
    assert rejection.reason == "unparseable_value"
    assert "number word group" in rejection.detail


def test_a_word_number_without_a_duration_unit_is_not_a_duration() -> None:
    document = Curriculum(duration_months=field("One of the programmes"))

    result = validate(document, "One of the programmes is listed\n")

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "duration_months")
    assert rejection.reason == "unparseable_value"


def test_a_duration_unit_that_cannot_convert_rejects() -> None:
    document = Curriculum(duration_months=field("six hours training"))

    result = validate(document, "Duration: six hours training\n")

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "duration_months")
    assert rejection.reason == "unparseable_unit"


def test_word_number_count_parses_a_printed_quantity() -> None:
    document = SeatMatrix(intake=field("one hundred twenty seats"))

    result = validate(document, "Intake: one hundred twenty seats\n")

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 120
    assert claim.qualifier["number_words"] == "one hundred twenty"


# ---------------------------------------------------- printed currency variants
# The Hindi fee table prints its currency as a word ("राशि (रूपये में)"); the
# parser only knew the Latin rupee tokens, so a mandatory fee with no currency
# in its own span was rejected as unparseable even though the page declared it.


def test_devanagari_rupee_caption_supplies_the_currency() -> None:
    text = (
        "राजस्थान स्वास्थ्य विज्ञान विश्वविद्यालय, जयपुर\n"
        "शुल्क का विवरण\n"
        "राशि (रूपये में)\n"
        "आवेदन फार्म शुल्क 1,000.00\n"
        "per annum\n"
    )
    document = FeeStructure(
        fee_period=field("per annum"),
        mandatory_fees=field("आवेदन फार्म शुल्क 1,000.00"),
    )

    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(text))],
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.mandatory")
    assert claim.value == 1000
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "caption"


def test_devanagari_rupee_column_header_supplies_the_currency() -> None:
    tables = [
        {
            "rows": [["शुल्क का विवरण", "राशि (रूपये में)"], ["आवेदन फार्म शुल्क", "1,000.00"]],
            "page": 1,
            "cells": [
                {
                    "row": 1,
                    "text": "1,000.00",
                    "header_text": "राशि (रूपये में)",
                    "ambiguous": False,
                }
            ],
            "column_header_uncertain": False,
        }
    ]
    text = "शुल्क का विवरण\nराशि (रूपये में)\nआवेदन फार्म शुल्क\n1,000.00\nper annum\n"
    document = FeeStructure(
        fee_period=field("per annum"),
        mandatory_fees=field("1,000.00"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.mandatory")
    assert claim.value == 1000
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "column_header"


def test_devanagari_rupee_in_the_span_is_the_currency() -> None:
    text = "शुल्क: रूपये 1,000 प्रति वर्ष\n"
    document = FeeStructure(mandatory_fees=field("शुल्क: रूपये 1,000 प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 1000
    assert claim.unit == "INR"
    assert claim.qualifier["period"] == "per_year"


# -------------------------------------------- fee recall roots (extract phase-3)


def test_bare_fused_amount_reaches_validation_and_rejects_coded() -> None:
    """Doc129 shape: a printed label+amount with no currency is quoted (prompt
    v8), so validation — not a silent model abstention — rejects it coded
    ``unparseable_unit``. No currency is invented and no claim is published.
    The spaced quote against the fused print also exercises the spacing rung.
    """

    text = "Tuition Fee85000 per year\n"
    document = FeeStructure(tuition_amount=field("Tuition Fee 85000 per year"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    assert len(result.rejections) == 1
    rejection = result.rejections[0]
    assert rejection.predicate == "fee.tuition"
    assert rejection.reason == "unparseable_unit"
    assert "no currency" in rejection.detail
    outcome = outcome_for(result, "tuition_amount")
    assert outcome.outcome == "rejected"  # coded rejection, never a silent abstain


def test_single_category_amount_quote_validates() -> None:
    """Doc29 shape: quoting exactly one category+amount per claim validates
    when currency+period are printed in the span; the whole multi-amount
    line quoted for one field is ``ambiguous_money``, which is why prompt
    v8 requires the single-category slice."""

    text = "Tuition fee: Rs. 85,000 per year Hostel fee: Rs. 20,000 per year\n"
    single = FeeStructure(tuition_amount=field("Tuition fee: Rs. 85,000 per year"))

    result = validate_document(single, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.value == 85000
    assert claim.unit == "INR"
    assert claim.qualifier["period"] == "per_year"

    whole = FeeStructure(
        tuition_amount=field("Tuition fee: Rs. 85,000 per year Hostel fee: Rs. 20,000 per year")
    )
    result = validate_document(whole, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    assert [r.reason for r in result.rejections] == ["ambiguous_money"]


def test_devanagari_ru_short_token_resolves_currency_inr() -> None:
    """Doc146 shape: ``रू0`` (glued short token) and ``रु.`` resolve INR via
    canonicalisation, and the document-token mechanism lends that one
    printed token to a bare amount in the same document scope."""

    from fmd.extract.validate import printed_currency

    assert printed_currency("रू0 500/-") == "INR"
    assert printed_currency("रु. 500") == "INR"
    assert printed_currency("राशि (रू में)") == "INR"
    # A syllable inside a longer word is never a currency token.
    assert printed_currency("रूप 500") is None
    assert printed_currency("रुचि 500") is None

    text = "शुल्क विवरण रू0\nआवेदन शुल्क 500/- प्रति वर्ष\n"
    document = FeeStructure(mandatory_fees=field("आवेदन शुल्क 500/- प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.mandatory")
    assert claim.value == 500
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "document"


def test_devanagari_ru_in_span_validates_amount() -> None:
    text = "शुल्क: रू 1,000 प्रति वर्ष\n"
    document = FeeStructure(mandatory_fees=field("शुल्क: रू 1,000 प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.value == 1000
    assert claim.unit == "INR"
    assert claim.qualifier["period"] == "per_year"


def test_devanagari_glued_zero_is_currency_artifact_not_amount() -> None:
    """``रू0 500/-``: the glued 0 is a danda/OCR artifact on the currency
    token, never an amount of zero — the amount is 500, in INR (both
    spellings). A bare ``रू0`` with no following amount still refuses coded."""
    for spelling in ("रू0", "रु0"):
        text = f"शुल्क: {spelling} 500/- प्रति वर्ष\n"
        document = FeeStructure(mandatory_fees=field(f"शुल्क: {spelling} 500/- प्रति वर्ष"))

        result = validate_document(
            document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED
        )

        assert result.rejections == [], spelling
        claim = next(item for item in result.claims if item.predicate == "fee.mandatory")
        assert claim.value == 500, spelling
        assert claim.unit == "INR", spelling

    # Bare artifact token alone: currency printed, no amount — coded refusal.
    text = "शुल्क: रू0 प्रति वर्ष\n"
    document = FeeStructure(mandatory_fees=field("शुल्क: रू0 प्रति वर्ष"))
    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    assert [r.reason for r in result.rejections] == ["unparseable_value"]


def test_devanagari_glued_zero_glued_to_previous_word_resolves_currency() -> None:
    """Doc192 shape: conversion glues the token to the previous word with
    no space (``शुल्करू0 500/-``). The 0-terminated alternative is exempt
    from the preceding-Devanagari lookbehind (the trailing 0 is the
    boundary), while the bare token keeps it: longer words stay excluded."""
    from fmd.extract.validate import printed_currency

    assert printed_currency("शुल्करू0 500/-") == "INR"
    assert printed_currency("शुल्करु0 500/-") == "INR"
    # Buried inside longer Devanagari words: still never a currency token
    # (रूप = form, रुचि, and रूपया buried after a Devanagari letter).
    assert printed_currency("रूप 500") is None
    assert printed_currency("रुचि 500") is None
    assert printed_currency("शुल्करूपया 500") is None
    assert printed_currency("रूप0 500") is None

    # Direct span: the amount parses in INR.
    text = "शुल्करू0 500/- प्रति वर्ष\n"
    document = FeeStructure(mandatory_fees=field("शुल्करू0 500/- प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.mandatory")
    assert claim.value == 500
    assert claim.unit == "INR"
    assert claim.qualifier["period"] == "per_year"

    # Document-token path: the one glued token on its own line lends its
    # currency to a bare amount in the same document scope.
    text = "शुल्क विवरण शुल्करू0\nआवेदन शुल्क 500/- प्रति वर्ष\n"
    document = FeeStructure(mandatory_fees=field("आवेदन शुल्क 500/- प्रति वर्ष"))

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.mandatory")
    assert claim.value == 500
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "document"

    # Bare glued token alone: currency printed, no amount — coded refusal.
    text = "शुल्करू0 प्रति वर्ष\n"
    document = FeeStructure(mandatory_fees=field("शुल्करू0 प्रति वर्ष"))
    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    assert [r.reason for r in result.rejections] == ["unparseable_value"]


# -------------------------------------------- normalisation never accepts a lie
# The three unresolved spans in the scale-50 run were checked against their
# documents: a Hindi quote that drops printed characters, an ellipsis-joined
# two-column quote, and a programme name that occurs nowhere. Presentation
# variants normalise; visible differences still reject.


def test_zero_width_formatting_characters_are_ignored_on_both_sides() -> None:
    text = "Fee: 1000 INR per year\n"
    resolution = resolve_quote(text, "Fee: 1000\u200b INR per year")

    assert resolution.status == "resolved"
    assert resolution.match is not None
    assert resolution.match.mode == "normalised"
    assert text[resolution.match.start : resolution.match.end] == "Fee: 1000 INR per year"


def test_unicode_dash_and_bracket_variants_normalise() -> None:
    text = "Session 2024-25 [provisional]\n"

    dash = resolve_quote(text, "Session 2024\u201025")
    bracket = resolve_quote(text, "Session 2024-25 \u2045provisional\u2046")

    assert dash.status == "resolved"
    assert bracket.status == "resolved"


def test_an_ellipsis_joined_quote_is_never_verbatim() -> None:
    text = (
        "The Act received the assent of the President on 4th March, 2014.\n"
        "The University is an institution of national importance.\n"
    )
    quote = (
        "The Act received the assent of the President on 4th March, 2014... "
        "The University is an institution of national importance."
    )

    resolution = resolve_quote(text, quote)

    assert resolution.status == "unresolved"
    assert "does not occur" in resolution.detail


def test_a_quote_that_inserts_a_printed_character_is_not_accepted() -> None:
    # The document prints "शक्त"; the model quote printed "शक्ति".
    resolution = resolve_quote("गति शक्त विश्वविद्यालय", "गति शक्ति विश्वविद्यालय")

    assert resolution.status == "unresolved"


def test_a_span_without_a_grade_still_rejects() -> None:
    from fmd.extract.schemas import Accreditation

    document = Accreditation(naac_grade=field("NAAC Accredited"))
    result = validate(document, "NAAC Accredited\n")

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "naac_grade")
    assert rejection.reason == "unparseable_value"
    assert "no grade" in rejection.detail


@pytest.mark.parametrize("grade", ["O", "A++", "A+", "A", "B++", "B+", "B", "C+", "C", "D"])
def test_every_accepted_grade_round_trips_without_truncation(grade: str) -> None:
    """``A+``/``A++`` must never be stored as ``A`` (the old word-boundary bug)."""
    text = f"NAAC Grade: {grade}\n"
    document = Accreditation(naac_grade=field(f"NAAC Grade: {grade}"))

    result = validate(document, text)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "accreditation.naac_grade")
    assert claim.value == grade
    assert claim.unit == "grade"


def test_grade_normalises_case_and_whitespace_only() -> None:
    text = "NAAC Grade: a +\n"
    document = Accreditation(naac_grade=field("NAAC Grade: a +"))

    result = validate(document, text)

    claim = next(item for item in result.claims if item.predicate == "accreditation.naac_grade")
    assert claim.value == "A+"


def test_lowercase_article_is_not_read_as_a_grade() -> None:
    text = "The college has a grade of B++ from NAAC.\n"
    document = Accreditation(naac_grade=field("a grade of B++"))

    result = validate(document, text)

    claim = next(item for item in result.claims if item.predicate == "accreditation.naac_grade")
    assert claim.value == "B++"


@pytest.mark.parametrize("quote", ["NAAC Grade: E", "NAAC Grade: A+++", "NAAC Grade: AA"])
def test_invalid_grade_rejects(quote: str) -> None:
    document = Accreditation(naac_grade=field(quote))

    result = validate(document, quote + "\n")

    assert result.claims == []
    rejection = next(item for item in result.rejections if item.field == "naac_grade")
    assert rejection.reason == "unparseable_value"


def test_real_style_naac_quote_keeps_the_full_grade() -> None:
    text = (
        "The Institution is accredited with NAAC Grade A+ (CGPA 3.51) for a period of five years.\n"
    )
    quote = "NAAC Grade A+ (CGPA 3.51)"
    document = Accreditation(naac_grade=field(quote))

    result = validate(document, text)

    claim = next(item for item in result.claims if item.predicate == "accreditation.naac_grade")
    assert claim.value == "A+"
    assert claim.quote == quote


# ------------------------------------------------------- structured abstain flags


def flagged(
    reason: str, *, text: str = "because", pages: list[int] | None = None
) -> ExtractedField:
    from fmd.extract.schemas import AbstainFlag

    return ExtractedField(
        quote=None,
        reason_if_null=text,
        abstain=AbstainFlag(
            reason_code=reason,  # type: ignore[arg-type]
            reason_text=text,
            pages_examined=pages,
        ),
    )


@pytest.mark.parametrize(
    "reason", ["not_in_source", "not_visible", "not_requested", "extraction_failed"]
)
def test_each_abstain_reason_survives_into_the_field_outcome(reason: str) -> None:
    result = validate(placement(highest_package=flagged(reason, pages=[3])))

    outcome = outcome_for(result, "highest_package")
    assert outcome.outcome == "abstained"  # UNKNOWN stays a value, never 0/50
    assert outcome.abstain == {
        "field": "highest_package",
        "reason_code": reason,
        "reason_text": "because",
        "pages_examined": [3],
    }
    assert result.flags_by_reason() == {reason: 1}


def test_the_pipeline_fills_the_field_name_never_trusts_the_model() -> None:
    from fmd.extract.schemas import AbstainFlag

    field_with_lie = ExtractedField(
        quote=None,
        abstain=AbstainFlag(field="some_other_field", reason_code="not_in_source"),
    )

    result = validate(placement(highest_package=field_with_lie))

    assert outcome_for(result, "highest_package").abstain["field"] == "highest_package"


def test_flags_aggregate_by_reason_and_leave_unflagged_abstains_countable() -> None:
    result = validate(
        placement(
            highest_package=flagged("not_in_source"),
            recruiters_count=flagged("not_visible"),
            outcome_basis=flagged("extraction_failed"),
        )
    )

    assert result.flags_by_reason() == {
        "extraction_failed": 1,
        "not_in_source": 1,
        "not_visible": 1,
    }
    # Every flagged field is still an abstention (UNKNOWN is a value), and the
    # remaining silent nulls stay countable beside the flags.
    assert all(item.outcome == "abstained" for item in result.outcomes if item.abstain)
    assert len(result.flags()) == 3
    assert (
        sum(1 for item in result.outcomes if item.outcome == "abstained" and item.abstain is None)
        == 2
    )


def test_a_quote_wins_over_a_contradictory_abstain_flag() -> None:
    from fmd.extract.schemas import AbstainFlag

    contradictory = ExtractedField(
        quote="Eligible students: 120",
        confidence=0.9,
        abstain=AbstainFlag(reason_code="not_visible"),
    )

    result = validate(placement(eligible_count=contradictory))

    assert outcome_for(result, "eligible_count").outcome == "resolved"
    assert result.flags() == []  # metadata never overrides evidence


# ------------------------------------------------------------------ quote-content guards

REJECTION_FIXTURES = Path(__file__).parent / "fixtures" / "extract" / "verification_rejections.json"


def _rejection_cases() -> list[dict]:
    return json.loads(REJECTION_FIXTURES.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case", _rejection_cases(), ids=[str(case["id"]) for case in _rejection_cases()]
)
def test_measured_verification_rejections_are_stopped_at_extraction(case: dict) -> None:
    """The seven claims the verifier rejected on the scale-50 run.

    Each one is a quote that resolves but is not the field's evidence (a
    legislative establishment clause, a curriculum authority, a class count
    posing as the eligible cohort). The verifier was right to reject all
    seven; the extraction guard now stops the same shape one stage earlier,
    so no claim and no repair call are spent on it. The fixture stores the
    verbatim quote and its source window from the run.
    """
    document = FAMILIES[case["family"]](
        **{name: ExtractedField(**field) for name, field in case["fields"].items()}
    )

    result = validate(document, case["text"])

    outcomes = {outcome.field: outcome.outcome for outcome in result.outcomes}
    for name, expected in case["expected"].items():
        assert outcomes[name] == expected
    # The fields the fixture does not populate stay silent abstentions, never claims.
    assert all(
        outcome == "abstained" for name, outcome in outcomes.items() if name not in case["expected"]
    )
    assert result.claims == []
    assert result.rejections and all(
        rejection.reason == "guard_violation" for rejection in result.rejections
    )


def test_eligible_wording_in_the_row_or_column_label_still_counts() -> None:
    """The guard is about the source's own wording, not a blanket number ban."""
    document = PlacementReport(
        eligible_count=ExtractedField(quote="120", context="Eligible for placement")
    )

    result = validate(document, "Eligible for placement\n120")

    assert outcome_for(result, "eligible_count").outcome == "resolved"


def test_ugc_act_recognition_wording_is_not_a_legislative_quote() -> None:
    """A recognition clause that cites an Act is still recognition, not establishment."""
    quote = "The College is recognised under Section 2(f) of the UGC Act."
    document = Accreditation(institution_recognition_status=ExtractedField(quote=quote))

    result = validate(document, quote)

    assert outcome_for(result, "institution_recognition_status").outcome == "resolved"


def test_recognition_value_is_normalised_and_raw_is_kept() -> None:
    """The claim value is the scoring vocabulary; the wording stays in qualifier."""
    quote = "2(f) & 12B"
    document = Accreditation(institution_recognition_status=ExtractedField(quote=quote))

    result = validate(document, quote)

    claim = result.claims[0]
    assert claim.predicate == "accreditation.institution_recognition_status"
    assert claim.value == "recognised"
    assert claim.qualifier["raw_value"] == quote
    assert claim.qualifier["recognition_components"] == ["12b", "2f"]


def test_naac_grade_sentence_records_the_grade_and_the_raw_wording() -> None:
    quote = "Accredited by the NAAC with an 'A' Grade"
    document = Accreditation(institution_recognition_status=ExtractedField(quote=quote))

    result = validate(document, quote)

    claim = result.claims[0]
    assert claim.value == "A"
    assert claim.qualifier["raw_value"] == quote
    assert claim.qualifier["recognition_kind"] == "naac_grade"


def test_body_with_a_grade_record_is_kept() -> None:
    text = "University Grants Commission\nGrade: A+"
    document = Accreditation(
        naac_grade=ExtractedField(quote="Grade: A+"),
        recognition_body=ExtractedField(quote="University Grants Commission"),
    )

    result = validate(document, text)

    assert outcome_for(result, "recognition_body").outcome == "resolved"


def test_body_from_a_ugc_act_recognition_clause_is_kept():
    """An Act citation that names the regulator is recognition, not establishment."""
    quote = "UNIVERSITY LISTED IN UGC AS PER THE SECTION 2(F) OF THE UGC ACT, 1956"
    document = Accreditation(
        institution_recognition_status=ExtractedField(quote=quote),
        recognition_body=ExtractedField(quote=quote),
    )

    result = validate(document, quote)

    assert outcome_for(result, "institution_recognition_status").outcome == "resolved"
    assert outcome_for(result, "recognition_body").outcome == "resolved"


# ------------------------------------------------- rejection forensics (table rows, units, scope)


class _Table:
    """Duck-typed acquisition table: rows, page, cells, uncertainty flag."""

    def __init__(self, rows, *, page=1, cells=None, uncertain=False):
        self.rows = rows
        self.page = page
        self.cells = cells or []
        self.column_header_uncertain = uncertain


def test_label_and_value_in_separate_cells_resolve_to_the_verbatim_value_cell() -> None:
    """A label+value quote is composed from one row; only the cell is published."""
    text = "Fee details\nParticulars Amount\nHostel Fee\n₹ 8500.00 per year\n"
    tables = [_Table([["Particulars", "Amount"], ["Hostel Fee", "₹ 8500.00"]])]
    document = FeeStructure(
        hostel_amount=field("Hostel Fee 8500.00", context="Hostel Fee"),
        fee_period=field("per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.hostel")
    assert claim.quote == "₹ 8500.00"
    assert text[claim.char_start : claim.char_end] == claim.quote
    assert claim.qualifier["disambiguation"] == "table_row"
    assert claim.qualifier["row"]["row_label"] == "Hostel Fee"


def test_composed_table_quote_without_context_resolves_when_one_row_prints_it() -> None:
    text = "Fee Head Particulars Amount (₹)\nHostel Fee Hostel\n8500.00 per year\n"
    tables = [
        _Table(
            [
                ["Fee Head", "Particulars", "Amount (₹)"],
                ["Hostel Fee", "Hostel", "8500.00"],
            ]
        )
    ]
    document = FeeStructure(
        hostel_amount=field("Hostel Fee 8500.00"),
        fee_period=field("per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.hostel")
    assert claim.quote == "8500.00"
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "column_header"
    assert claim.qualifier["disambiguation"] == "table_row"


def test_a_composed_quote_that_cannot_be_anchored_rejects_with_the_precise_reason() -> None:
    # The row's cells are not printed in the document text: no verbatim anchor.
    text = "Fee details only\n"
    tables = [_Table([["Particulars", "Amount"], ["Hostel Fee", "8500.00"]])]
    document = FeeStructure(hostel_amount=field("Hostel Fee 8500.00"))

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    rejection = next(item for item in result.rejections if item.field == "hostel_amount")
    assert rejection.reason == "unresolved_span"
    assert "row cannot be located verbatim in the text" in rejection.detail


def test_currency_is_borrowed_from_the_header_without_cell_links() -> None:
    """The column header is geometry: it labels the cell even with no cell links."""
    text = "Fee Head Amount (₹)\nTuition fee 85000 per year\n"
    tables = [_Table([["Fee Head", "Amount (₹)"], ["Tuition fee", "85000"]])]
    document = FeeStructure(
        tuition_amount=field("85000", context="Tuition fee"),
        fee_period=field("per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.value == 85000
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "column_header"


def test_a_money_value_cell_keeps_its_printed_currency() -> None:
    text = "Fee Head Amount\nTuition fee ₹ 85000 per year\n"
    tables = [_Table([["Fee Head", "Amount"], ["Tuition fee", "₹ 85000"]])]
    document = FeeStructure(
        tuition_amount=field("Tuition fee 85000", context="Tuition fee"),
        fee_period=field("per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.quote == "₹ 85000"
    assert claim.unit == "INR"


def test_bare_rate_inherits_the_percent_unit_from_its_column_header() -> None:
    text = "Particulars Placement %\nStudents placed 80\nEligible students 100\n"
    tables = [
        _Table(
            [
                ["Particulars", "Placement %"],
                ["Students placed", "80"],
                ["Eligible students", "100"],
            ]
        )
    ]
    document = PlacementReport(
        placement_rate=field("80", context="Students placed"),
        eligible_count=field("Eligible students 100"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    rate = next(item for item in result.claims if item.predicate == "placement.rate")
    assert rate.value == pytest.approx(0.8)
    assert rate.qualifier["denominator"] == 100


def test_count_words_and_lpa_across_a_line_break_still_parse() -> None:
    """Regression: printed number words and a magnitude split by a newline."""
    curriculum = validate(Curriculum(semester_count=field("three semesters")), "three semesters")
    assert next(c for c in curriculum.claims if c.predicate == "curriculum.semesters").value == 3

    placement_result = validate(
        PlacementReport(median_salary=field("6 \nLPA")), "Median salary\n6 \nLPA\n"
    )
    salary = next(c for c in placement_result.claims if c.predicate == "salary.median")
    assert salary.value == 600000
    assert salary.qualifier["magnitude_text"] == "LPA"


def test_body_without_a_record_or_issuing_wording_is_an_orphan() -> None:
    text = "NIRF Ranking 2024\nMinistry of Education\n"
    document = Accreditation(recognition_body=field("Ministry of Education"))

    result = validate(document, text)

    outcome = outcome_for(result, "recognition_body")
    assert outcome.outcome == "rejected_guard:orphan_body"


def test_body_with_a_failed_record_attempt_is_rejected_as_body_without_a_record() -> None:
    # The grade was attempted (quoted) but never resolved: the body issued nothing.
    text = "Ministry of Education\nSomething unrelated\n"
    document = Accreditation(
        recognition_body=field("Ministry of Education"),
        naac_grade=field("Something unrelated"),
    )

    result = validate(document, text)

    outcome = outcome_for(result, "recognition_body")
    assert outcome.outcome == "rejected_guard:body_without_a_record"


def test_body_with_issuing_wording_survives_without_a_record() -> None:
    text = "Accredited by NAAC\n"
    document = Accreditation(recognition_body=field("Accredited by NAAC"))

    result = validate(document, text)

    assert outcome_for(result, "recognition_body").outcome == "resolved"


def test_institution_level_recognition_is_rerouted_not_rejected(registry) -> None:
    quote = "NAAC accredited with A+ grade"
    document = Accreditation(recognition_status=field(quote))

    result = validate_document(
        document,
        quote,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        predicate_rules=registry.predicates,
    )

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.predicate == "accreditation.institution_recognition_status"
    assert claim.qualifier["rerouted_from"] == "accreditation.recognition_status"


def test_a_bare_grade_in_the_institution_status_slot_reroutes_to_the_grade_predicate() -> None:
    """A grade is not a recognition status: the claim moves to its owning field."""
    document = Accreditation(institution_recognition_status=field("A+"))

    result = validate(document, "A+")

    assert result.rejections == []
    claim = result.claims[0]
    assert claim.predicate == "accreditation.naac_grade"
    assert claim.value == "A+"
    assert claim.unit == "grade"
    assert claim.qualifier["rerouted_from"] == "accreditation.institution_recognition_status"


def test_a_grade_sentence_in_the_institution_status_slot_stays_a_status() -> None:
    """Only a bare token is a grade fact; a sentence states accreditation."""
    quote = "Accredited by the NAAC with an 'A' Grade"
    document = Accreditation(institution_recognition_status=field(quote))

    result = validate(document, quote)

    claim = result.claims[0]
    assert claim.predicate == "accreditation.institution_recognition_status"
    assert claim.qualifier["recognition_kind"] == "naac_grade"


def test_a_printed_negative_accreditation_answer_is_a_value_with_polarity() -> None:
    quote = "Does your institute have a valid NAAC Accreditation? NO"
    document = Accreditation(institution_recognition_status=field(quote))

    result = validate(document, quote)

    claim = result.claims[0]
    assert claim.value == quote
    assert claim.qualifier["recognition_polarity"] == "negative"


def test_a_printed_positive_accreditation_answer_records_positive_polarity() -> None:
    quote = "Does your institute have a valid NAAC Accreditation? YES"
    document = Accreditation(institution_recognition_status=field(quote))

    result = validate(document, quote)

    assert result.claims[0].qualifier["recognition_polarity"] == "positive"


def test_inline_currency_words_supply_the_sibling_currency() -> None:
    """``Indian Rupees`` is a printed currency declaration, not a default."""
    text = "Indian Rupees\nTuition 85000 per year\n"
    document = FeeStructure(
        currency=field("Indian Rupees"),
        tuition_amount=field("85000 per year"),
    )

    result = validate(document, text)

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "sibling:fee.currency"


def test_a_currency_word_in_the_quote_borrows_its_code_from_the_header() -> None:
    """``Rs. 300000`` composed against a row whose header declares the currency."""
    text = "Fee Head Amount (Rs.)\nTuition fee 300000 per year\n"
    tables = [_Table([["Fee Head", "Amount (Rs.)"], ["Tuition fee", "300000"]])]
    document = FeeStructure(
        tuition_amount=field("Rs. 300000", context="Tuition fee"),
        fee_period=field("per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.quote == "300000"
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "column_header"


def test_a_value_cell_never_anchors_inside_a_longer_number() -> None:
    """A cell ``8500`` is not anchored inside the printed ``18500``."""
    text = "Particulars Amount\nHostel Fee\n18500\n"
    tables = [_Table([["Particulars", "Amount"], ["Hostel Fee", "8500"]])]
    document = FeeStructure(hostel_amount=field("Hostel Fee 8500"))

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    rejection = next(item for item in result.rejections if item.field == "hostel_amount")
    assert rejection.reason == "unresolved_span"
    assert "occurs 0 times in the row" in rejection.detail


def test_a_bare_money_quote_borrows_the_value_cells_printed_currency() -> None:
    text = "Particulars Amount\nTuition fee ₹ 85000 per year\n"
    tables = [_Table([["Particulars", "Amount"], ["Tuition fee", "₹ 85000"]])]
    document = FeeStructure(
        tuition_amount=field("85000", context="Tuition fee"),
        fee_period=field("per year"),
    )

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.unit == "INR"
    assert claim.qualifier["currency_source"] == "value_cell"


def test_a_quote_that_prints_the_period_keeps_it_beside_a_bare_value_cell() -> None:
    """The row's value cell never replaces a quote that prints the period."""
    text = "Particulars Amount (INR) Period\nTuition fee 85000 per year\n"
    tables = [
        _Table(
            [
                ["Particulars", "Amount (INR)", "Period"],
                ["Tuition fee", "85000", "per year"],
            ]
        )
    ]
    document = FeeStructure(tuition_amount=field("85000 per year", context="Tuition fee"))

    result = validate_document(
        document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED, tables=tables
    )

    assert result.rejections == []
    claim = next(item for item in result.claims if item.predicate == "fee.tuition")
    assert claim.value == 85000
    assert claim.qualifier["period"] == "per_year"


# ------------------------------------------------------- inline currency
# A fee table often prints "Rs." only beside its amounts, so the currency
# field has no standalone quote of its own. The amount's verbatim span is then
# the currency's evidence: one agreeing code is derived from it, disagreeing
# codes are never guessed.


def test_inline_amount_carries_its_currency_when_no_standalone_quote_exists() -> None:
    text = "Course Fee Rs. 35000/-\nAll fees are charged per year.\n"
    document = FeeStructure(
        currency=ExtractedField(
            quote=None,
            abstain={
                "reason_code": "extraction_failed",
                "reason_text": "the currency is readable only inline with the amounts",
            },
        ),
        fee_period=field("All fees are charged per year"),
        tuition_amount=field("Course Fee Rs. 35000/-"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.rejections == []
    currency = next(claim for claim in result.claims if claim.predicate == "fee.currency")
    assert currency.value == "INR"
    assert currency.quote == "Course Fee Rs. 35000/-"
    assert currency.method == "derived"
    assert currency.qualifier["derived_from"] == "inline_amount"
    outcome = outcome_for(result, "currency")
    assert outcome.outcome == "resolved"
    assert outcome.abstain is None
    assert outcome.detail == "derived_from:inline_amount"
    tuition = next(claim for claim in result.claims if claim.predicate == "fee.tuition")
    assert tuition.unit == "INR"


def test_disagreeing_inline_currencies_are_never_guessed() -> None:
    text = "Course Fee Rs. 35000/- per year\nHostel Fee $ 500 per year\n"
    document = FeeStructure(
        currency=ExtractedField(quote=None),
        tuition_amount=field("Course Fee Rs. 35000/- per year"),
        hostel_amount=field("Hostel Fee $ 500 per year"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert "fee.currency" not in {claim.predicate for claim in result.claims}
    assert outcome_for(result, "currency").outcome == "abstained"
    units = {
        claim.predicate: claim.unit
        for claim in result.claims
        if claim.predicate in {"fee.tuition", "fee.hostel"}
    }
    assert units == {"fee.tuition": "INR", "fee.hostel": "USD"}
