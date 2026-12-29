"""Extract phase-1 money/duration fixes: document currency context and
composite printed durations.

Measured defects (phase-extract-1): bare annexure amounts lost because the
currency token printed elsewhere in the document (doc301 shape), and printed
composite durations lost to multi-unit refusals (doc200/doc204/doc208
shapes). All offline; spans stay the full printed phrases.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fmd.extract.schemas import Curriculum, FeeStructure
from fmd.extract.schemas.base import ExtractedField
from fmd.extract.validate import validate_document

OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)


def _field(quote: str) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=0.9)


def _abstain(reason: str) -> ExtractedField:
    return ExtractedField(
        quote=None,
        abstain={"reason_code": reason, "reason_text": "no standalone currency quote"},
    )


def _by_predicate(result) -> dict[str, object]:
    return {claim.predicate: claim for claim in result.claims}


# ------------------------------------------------------------------- currency

ANNEXURE = "Annexure II\nTuition fee 85000 per year\nHostel fee 24000 per year\n"


def test_bare_annexure_amounts_take_the_documents_printed_currency_token() -> None:
    """Doc301 shape: amounts bare, one currency token in its own sentence."""
    text = ANNEXURE + "All amounts payable in Indian Rupees.\n"
    document = FeeStructure(
        currency=_abstain("not_in_source"),
        tuition_amount=_field("Tuition fee 85000 per year"),
        hostel_amount=_field("Hostel fee 24000 per year"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    claims = _by_predicate(result)
    tuition = claims["fee.tuition"]  # type: ignore[index]
    assert tuition.value == 85000  # type: ignore[attr-defined]
    assert tuition.unit == "INR"  # type: ignore[attr-defined]
    # Basis recorded, never inferred silently.
    assert tuition.qualifier["currency_source"] == "sibling:fee.currency"  # type: ignore[index]
    currency = claims["fee.currency"]  # type: ignore[index]
    assert currency.value == "INR"  # type: ignore[attr-defined]
    assert currency.qualifier["derived_from"] == "document_inline_token"  # type: ignore[index]
    assert currency.method == "derived"  # type: ignore[attr-defined]


def test_bare_amounts_still_refuse_with_no_currency_token_anywhere() -> None:
    document = FeeStructure(
        currency=_abstain("not_in_source"),
        tuition_amount=_field("Tuition fee 85000 per year"),
    )

    result = validate_document(
        document, ANNEXURE, extraction_id=1, entity_id=2, observed_at=OBSERVED
    )

    assert "fee.tuition" not in _by_predicate(result)
    rejection = next(r for r in result.rejections if r.field == "tuition_amount")
    assert rejection.reason == "unparseable_unit"
    assert "no currency" in rejection.detail


def test_document_token_is_the_fallback_when_no_currency_field_resolved() -> None:
    text = ANNEXURE + "Fees are quoted in INR.\n"
    document = FeeStructure(
        tuition_amount=_field("Tuition fee 85000 per year"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    tuition = _by_predicate(result)["fee.tuition"]  # type: ignore[index]
    assert tuition.unit == "INR"  # type: ignore[attr-defined]
    assert tuition.qualifier["currency_source"] == "document"  # type: ignore[index]


def test_two_competing_document_currencies_never_supply_bare_amounts() -> None:
    text = ANNEXURE + "Amounts in Indian Rupees. Scholarships in USD.\n"
    document = FeeStructure(
        currency=_abstain("not_in_source"),
        tuition_amount=_field("Tuition fee 85000 per year"),
    )

    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert "fee.tuition" not in _by_predicate(result)
    assert "fee.currency" not in _by_predicate(result)


# --------------------------------------------------------- composite durations


def _curriculum(text: str, *, duration: str | None, internship: str | None):
    document = Curriculum(
        duration_months=_field(duration) if duration else None,
        internship_months=_field(internship) if internship else None,
    )
    return validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)


def test_including_phrase_gives_total_and_internship_component() -> None:
    """Doc200 shape, number words: total 48 contains internship 12."""
    phrase = "four years including one year of Internship"
    text = f"B.Sc. MLT duration: {phrase}\n"
    result = _curriculum(text, duration=phrase, internship=phrase)

    claims = _by_predicate(result)
    duration = claims["curriculum.duration_months"]  # type: ignore[index]
    internship = claims["curriculum.internship_months"]  # type: ignore[index]
    assert duration.value == 48  # type: ignore[attr-defined]
    assert internship.value == 12  # type: ignore[attr-defined]
    # Span is the full printed phrase on both claims.
    assert duration.quote == phrase  # type: ignore[attr-defined]
    assert internship.quote == phrase  # type: ignore[attr-defined]
    assert "composite_including" in duration.qualifier["duration_basis"]  # type: ignore[index]
    assert internship.qualifier["duration_basis"] == (  # type: ignore[index]
        "composite_including_internship: the printed internship component inside the stated total"
    )
    assert duration.qualifier["number_words"] == "four"  # type: ignore[index]
    assert internship.qualifier["number_words"] == "one"  # type: ignore[index]


def test_including_phrase_with_digits() -> None:
    phrase = "4 years including 6 months internship"
    text = f"Duration {phrase}\n"
    result = _curriculum(text, duration=phrase, internship=phrase)

    claims = _by_predicate(result)
    assert claims["curriculum.duration_months"].value == 48  # type: ignore[attr-defined]
    assert claims["curriculum.internship_months"].value == 6  # type: ignore[attr-defined]


def test_ampersand_internship_captures_component_but_refuses_ambiguous_total() -> None:
    """Doc208 shape, pinned semantics: '3 years & 6 months internship' does
    not say whether the 3 years already include the 6 internship months
    (36 total) or sit beside them (42). The duration therefore refuses —
    a total either way would be a guess — while the labelled internship
    component captures on its own field.
    """
    phrase = "3 years & 6 months internship"
    text = f"Programme structure: {phrase}\n"
    result = _curriculum(text, duration=phrase, internship=phrase)

    claims = _by_predicate(result)
    assert claims["curriculum.internship_months"].value == 6  # type: ignore[attr-defined]
    assert "curriculum.duration_months" not in claims
    rejection = next(r for r in result.rejections if r.field == "duration_months")
    assert rejection.reason == "unparseable_value"
    assert "refusing to guess" in rejection.detail


def test_plain_years_months_sum_to_the_total() -> None:
    phrase = "3 years 6 months"
    text = f"Duration: {phrase}\n"
    result = _curriculum(text, duration=phrase, internship=None)

    duration = _by_predicate(result)["curriculum.duration_months"]  # type: ignore[index]
    assert duration.value == 42  # type: ignore[attr-defined]
    assert duration.qualifier["duration_basis"] == (  # type: ignore[index]
        "composite_sum: years and months components sum to the total"
    )


def test_ampersand_without_internship_word_sums() -> None:
    phrase = "3 years & 6 months"
    text = f"Duration: {phrase}\n"
    result = _curriculum(text, duration=phrase, internship=None)

    duration = _by_predicate(result)["curriculum.duration_months"]  # type: ignore[index]
    assert duration.value == 42  # type: ignore[attr-defined]


def test_including_component_without_internship_word_is_no_internship() -> None:
    phrase = "four years including one year"
    text = f"Duration: {phrase}\n"
    result = _curriculum(text, duration=phrase, internship=phrase)

    claims = _by_predicate(result)
    assert claims["curriculum.duration_months"].value == 48  # type: ignore[attr-defined]
    assert "curriculum.internship_months" not in claims
    rejection = next(r for r in result.rejections if r.field == "internship_months")
    assert rejection.reason == "unparseable_value"
