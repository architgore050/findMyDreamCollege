"""Extract phase-2 Fix 2: duration grammar completion.

Shapes measured live: a parenthetical restatement in a second unit
("four years (Eight Semesters)"), half-year totals ("Three Years and Half
Year", "three and a half years"), and digit-unit forms glued with no space
("4Years", "1year"). Composite semantics pinned in phase 1 are unchanged
(the phase-1 test module still pins doc200/doc208). Offline only.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fmd.extract.schemas import Curriculum
from fmd.extract.schemas.base import ExtractedField
from fmd.extract.validate import _printed_duration_units, validate_document

OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)


def _field(quote: str) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=0.9)


def _curriculum(
    text: str,
    *,
    duration: str | None,
    internship: str | None = None,
    semesters: str | None = None,
):
    document = Curriculum(
        duration_months=_field(duration) if duration else None,
        internship_months=_field(internship) if internship else None,
        semester_count=_field(semesters) if semesters else None,
    )
    return validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)


def _by_predicate(result) -> dict[str, object]:
    return {claim.predicate: claim for claim in result.claims}


# ------------------------------------------------------------------- (c) glued


def test_glued_digit_unit_is_recognised() -> None:
    assert _printed_duration_units("4Years") == {"years"}
    assert _printed_duration_units("1year") == {"years"}
    assert _printed_duration_units("6mos") == {"months"}
    # A unit buried inside a longer word is still not a unit.
    assert _printed_duration_units("xyears") == set()


def test_glued_digit_years_convert_to_months_not_bare_count() -> None:
    """Doc900/898 shapes: "4Years" is 48 months in-band, never out_of_band 4."""
    result = _curriculum("Duration: 4Years\n", duration="4Years")

    duration = _by_predicate(result)["curriculum.duration_months"]  # type: ignore[index]
    assert duration.value == 48  # type: ignore[attr-defined]
    assert duration.qualifier["printed_unit"] == "years"  # type: ignore[index]
    assert duration.qualifier["unit_conversion"] == "years*12=months"  # type: ignore[index]
    assert not result.rejections


def test_glued_digit_year_internship_component() -> None:
    result = _curriculum("Internship: 1year\n", duration=None, internship="1year")

    internship = _by_predicate(result)["curriculum.internship_months"]  # type: ignore[index]
    assert internship.value == 12  # type: ignore[attr-defined]


# ------------------------------------------------------------- (a) parenthetical


def test_parenthetical_restatement_takes_the_stated_total() -> None:
    phrase = "four years (Eight Semesters)"
    text = f"B.Sc. MLT duration: {phrase}\n"
    result = _curriculum(text, duration=phrase, semesters="(Eight Semesters)")

    claims = _by_predicate(result)
    duration = claims["curriculum.duration_months"]  # type: ignore[index]
    assert duration.value == 48  # type: ignore[attr-defined]
    assert duration.quote == phrase  # type: ignore[attr-defined]
    assert "composite_parenthetical" in duration.qualifier["duration_basis"]  # type: ignore[index]
    # The semesters field still captures the parenthetical on its own field.
    assert claims["curriculum.semesters"].value == 8  # type: ignore[attr-defined]


def test_parenthetical_restatement_with_digits_and_glued_units() -> None:
    phrase = "4Years (8Semesters)"
    result = _curriculum(f"Duration {phrase}\n", duration=phrase)

    duration = _by_predicate(result)["curriculum.duration_months"]  # type: ignore[index]
    assert duration.value == 48  # type: ignore[attr-defined]


def test_parenthetical_total_refuses_on_the_internship_field() -> None:
    phrase = "four years (Eight Semesters)"
    result = _curriculum(f"Duration {phrase}\n", duration=None, internship=phrase)

    assert "curriculum.internship_months" not in _by_predicate(result)
    rejection = next(r for r in result.rejections if r.field == "internship_months")
    assert "no internship component" in rejection.detail


# ------------------------------------------------------------------- (b) half year


def test_half_year_word_forms_are_42_months() -> None:
    for phrase in (
        "Three Years and Half Year",
        "three and a half years",
        "three years and half a year",
    ):
        result = _curriculum(f"Duration: {phrase}\n", duration=phrase)

        duration = _by_predicate(result)["curriculum.duration_months"]  # type: ignore[index]
        assert duration.value == 42, phrase  # type: ignore[attr-defined]
        assert "composite_half_year" in duration.qualifier["duration_basis"]  # type: ignore[index]


def test_half_year_digit_forms_are_42_months() -> None:
    for phrase in ("3 and a half years", "3 years and half a year", "3.5 years", "3.5Years"):
        result = _curriculum(f"Duration: {phrase}\n", duration=phrase)

        duration = _by_predicate(result)["curriculum.duration_months"]  # type: ignore[index]
        assert duration.value == 42, phrase  # type: ignore[attr-defined]


def test_bare_half_year_is_six_months() -> None:
    result = _curriculum("Internship: half a year\n", duration=None, internship=None)
    # No field quoted it: nothing captured, nothing rejected.
    assert result.claims == []

    result = _curriculum("Duration: half a year\n", duration="half a year")
    duration = _by_predicate(result)["curriculum.duration_months"]  # type: ignore[index]
    assert duration.value == 6  # type: ignore[attr-defined]


def test_half_year_total_refuses_on_the_internship_field() -> None:
    phrase = "three and a half years"
    result = _curriculum(f"Duration: {phrase}\n", duration=None, internship=phrase)

    assert "curriculum.internship_months" not in _by_predicate(result)
    rejection = next(r for r in result.rejections if r.field == "internship_months")
    assert "no internship component" in rejection.detail


# ------------------------------------------------------------------- refusals kept


def test_unparenthesised_multi_unit_span_still_refuses() -> None:
    phrase = "four years eight semesters"
    result = _curriculum(f"Duration: {phrase}\n", duration=phrase)

    assert "curriculum.duration_months" not in _by_predicate(result)
    assert result.rejections


def test_digit_multi_unit_span_still_refuses() -> None:
    phrase = "3 years 6 semesters"
    result = _curriculum(f"Duration: {phrase}\n", duration=phrase)

    assert "curriculum.duration_months" not in _by_predicate(result)
    rejection = next(r for r in result.rejections if r.field == "duration_months")
    assert rejection.reason == "unparseable_unit"
