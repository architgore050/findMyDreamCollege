"""Pipeline derivations (method=derived) are arithmetic on a printed span."""

from __future__ import annotations

from fmd.db.repositories import ClaimCreate
from fmd.extract.derive import NAAC_VALIDITY_YEARS, derived_accreditation_claims

TEXT = (
    "National Assessment and Accreditation Council\n"
    "258th Meeting of the Standing Committee (8th August 2025)\n"
    "Grade: A++\n"
)


def _claim(
    predicate: str,
    value: object,
    quote: str,
    start: int,
    end: int | None = None,
    *,
    method: str = "extracted",
) -> ClaimCreate:
    return ClaimCreate(
        extraction_id=7,
        entity_id=11,
        predicate=predicate,
        value=value,
        quote=quote,
        char_start=start,
        char_end=end if end is not None else start + len(quote),
        method=method,
    )


def _grade() -> ClaimCreate:
    start = TEXT.index("Grade: A++")
    return _claim("accreditation.naac_grade", "A++", "Grade: A++", start)


def test_standing_committee_date_plus_five_years_is_a_derived_claim() -> None:
    derived = derived_accreditation_claims([_grade()], text=TEXT)
    assert len(derived) == 1
    claim = derived[0]
    assert claim.predicate == "accreditation.valid_until"
    assert claim.value == "2030-08-08"
    assert claim.unit == "date"
    assert claim.method == "derived"
    # The span is the printed source line, and it resolves in the text.
    assert claim.quote == "258th Meeting of the Standing Committee (8th August 2025)"
    assert TEXT[claim.char_start : claim.char_end] == claim.quote
    assert claim.qualifier["derived_from"] == "standing_committee_date"
    assert claim.qualifier["derived_from_value"] == "2025-08-08"
    assert claim.qualifier["validity_years"] == NAAC_VALIDITY_YEARS
    assert claim.qualifier["derivation"] == "naac_standing_committee_date_plus_5y"
    # The derived claim belongs to the same extraction/entity as its input.
    assert (claim.extraction_id, claim.entity_id) == (7, 11)


def test_a_printed_valid_until_wins_over_the_derivation() -> None:
    printed = _claim("accreditation.valid_until", "2029-05-31", "valid until 2029-05-31", 0)
    assert derived_accreditation_claims([_grade(), printed], text=TEXT) == []


def test_no_grade_means_no_validity_derivation() -> None:
    assert derived_accreditation_claims([], text=TEXT) == []
    name_only = _claim("accreditation.institution_name", "KGMU", "KGMU", 0)
    assert derived_accreditation_claims([name_only], text=TEXT) == []


def test_a_header_without_a_parseable_date_is_not_guessed() -> None:
    text = "258th Meeting of the Standing Committee (date not printed)\nGrade: A+"
    grade = _claim("accreditation.naac_grade", "A+", "Grade: A+", text.index("Grade"))
    assert derived_accreditation_claims([grade], text=text) == []


def test_a_document_without_the_standing_committee_line_derives_nothing() -> None:
    text = "NAAC Grade: A+ (valid for five years from issue)"
    grade = _claim("accreditation.naac_grade", "A+", "Grade: A+", text.index("Grade"))
    assert derived_accreditation_claims([grade], text=text) == []
