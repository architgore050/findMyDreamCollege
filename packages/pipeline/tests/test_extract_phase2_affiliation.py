"""Extract phase-2 Fix 3 (extractor side): deterministic affiliation guard.

A bare university name (the offering institution's own footer name, a
publisher imprint) proposed as ``affiliated_university`` abstains at
extraction unless explicit affiliation wording appears in the quote's
neighbourhood. Offline only.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fmd.extract.schemas import Accreditation, Curriculum
from fmd.extract.schemas.base import ExtractedField
from fmd.extract.validate import (
    _AFFILIATION_UNDER,
    _AFFILIATION_WORDING,
    validate_document,
)

OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)


def _field(quote: str) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=0.9)


def _curriculum_affiliation(text: str, quote: str):
    document = Curriculum(affiliated_university=_field(quote))
    return validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)


def test_publisher_only_neighbourhood_abstains_with_coded_guard() -> None:
    """Doc204 shape: an ordinances publisher is not an affiliation."""
    name = "Rajiv Gandhi University of Health Sciences"
    text = f"Ordinances, published by {name}, Bengaluru.\nB.Sc. MLT syllabus.\n"
    result = _curriculum_affiliation(text, name)

    assert result.claims == []
    rejection = next(r for r in result.rejections if r.field == "affiliated_university")
    assert rejection.reason == "guard_violation"
    assert rejection.guard == "affiliation_wording_missing"
    outcome = next(o for o in result.outcomes if o.field == "affiliated_university")
    assert outcome.outcome == "rejected_guard:affiliation_wording_missing"
    # Absence evidence is self-describing: the patterns searched for are
    # recorded beside the empty token list (tokens/distance semantics
    # unchanged).
    evidence = rejection.guard_evidence
    assert evidence is not None
    assert evidence["tokens"] == []
    assert evidence["distance_chars"] is None
    assert evidence["searched_for"] == [
        _AFFILIATION_WORDING.pattern,
        _AFFILIATION_UNDER.pattern,
    ]
    assert any("affiliat" in pattern for pattern in evidence["searched_for"])
    assert any("under" in pattern for pattern in evidence["searched_for"])
    assert rejection.as_dict()["guard_evidence"] == evidence


def test_self_name_footer_neighbourhood_abstains() -> None:
    """Doc200 shape: the issuer's own footer name proves only who issued it."""
    name = "Indira Gandhi National Open University"
    text = f"Diploma in Medical Laboratory Technology\n{name} | www.ignou.ac.in\n"
    result = _curriculum_affiliation(text, name)

    assert result.claims == []
    rejection = next(r for r in result.rejections if r.field == "affiliated_university")
    assert rejection.guard == "affiliation_wording_missing"


def test_explicit_affiliated_to_wording_passes() -> None:
    phrase = "affiliated to Manipal University"
    text = f"The City Institute is {phrase} for the B.Sc. MLT programme.\n"
    result = _curriculum_affiliation(text, phrase)

    assert [claim.predicate for claim in result.claims] == ["curriculum.affiliated_university"]
    assert not result.rejections


def test_explicit_wording_near_a_bare_name_span_passes() -> None:
    """The span may be the name alone when the wording sits beside it."""
    text = "The institute is affiliated to Manipal University, Jaipur.\n"
    result = _curriculum_affiliation(text, "Manipal University")

    assert [claim.predicate for claim in result.claims] == ["curriculum.affiliated_university"]


def test_under_name_university_wording_passes() -> None:
    text = "The college runs B.Sc. MLT under Manipal University.\n"
    result = _curriculum_affiliation(text, "Manipal University")

    assert [claim.predicate for claim in result.claims] == ["curriculum.affiliated_university"]


def test_generic_under_the_university_does_not_pass() -> None:
    text = "The college is governed under the university regulations.\n"
    result = _curriculum_affiliation(text, "the university regulations")

    assert result.claims == []
    rejection = next(r for r in result.rejections if r.field == "affiliated_university")
    assert rejection.guard == "affiliation_wording_missing"


def test_accreditation_family_affiliation_guard_applies_too() -> None:
    name = "Some Other University"
    text = f"Certificate issued by {name}.\n"
    document = Accreditation(affiliated_university=_field(name))
    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)

    assert result.claims == []
    rejection = next(r for r in result.rejections if r.field == "affiliated_university")
    assert rejection.guard == "affiliation_wording_missing"


def test_wording_far_outside_the_neighbourhood_does_not_pass() -> None:
    """Affiliation wording 500 chars away is a different statement."""
    name = "Manipal University"
    far = "affiliated to " + "x" * 400 + " "
    text = f"{far}{name} published this syllabus.\n"
    result = _curriculum_affiliation(text, name)

    assert result.claims == []
