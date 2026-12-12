"""Pipeline derivations: values computed from an extracted span, method=derived.

The model never computes (prompt rule: "never compute, convert or infer").
Some registry facts are nonetheless defined arithmetic on a printed value: a
NAAC grade is valid for five years from the Standing Committee date (spec 06
§4.3.1). That arithmetic belongs to the pipeline, which records it as a
``method='derived'`` claim quoting the *same* printed text as its input, with
the rule in ``qualifier_json`` so the derivation is auditable and reversible
(invariant 3: every published number resolves to a span).

Only explicit rules live here; nothing is inferred from prose.
"""

from __future__ import annotations

import re
from datetime import date

from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta

from fmd.db.repositories import ClaimCreate

#: Spec 06 §NAAC: a NAAC grade is valid for five years from the Standing
#: Committee date. The number is the specification's, not a guess.
NAAC_VALIDITY_YEARS = 5

#: The header NAAC prints on every Standing Committee results PDF, e.g.
#: "258th Meeting of the Standing Committee (8th August 2025)". Group 2 is the
#: printed date; the whole match is the quote, so the span resolves.
SC_MEETING_DATE = re.compile(
    r"(?i)\b(\d{1,3})(?:st|nd|rd|th)\s+meeting\s+of\s+the\s+standing\s+committee"
    r"\s*\(([^)]+)\)"
)

#: The grade-bearing predicates. A validity date only means something beside
#: one of them: an SC header on a page with no grade is not this institution's.
_GRADE_PREDICATES = frozenset(
    {"accreditation.naac_grade", "accreditation.institution_recognition_status"}
)


def _iso_date(value: object) -> date | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _printed_date(text: str) -> date | None:
    try:
        return date_parser.parse(text, dayfirst=True, fuzzy=True).date()
    except (ValueError, OverflowError, TypeError):
        return None


def derived_accreditation_claims(claims: list[ClaimCreate], *, text: str) -> list[ClaimCreate]:
    """Claims the pipeline may derive from extracted accreditation spans.

    * Standing Committee date + five years -> ``accreditation.valid_until``
      with ``method='derived'``, attached to the grade claim's extraction and
      entity. Skipped when the document prints a ``valid_until`` itself (the
      printed value always wins), when no grade was extracted, or when the
      header date cannot be parsed -- a derivation that would guess is not
      emitted.

    The derived claim quotes the Standing Committee line and spans it in the
    extraction text; the qualifier records the source value and the rule.
    """
    grade = next((claim for claim in claims if claim.predicate in _GRADE_PREDICATES), None)
    if grade is None:
        return []
    if any(claim.predicate == "accreditation.valid_until" for claim in claims):
        return []
    match = SC_MEETING_DATE.search(text or "")
    if match is None:
        return []
    start = _printed_date(match.group(2))
    if start is None:
        return []
    expiry = start + relativedelta(years=NAAC_VALIDITY_YEARS)
    return [
        grade.model_copy(
            update={
                "predicate": "accreditation.valid_until",
                "value": expiry.isoformat(),
                "unit": "date",
                "quote": match.group(0),
                "char_start": match.start(),
                "char_end": match.end(),
                "method": "derived",
                "qualifier": {
                    **(grade.qualifier or {}),
                    "derived_from": "standing_committee_date",
                    "derived_from_value": start.isoformat(),
                    "derived_from_quote": match.group(0),
                    "validity_years": NAAC_VALIDITY_YEARS,
                    "derivation": "naac_standing_committee_date_plus_5y",
                },
            }
        )
    ]


__all__ = ["NAAC_VALIDITY_YEARS", "SC_MEETING_DATE", "derived_accreditation_claims"]
