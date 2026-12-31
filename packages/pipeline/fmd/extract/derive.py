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

#: CR-40: how far (in characters) a Standing Committee header may sit from
#: the grade claim's span and still be that grade's own section header. A
#: results PDF prints its meeting header above the grades it decides; the
#: first header anywhere in the document belongs to whichever section came
#: first, not necessarily to this grade.
NAAC_HEADER_MAX_DISTANCE_CHARS = 4000


def _header_for_grade(text: str, grade: ClaimCreate) -> tuple[re.Match[str], int] | None:
    """The Standing Committee header scoped to ``grade``'s own span (CR-40).

    The nearest preceding header wins (a section header precedes the grades
    it decides); a following header is used only when none precedes. The
    gap between the header and the grade span must stay within
    ``NAAC_HEADER_MAX_DISTANCE_CHARS`` — beyond that the header is another
    section's business and no validity date is derived.
    """
    start = int(grade.char_start or 0)
    end = int(grade.char_end or start)
    best: tuple[tuple[int, int, int], re.Match[str], int] | None = None
    for match in SC_MEETING_DATE.finditer(text or ""):
        if match.start() < end and match.end() > start:
            gap = 0
        elif match.end() <= end:
            gap = end - match.end()
        else:
            gap = match.start() - end
        side = 0 if match.end() <= end else 1
        key = (side, gap, -match.start())
        if best is None or key < best[0]:
            best = (key, match, gap)
    if best is None or best[2] > NAAC_HEADER_MAX_DISTANCE_CHARS:
        return None
    return best[1], best[2]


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
    scoped = _header_for_grade(text or "", grade)
    if scoped is None:
        return []
    match, header_gap = scoped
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
                    "standing_committee_header_distance_chars": header_gap,
                    "derivation": "naac_standing_committee_date_plus_5y",
                },
            }
        )
    ]


__all__ = [
    "NAAC_HEADER_MAX_DISTANCE_CHARS",
    "NAAC_VALIDITY_YEARS",
    "SC_MEETING_DATE",
    "derived_accreditation_claims",
]
