"""Programme-name normalisation shared by grouping and scoping.

The duplicate-row defect this fixes, measured on the operator DB: a seat-matrix
row numbered ``3.`` produced a claim whose value was ``3. B.Sc. Medical
Laboratory Technology``, and ER normalisation kept the leading ``3`` as a token
— so the same programme became a second (institution, normalised name) row.
Stripping leading row numbering *before* ER normalisation merges it back.

Order of operations (each step feeds the next):

1. strip decoration bullets and leading row numbering (``"3. "``, ``"3) "``,
   ``"(3) "``, ``"#3 "``, ``"Sl. 3. "``-style prefixes), repeatedly;
2. collapse whitespace;
3. ER normalisation (NFKC, casefold, punctuation folding, tokenisation) via
   :func:`fmd.er.normalise.normalise_name`;
4. registry alias canonicalisation (the caller owns the alias table).

Nothing here reads config, the database or a model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from fmd.er.normalise import normalise_name

#: Bullets and list markers that are page furniture, not programme names.
_BULLET = re.compile(r"^\s*[#•*·‣◦▪\-–—]+\s*")

#: Bullet glued to a row number: ``#5 B.Sc.``, ``*3. MBBS``.
_BULLET_NUMBERING = re.compile(r"^\s*[#•*·‣◦▪]\s*\d{1,3}\s*[.)\]:\-]?\s+")

#: Leading row numbering: ``3.``, ``3)``, ``3 -``, ``03.`` — digits plus a
#: separator, only stripped when a space separates it from the name so a real
#: name like ``3-Year B.Sc.`` (no space after the hyphen) survives.
_NUMBERING = re.compile(r"^\s*\d{1,3}\s*[.)\]:\-–—]\s+")

#: Parenthesised row numbering: ``(3) B.Sc. MLT``.
_PAREN_NUMBERING = re.compile(r"^\s*\(\s*\d{1,3}\s*\)\s*")

#: Serial-label numbering: ``Sl. 3. B.Sc.``, ``Sr.No. 12 B.Sc.`` — the label is
#: furniture, the digits are the row number.
_SERIAL_LABEL = re.compile(
    r"^\s*(?:sl\.?|s\.?\s?no\.?|sr\.?\s?no\.?|s\.?\s?serial|no\.?)\s*[:.\-]?\s*\d{0,3}\s*[.)\]:\-]?\s+",
    re.IGNORECASE,
)

_MAX_STRIPS = 4

#: Tokens that name a document *heading*, never a programme: a syllabus,
#: curriculum, regulations booklet or prospectus is the container a claim was
#: read from. A ``*.programme_name`` value carrying one of these is the
#: document's title, so materialisation refuses it instead of inventing a
#: programme row for the booklet (drained13ad: "SYLLABUS FOR DMLT COURSE",
#: "B.Sc(MLT) Syllabus 2018-2019").
DOCUMENT_TITLE_TOKENS = frozenset(
    {
        "syllabus",
        "syllabi",
        "syllabuses",
        "curriculum",
        "curricula",
        "regulation",
        "regulations",
        "prospectus",
        "prospectuses",
    }
)


def document_title_token(name: str) -> str | None:
    """The document-heading token in ``name``, or ``None`` for a real name.

    Matched on the ER-normalised label as a whole token, so
    "B.Sc(MLT) Syllabus 2018-2019" is a title while a name merely containing
    the letters (``"Syllabusabad"``) is not.
    """
    for token in normalise_programme_label(name).split():
        if token in DOCUMENT_TITLE_TOKENS:
            return token
    return None


def name_claim_id(field_sources: Mapping[str, Any], name_predicates: Sequence[str]) -> str | None:
    """The claim id that proved a stored name, from predicate-keyed sources.

    ``field_sources`` maps the predicate that produced a value to its claim id,
    so the mapping's name predicates select the name claim. A row without one
    (a hand-inserted fixture) reports no claim id rather than guessing.
    """
    if not isinstance(field_sources, Mapping):
        return None
    for predicate in name_predicates:
        claim_id = field_sources.get(predicate)
        if claim_id:
            return str(claim_id)
    return None


def strip_row_numbering(name: str) -> str:
    """Remove leading row-number prefixes (page furniture), keeping the name.

    Applied repeatedly because documents mix markers (``"#3. B.Sc."``). A
    prefix is only furniture when something follows it; a name that *is* a
    number never reaches this module as a programme name.
    """
    text = " ".join(str(name or "").split())
    for _ in range(_MAX_STRIPS):
        stripped = _SERIAL_LABEL.sub("", text, count=1)
        stripped = _PAREN_NUMBERING.sub("", stripped, count=1)
        stripped = _BULLET_NUMBERING.sub("", stripped, count=1)
        stripped = _NUMBERING.sub("", stripped, count=1)
        stripped = _BULLET.sub("", stripped, count=1)
        stripped = " ".join(stripped.split())
        if stripped == text:
            return text
        text = stripped
    return text


def normalise_programme_label(name: str) -> str:
    """Numbering-stripped, whitespace-collapsed, ER-normalised label."""
    return normalise_name(strip_row_numbering(name)).text


#: Raw tokenisation for joined-form comparison: casefold, then split on any
#: non-word run. Unlike ER normalisation this keeps stopwords (``of``, ``in``)
#: as tokens — that is the point: a glued print (``Bachelorof``) and its
#: spaced print (``Bachelor of``) join to the same form only when the
#: stopword token is present on both sides of the comparison.
_RAW_TOKEN = re.compile(r"[^\w]+")


def raw_token_sequence(text: object) -> tuple[str, ...]:
    """Casefolded word tokens of ``text``, punctuation/space as separators."""
    return tuple(token for token in _RAW_TOKEN.split(str(text or "").casefold()) if token)


def joined_form(tokens: Sequence[str]) -> str:
    """Space/punctuation-insensitive joined form of a token sequence."""
    return "".join(tokens)


def joined_window_contains(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    """True when some contiguous window of ``haystack`` joins to ``needle``.

    Tokenisation may differ inside the window (``bachelorof`` in the needle
    against ``bachelor`` + ``of`` in the haystack): the *joined* forms must
    be exactly equal, so this is an exact match after joining, never a
    fuzzy or partial one.
    """
    if not needle:
        return False
    target = joined_form(needle)
    if not target:
        return False
    joined = ""
    for start in range(len(haystack)):
        joined = haystack[start]
        if joined == target:
            return True
        for end in range(start + 1, len(haystack)):
            joined += haystack[end]
            if joined == target:
                return True
            if len(joined) >= len(target):
                break
    return False


__all__ = [
    "DOCUMENT_TITLE_TOKENS",
    "document_title_token",
    "joined_form",
    "joined_window_contains",
    "name_claim_id",
    "normalise_programme_label",
    "raw_token_sequence",
    "strip_row_numbering",
]
