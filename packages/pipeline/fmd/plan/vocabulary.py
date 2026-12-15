"""Shared text normalisation and token matching for the planner.

The planner matches lowercase vocabulary against document text in two places:
the document-shape gates (:mod:`fmd.plan.gates`: MLT relevance, programme
evidence) and the family rules (:mod:`fmd.plan.rules`: URL, anchor, text,
heading and title channels). Both must agree on what "the text contains the
token" means, so the contract lives here once:

* separators (``_``, ``-``) and runs of whitespace collapse to one space, so
  ``Seat-Matrix`` matches ``seat matrix``;
* a dot between two letters is an acronym separator: ``M.L.T.`` becomes
  ``MLT`` and ``B.Sc. (M.L.T.)`` names the ``MLT`` abbreviation. Devanagari
  dotted abbreviations (``एम.एल.टी.``) collapse the same way;
* a token matches at a word start only, never inside a longer word. The left
  boundary is Unicode-aware and includes the Devanagari block explicitly,
  because Devanagari vowel signs are combining marks rather than word
  characters: without it ``मेडिकल`` would fire inside ``पैरामेडिकल``. The
  boundary is on the left only, so stems keep working (``fee`` matches
  ``fees``, ``सीट`` matches ``सीटें``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator

#: A dot between two letters joins an abbreviation, never a sentence: the
#: neighbours must be Unicode letters (not digits, not spaces, not punctuation).
_JOINED_ABBREVIATION = re.compile(r"(?<=[^\W\d_])\.(?=[^\W\d_])")

#: Devanagari (U+0900–U+097F) carries letters *and* vowel signs/marks; a token
#: must not start in the middle of a Devanagari word.
_LEFT_BOUNDARY = r"(?<![\w\u0900-\u097F])"


def normalise(value: str | None) -> str:
    """Lowercase, collapse separators and join dotted abbreviations."""
    if not value:
        return ""
    lowered = value.lower().replace("_", " ").replace("-", " ")
    joined = _JOINED_ABBREVIATION.sub("", lowered)
    return " ".join(joined.split())


def token_pattern(token: str) -> re.Pattern[str]:
    """A token matches at a word start, never inside a longer word."""
    return re.compile(_LEFT_BOUNDARY + re.escape(normalise(token)))


def _normalised_chars(value: str) -> Iterator[tuple[str, int]]:
    """Yield ``(char, source_index)`` for every char of :func:`normalise`."""
    if not value:
        return
    dropped = {match.start() for match in _JOINED_ABBREVIATION.finditer(value)}
    emitted = False
    pending_space_at: int | None = None
    for index, char in enumerate(value):
        if index in dropped:
            continue
        for lowered in char.lower():
            if lowered in "_-":
                lowered = " "
            if lowered.isspace():
                if emitted and pending_space_at is None:
                    pending_space_at = index
                continue
            if pending_space_at is not None:
                yield " ", pending_space_at
                pending_space_at = None
            yield lowered, index
            emitted = True


def source_offset(value: str, position: int) -> int:
    """Map ``position`` in :func:`normalise`'s output back to ``value``.

    Normalisation deletes dots, swaps separators for spaces and collapses
    whitespace, so a normalised offset is not a source offset. The returned
    index is the source character that produced the normalised character at
    ``position`` -- enough to report where a vocabulary hit actually sits in a
    document (the evidence for accepting it).
    """
    if position <= 0:
        return 0
    last = 0
    for index, (_, origin) in enumerate(_normalised_chars(value)):
        if index == position:
            return origin
        last = origin
    return last
