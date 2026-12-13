"""Identifier keys shared across layers (no imports beyond the standard library).

The AISHE code is printed in several shapes by several publishers (``U-0523``
on a NAAC grade sheet, ``U0523`` or ``u 523`` in an inventory spreadsheet). One
normaliser, used by both the extraction join and the entity repository, is what
makes the join exact rather than fuzzy: both sides of the comparison are reduced
to the same canonical ``<letter>-<digits>`` form before they are compared.

Normalisation is deliberately conservative: it unifies case, separators and
surrounding whitespace, and nothing else. It never pads, truncates or rounds the
digits, so two codes that differ in a digit are two different keys and a
malformed string is not a key at all.
"""

from __future__ import annotations

import re
import unicodedata

#: One AISHE code inside a larger printed string. A letter prefix (U university,
#: C college, S stand-alone) followed by 1..6 digits, with optional separators.
#: The lookarounds keep it from biting a fragment out of a longer alphanumeric
#: token (``SU-0523`` or ``U-05231``).
_AISHE = re.compile(r"(?<![A-Z0-9])([A-Z])[\s.\-_/–—−]*(\d{1,6})(?![0-9])")

#: A NIRF institute id as NIRF prints it: ``IR-<stream>-<kind>-<serial>``, e.g.
#: ``IR-D-N-15`` (Medical, deemed university) or ``IR-E-U-1389`` (Engineering,
#: university). It is printed bare in ranking tables and bracketed
#: (``[IR-E-U-1389]``) beside an institution name. It is an institute code, NOT
#: an AISHE code: its trailing ``U-1389`` is a ranking serial, so reading it as
#: an AISHE code would join the wrong institution.
_NIRF_INSTITUTE = re.compile(r"(?<![A-Z0-9])(IR-[A-Z]-[A-Z]-\d{1,5})(?![0-9])")


def _folded(text: str | None) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).upper()


def _mask_nirf_ids(folded: str) -> str:
    """Blank every NIRF id so the AISHE pattern cannot read into it."""
    return _NIRF_INSTITUTE.sub(lambda match: " " * len(match.group(1)), folded)


def find_nirf_institute_ids(text: str | None) -> list[str]:
    """Every NIRF institute id printed in ``text`` (bare or bracketed), in order."""
    if not text:
        return []
    return [match.group(1) for match in _NIRF_INSTITUTE.finditer(_folded(text))]


def find_institute_codes(text: str | None) -> list[tuple[str, str]]:
    """Every institute code printed in ``text`` as ``(kind, code)``.

    ``kind`` is ``"aishe"`` (``U-0523``) or ``"nirf"`` (``IR-E-U-1389``). Codes
    keep their printed order, so the first entry is the primary candidate and
    more than one entry means the text identifies no single institution.
    """
    if not text:
        return []
    folded = _folded(text)
    found: list[tuple[int, str, str]] = []
    for match in _NIRF_INSTITUTE.finditer(folded):
        found.append((match.start(), "nirf", match.group(1)))
    masked = _mask_nirf_ids(folded)
    for match in _AISHE.finditer(masked):
        found.append((match.start(), "aishe", f"{match.group(1)}-{match.group(2)}"))
    found.sort(key=lambda item: (item[0], item[1]))
    return [(kind, code) for _, kind, code in found]


def find_aishe_codes(text: str | None) -> list[str]:
    """Every AISHE code printed in ``text``, in printed order, normalised.

    A bracketed NIRF institute id is not an AISHE code: its ``U-1389`` tail is a
    ranking serial, so that span is masked before matching. More than one code
    means the text does not identify one institution, so callers must treat it
    as ambiguous rather than take the first.
    """
    if not text:
        return []
    folded = _mask_nirf_ids(_folded(text))
    return [f"{letter}-{digits}" for letter, digits in _AISHE.findall(folded)]


def normalise_aishe_code(text: str | None) -> str | None:
    """The single canonical AISHE code in ``text``, or ``None``.

    ``None`` covers both "no code printed" and "several codes printed": neither
    is a key, and picking one of several would be a guess.
    """
    codes = find_aishe_codes(text)
    return codes[0] if len(codes) == 1 else None


def compact_aishe_code(text: str | None) -> str | None:
    """The comparison form stored-side: canonical code without the separator.

    ``U-0523`` -> ``U0523``. Used in SQL against ``entities.aishe_code`` so a
    stored ``U 0523`` and a printed ``U-0523`` compare equal, while a stored
    string holding two codes or a different number never does.
    """
    canonical = normalise_aishe_code(text)
    return None if canonical is None else canonical.replace("-", "")


__all__ = [
    "compact_aishe_code",
    "find_aishe_codes",
    "find_institute_codes",
    "find_nirf_institute_ids",
    "normalise_aishe_code",
]
