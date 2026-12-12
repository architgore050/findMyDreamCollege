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


def find_aishe_codes(text: str | None) -> list[str]:
    """Every AISHE code printed in ``text``, in printed order, normalised.

    More than one code means the text does not identify one institution, so
    callers must treat it as ambiguous rather than take the first.
    """
    if not text:
        return []
    folded = unicodedata.normalize("NFKC", str(text)).upper()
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


__all__ = ["compact_aishe_code", "find_aishe_codes", "normalise_aishe_code"]
