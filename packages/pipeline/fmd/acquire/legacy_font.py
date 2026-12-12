"""Legacy-font Indic detection (Kruti Dev / Chanakya style).

A born-digital Hindi PDF typeset in a legacy font carries **no Devanagari
codepoints**: the font maps Devanagari glyph shapes onto Latin/ASCII (Kruti Dev)
or Latin-1 (Chanakya) codepoints, so the text layer reads as Latin mojibake.
``devanagari_forces_t2`` can never fire on such a document and the flat text is
not evidence of anything.

This module scores the visible fingerprint of that encoding so the tiers can
route the page to OCR/vision (which reads the rendered glyphs, not the text
layer) instead of trusting the mojibake:

* bracket glyphs (``¼``/``½``) that legacy fonts print for ``(``/``)`` when
  they sit against a word - a real fraction ("¼ cup") is not counted;
* Indic ligature clusters (``{k``, ``Hk``, ``Fk``, ...) that are essentially
  impossible in English prose;
* punctuation glued inside words (``,d``, ``:Ik``, ``;s``): Kruti Dev uses
  ASCII punctuation as vowel signs, so a comma/colon/semicolon directly against
  a letter is a word-internal glyph, not punctuation;
* the consonant ``k`` dominating the Latin letters (it encodes ``ा`` and part
  of many consonants, so it is far more frequent than in English);
* Chanakya-style Latin-1 glyphs (``å``, ``æ``, ``Ø``, ``Ù``, ``Ú``).

The detector is a heuristic, never a decoder: it decides "this text layer is
not trustworthy evidence", not what the text says. A wrong guess only routes a
document to OCR or to human review - it can never invent a claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Glyphs legacy Devanagari fonts print for parentheses: Kruti Dev maps
#: ``(`` to ``¼`` and ``)`` to ``½``.
_BRACKET_GLYPHS = frozenset({"\u00bc", "\u00bd"})

#: Ligature clusters of the Kruti Dev mapping (``{k`` = क्, ``Hk`` = भ, ...)
#: plus its most common word-internal fragments (``gS`` = है, ``vk`` = अ/औ,
#: ``dq`` = कु, ``qN`` = छ, ``:I``/``;s`` = vowel-sign + punctuation, ``kS`` =
#: ौ). English prose does not contain them.
_STRONG_LIGATURE = re.compile(
    r"\{k|\[k|'k|\"k|Hk|Fk|/k|\.k|Ek|\?k|Kk|:k|;k|:I|;s|gS|gks|vk|dq|qN|kS"
)

#: Latin-1 glyphs the Chanakya mapping uses for conjuncts.
_LATIN1_GLYPHS = frozenset("\u00e5\u00e6\u00d8\u00d9\u00da")

#: Punctuation used as a vowel sign / half form: it touches a letter inside a
#: word, where real prose always has a space after it.
_GLUED_PUNCTUATION = re.compile(r"[A-Za-z\u00bc\u00bd]?[,:;][A-Za-z]")

_LATIN_LETTER = re.compile(r"[A-Za-z]")

_WEIGHT_BRACKET = 3
_WEIGHT_LIGATURE = 2
_WEIGHT_GLUED = 1
_WEIGHT_LATIN1 = 1
#: ``k`` encodes ``ा`` and part of many consonants, so it is far more frequent
#: in Kruti Dev than in English (~1%). The component is graded up to this cap.
_WEIGHT_K_CAP = 4
_K_WEIGHT_SCALE = 20
#: Below this share of Latin letters, ``k`` is ordinary English.
_K_SHARE_FLOOR = 0.05
#: Components are capped: a long legacy page must not drown out the others,
#: and one repeated glyph is not five independent signals.
_COMPONENT_CAP = 4


@dataclass(frozen=True)
class LegacyIndicEvidence:
    """Measured legacy-font fingerprint of one text layer."""

    score: int
    bracket_glyphs: int
    ligatures: int
    glued_punctuation: int
    latin1_glyphs: int
    k_share: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "score": self.score,
            "bracket_glyphs": self.bracket_glyphs,
            "ligatures": self.ligatures,
            "glued_punctuation": self.glued_punctuation,
            "latin1_glyphs": self.latin1_glyphs,
            "k_share": round(self.k_share, 3),
        }

    def summary(self) -> str:
        return (
            f"score={self.score} brackets={self.bracket_glyphs} "
            f"ligatures={self.ligatures} glued_punctuation={self.glued_punctuation} "
            f"latin1_glyphs={self.latin1_glyphs} k_share={self.k_share:.3f}"
        )


def _word_bracket_glyphs(text: str) -> int:
    """Bracket glyphs touching a letter: ``¼v{kjs½`` yes, ``¼ cup`` no."""
    count = 0
    for index, char in enumerate(text):
        if char not in _BRACKET_GLYPHS:
            continue
        before = text[index - 1] if index else ""
        after = text[index + 1] if index + 1 < len(text) else ""
        if (before.isascii() and before.isalpha()) or (after.isascii() and after.isalpha()):
            count += 1
    return count


def legacy_indic_evidence(text: str) -> LegacyIndicEvidence:
    """Measure the legacy-font fingerprint of ``text`` (never a decode)."""
    bracket_glyphs = _word_bracket_glyphs(text)
    ligatures = len(_STRONG_LIGATURE.findall(text))
    glued = len(_GLUED_PUNCTUATION.findall(text))
    latin1 = sum(1 for char in text if char in _LATIN1_GLYPHS)
    letters = _LATIN_LETTER.findall(text)
    k_share = (letters.count("k") / len(letters)) if letters else 0.0
    k_component = (
        min(int(k_share * _K_WEIGHT_SCALE), _WEIGHT_K_CAP) if k_share >= _K_SHARE_FLOOR else 0
    )
    score = (
        _WEIGHT_BRACKET * min(bracket_glyphs, _COMPONENT_CAP)
        + _WEIGHT_LIGATURE * min(ligatures, _COMPONENT_CAP)
        + _WEIGHT_GLUED * min(glued, _COMPONENT_CAP)
        + _WEIGHT_LATIN1 * min(latin1, _COMPONENT_CAP)
        + k_component
    )
    return LegacyIndicEvidence(
        score=score,
        bracket_glyphs=bracket_glyphs,
        ligatures=ligatures,
        glued_punctuation=glued,
        latin1_glyphs=latin1,
        k_share=k_share,
    )


def detect_legacy_font_indic(text: str, *, min_score: int) -> LegacyIndicEvidence | None:
    """Evidence when ``text`` looks like legacy-font Indic, else ``None``.

    ``min_score`` is the registry threshold (``acquire.yaml:tiers``): the
    detector has no opinion of its own about how much evidence is enough.
    """
    evidence = legacy_indic_evidence(text)
    return evidence if evidence.score >= min_score else None


__all__ = [
    "LegacyIndicEvidence",
    "detect_legacy_font_indic",
    "legacy_indic_evidence",
]
