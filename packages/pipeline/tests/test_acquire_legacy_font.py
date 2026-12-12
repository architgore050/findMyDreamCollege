"""Legacy-font Indic detection: a heuristic fingerprint, never a decode."""

from __future__ import annotations

from fmd.acquire.legacy_font import detect_legacy_font_indic, legacy_indic_evidence

#: The RUHS fee line: Kruti-Dev-style Hindi where ``(``/``)`` are ¼/½.
KRUTI_DEV = "1,000.00 \u00bcv{kjs ,d gtkj :Ik;s\u00bd"


def test_kruti_dev_fee_line_is_detected() -> None:
    evidence = detect_legacy_font_indic(KRUTI_DEV, min_score=6)

    assert evidence is not None
    assert evidence.bracket_glyphs == 2
    assert evidence.ligatures >= 1
    assert evidence.glued_punctuation >= 2
    assert evidence.k_share > 0.2


def test_plain_english_is_not_detected() -> None:
    text = "The annual fee is 1,000.00 (one thousand rupees) payable per year."
    assert detect_legacy_font_indic(text, min_score=6) is None


def test_unicode_devanagari_is_not_legacy_mojibake() -> None:
    assert detect_legacy_font_indic("कुल शुल्क ₹५०,००० प्रति वर्ष", min_score=6) is None


def test_real_fraction_glyphs_are_not_parentheses() -> None:
    """¼/½ between numbers or before a space are fractions, not brackets."""
    text = "Mix ¼ cup flour with ½ tsp salt and 1¼ cups water."
    evidence = legacy_indic_evidence(text)

    assert evidence.bracket_glyphs == 0
    assert detect_legacy_font_indic(text, min_score=6) is None


def test_bracketless_kruti_sentence_is_detected() -> None:
    """The bracket glyphs are one signal; a page may print none of them."""
    evidence = detect_legacy_font_indic("gtkj :Ik;s vkSj dqN ugha", min_score=6)

    assert evidence is not None
    assert evidence.bracket_glyphs == 0
    assert evidence.ligatures >= 3


def test_one_marker_is_below_the_registry_floor() -> None:
    assert detect_legacy_font_indic("the domain {k.example", min_score=6) is None


def test_chanakya_latin1_glyphs_contribute_to_the_score() -> None:
    evidence = legacy_indic_evidence("åØÙ Úæ")
    assert evidence.latin1_glyphs == 5
    # Capped at four: one repeated glyph is not five independent signals.
    assert evidence.score == 4
