"""Pre-OCR legacy-font probe: font/encoding verdicts and the early park.

The PDFs are built by hand (``tests/pdf_builder.py``): a legacy page uses a
custom Type1 font name from the registry with Kruti-Dev-style mojibake, a
Unicode page uses Helvetica with ordinary English. No font files, no binary
fixtures, no OCR, no GPU.
"""

from __future__ import annotations

import struct

import pytest
from pdf_builder import Page, build_pdf

from fmd.acquire.errors import TierUnavailable
from fmd.acquire.legacy_font_probe import (
    LEGACY,
    LEGACY_FONT_ONLY,
    MIXED,
    NEUTRAL,
    NO_TEXT_LAYER,
    UNICODE,
    UNICODE_TEXT_LAYER,
    FontCmapRecord,
    FontFacts,
    classify_font,
    font_facts,
    probe_legacy_fonts,
    select_sample_pages,
)
from fmd.acquire.tiers import AcquirePolicy, ExtractedDoc, run_tiers, t0_extract

#: Kruti-Dev-style Hindi: ¼/½ brackets, Indic ligature clusters, glued
#: punctuation and a k-dominated alphabet. WinAnsi bytes, so octal escapes.
LEGACY_TEXT = b"\274v{kjs ,d gtkj :Ik;s\275 vkSj dqN ugha"

#: The same fingerprint as decoded text (what an OCR that cannot read the
#: rendered glyphs returns).
LEGACY_MOJIBAKE = "\u00bcv{kjs ,d gtkj :Ik;s\u00bd vkSj dqN ugha"

#: Real Devanagari: what a successful OCR decode looks like.
DECODED_HINDI = (
    "\u0915\u0941\u0932 \u0936\u0941\u0932\u094d\u0915 \u092a\u093e\u0902\u091a "
    "\u0939\u091c\u093e\u0930 \u0930\u0941\u092a\u092f\u0947 "
    "\u092a\u094d\u0930\u0924\u093f \u0935\u0930\u094d\u0937"
)

#: Ordinary English with the glued punctuation that trips the text heuristic.
ENGLISH_WITH_GLUED_PUNCTUATION = (
    b"(BDS),Homeopathy;and students:mentor ratio .k dq Affiliated College,Salem R.No.89/2016"
)

ENGLISH = (
    b"The annual report lists placements and fees for every programme. "
    b"Eligible students: 120. Students placed: 96. Median salary INR 420000."
) * 4


def _policy() -> AcquirePolicy:
    return AcquirePolicy.load()


def _legacy_pdf() -> bytes:
    return build_pdf([Page("KrutiDev010", LEGACY_TEXT)])


def _unicode_pdf() -> bytes:
    return build_pdf([Page("Helvetica", ENGLISH)])


def _lookalike_pdf() -> bytes:
    """Fingerprint-triggering English in a genuinely Unicode font."""
    return build_pdf([Page("Helvetica", ENGLISH_WITH_GLUED_PUNCTUATION)])


def _mixed_pdf() -> bytes:
    return build_pdf([Page("KrutiDev010", LEGACY_TEXT), Page("Helvetica", ENGLISH)])


def _no_text_pdf() -> bytes:
    return build_pdf([Page("Helvetica", b"")])


def _stub_doc(text: str, *, tier: str = "T2") -> ExtractedDoc:
    return ExtractedDoc(text=text, page_map=[], tables=[], tier=tier, tool="stub")


def _lookalike_pages(count: int) -> bytes:
    """Fingerprint-triggering English in Unicode fonts, one page per entry."""
    return build_pdf([Page("Helvetica", ENGLISH_WITH_GLUED_PUNCTUATION)] * count)


def _pdf_page_count(data: bytes) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:
        return len(pdf)
    finally:
        pdf.close()


# ------------------------------------------------------------- font facts


def _sfnt(tables: dict[str, bytes]) -> bytes:
    """A minimal sfnt wrapper around ``tables`` (enough for the probe's parser)."""
    header = struct.pack(">IHHHH", 0x00010000, len(tables), 16, 0, 0)
    offset = 12 + 16 * len(tables)
    records = b""
    body = b""
    for tag, data in tables.items():
        padded = data + b"\x00" * (-len(data) % 4)
        records += tag.encode("latin-1") + struct.pack(">III", 0, offset, len(data))
        body += padded
        offset += len(padded)
    return header + records + body


def _cmap_format6(first: int, count: int, *, platform: int = 3, encoding: int = 1) -> bytes:
    glyphs = b"".join(struct.pack(">H", index + 1) for index in range(count))
    subtable = struct.pack(">HHHHH", 6, 10 + len(glyphs), 0, first, count) + glyphs
    header = struct.pack(">HH", 0, 1)
    record = struct.pack(">HHI", platform, encoding, 12)
    return header + record + subtable


def _os2(*, unicode_ranges: int = 0, indic: bool = False) -> bytes:
    table = bytearray(78)
    ranges = unicode_ranges | ((1 << 16) if indic else 0)
    table[42:46] = struct.pack(">I", ranges)
    return bytes(table)


def test_font_facts_read_an_ascii_only_unicode_cmap() -> None:
    facts = font_facts(
        "Legacy010",
        "Legacy010",
        True,
        _sfnt({"cmap": _cmap_format6(0x20, 0x5F), "OS/2": _os2()}),
    )

    assert facts.unicode_codes == 0x5F
    assert facts.unicode_max == 0x7E
    assert facts.indic_codes == 0
    assert facts.os2_unicode_ranges == 0
    verdict = classify_font(facts, legacy_families=())
    assert verdict.font_class == LEGACY
    assert verdict.reason == "ascii_only_unicode_cmap_without_unicode_ranges"


def test_font_facts_read_a_devanagari_cmap() -> None:
    facts = font_facts(
        "NotoSansDevanagari",
        "Noto Sans Devanagari",
        True,
        _sfnt({"cmap": _cmap_format6(0x0900, 0x80), "OS/2": _os2(indic=True)}),
    )

    assert facts.indic_codes == 0x80
    verdict = classify_font(facts, legacy_families=())
    assert verdict.font_class == UNICODE
    assert verdict.reason == "maps_indic_codepoints"


def test_a_latin_only_subset_with_declared_ranges_is_not_legacy() -> None:
    """A subset that keeps OS/2 Latin ranges is a subset, not legacy evidence."""
    facts = font_facts(
        "ABCDEE+TimesNewRoman",
        "Times New Roman",
        True,
        _sfnt({"cmap": _cmap_format6(0x20, 0x5F), "OS/2": _os2(unicode_ranges=1)}),
    )

    assert classify_font(facts, legacy_families=()).font_class == NEUTRAL


def test_a_mac_roman_font_is_a_standard_latin_encoding() -> None:
    facts = FontFacts(
        name="Georgia",
        family="Georgia",
        embedded=True,
        cmap_records=(FontCmapRecord(1, 0, 6),),
        unicode_codes=0,
        unicode_max=0,
        indic_codes=0,
        os2_unicode_ranges=10,
        os2_indic=False,
    )

    verdict = classify_font(facts, legacy_families=())
    assert verdict.font_class == NEUTRAL
    assert verdict.reason == "standard_latin_encoding"


def test_a_registered_legacy_family_is_legacy_without_a_font_program() -> None:
    facts = FontFacts(
        name="Nudi01e",
        family="Nudi01e",
        embedded=True,
        cmap_records=(),
        unicode_codes=0,
        unicode_max=0,
        indic_codes=0,
        os2_unicode_ranges=0,
        os2_indic=False,
    )

    verdict = classify_font(facts, legacy_families=("nudi",))
    assert verdict.font_class == LEGACY
    assert verdict.reason == "legacy_font_family"


def test_a_missing_cmap_is_not_proof_of_anything() -> None:
    """Embedded subsets routinely strip cmap; that alone must never park."""
    facts = FontFacts(
        name="ABCDEE+OpenSans",
        family="OpenSans",
        embedded=True,
        cmap_records=(),
        unicode_codes=0,
        unicode_max=0,
        indic_codes=0,
        os2_unicode_ranges=0,
        os2_indic=False,
    )

    assert classify_font(facts, legacy_families=()).font_class == NEUTRAL


# ----------------------------------------------------------------- verdicts


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pypdfium2") is None,
    reason="pypdfium2 is not installed; run `uv sync --all-extras`",
)
def test_legacy_font_pdf_verdict_is_legacy_font_only() -> None:
    result = probe_legacy_fonts(_legacy_pdf(), policy=_policy())

    assert result.verdict == LEGACY_FONT_ONLY
    assert result.devanagari_chars == 0
    assert result.legacy_char_share == 1.0
    assert any(font.font_class == LEGACY for font in result.fonts)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pypdfium2") is None,
    reason="pypdfium2 is not installed; run `uv sync --all-extras`",
)
def test_mixed_pdf_verdict_is_mixed() -> None:
    result = probe_legacy_fonts(_mixed_pdf(), policy=_policy())

    assert result.verdict == MIXED
    assert 0.0 < result.legacy_char_share < 1.0


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pypdfium2") is None,
    reason="pypdfium2 is not installed; run `uv sync --all-extras`",
)
def test_unicode_pdf_verdict_is_unicode() -> None:
    assert probe_legacy_fonts(_unicode_pdf(), policy=_policy()).verdict == (UNICODE_TEXT_LAYER)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pypdfium2") is None,
    reason="pypdfium2 is not installed; run `uv sync --all-extras`",
)
def test_legacy_looking_english_in_unicode_fonts_verdict_is_unicode() -> None:
    """The text heuristic fires, but the fonts are Unicode: never park."""
    result = probe_legacy_fonts(_lookalike_pdf(), policy=_policy())

    assert result.verdict == UNICODE_TEXT_LAYER
    assert result.legacy_score >= _policy().legacy_indic_min_score


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pypdfium2") is None,
    reason="pypdfium2 is not installed; run `uv sync --all-extras`",
)
def test_image_only_pdf_verdict_is_no_text_layer() -> None:
    """An image-only scan has no fonts to judge: OCR stays the only reader."""
    assert probe_legacy_fonts(_no_text_pdf(), policy=_policy()).verdict == (NO_TEXT_LAYER)


# ------------------------------------------------------- tiers integration


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_legacy_font_pdf_is_parked_before_any_conversion() -> None:
    calls: list[str] = []

    def t2(_data: bytes) -> ExtractedDoc:
        calls.append("T2")
        return _stub_doc("should never run")

    doc = run_tiers(_legacy_pdf(), policy=_policy(), t2=t2)

    assert calls == [], "the probe must park before the OCR conversion"
    assert doc.tier == "T3"
    assert doc.needs_review is True
    assert doc.review_reason == "legacy_font_undecodable"
    assert doc.review_reasons() == ["legacy_font_undecodable"]
    assert doc.legacy_font_indic is True
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["verdict"] == LEGACY_FONT_ONLY
    assert any("legacy_font_probe" in note for note in doc.notes)
    assert doc.as_review_item()["legacy_font_probe"]["verdict"] == LEGACY_FONT_ONLY


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_mixed_pdf_converts_and_records_the_verdict() -> None:
    calls: list[str] = []

    def t2(_data: bytes) -> ExtractedDoc:
        calls.append("T2")
        return _stub_doc("ocr text")

    doc = run_tiers(_mixed_pdf(), policy=_policy(), t2=t2)

    assert calls == ["T2"]
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["verdict"] == MIXED
    assert any("verdict=mixed" in note for note in doc.notes)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_usable_unicode_text_layer_still_converts() -> None:
    calls: list[str] = []

    def t2(_data: bytes) -> ExtractedDoc:
        calls.append("T2")
        return _stub_doc("ocr text")

    doc = run_tiers(_lookalike_pdf(), policy=_policy(), t2=t2)

    assert calls == ["T2"]
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["verdict"] == UNICODE_TEXT_LAYER


def test_an_unreadable_probe_never_parks() -> None:
    """A probe that cannot measure records the reason and converts as before."""
    calls: list[str] = []

    def t0(_data: bytes) -> ExtractedDoc:
        return _stub_doc("\u00bcv{kjs ,d gtkj :Ik;s\u00bd vkSj dqN ugha", tier="T0")

    def t2(_data: bytes) -> ExtractedDoc:
        calls.append("T2")
        return _stub_doc("\u00bcv{kjs ,d gtkj :Ik;s\u00bd vkSj dqN ugha")

    doc = run_tiers(b"not a pdf", policy=_policy(), t0=t0, t2=t2)

    assert calls == ["T2"]
    assert doc.needs_review is True
    assert doc.review_reason == "legacy_font_undecodable"
    assert any("legacy_font_probe: unavailable" in note for note in doc.notes)


# --------------------------------------------------- pre-OCR decode sample


def test_sample_pages_spread_over_the_text_bearing_pages() -> None:
    assert select_sample_pages([10, 0, 10, 0, 10, 0, 10], max_pages=3) == (1, 5, 7)
    assert select_sample_pages([0, 0], max_pages=3) == ()
    assert select_sample_pages([5, 0, 7], max_pages=2) == (1, 3)
    assert select_sample_pages([5, 9, 7], max_pages=1) == (2,)
    assert select_sample_pages([1, 2, 3], max_pages=5) == (1, 2, 3)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_an_undecodable_sample_parks_before_the_full_conversion() -> None:
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        return _stub_doc(LEGACY_MOJIBAKE)

    doc = run_tiers(_lookalike_pages(5), policy=_policy(), t2=t2)

    assert len(calls) == 1, "only the sample may be converted, never the document"
    assert _pdf_page_count(calls[0]) == _policy().legacy_font_sample_pages
    assert doc.tier == "T3"
    assert doc.needs_review is True
    assert doc.review_reason == "legacy_font_undecodable"
    assert doc.legacy_font_indic is True
    assert doc.legacy_font_probe is not None
    sample = doc.legacy_font_probe["sample"]
    assert sample["verdict"] == "undecodable"
    assert sample["pages"] == [1, 3, 5]
    assert sample["glued_punctuation"] >= 1
    assert "legacy_font_sample" in (doc.review_detail or "")
    assert "score=" in (doc.review_detail or "")
    assert "glued_punctuation=" in (doc.review_detail or "")
    assert any("legacy_font_sample" in note for note in doc.notes)
    review = doc.as_review_item()
    assert review["reasons"] == ["legacy_font_undecodable"]
    assert review["legacy_font_probe"]["sample"]["score"] == sample["score"]


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_a_decodable_sample_is_not_parked() -> None:
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        if len(calls) == 1:
            return _stub_doc(DECODED_HINDI)
        return _stub_doc("full document text")

    doc = run_tiers(_lookalike_pages(5), policy=_policy(), t2=t2)

    assert len(calls) == 2, "the full conversion still runs after a decoded sample"
    assert doc.tier == "T2"
    assert doc.needs_review is False
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["sample"]["verdict"] == "decoded"


CLEAN_ENGLISH = (
    "The annual report lists placements and fees for every programme. "
    "Eligible students: 120. Students placed: 96. Median salary INR 420000."
)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_unicode_probe_and_clean_decoded_sample_downgrades_to_native_t0() -> None:
    """Docs 200/204 shape: Unicode fonts + a decoded clean sample ⇒ native T0.

    The text layer carries the legacy fingerprint (score >= threshold, so
    routing escalated to OCR), the probe says the fonts are Unicode, and
    the OCR sample renders clean readable English with no fingerprint and
    no Devanagari. The full-document OCR must not run: the native text
    layer is accepted as T0 with the downgrade recorded.
    """
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        assert _pdf_page_count(data) == _policy().legacy_font_sample_pages, (
            "only the sample pages may be converted, never the document"
        )
        return _stub_doc(CLEAN_ENGLISH)

    doc = run_tiers(_lookalike_pages(5), policy=_policy(), t2=t2)

    assert len(calls) == 1, "the sample ran; the full OCR must be skipped"
    assert doc.tier == "T0"
    assert doc.needs_review is False
    assert doc.legacy_font_indic is True  # the fingerprint that routed it, audited
    assert "Affiliated College" in doc.text  # the native text layer, verbatim
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["verdict"] == UNICODE_TEXT_LAYER
    sample = doc.legacy_font_probe["sample"]
    assert sample["verdict"] == "decoded"
    assert sample["devanagari_chars"] == 0
    assert sample["score"] < _policy().legacy_indic_min_score
    assert doc.legacy_font_probe["downgrade"] == "unicode_clean_sample"
    assert sample["downgrade"] == "unicode_clean_sample"
    assert any("legacy_font_downgrade" in note for note in doc.notes)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_mixed_probe_never_downgrades_even_with_a_clean_sample() -> None:
    """Doc 606 shape: a mixed probe keeps the full OCR (the sample is not
    the only evidence; a mixed text layer is not a Unicode text layer)."""
    from fmd.acquire.legacy_font_probe import MIXED as _MIXED
    from fmd.acquire.legacy_font_probe import LegacyFontProbe

    probed = LegacyFontProbe(
        verdict=_MIXED,
        pages=5,
        text_chars=1000,
        devanagari_chars=0,
        legacy_score=10,
        legacy_char_share=0.5,
        fonts=(),
        detail="mixed probe (test fixture)",
        sample_pages=(1, 3, 5),
    )
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        return _stub_doc(CLEAN_ENGLISH)

    doc = run_tiers(
        _lookalike_pages(5),
        policy=_policy(),
        t2=t2,
        legacy_probe=lambda _data, policy=None: probed,
    )

    assert len(calls) == 2, "sample + full conversion: a mixed probe never downgrades"
    assert doc.tier == "T2"
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["verdict"] == _MIXED
    assert "downgrade" not in doc.legacy_font_probe


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_devanagari_probe_never_downgrades_even_with_a_clean_sample() -> None:
    """A Devanagari-bearing probe is not the readable-English false positive."""
    from fmd.acquire.legacy_font_probe import LegacyFontProbe

    probed = LegacyFontProbe(
        verdict=UNICODE_TEXT_LAYER,
        pages=5,
        text_chars=1000,
        devanagari_chars=42,
        legacy_score=10,
        legacy_char_share=0.0,
        fonts=(),
        detail="Unicode Devanagari probe (test fixture)",
        sample_pages=(1, 3, 5),
    )
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        return _stub_doc(CLEAN_ENGLISH)

    doc = run_tiers(
        _lookalike_pages(5),
        policy=_policy(),
        t2=t2,
        legacy_probe=lambda _data, policy=None: probed,
    )

    assert len(calls) == 2, "sample + full conversion: a Devanagari probe never downgrades"
    assert doc.tier == "T2"
    assert doc.legacy_font_probe is not None
    assert "downgrade" not in doc.legacy_font_probe


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_legacy_fingerprint_in_the_sample_never_downgrades() -> None:
    """Legacy-Hindi evidence in the sample keeps the OCR/T3 path unchanged:
    an undecodable sample parks before conversion, with no downgrade."""
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        return _stub_doc(LEGACY_MOJIBAKE)

    doc = run_tiers(_lookalike_pages(5), policy=_policy(), t2=t2)

    assert len(calls) == 1, "only the sample may be converted"
    assert doc.tier == "T3"
    assert doc.review_reason == "legacy_font_undecodable"
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["sample"]["verdict"] == "undecodable"
    assert "downgrade" not in doc.legacy_font_probe


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_an_empty_sample_never_parks() -> None:
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        return _stub_doc("") if len(calls) == 1 else _stub_doc("full document text")

    doc = run_tiers(_lookalike_pages(5), policy=_policy(), t2=t2)

    assert len(calls) == 2
    assert doc.needs_review is False
    assert doc.legacy_font_probe is not None
    assert doc.legacy_font_probe["sample"]["verdict"] == "no_verdict"


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_an_anomalous_sample_never_parks() -> None:
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        if len(calls) == 1:
            return ExtractedDoc(
                text=LEGACY_MOJIBAKE,
                page_map=[],
                tables=[],
                tier="T2",
                tool="stub",
                needs_review=True,
                review_reason="test_anomaly",
            )
        return _stub_doc("full document text")

    doc = run_tiers(_lookalike_pages(5), policy=_policy(), t2=t2)

    assert len(calls) == 2
    assert doc.needs_review is False


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_an_unavailable_sample_continues_to_the_full_conversion() -> None:
    calls: list[bytes] = []

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        if len(calls) == 1:
            raise TierUnavailable("sample OCR unavailable")
        return _stub_doc("full document text")

    doc = run_tiers(_lookalike_pages(5), policy=_policy(), t2=t2)

    assert len(calls) == 2
    assert doc.needs_review is False
    assert any("legacy_font_sample: unavailable" in note for note in doc.notes)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_an_image_only_scan_is_not_sampled() -> None:
    calls: list[bytes] = []

    def t2(_data: bytes) -> ExtractedDoc:
        calls.append(_data)
        return _stub_doc("ocr text")

    doc = run_tiers(build_pdf([Page("Helvetica", b"")] * 5), policy=_policy(), t2=t2)

    assert len(calls) == 1
    assert doc.legacy_font_probe is None


# ---------------------------------------------------- acquisition stage (DB-ish)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_acquire_stage_counts_the_sample_verdict_and_net_pages(tmp_path, monkeypatch) -> None:
    """An inconclusive probe + an undecodable sample parks and reports the net.

    The document is fingerprint-triggering English in Unicode fonts (so the
    font probe cannot park it), and the injected OCR returns the fingerprint:
    the sample is the only check that can refuse it before the full conversion.
    """
    from pathlib import Path

    from test_w10_support import RaisingRouter, SnapshotHarness

    from fmd.config import load_registry
    from fmd.orchestrate.acquire import AcquisitionStage
    from fmd.orchestrate.ledger import RunSummary, utcnow

    registry = load_registry(Path(__file__).resolve().parents[3] / "config", env={})
    harness = SnapshotHarness(tmp_path / "harness", registry, router=RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/lookalike.pdf", content=_lookalike_pages(5))

    def no_full_t2(data: bytes, **_kwargs: object) -> ExtractedDoc:
        assert _pdf_page_count(data) == 3, "only the sample pages may be converted"
        return _stub_doc(LEGACY_MOJIBAKE)

    monkeypatch.setattr("fmd.acquire.tiers.t2_extract", no_full_t2)
    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=t0_extract,
        t1=lambda _data: (_ for _ in ()).throw(AssertionError("T1 must not run")),
    )

    summary = RunSummary(run_id="test", stage="acquire", started_at=utcnow())
    stage.run(summary=summary, limit=5)

    document = harness.documents.get_by_url("https://college.ac.in/lookalike.pdf")
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "t3_needs_review:legacy_font_undecodable"
    assert summary.counts["legacy_font_probe:unicode_text_layer"] == 1
    assert summary.counts["legacy_font_sample:undecodable"] == 1
    assert summary.counts["legacy_font_sample_pages"] == 3
    assert summary.counts["legacy_font_sample_pages_saved"] == 5 - 3
    outcome = summary.outcomes[-1]
    assert outcome["review"]["legacy_font_probe"]["sample"]["verdict"] == "undecodable"


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_acquire_stage_counts_the_downgrade_and_net_pages(tmp_path, monkeypatch) -> None:
    """A downgraded document parses as T0, counts the downgrade by code, and
    reports the pages the full OCR saved (net of the sample)."""
    from pathlib import Path

    from test_w10_support import RaisingRouter, SnapshotHarness

    from fmd.config import load_registry
    from fmd.orchestrate.acquire import AcquisitionStage
    from fmd.orchestrate.ledger import RunSummary, utcnow

    registry = load_registry(Path(__file__).resolve().parents[3] / "config", env={})
    harness = SnapshotHarness(tmp_path / "harness", registry, router=RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/downgrade.pdf", content=_lookalike_pages(5))

    def only_the_sample(data: bytes, **_kwargs: object) -> ExtractedDoc:
        assert _pdf_page_count(data) == 3, "only the sample pages may be converted"
        return _stub_doc(CLEAN_ENGLISH)

    monkeypatch.setattr("fmd.acquire.tiers.t2_extract", only_the_sample)
    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=t0_extract,
        t1=lambda _data: (_ for _ in ()).throw(AssertionError("T1 must not run")),
    )

    summary = RunSummary(run_id="test", stage="acquire", started_at=utcnow())
    stage.run(summary=summary, limit=5)

    document = harness.documents.get_by_url("https://college.ac.in/downgrade.pdf")
    assert document.plan_state != "needs_review"
    assert summary.counts["parsed"] == 1
    assert summary.counts["legacy_font_probe:unicode_text_layer"] == 1
    assert summary.counts["legacy_font_sample:decoded"] == 1
    assert summary.counts["legacy_font_downgrade:unicode_clean_sample"] == 1
    assert summary.counts["legacy_font_downgrade_pages_saved"] == 5 - 3
    outcome = summary.outcomes[-1]
    assert outcome["tier"] == "T0"
    assert outcome["outcome"] == "converted"


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("pdftext") is None,
    reason="pdftext is not installed; run `uv sync --all-extras`",
)
def test_acquire_stage_parks_a_legacy_font_pdf_once_with_metrics(tmp_path, monkeypatch) -> None:
    """The stage parks before OCR, counts the verdict and the saved pages.

    The second run selects nothing: a parked document keeps its reason and is
    not re-acquired.
    """
    from pathlib import Path

    from test_w10_support import RaisingRouter, SnapshotHarness

    from fmd.config import load_registry
    from fmd.orchestrate.acquire import AcquisitionStage
    from fmd.orchestrate.ledger import RunSummary, utcnow

    registry = load_registry(Path(__file__).resolve().parents[3] / "config", env={})
    harness = SnapshotHarness(tmp_path / "harness", registry, router=RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/legacy.pdf", content=_legacy_pdf())

    def no_t2(_data: bytes, **_kwargs: object) -> ExtractedDoc:
        raise AssertionError("T2 must not run: the probe parks the document first")

    monkeypatch.setattr("fmd.acquire.tiers.t2_extract", no_t2)
    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=t0_extract,
        t1=lambda _data: (_ for _ in ()).throw(AssertionError("T1 must not run")),
    )

    summary = RunSummary(run_id="test", stage="acquire", started_at=utcnow())
    stage.run(summary=summary, limit=5)

    document = harness.documents.get_by_url("https://college.ac.in/legacy.pdf")
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "t3_needs_review:legacy_font_undecodable"
    assert summary.counts["needs_review"] == 1
    assert summary.counts["needs_review_reason:legacy_font_undecodable"] == 1
    assert summary.counts["legacy_font_probe:legacy_font_only"] == 1
    assert summary.counts["legacy_font_probe_pages_saved"] == 1
    outcome = summary.outcomes[-1]
    assert outcome["outcome"] == "needs_review"
    assert outcome["review"]["legacy_font_probe"]["verdict"] == LEGACY_FONT_ONLY

    second = RunSummary(run_id="test-2", stage="acquire", started_at=utcnow())
    stage.run(summary=second, limit=5)
    assert second.counts["selected"] == 0
