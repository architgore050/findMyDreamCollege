from __future__ import annotations

import sys
from dataclasses import replace

import pytest

from fmd.acquire.canonical import PageGeometry, TextBlock, build_canonical
from fmd.acquire.errors import TierUnavailable
from fmd.acquire.legacy_font_probe import LEGACY_FONT_ONLY, UNICODE_TEXT_LAYER, LegacyFontProbe
from fmd.acquire.tiers import (
    T2_BACKENDS,
    AcquirePolicy,
    indic_self_check,
    plan_tiers,
    probe,
    run_tiers,
    t0_extract,
    t1_extract,
    t2_extract,
)
from fmd.acquire.types import ExtractedDoc, PageSpan, ScanProfile, Table


def _policy() -> AcquirePolicy:
    return AcquirePolicy.load()


def _doc(
    text: str,
    *,
    tier: str = "T0",
    blocks: list[TextBlock] | None = None,
    tool: str = "stub",
    tables: list[Table] | None = None,
    two_column: bool = False,
) -> ExtractedDoc:
    if blocks is None:
        blocks = [TextBlock(page_no=1, text=text, bbox=(10, 10, 500, 20))]
    page = PageGeometry(
        page_no=1,
        width=600.0,
        height=800.0,
        bbox=(0.0, 0.0, 600.0, 800.0),
        char_start=0,
        char_end=0,
    )
    canonical = build_canonical(blocks, [page])
    return ExtractedDoc(
        text=canonical.text,
        page_map=[PageSpan(page=1, char_start=0, char_end=len(canonical.text))],
        tables=tables or [],
        tier=tier,
        tool=tool,
        canonical=canonical,
        pages=canonical.pages,
        blocks=tuple(blocks),
        bbox_granularity=canonical.granularity,
        two_column=two_column,
    )


LONG_TEXT = (
    "Programme: BSc Medical Laboratory Technology. Sanctioned intake: 60 seats. "
    "Duration: four years including a 1800-hour internship in semesters seven and eight. "
    "Eligible students: 120. Students placed: 96. Median salary INR 420000 per annum. "
    "The report counts internships separately from employment outcomes."
)


def _multi_doc(pages_text: dict[int, str], *, tier: str = "T0") -> ExtractedDoc:
    """A document whose page geometry covers every page, text-bearing or not."""
    blocks = [
        TextBlock(page_no=page_no, text=text, bbox=(10, 10, 500, 20))
        for page_no, text in sorted(pages_text.items())
        if text.strip()
    ]
    geoms = [
        PageGeometry(
            page_no=page_no,
            width=600.0,
            height=800.0,
            bbox=(0.0, 0.0, 600.0, 800.0),
            char_start=0,
            char_end=0,
        )
        for page_no in sorted(pages_text)
    ]
    canonical = build_canonical(blocks, geoms)
    return ExtractedDoc(
        text=canonical.text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        tables=[],
        tier=tier,
        tool="stub",
        canonical=canonical,
        pages=canonical.pages,
        blocks=tuple(blocks),
        bbox_granularity=canonical.granularity,
    )


def test_clean_text_layer_routes_to_t0_only() -> None:
    calls: list[str] = []
    doc = _doc(LONG_TEXT)

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: doc,
        t1=lambda _: calls.append("T1") or _doc("x", tier="T1"),
        t2=lambda _: calls.append("T2") or _doc("x", tier="T2"),
    )

    assert result.tier == "T0"
    assert calls == []
    assert plan_tiers(probe(doc)).tier == "T0"


def test_table_layout_routes_to_t1() -> None:
    profile = ScanProfile(
        page_count=1,
        char_count=400,
        chars_per_page=400.0,
        devanagari_chars=0,
        devanagari_share=0.0,
        tables_detected=True,
    )
    assert plan_tiers(profile).tier == "T1"


def test_two_column_layout_routes_to_t1() -> None:
    doc = replace(_doc(LONG_TEXT), two_column=True)
    assert plan_tiers(probe(doc)).tier == "T1"


def test_image_only_page_routes_to_t2() -> None:
    profile = ScanProfile(
        page_count=2,
        char_count=0,
        chars_per_page=0.0,
        devanagari_chars=0,
        devanagari_share=0.0,
        tables_detected=False,
        image_only=True,
    )
    assert plan_tiers(profile).tier == "T2"


def test_whitespace_only_text_layer_is_image_only() -> None:
    """A scan with only page-break newlines is image-only, not sparse text."""
    doc = _doc("\n\n\n\n\n\n")
    profile = probe(doc)
    assert profile.char_count == 0
    assert profile.image_only is True
    assert plan_tiers(profile).tier == "T2"


def test_mixed_document_profile_detects_the_image_only_page() -> None:
    """Per-page detection: page 2 has no text layer, page 1 is born-digital."""
    profile = probe(_multi_doc({1: LONG_TEXT, 2: ""}))

    assert profile.image_only is False
    assert profile.image_only_pages == (2,)
    decision = plan_tiers(profile)
    assert decision.tier == "T2"
    assert "mixed_image_only_pages" in decision.reasons


def test_mixed_document_routes_to_t2_and_stamps_page_loss() -> None:
    """The scanned page is OCR-read (never silently absent) and stamped."""
    calls: list[str] = []
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _multi_doc({1: LONG_TEXT * 2, 2: ""}),
        t2=lambda _: (
            calls.append("T2")
            or _multi_doc({1: LONG_TEXT * 2, 2: "Scanned fee table tuition 50000"}, tier="T2")
        ),
    )

    assert calls == ["T2"]
    assert result.tier == "T2"
    assert "50000" in result.text  # the image page's text, with provenance
    assert result.image_only_pages == (2,)
    assert result.to_structure()["image_only_pages"] == [2]


def test_mixed_document_t2_unavailable_parks_with_page_loss_metadata() -> None:
    """OCR unavailable on a mixed doc: T3 review naming the lost pages."""

    def unavailable(_: bytes) -> ExtractedDoc:
        raise TierUnavailable("models_missing")

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _multi_doc({1: LONG_TEXT * 2, 2: ""}),
        t2=unavailable,
    )

    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "tier_unavailable"
    assert result.image_only_pages == (2,)
    assert result.review_detail is not None and "image-only pages" in result.review_detail
    assert result.as_review_item()["image_only_pages"] == [2]


def test_t1_result_with_an_empty_page_escalates_to_t2() -> None:
    """Docling (do_ocr off) returning no blocks for a page must escalate."""
    calls: list[str] = []
    table_text = LONG_TEXT + "\n50000 60 4\n45000 60 4\n40000 60 4"

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(table_text),
        t1=lambda _: calls.append("T1") or _multi_doc({1: table_text, 2: ""}, tier="T1"),
        t2=lambda _: (
            calls.append("T2")
            or _multi_doc({1: table_text, 2: "Scanned page tuition 50000"}, tier="T2")
        ),
    )

    assert calls == ["T1", "T2"]
    assert result.tier == "T2"
    assert result.image_only_pages == (2,)


def test_t1_empty_page_then_t2_unavailable_keeps_page_loss() -> None:
    """Regression: T1-empty-page escalates, T2 raises -> parked WITH (2,).

    The page loss is producer-side (the T1 escalated profile), not on the
    T0 base the fallback parks from: ``_fallback`` must receive the unioned
    loss threaded from the dispatcher, never re-probe the base alone.
    """
    table_text = LONG_TEXT + "\n50000 60 4\n45000 60 4\n40000 60 4"

    def unavailable(_: bytes) -> ExtractedDoc:
        raise TierUnavailable("models_missing")

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(table_text),
        t1=lambda _: _multi_doc({1: table_text, 2: ""}, tier="T1"),
        t2=unavailable,
    )

    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "tier_unavailable"
    assert result.image_only_pages == (2,)
    assert result.review_detail is not None and "[2]" in result.review_detail


def _legacy_probe(
    verdict: str, *, pages: int = 5, sample_pages: tuple[int, ...] = ()
) -> LegacyFontProbe:
    return LegacyFontProbe(
        verdict=verdict,
        pages=pages,
        text_chars=1000,
        devanagari_chars=0,
        legacy_score=20,
        legacy_char_share=0.9,
        fonts=(),
        detail="test probe fixture",
        sample_pages=sample_pages,
    )


def test_legacy_probe_park_carries_page_loss() -> None:
    """Regression: the pre-OCR probe park is stamped with producer page loss."""
    calls: list[str] = []
    probed = _legacy_probe(LEGACY_FONT_ONLY, pages=2)

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _multi_doc({1: LEGACY_HINDI * 3, 2: ""}),
        t2=lambda _: calls.append("T2") or _doc(LONG_TEXT, tier="T2"),
        legacy_probe=lambda _data, policy=None: probed,
    )

    assert calls == []
    assert result.tier == "T3"
    assert result.review_reason == "legacy_font_undecodable"
    assert result.image_only_pages == (2,)


def test_legacy_sample_park_carries_page_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the sample-decode park is stamped with producer page loss."""
    monkeypatch.setattr("fmd.acquire.tiers.slice_pdf_pages", lambda _data, _pages: b"sample-bytes")
    calls: list[bytes] = []
    probed = _legacy_probe(UNICODE_TEXT_LAYER, pages=5, sample_pages=(1, 3, 5))

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        return _doc(LEGACY_HINDI * 3, tier="T2")

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _multi_doc(
            {
                1: LEGACY_HINDI * 2,
                2: "",
                3: LEGACY_HINDI * 2,
                4: LEGACY_HINDI * 2,
                5: LEGACY_HINDI * 2,
            }
        ),
        t2=t2,
        legacy_probe=lambda _data, policy=None: probed,
    )

    assert len(calls) == 1, "only the sample may be converted, never the document"
    assert result.tier == "T3"
    assert result.review_reason == "legacy_font_undecodable"
    assert result.image_only_pages == (2,)


def test_native_downgrade_carries_page_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the probe-veto T0 downgrade is stamped, never page-clean."""
    monkeypatch.setattr("fmd.acquire.tiers.slice_pdf_pages", lambda _data, _pages: b"sample-bytes")
    calls: list[bytes] = []
    probed = _legacy_probe(UNICODE_TEXT_LAYER, pages=5, sample_pages=(1, 3, 5))

    def t2(data: bytes) -> ExtractedDoc:
        calls.append(data)
        return _doc(LONG_TEXT, tier="T2")

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _multi_doc(
            {
                1: LEGACY_HINDI * 2,
                2: "",
                3: LEGACY_HINDI * 2,
                4: LEGACY_HINDI * 2,
                5: LEGACY_HINDI * 2,
            }
        ),
        t2=t2,
        legacy_probe=lambda _data, policy=None: probed,
    )

    assert len(calls) == 1, "the sample ran; the full OCR must be skipped"
    assert result.tier == "T0"
    assert result.legacy_font_probe is not None
    assert result.legacy_font_probe.get("downgrade") == "unicode_clean_sample"
    assert result.image_only_pages == (2,)


def test_early_base_ocr_anomaly_return_carries_probe_page_loss() -> None:
    """Regression: the pre-probe ``base.ocr_anomaly`` return stamps base loss.

    The early return fires before ``loss_pages`` exists, so it must stamp
    ``probe(base).image_only_pages`` itself — page 2 has no text layer and
    must not go silent just because T0 was refused.
    """
    calls: list[str] = []
    base = replace(_multi_doc({1: LONG_TEXT * 2, 2: ""}), ocr_anomaly=True)

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: base,
        t1=lambda _: calls.append("T1") or _doc(LONG_TEXT, tier="T1"),
        t2=lambda _: calls.append("T2") or _doc(LONG_TEXT, tier="T2"),
    )

    assert calls == []
    assert result.ocr_anomaly is True
    assert result.image_only_pages == (2,)


def test_t1_needs_review_return_carries_union_probe_page_loss() -> None:
    """Regression: the T1 anomaly/needs_review return unions T1 probe loss.

    ``probe(result).image_only_pages == (2,)`` for the T1 parse (page 2 read
    empty), so the stamped loss must be the union of the base loss and the
    T1 probe loss, not the base loss alone.
    """
    calls: list[str] = []
    table_text = LONG_TEXT + "\n50000 60 4\n45000 60 4\n40000 60 4"
    t1_result = replace(
        _multi_doc({1: table_text, 2: ""}, tier="T1"),
        needs_review=True,
    )

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(table_text),
        t1=lambda _: calls.append("T1") or t1_result,
        t2=lambda _: calls.append("T2") or _doc(LONG_TEXT, tier="T2"),
    )

    assert calls == ["T1"]
    assert result.needs_review is True
    assert result.image_only_pages == (2,)


def test_empty_t1_result_escalates_to_t2_before_any_llm() -> None:
    """Docling returning nothing on a scan must try OCR, not emit empty text."""
    calls: list[str] = []
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc("Page 1 of 14"),
        t1=lambda _: calls.append("T1") or _doc("", tier="T1"),
        t2=lambda _: calls.append("T2") or _doc("Annual report total income 50000", tier="T2"),
    )
    assert calls == ["T1", "T2"]
    assert result.tier == "T2"
    assert "50000" in result.text


def test_t1_artifacts_unavailable_on_a_scan_tries_t2() -> None:
    """Offline Docling is not a dead end for a scan: T2 needs no HF artifacts."""
    from fmd.acquire.errors import ArtifactsUnavailable

    def unavailable(_: bytes) -> ExtractedDoc:
        raise ArtifactsUnavailable("artifacts_unavailable_offline: no cache")

    calls: list[str] = []
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc("Page 1 of 14"),
        t1=unavailable,
        t2=lambda _: calls.append("T2") or _doc("Annual report total income 50000", tier="T2"),
    )
    assert calls == ["T2"]
    assert result.tier == "T2"
    assert "T1 unavailable offline" in result.notes[0]


def test_sparse_scan_t2_unavailable_routes_to_t3_not_the_llm() -> None:
    """A page-number layer is not evidence: no T0 fallback, no claims."""

    def unavailable(_: bytes) -> ExtractedDoc:
        raise TierUnavailable("models_missing")

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc("शुल्क Page 1 of 14"),
        t2=unavailable,
    )
    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "ocr_unavailable_sparse_scan"
    assert result.fallback_from == "T2"


def test_devanagari_routes_to_t2_even_with_a_text_layer() -> None:
    doc = _doc(LONG_TEXT + " शुल्क और पात्रता की जानकारी।")
    assert plan_tiers(probe(doc)).tier == "T2"


def test_stray_devanagari_in_a_large_english_report_does_not_route_to_t2() -> None:
    """39 Devanagari chars in a 42k-char English report are two prayer marks."""
    profile = ScanProfile(
        page_count=1,
        char_count=41920,
        chars_per_page=41920.0,
        devanagari_chars=39,
        devanagari_share=39 / (39 + 30000),
        tables_detected=False,
    )
    decision = plan_tiers(profile)
    assert decision.tier == "T0"
    assert "devanagari" not in decision.reasons


def test_sparse_text_layer_with_a_few_devanagari_chars_still_routes_to_t2() -> None:
    """When the layer is page furniture, a few characters are the evidence."""
    profile = ScanProfile(
        page_count=1,
        char_count=12,
        chars_per_page=12.0,
        devanagari_chars=7,
        devanagari_share=0.7,
        tables_detected=False,
    )
    assert plan_tiers(profile).tier == "T2"


#: Legacy-font Hindi (Kruti Dev): no Devanagari codepoints at all, so the
#: Devanagari routing evidence can never fire on it.
LEGACY_HINDI = "1,000.00 \u00bcv{kjs ,d gtkj :Ik;s\u00bd"


def test_legacy_font_hindi_routes_to_t2_with_its_reason() -> None:
    decision = plan_tiers(probe(_doc(LEGACY_HINDI)))

    assert decision.tier == "T2"
    assert decision.reasons == ("legacy_font_indic",)


def test_legacy_font_hindi_is_recorded_on_the_profile() -> None:
    profile = probe(_doc(LEGACY_HINDI))

    assert profile.devanagari_chars == 0
    assert profile.legacy_indic is True


def test_legacy_font_decoded_by_ocr_is_kept_and_recorded() -> None:
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(LEGACY_HINDI),
        t2=lambda _: _doc("कुल शुल्क ₹५०,००० प्रति वर्ष", tier="T2"),
    )

    assert result.tier == "T2"
    assert result.legacy_font_indic is True
    assert result.needs_review is False
    assert any("legacy_font_indic" in note for note in result.notes)
    assert result.to_structure()["legacy_font_indic"] is True


def test_legacy_font_undecodable_routes_to_t3_with_a_reason() -> None:
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(LEGACY_HINDI),
        t2=lambda _: _doc(LEGACY_HINDI, tier="T2"),
    )

    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "legacy_font_undecodable"
    assert result.legacy_font_indic is True
    assert result.as_review_item()["reasons"] == ["legacy_font_undecodable"]
    assert result.review_detail is not None and "score=" in result.review_detail


def test_legacy_font_empty_ocr_transcript_routes_to_t3() -> None:
    """OCR that reads nothing from a legacy page is a failed decode, not text."""
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(LEGACY_HINDI),
        t2=lambda _: _doc("", tier="T2"),
    )

    assert result.tier == "T3"
    assert result.review_reason == "legacy_font_undecodable"
    assert result.review_detail is not None and "empty transcript" in result.review_detail


def test_low_table_confidence_escalates_to_t2() -> None:
    profile = ScanProfile(
        page_count=1,
        char_count=500,
        chars_per_page=500.0,
        devanagari_chars=0,
        devanagari_share=0.0,
        tables_detected=True,
        table_confidence=0.0,
    )
    assert plan_tiers(profile).tier == "T2"


def test_indic_self_check_scores_mojibake_low_and_hindi_high() -> None:
    assert indic_self_check("कुल शुल्क: ₹५०,००० प्रति वर्ष", min_line_chars=2) > 0.5
    assert indic_self_check("कुल broken latin mojibake à¤•à¥ à¤¶à¥", min_line_chars=2) < 0.5


def test_indic_self_check_ignores_lines_below_the_evidence_floor() -> None:
    """One glyph on a long English line is a misread, not a mojibake signal."""
    english = "Annual report total income 50000 expenditure 42000 क"
    assert indic_self_check(english, min_line_chars=2) == 1.0


def test_one_stray_devanagari_glyph_does_not_trigger_the_fallback() -> None:
    """An English scan with one misread glyph stays on T2 (no fallback engine)."""
    calls: list[str] = []
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(""),
        t2=lambda _: _doc("Annual report total income 50000 expenditure 42000 क", tier="T2"),
    )
    assert calls == []
    assert result.tier == "T2"


def test_stray_glyphs_in_a_large_english_transcript_do_not_run_the_fallback() -> None:
    """Count alone is not evidence: the share gate keeps an English doc on T2."""
    calls: list[str] = []
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(""),
        t2=lambda _: _doc(LONG_TEXT * 8 + " " + "क" * 10, tier="T2"),
    )
    assert calls == []
    assert result.tier == "T2"


def test_failed_indic_self_check_parks_to_t3_with_measured_ratio() -> None:
    """A mojibake Hindi transcript parks; the reason and ratio are recorded.

    No endpoint/engine question is involved any more: the configured engine
    read the document, the self-check measured it, and the park is the
    outcome (invariant 12 — no automatic second engine).
    """
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(""),
        t2=lambda _: _doc("शुल्क Total fees 50000 payable per year", tier="T2"),
    )

    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "indic_self_check_failed"
    assert result.review_detail is not None and "Indic self-check" in result.review_detail
    assert "rapidocr" in result.review_detail  # the single configured reader
    review = result.as_review_item()
    assert review["reasons"] == ["indic_self_check_failed"]
    assert "Indic self-check" in (review["review_detail"] or "")


def test_failed_indic_self_check_never_runs_a_second_engine() -> None:
    """Invariant 12: self-check failure parks to T3; no second engine runs."""
    seen: list[str] = []
    t2_doc = _doc("शुल्क Total fees 50000 payable per year on registration", tier="T2")

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(""),
        t1=lambda _: _doc("", tier="T1"),
        t2=lambda _: seen.append("T2") or t2_doc,
    )

    assert seen == ["T2"]  # the alternate engine was never invoked
    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "indic_self_check_failed"


def test_ocr_repetition_loop_routes_to_t3_before_claims() -> None:
    blocks = [
        TextBlock(page_no=1, text=LONG_TEXT, bbox=(10, 10, 500, 20)),
        TextBlock(page_no=1, text="Fee 50000 " * 71, bbox=(10, 30, 500, 40)),
    ]
    calls: list[str] = []
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(""),
        t1=lambda _: calls.append("T1") or _doc("x", tier="T1"),
        t2=lambda _: calls.append("T2") or _doc("", tier="T2", blocks=blocks),
    )

    assert result.tier == "T3"
    assert result.ocr_anomaly is True
    assert result.needs_review is True
    assert result.guard_trips_by_name() == {"repetition_loop": 1}
    assert calls == ["T2"]


def test_t1_long_table_is_not_refused() -> None:
    table = "\n".join(
        f"BSc MLT year {row % 4 + 1} tuition {45000 + row * 315} lab {2500 + row * 17}"
        for row in range(20)
    )
    t1_blocks = [
        TextBlock(page_no=1, text="Fees payable at admission", bbox=(10, 10, 500, 20)),
        TextBlock(page_no=1, text="See table below", bbox=(10, 30, 500, 40)),
        TextBlock(page_no=1, text=table, bbox=(10, 50, 500, 700)),
    ]
    calls: list[str] = []

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(LONG_TEXT + "\n50000 60 4\n45000 60 4\n40000 60 4"),
        t1=lambda _: calls.append("T1") or _doc("", tier="T1", blocks=t1_blocks),
        t2=lambda _: calls.append("T2") or _doc("x", tier="T2"),
    )

    assert result.tier == "T1"
    assert result.ocr_anomaly is False
    assert calls == ["T1"]


# --------------------------------------------------------------------------- lazy imports


def test_t0_missing_pdftext_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pdftext.extraction", None)
    with pytest.raises(TierUnavailable) as excinfo:
        t0_extract(b"%PDF-1.4")
    assert "uv sync --all-extras" in str(excinfo.value)


def test_t1_missing_docling_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FMD_DOCLING_DEVICE", "cuda")
    # Device preflight is a separate hard failure (tested below); here the
    # missing Docling install is the subject.
    monkeypatch.setattr("fmd.acquire.tiers._preflight_cuda", lambda device, policy: None)
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    with pytest.raises(TierUnavailable) as excinfo:
        t1_extract(b"%PDF-1.4")
    assert "uv sync --all-extras" in str(excinfo.value)


def test_offline_t1_without_artifacts_fails_fast_with_named_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline must never reach the Hub: no path => immediate TierUnavailable."""
    import time

    from fmd.acquire.errors import ArtifactsUnavailable

    monkeypatch.setenv("FMD_OFFLINE", "1")
    # Pinned so _enforce_offline_env()'s setdefault cannot leak Hub flags into
    # later tests through the real process environment.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.delenv("FMD_DOCLING_ARTIFACTS", raising=False)
    start = time.monotonic()
    with pytest.raises(ArtifactsUnavailable) as excinfo:
        t1_extract(b"%PDF-1.4")
    elapsed = time.monotonic() - start
    assert "artifacts_unavailable_offline" in str(excinfo.value)
    assert "FMD_DOCLING_ARTIFACTS" in str(excinfo.value)
    assert elapsed < 5.0


def test_offline_t1_with_empty_artifact_dir_fails_fast(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from fmd.acquire.errors import ArtifactsUnavailable

    monkeypatch.setenv("FMD_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.setenv("FMD_DOCLING_ARTIFACTS", str(tmp_path))
    with pytest.raises(ArtifactsUnavailable) as excinfo:
        t1_extract(b"%PDF-1.4")
    assert "artifacts_unavailable_offline" in str(excinfo.value)
    assert str(tmp_path) in str(excinfo.value)


def test_offline_t1_artifact_gap_routes_to_t3_not_flat_t0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A table question is not answered by T0 text just because the cache is gone."""
    from fmd.acquire.errors import ArtifactsUnavailable

    def unavailable(_: bytes) -> ExtractedDoc:
        raise ArtifactsUnavailable("artifacts_unavailable_offline: no cache")

    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(LONG_TEXT + "\n50000 60 4\n45000 60 4\n40000 60 4"),
        t1=unavailable,
    )

    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "artifacts_unavailable_offline"
    assert result.fallback_from == "T1"
    assert result.as_review_item()["reasons"] == ["artifacts_unavailable_offline"]
    assert "T1 unavailable offline" in result.notes[0]


def test_t2_without_endpoint_is_an_explicit_tier_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An endpoint-backed T2 (qwen3vl) without FMD_T2_URL names the env var."""
    monkeypatch.delenv("FMD_T2_URL", raising=False)
    with pytest.raises(TierUnavailable) as excinfo:
        t2_extract(b"%PDF-1.4", policy=_policy_with_t2_backend("qwen3vl"))
    assert "FMD_T2_URL" in str(excinfo.value)


def test_t2_rapidocr_without_models_names_the_prefetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The in-process default (rapidocr) without models names the prefetch."""
    # An explicit empty root: the registry's default now points at the checked-in
    # data/rapidocr-models directory, so absence must be simulated, not assumed.
    monkeypatch.setenv("FMD_RAPIDOCR_MODELS", str(tmp_path))
    monkeypatch.setenv("FMD_OCR_DEVICE", "cuda")
    import fmd.acquire.rapidocr_backend as rapidocr_backend

    monkeypatch.setattr(rapidocr_backend, "_onnx_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(rapidocr_backend, "vram_free_gib", lambda: 8.0)
    with pytest.raises(TierUnavailable) as excinfo:
        t2_extract(b"%PDF-1.4")
    assert "models_missing" in str(excinfo.value)
    assert "scripts/ocr_validate.py --prefetch" in str(excinfo.value)


# --------------------------------------------------------------------------- OCR contract


def test_t2_blocks_carry_block_boxes_and_page_geometry() -> None:
    class Backend:
        def extract(self, data: bytes) -> dict:
            return {
                "pages": [{"page": 1, "width": 600, "height": 800, "bbox": [0, 0, 600, 800]}],
                "blocks": [
                    {
                        "page": 1,
                        "block_order": 0,
                        "block_bbox": [10, 10, 200, 30],
                        "block_content": "Total fee INR 50000",
                    },
                    {
                        "page": 1,
                        "block_order": 1,
                        "block_bbox": [10, 40, 200, 60],
                        "block_content": "per year",
                    },
                ],
                "tool": "fake-paddleocr",
            }

    doc = t2_extract(b"x", backend=Backend(), policy=_policy())

    assert doc.tier == "T2"
    assert doc.bbox_granularity == "block"
    hits = doc.canonical.resolve("Total fee INR 50000") if doc.canonical else []
    assert hits and hits[0].granularity == "block"
    assert hits[0].bbox == (10.0, 10.0, 200.0, 30.0)


def test_t1_docling_document_provides_table_cells_and_uncertainty() -> None:
    class Box:
        def __init__(self, left: float, top: float, right: float, bottom: float) -> None:
            self.l, self.t, self.r, self.b = left, top, right, bottom

        def to_top_left_origin(self, page_height: float) -> Box:
            return self

    class Prov:
        page_no = 1
        bbox = Box(10, 10, 200, 30)

    class Item:
        def __init__(self, text: str, prov: Prov) -> None:
            self.text = text
            self.prov = [prov]
            self.data = None

    class Page:
        page_no = 1
        size = type("Size", (), {"width": 600.0, "height": 800.0})()

        def __init__(self) -> None:
            pass

    cells = [
        {
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 2,
            "row_span": 1,
            "col_span": 2,
            "text": "Fees",
            "column_header": True,
            "bbox": Box(10, 10, 200, 30),
        },
        {
            "start_row_offset_idx": 1,
            "end_row_offset_idx": 2,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 1,
            "row_span": 1,
            "col_span": 1,
            "text": "50000",
            "column_header": False,
            "bbox": Box(10, 40, 100, 60),
        },
    ]

    class TableData:
        table_cells = cells
        num_rows = 2
        num_cols = 2

    class TableItem:
        text = None
        prov = [Prov()]
        bbox = None

        def __init__(self) -> None:
            self.data = TableData()

    class Document:
        pages = {1: Page()}

        def iterate_items(self):
            return [(Item("Programme: BSc MLT", Prov()), 0), (TableItem(), 0)]

    class Converter:
        def convert(self, path: str):
            return type("Result", (), {"document": Document()})()

    doc = t1_extract(b"%PDF-1.4", converter=Converter(), policy=_policy())

    assert doc.tier == "T1"
    assert doc.bbox_granularity == "span"
    assert doc.tables[0].column_header_uncertain is True
    assert doc.table_confidence == 0.0
    assert "Programme: BSc MLT" in doc.text
    assert "50000" in doc.text


# --------------------------------------------------------------------------- service failures


def test_t2_engine_comes_from_the_registry() -> None:
    """T2 selects its single engine from the matrix; paddleocr survives only there."""
    policy = _policy()

    # Default on this host: in-process PP-OCR via the RapidOCR runner, with the
    # Devanagari rec model pinned as a first-class LangRec value.
    assert policy.backend("T2").backend == "rapidocr"
    assert policy.backend("T2").tool == "rapidocr"
    models = policy.backend("T2").models
    assert models["det"] == "PP-OCRv6_det_small.onnx"
    assert models["rec"] == "devanagari_PP-OCRv5_rec_mobile.onnx"
    assert models["rec_keys"] == "ppocrv5_devanagari_dict.txt"
    assert models["lang_rec"] == "devanagari"
    assert models["sha256"]["rec"].startswith("d6f0a906")
    # Qwen3-VL stays fully wired as a selectable backend, never the default
    # and never an automatic fallback: there is no devanagari_fallback key —
    # backends.T2.backend is the single reader (invariant 12).
    assert "devanagari_fallback" not in policy.backend("T2").model_dump()
    assert policy.backend("T2").service["backend"] == "qwen3vl"
    assert policy.backend("T2").service["served_name"] == "Qwen3-VL-8B-Instruct"
    assert policy.backend("T2").endpoint_env == "FMD_T2_URL"
    # paddleocr survives solely as a T2.backend value: there is no T2b tier,
    # backend block, or endpoint env any more (invariant 12).
    assert "paddleocr" in T2_BACKENDS
    with pytest.raises(TierUnavailable):
        policy.backend("T2b")


def _policy_with_t2_backend(name: str) -> AcquirePolicy:
    """The real registry with ``backends.T2.backend`` overridden (no mutation)."""
    from fmd.config import get_registry
    from fmd.config.models import AcquireBackend

    acquire = get_registry().acquire.model_copy(deep=True)
    spec = dict(acquire.backends["T2"].model_dump())
    spec["backend"] = name
    acquire.backends["T2"] = AcquireBackend(**spec)
    return AcquirePolicy.load(acquire=acquire)


@pytest.fixture
def qwen_t2_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve ``FMD_T2_BACKEND=qwen3vl`` for one test, registry cache included.

    ``run_tiers`` calls the real ``t2_extract`` without a policy argument (the
    tier loads the registry itself), so the backend is switched through the
    ``${FMD_T2_BACKEND:-rapidocr}`` interpolation and the registry cache is
    rebuilt — and rebuilt again on teardown so the default never leaks.
    """
    from fmd.config.loader import reset_registry_cache

    monkeypatch.setenv("FMD_T2_BACKEND", "qwen3vl")
    reset_registry_cache()
    yield
    monkeypatch.undo()
    reset_registry_cache()


@pytest.mark.parametrize("status", [429, 500, 503])
def test_ocr_service_http_error_is_tier_unavailable(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """429/500/503 from the OCR service is "unavailable", never an empty document."""
    import httpx

    from fmd.acquire import tiers as tiers_module

    def post(url: str, **kwargs: object) -> httpx.Response:
        request = httpx.Request("POST", url)
        return httpx.Response(
            status, json={"detail": "backend_http_429: engine said no"}, request=request
        )

    monkeypatch.setenv("FMD_T2_URL", "http://ocr.test")
    monkeypatch.setattr(tiers_module.httpx, "post", post)

    with pytest.raises(TierUnavailable) as excinfo:
        t2_extract(b"%PDF-1.4", policy=_policy_with_t2_backend("qwen3vl"))
    assert "ocr.test" in str(excinfo.value)
    assert str(status) in str(excinfo.value)


def test_unavailable_vision_engine_parks_to_t3_never_t0(
    monkeypatch: pytest.MonkeyPatch, qwen_t2_backend: None
) -> None:
    """OCR unavailable on a Devanagari document: T3 review, never flat T0.

    The T0 text layer cannot answer why OCR was selected (Devanagari), so
    substituting it would publish claims from a tier that never read the
    document properly (invariant 12). The failure is honest: stable
    ``tier_unavailable`` reason, detail carrying the service error.
    """
    import httpx

    from fmd.acquire import tiers as tiers_module

    def post(url: str, **kwargs: object) -> httpx.Response:
        request = httpx.Request("POST", url)
        return httpx.Response(
            503,
            json={"detail": "vision_unavailable: vLLM is not answering at http://host:8001/v1"},
            request=request,
        )

    monkeypatch.setenv("FMD_T2_URL", "http://ocr.test")
    monkeypatch.setattr(tiers_module.httpx, "post", post)

    result = run_tiers(
        b"ignored",
        policy=_policy_with_t2_backend("qwen3vl"),
        t0=lambda _: _doc(LONG_TEXT + " शुल्क और पात्रता की जानकारी।"),
        t2=t2_extract,
    )

    assert result.tier == "T3"
    assert result.tier != "T0"
    assert result.needs_review is True
    assert result.review_reason == "tier_unavailable"
    assert result.fallback_from == "T2"
    # The service's /health carries the `vision_unavailable` label; the tier note
    # records that T2 could not run and why. `tiers._ocr_tier` formats an
    # httpx.HTTPStatusError, which omits the response body, so the label itself
    # lives on the service health probe (tests/test_ocr_service.py) -- the note
    # and review detail must still make the failure visible.
    assert "T2 unavailable" in result.notes[0]
    assert "503" in result.notes[0]
    assert result.review_detail is not None and "503" in result.review_detail


def test_t1_unavailable_on_born_digital_doc_parks_to_t3_never_t0() -> None:
    """T1 (Docling) missing on a table document: review, not flat T0 text."""

    def unavailable(_: bytes) -> ExtractedDoc:
        raise TierUnavailable("docling is not installed")

    table_text = "\n".join(
        [
            "Programme              Seats   Year",
            "BSc MLT                 60      2025",
            "BSc MLT (lateral)       12      2025",
            "MSc MLT                 10      2025",
            LONG_TEXT,
        ]
    )
    result = run_tiers(
        b"ignored",
        policy=_policy(),
        t0=lambda _: _doc(table_text),
        t1=unavailable,
    )

    assert result.tier == "T3"
    assert result.needs_review is True
    assert result.review_reason == "tier_unavailable"
    assert result.fallback_from == "T1"
    assert "docling is not installed" in (result.review_detail or "")


def test_image_only_page_with_no_vision_engine_produces_no_claims(
    monkeypatch: pytest.MonkeyPatch, qwen_t2_backend: None
) -> None:
    """The scanned-page path: no OCR, no text, so no claims and a review item."""
    import httpx

    from fmd.acquire import tiers as tiers_module

    def post(url: str, **kwargs: object) -> httpx.Response:
        request = httpx.Request("POST", url)
        return httpx.Response(
            503, json={"detail": "vision_unavailable: no weights"}, request=request
        )

    monkeypatch.setenv("FMD_T2_URL", "http://ocr.test")
    monkeypatch.setattr(tiers_module.httpx, "post", post)

    with pytest.raises(TierUnavailable) as excinfo:
        run_tiers(
            b"ignored",
            policy=_policy_with_t2_backend("qwen3vl"),
            t0=lambda _: _doc(""),
            t2=t2_extract,
        )
    message = str(excinfo.value)
    assert "cannot be extracted on this host" in message
    assert "503" in message


# --------------------------------------------------------------------------- device / OOM


def test_docling_device_is_cuda_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant 11: Docling gets an explicit CUDA device; cpu/auto fail by name."""
    from fmd.acquire.tiers import docling_device

    monkeypatch.setenv("FMD_DOCLING_DEVICE", "cuda")
    assert docling_device(_policy()) == "cuda"
    monkeypatch.setenv("FMD_DOCLING_DEVICE", "cuda:1")
    assert docling_device(_policy()) == "cuda:1"
    for forbidden in ("cpu", "auto"):
        monkeypatch.setenv("FMD_DOCLING_DEVICE", forbidden)
        with pytest.raises(Exception) as excinfo:
            docling_device(_policy())
        assert "invariant 11" in str(excinfo.value)


def test_docling_device_unset_is_a_named_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from fmd.acquire.tiers import docling_device

    monkeypatch.delenv("FMD_DOCLING_DEVICE", raising=False)

    class Policy:
        @staticmethod
        def backend(tier: str):
            assert tier == "T1"
            return SimpleNamespace(device=None)

    with pytest.raises(Exception) as excinfo:
        docling_device(Policy())
    assert "acquisition_failed:docling_device_unset" in str(excinfo.value)


def test_invalid_docling_device_is_a_named_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from fmd.acquire.tiers import docling_device

    monkeypatch.setenv("FMD_DOCLING_DEVICE", "rocm")
    with pytest.raises(Exception) as excinfo:
        docling_device(_policy())
    assert "acquisition_failed:invalid_docling_device" in str(excinfo.value)


def test_docling_oom_does_not_fall_back_to_flat_t0_text() -> None:
    """A CUDA OOM is an acquisition failure, never a clean 0-claim extraction."""
    from fmd.acquire.errors import AcquisitionFailed

    class OomConverter:
        def convert(self, path: str) -> object:
            raise RuntimeError("CUDA out of memory. Tried to allocate 50.00 MiB")

    table_text = LONG_TEXT + "\n50000 60 4\n45000 60 4\n40000 60 4"

    with pytest.raises(AcquisitionFailed) as excinfo:
        run_tiers(
            b"ignored",
            policy=_policy(),
            t0=lambda _: _doc(table_text),
            t1=lambda _: t1_extract(b"%PDF-1.4", converter=OomConverter(), policy=_policy()),
        )
    assert excinfo.value.reason == "acquisition_failed:docling_cuda_oom"
    assert "out of memory" in str(excinfo.value)


class _FakeBox:
    def __init__(self) -> None:
        self.l, self.t, self.r, self.b = 10, 10, 200, 30

    def to_top_left_origin(self, page_height: float) -> _FakeBox:
        return self


def test_docling_wrapped_oom_is_not_mistaken_for_a_tier_fallback() -> None:
    """Docling wraps the real OOM in a generic RuntimeError; the cause is read."""
    from fmd.acquire.errors import AcquisitionFailed

    class WrappedOomConverter:
        def convert(self, path: str) -> object:
            try:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            except RuntimeError as cause:
                raise RuntimeError("Pipeline StandardPdfPipeline failed") from cause

    with pytest.raises(AcquisitionFailed) as excinfo:
        t1_extract(b"%PDF-1.4", converter=WrappedOomConverter(), policy=_policy())
    assert excinfo.value.reason == "acquisition_failed:docling_cuda_oom"


class _FakeProv:
    def __init__(self, page_no: int) -> None:
        self.page_no = page_no
        self.bbox = _FakeBox()


class _FakeItem:
    data = None
    label = None

    def __init__(self, page_no: int) -> None:
        self.text = f"page {page_no} text"
        self.prov = [_FakeProv(page_no)]


class _FakePage:
    def __init__(self, page_no: int) -> None:
        self.page_no = page_no
        self.size = type("Size", (), {"width": 600.0, "height": 800.0})()


class _FakeDoclingDocument:
    def __init__(self, pages: range) -> None:
        self.pages = {page: _FakePage(page) for page in pages}

    def iterate_items(self):
        return [(_FakeItem(page), 0) for page in sorted(self.pages)]


class _RangeOomConverter:
    """OOMs on the configured page ranges, returns a fake document otherwise."""

    def __init__(self, oom: set[tuple[int, int]]) -> None:
        self.oom = oom
        self.calls: list[tuple[int, int]] = []

    def convert(self, path: str, page_range: tuple[int, int] = (1, 10**9)):
        self.calls.append(page_range)
        if page_range in self.oom:
            raise RuntimeError("CUDA out of memory. Tried to allocate 50.00 MiB")
        start, end = page_range
        return type("Result", (), {"document": _FakeDoclingDocument(range(start, end + 1))})()


def _policy_with_t1_splits(value: int) -> AcquirePolicy:
    from fmd.config import get_registry
    from fmd.config.models import AcquireBackend

    acquire = get_registry().acquire.model_copy(deep=True)
    # Strict ConfigModel (extra="forbid"): override the declared typed field
    # through validation, never through __pydantic_extra__ (always None).
    spec = AcquireBackend(**{**acquire.backends["T1"].model_dump(), "oom_split_max_splits": value})
    assert spec.oom_split_max_splits == value
    acquire.backends["T1"] = spec
    return AcquirePolicy.load(acquire=acquire)


def test_docling_oom_retries_with_smaller_page_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA OOM halves the page range and merges the chunks into one parse."""
    monkeypatch.setattr("fmd.acquire.tiers._pdf_page_count", lambda path: 8)
    converter = _RangeOomConverter(oom={(1, 8), (1, 4)})

    doc = t1_extract(b"%PDF-1.4", converter=converter, policy=_policy())

    assert converter.calls == [(1, 8), (1, 4), (1, 2), (3, 4), (5, 8)]
    assert [page.page_no for page in doc.pages] == list(range(1, 9))
    assert doc.text.index("page 3 text") < doc.text.index("page 5 text")
    assert {block.page_no for block in doc.blocks} == set(range(1, 9))
    assert any(note.startswith("docling_oom_split pages=1-8") for note in doc.notes)
    assert any(note.startswith("docling_oom_split pages=1-4") for note in doc.notes)


def test_docling_single_page_oom_fails_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    """The split bottoms out at one page; that page still OOMs => hard failure."""
    from fmd.acquire.errors import AcquisitionFailed

    monkeypatch.setattr("fmd.acquire.tiers._pdf_page_count", lambda path: 2)
    converter = _RangeOomConverter(oom={(1, 2), (1, 1)})

    with pytest.raises(AcquisitionFailed) as excinfo:
        t1_extract(b"%PDF-1.4", converter=converter, policy=_policy())

    assert excinfo.value.reason == "acquisition_failed:docling_cuda_oom"
    assert "single page 1" in str(excinfo.value)
    assert "invariant 11" in str(excinfo.value)
    assert converter.calls == [(1, 2), (1, 1)]


def test_docling_oom_split_budget_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The configured split budget stops the retry loop, recorded in the reason."""
    from fmd.acquire.errors import AcquisitionFailed

    monkeypatch.setattr("fmd.acquire.tiers._pdf_page_count", lambda path: 2)
    converter = _RangeOomConverter(oom={(1, 2)})

    with pytest.raises(AcquisitionFailed) as excinfo:
        t1_extract(
            b"%PDF-1.4",
            converter=converter,
            policy=_policy_with_t1_splits(0),
        )

    assert excinfo.value.reason == "acquisition_failed:docling_cuda_oom"
    assert "split budget (0) is exhausted" in str(excinfo.value)
    assert converter.calls == [(1, 2)]


def test_page_count_probe_records_an_unreadable_container(tmp_path, caplog) -> None:
    """The OOM-split sizing probe is best-effort but never silent."""
    from fmd.acquire.tiers import _pdf_page_count

    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    with caplog.at_level("DEBUG"):
        assert _pdf_page_count(broken) is None
    assert any("page count" in record.message for record in caplog.records)
