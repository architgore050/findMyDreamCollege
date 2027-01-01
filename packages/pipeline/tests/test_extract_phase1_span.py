"""Extract phase-1 span fixes: whitespace rung, window scope, honest labels.

Measured defects (phase-extract-1): printed phrases lost because conversion
joined/dropped whitespace at word boundaries (doc129/doc204 shapes), generic
quotes quoted from one chunk window could not be located in the full text
(doc606 shapes), and a quote absent from its window but repeated in the full
text was mislabelled ``unresolved_span``. All offline; no model calls.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fmd.acquire.types import PageSpan
from fmd.extract.prompts import load_prompt
from fmd.extract.schemas import Curriculum
from fmd.extract.schemas.base import ExtractedField
from fmd.extract.validate import quote_occurrence_count, resolve_quote, validate_document

OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)


def _field(quote: str, **overrides: object) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=0.9, **overrides)  # type: ignore[arg-type]


# ------------------------------------------------------------- whitespace rung


def test_whitespace_deleted_rung_resolves_the_collapsed_registration_line() -> None:
    """Doc129 shape: conversion collapsed the spaces after a serial number."""
    text = "Fee annexure\n1UniversityRegistration2500\nHostel fee 40000 per year\n"
    resolution = resolve_quote(text, "University Registration 2500")
    assert resolution.status == "resolved"
    assert resolution.match is not None
    assert text[resolution.match.start : resolution.match.end] == "UniversityRegistration2500"
    assert resolution.match.quote == "UniversityRegistration2500"


def test_whitespace_deleted_rung_resolves_the_joined_duration_line() -> None:
    """Doc204 shape: a line break ate the space inside 'of four'/'from the'."""
    text = "The B.Sc. MLT programme extends for a period \noffour yearsfromthe date of admission.\n"
    resolution = resolve_quote(text, "period of four years")
    assert resolution.status == "resolved"
    assert resolution.match is not None
    assert text[resolution.match.start : resolution.match.end] == "period \noffour years"


def test_whitespace_deleted_rung_still_refuses_unrelated_text() -> None:
    text = "University Examination 2500\nHostel fee 40000 per year\n"
    resolution = resolve_quote(text, "University Registration 2500")
    assert resolution.status == "unresolved"


def test_whitespace_deleted_rung_stays_ambiguous_on_two_collapsed_hits() -> None:
    text = "1UniversityRegistration2500\n2UniversityRegistration2500\n"
    resolution = resolve_quote(text, "University Registration 2500")
    assert resolution.status == "ambiguous"


# ----------------------------------------------------------------- window scope

#: Doc606 shape: the programme heading and the university name repeat on page
#: after page; only the originating window's page knows which occurrence the
#: model quoted.
GENERIC = "Diploma in Food Safety"
UNIVERSITY = "Indira Gandhi National Open University"


def _generic_document() -> tuple[str, list[PageSpan], dict[str, tuple[int, int]]]:
    pages: list[PageSpan] = []
    hits: dict[str, tuple[int, int]] = {}
    parts: list[str] = []
    cursor = 0
    for page_no in (1, 2, 3, 4, 5):
        body = f"{GENERIC}\n{UNIVERSITY}\nPage {page_no} body text.\n"
        if page_no == 3:
            hits["generic"] = (cursor, cursor + len(GENERIC))
            start = cursor + len(GENERIC) + 1
            hits["university"] = (start, start + len(UNIVERSITY))
        pages.append(PageSpan(page=page_no, char_start=cursor, char_end=cursor + len(body)))
        parts.append(body)
        cursor += len(body)
    return "".join(parts), pages, hits


def test_window_page_scope_resolves_a_generic_quote_before_full_text_search() -> None:
    text, pages, hits = _generic_document()
    window_pages = [pages[2]]  # page 3 is the originating chunk window
    resolution = resolve_quote(text, GENERIC, pages=pages, window_pages=window_pages)
    assert resolution.status == "resolved"
    assert resolution.match is not None
    assert (resolution.match.start, resolution.match.end) == hits["generic"]
    assert resolution.disambiguation == "unique_window"
    assert resolution.scope == "window"
    assert resolution.page_no == 3


def test_window_scope_resolves_the_repeated_university_name() -> None:
    text, pages, hits = _generic_document()
    resolution = resolve_quote(text, UNIVERSITY, pages=pages, window_pages=[pages[2]])
    assert resolution.status == "resolved"
    assert resolution.match is not None
    assert (resolution.match.start, resolution.match.end) == hits["university"]


def test_quote_absent_from_its_window_is_ambiguous_not_unresolved() -> None:
    text, pages, _hits = _generic_document()
    # A window over a synthetic page 9 that holds no occurrence, while the
    # full text repeats the quote five times: ambiguous, never unresolved.
    elsewhere = PageSpan(page=9, char_start=len(text), char_end=len(text) + 10)
    resolution = resolve_quote(text, GENERIC, pages=pages, window_pages=[elsewhere])
    assert resolution.status == "ambiguous"
    assert "absent from originating window" in resolution.detail
    assert "5 time(s)" in resolution.detail


def test_validate_document_uses_the_window_scope_for_generic_quotes() -> None:
    text, pages, hits = _generic_document()
    document = Curriculum(programme_name=_field(GENERIC))
    result = validate_document(
        document,
        text,
        extraction_id=1,
        entity_id=2,
        observed_at=OBSERVED,
        pages=pages,
        window_pages=[pages[2]],
    )
    claim = next(c for c in result.claims if c.predicate == "curriculum.programme_name")
    assert (claim.char_start, claim.char_end) == hits["generic"]
    assert claim.qualifier["resolution_scope"] == "window"
    assert claim.qualifier["scope_page_no"] == 3


def test_occurrence_count_counts_full_text_repeats() -> None:
    text, _pages, _hits = _generic_document()
    assert quote_occurrence_count(text, GENERIC) == 5
    assert quote_occurrence_count(text, UNIVERSITY) == 5
    assert quote_occurrence_count(text, "Not printed anywhere") == 0


# --------------------------------------------------------------------- prompts


def test_generic_quote_context_rule_shipped_and_old_prompts_kept() -> None:
    for name, latest, previous in (
        ("curriculum", "v11", "v10"),
        ("accreditation", "v13", "v12"),
    ):
        prompt = load_prompt(name)
        assert prompt.version == latest
        assert load_prompt(name, previous).version == previous  # kept for replay
        flattened = " ".join(prompt.text.split()).lower()
        assert "generic quotes need context" in flattened
        assert "must also return `context`" in flattened
    # v9 (extract phase-3 #3): repeatedly-occurring name fields REQUIRE
    # verbatim neighbouring context — the doc200 affiliation-header shape.
    curriculum = " ".join(load_prompt("curriculum").text.split()).lower()
    assert "repeatedly-occurring name fields require context" in curriculum
    assert "affiliation header" in curriculum
