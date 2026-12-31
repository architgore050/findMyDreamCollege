"""Deterministic date parsing for exam windows: precision, timezone, no fabrication.

Spec 17 §4/§6: a full date is ``precision: day``; a month-only span is
``precision: month`` and never becomes a fabricated day. Printed Indian
deadlines are Asia/Kolkata; a printed time of day is stored as the equivalent
UTC instant beside the original printed text, and the printed day never shifts.
"""

from __future__ import annotations

from datetime import datetime

from fmd.acquire.types import PageSpan
from fmd.extract.schemas import ExamNotification, ExtractedField
from fmd.extract.validate import (
    DERIVATION_VERSION,
    _cycle_year_weak_span,
    _date_derived_value,
    validate_document,
)
from fmd.filters.impl import _month_bounds

OBSERVED = datetime(2026, 11, 16, 9, 30)

EXACT_TEXT = (
    "Maharashtra State Common Entrance Test Cell, Government of Maharashtra\n"
    "MHT-CET (PCB) 2027 — Notification No. 12/2026\n"
    "\n"
    "Online application form submission on the official portal starts on\n"
    "12 January 2027. The window closes up to 5:00 pm on 12/03/2027.\n"
    "The examination will be conducted on 22 April 2027 and 23 April 2027 at\n"
    "examination centres across Maharashtra. Candidates must appear in person\n"
    "at the allotted centre; no remote attempt is provided.\n"
    "Application fee: INR 800 for the open category.\n"
)


def derived(text: str, predicate: str | None = None):
    return _date_derived_value(text, text, predicate=predicate)


# ------------------------------------------------------------------ precision


def test_full_date_is_day_precision_with_printed_token() -> None:
    derived_value = derived("registration starts 12 January 2027")

    assert derived_value.value == "2027-01-12"
    assert derived_value.precision == "day"
    assert derived_value.date_text == "12 January 2027"
    assert derived_value.reason is None


def test_month_only_span_is_month_precision_and_never_a_day() -> None:
    derived_value = derived("open up to March 2027")

    assert derived_value.value == "2027-03"
    assert derived_value.precision == "month"
    assert derived_value.date_text == "March 2027"
    assert derived_value.reason is None
    # No fabricated day anywhere in the value.
    assert len(str(derived_value.value)) == 7


def test_numeric_month_year_is_month_precision() -> None:
    derived_value = derived("window: 03/2027")

    assert derived_value.value == "2027-03"
    assert derived_value.precision == "month"


def test_a_full_date_never_degrades_to_month_precision() -> None:
    derived_value = derived("12 March 2027")

    assert derived_value.value == "2027-03-12"
    assert derived_value.precision == "day"


def test_non_month_words_are_not_dates() -> None:
    derived_value = derived("Session 2026-27")

    assert derived_value.value is None
    assert derived_value.reason == "unparseable_value"


def test_iso_date_stays_day_precision() -> None:
    derived_value = derived("2027-03-12")

    assert derived_value.value == "2027-03-12"
    assert derived_value.precision == "day"
    assert derived_value.date_text == "2027-03-12"


# ------------------------------------------------------------------ timezone


def test_printed_time_is_stored_as_utc_instant_without_day_shift() -> None:
    """5:00 pm IST on 12/03/2027 is 11:30Z — still the printed day."""

    derived_value = derived("closes up to 5:00 pm on 12/03/2027")

    assert derived_value.value == "2027-03-12T11:30:00+00:00"
    assert derived_value.precision == "day"
    assert derived_value.date_text == "12/03/2027 5:00 pm"


def test_twenty_four_hour_time_is_also_the_same_printed_day() -> None:
    derived_value = derived("window closes 22-04-2027 at 17:00")

    assert derived_value.value == "2027-04-22T11:30:00+00:00"
    assert derived_value.precision == "day"


def test_late_evening_ist_deadline_lands_on_the_printed_day_in_utc() -> None:
    """23:30 IST on the 12th is 18:00Z on the 12th: IST has no half-year shift."""

    derived_value = derived("closes 12/03/2027 at 11:30 pm")

    assert derived_value.value == "2027-03-12T18:00:00+00:00"


def test_month_bounds_are_ist_day_boundaries() -> None:
    bounds = _month_bounds("2027-03")

    assert bounds is not None
    start, end = bounds
    assert start.isoformat() == "2027-03-01T00:00:00+05:30"
    assert end.isoformat() == "2027-04-01T00:00:00+05:30"


def test_month_bounds_reject_non_months() -> None:
    assert _month_bounds("March 2027") is None
    assert _month_bounds("2027-13") is None
    assert _month_bounds("2027-03-12") is None


# ------------------------------------------------- validate_document plumbing


def validate(document, text: str):
    return validate_document(
        document,
        text,
        extraction_id=3,
        entity_id=9,
        observed_at=OBSERVED,
    )


def field(quote: str | None, *, confidence: float | None = 0.9) -> ExtractedField:
    return ExtractedField(quote=quote, confidence=confidence)


def notification(**overrides) -> ExamNotification:
    values = {
        "exam_name": field("MHT-CET (PCB) 2027"),
        "cycle_year": field("MHT-CET (PCB) 2027"),
        "scope": field("State Common Entrance Test Cell"),
        "state": field("Government of Maharashtra"),
        "registration_opens": field("starts on\n12 January 2027"),
        "registration_closes": field("closes up to 5:00 pm on 12/03/2027"),
        "exam_date": None,
        "sitting_dates": field("conducted on 22 April 2027 and 23 April 2027"),
        "requires_travel": field("no remote attempt is provided"),
        "fee_amount": field("Application fee: INR 800"),
    }
    values.update(overrides)
    return ExamNotification(**values)


def test_exact_notification_resolves_spans_and_qualifiers() -> None:
    result = validate(notification(), EXACT_TEXT)

    assert result.rejections == []
    predicates = {claim.predicate for claim in result.claims}
    assert predicates == {
        "exam.name",
        "exam.cycle_year",
        "exam.scope",
        "exam.state",
        "exam.registration_opens",
        "exam.registration_closes",
        "exam.sitting_dates",
        "exam.requires_travel",
        "exam.fee",
    }
    for claim in result.claims:
        assert EXACT_TEXT[claim.char_start : claim.char_end] == claim.quote

    closes = next(c for c in result.claims if c.predicate == "exam.registration_closes")
    assert closes.value == "2027-03-12T11:30:00+00:00"
    assert closes.qualifier["precision"] == "day"
    assert closes.qualifier["date_text"] == "12/03/2027 5:00 pm"
    assert closes.qualifier["tz"] == "Asia/Kolkata"

    sittings = next(c for c in result.claims if c.predicate == "exam.sitting_dates")
    # Derivation v13: parsed ISO dates, never the prose sentence.
    assert sittings.value == ["2027-04-22", "2027-04-23"]
    # Still informational: precision is recorded, but no gated instant/tz.
    assert sittings.qualifier.get("precision") == "day"
    assert sittings.qualifier.get("tz") is None

    opens = next(c for c in result.claims if c.predicate == "exam.registration_opens")
    assert opens.value == "2027-01-12"
    assert opens.qualifier["precision"] == "day"
    assert opens.qualifier["date_text"] == "12 January 2027"

    fee = next(c for c in result.claims if c.predicate == "exam.fee")
    assert fee.value == 800
    assert fee.unit == "INR"


def test_month_precision_notification_keeps_the_month_and_the_printed_text() -> None:
    text = (
        "West Bengal Joint Entrance Examinations Board\n"
        "JENPAS-UG 2027 — Advance Notice\n"
        "\n"
        "Online application will commence from January 2027.\n"
        "The application window is expected to remain open up to March 2027.\n"
        "Date of examination: to be notified later on the Board website.\n"
    )
    document = notification(
        exam_name=field("JENPAS-UG 2027"),
        cycle_year=field("JENPAS-UG 2027"),
        scope=None,
        state=field("West Bengal Joint Entrance Examinations Board"),
        registration_opens=field("commence from January 2027"),
        registration_closes=field("open up to March 2027"),
        sitting_dates=None,
        requires_travel=None,
        fee_amount=None,
    )

    result = validate(document, text)

    assert result.rejections == []
    closes = next(c for c in result.claims if c.predicate == "exam.registration_closes")
    assert closes.value == "2027-03"
    assert closes.qualifier["precision"] == "month"
    assert closes.qualifier["date_text"] == "March 2027"
    assert "T" not in str(closes.value)


def test_registration_close_is_not_taken_from_a_sitting_sentence() -> None:
    """Only a sitting date is printed: registration_closes stays null."""

    text = (
        "State Board of Technical Education\n"
        "DPH Entrance Test 2027\n"
        "\n"
        "The examination will be conducted on 22 April 2027.\n"
    )
    document = notification(
        exam_name=field("DPH Entrance Test 2027"),
        cycle_year=field("DPH Entrance Test 2027"),
        scope=None,
        state=None,
        registration_opens=None,
        registration_closes=None,
        sitting_dates=field("conducted on 22 April 2027"),
        requires_travel=None,
        fee_amount=None,
    )

    result = validate(document, text)

    assert result.rejections == []
    predicates = {claim.predicate for claim in result.claims}
    assert "exam.registration_closes" not in predicates
    assert "exam.sitting_dates" in predicates
    sitting = next(c for c in result.claims if c.predicate == "exam.sitting_dates")
    assert sitting.value == ["2027-04-22"]


# ------------------------------------------------- interleaved table cells

# A two-column table read in linear order: the label cell and the date cell
# alternate line by line, so the row's wording never occurs contiguously.
INTERLEAVED_TEXT = (
    "Rajasthan University of Health Sciences\n"
    "Submission of online application form and fee by the\n"
    "(III Semester)\n"
    "18 December 2026\n"
    "eligible candidates\n"
    "through Lateral\n"
    "Last date of depositing the application fees\n"
    "22 December 2026\n"
    "Entry\n"
    "Last date of submitting the on-line application form at\n"
    "22 December 2026\n"
    "Paramedical Course website up to 5:00 PM\n"
)


def interleaved(**overrides) -> ExamNotification:
    values = {
        "exam_name": None,
        "cycle_year": None,
        "scope": None,
        "state": None,
        "registration_opens": field(
            "Submission of online application form and fee by the eligible "
            "candidates through Lateral Entry 18 December 2026"
        ),
        "registration_closes": None,
        "exam_date": None,
        "sitting_dates": None,
        "requires_travel": None,
        "fee_amount": None,
    }
    values.update(overrides)
    return ExamNotification(**values)


def test_interleaved_table_cell_still_resolves_the_printed_date() -> None:
    """The row wording is split across lines; the printed date is not lost."""

    result = validate(interleaved(), INTERLEAVED_TEXT)

    assert result.rejections == []
    opens = next(c for c in result.claims if c.predicate == "exam.registration_opens")
    assert opens.quote == "18 December 2026"
    assert INTERLEAVED_TEXT[opens.char_start : opens.char_end] == opens.quote
    assert opens.value == "2026-12-18"
    assert opens.qualifier["precision"] == "day"
    assert opens.qualifier["date_text"] == "18 December 2026"


def test_equivalent_printed_date_form_resolves() -> None:
    """The document's spelling of the same day is the span; the day is equal."""

    text = "Notification\n18th December, 2026\nis the last date.\n"

    result = validate(interleaved(), text)

    assert result.rejections == []
    opens = next(c for c in result.claims if c.predicate == "exam.registration_opens")
    assert opens.quote == "18th December, 2026"
    assert opens.value == "2026-12-18"


def test_a_different_printed_date_never_matches() -> None:
    """Equivalence is by parsed day: the 19th is never the 18th."""

    text = "Notification\n19 December 2026\nis the last date.\n"

    result = validate(interleaved(), text)

    assert [r.predicate for r in result.rejections] == ["exam.registration_opens"]
    assert result.rejections[0].reason == "unresolved_span"


def test_a_non_date_field_never_falls_back_to_a_date_token() -> None:
    """The date-token pass is gated on the field's declared unit kind."""

    result = validate(
        interleaved(
            exam_name=field(
                "Submission of online application form and fee by the eligible "
                "candidates through Lateral Entry 18 December 2026"
            ),
            registration_opens=None,
        ),
        INTERLEAVED_TEXT,
    )

    assert [r.predicate for r in result.rejections] == ["exam.name"]
    assert result.rejections[0].reason == "unresolved_span"


# ------------------------------------------------- predicate-aware derivation (v5)

RANGE_TEXT = (
    "State Entrance Cell\n"
    "NEET UG registration notification 2026\n"
    "Online registration window: 10.10.2026 to 18.10.2026 for eligible candidates.\n"
)


def test_range_span_opens_takes_first_and_closes_takes_last() -> None:
    """Claim-2346 shape: one window span quoted for both predicates."""

    opens = derived("10.10.2026 to 18.10.2026", predicate="exam.registration_opens")
    closes = derived("10.10.2026 to 18.10.2026", predicate="exam.registration_closes")

    assert opens.value == "2026-10-10"
    assert opens.date_text == "10.10.2026"
    assert closes.value == "2026-10-18"
    assert closes.date_text == "18.10.2026"


def test_registration_alias_predicates_are_window_aware_too() -> None:
    opens = derived("10.10.2026 to 18.10.2026", predicate="exam_registration_opens")
    closes = derived("10.10.2026 to 18.10.2026", predicate="exam_registration_closes")

    assert opens.value == "2026-10-10"
    assert closes.value == "2026-10-18"


def test_range_span_through_validate_document_closes_on_last_date() -> None:
    document = notification(
        registration_opens=field("10.10.2026 to 18.10.2026"),
        registration_closes=field("10.10.2026 to 18.10.2026"),
    )
    document.state = field("State Entrance Cell")
    document.exam_name = field("NEET UG registration notification 2026")
    document.cycle_year = field("NEET UG registration notification 2026")
    document.scope = None
    document.sitting_dates = None
    document.requires_travel = None
    document.fee_amount = None

    result = validate(document, RANGE_TEXT)

    by_predicate = {claim.predicate: claim for claim in result.claims}
    assert by_predicate["exam.registration_opens"].value == "2026-10-10"
    assert by_predicate["exam.registration_closes"].value == "2026-10-18"
    assert by_predicate["exam.registration_closes"].qualifier["date_text"] == "18.10.2026"


def test_single_date_is_unchanged_for_every_date_predicate() -> None:
    for predicate in (
        "exam.registration_opens",
        "exam.registration_closes",
        "exam.date",
        "accreditation.valid_until",
        "exam_registration_opens",
        "exam_registration_closes",
    ):
        value = derived("valid up to 12 March 2027", predicate=predicate)
        assert value.value == "2027-03-12", predicate
        assert value.date_text == "12 March 2027", predicate
        assert value.reason is None, predicate


def test_multi_date_span_refuses_coded_for_single_date_predicates() -> None:
    for predicate in ("exam.date", "accreditation.valid_until", None):
        value = derived("10.10.2026 to 18.10.2026", predicate=predicate)

        assert value.value is None, predicate
        assert value.reason == "unparseable_value", predicate
        assert "prints 2 full dates" in value.detail, predicate


def test_multi_month_span_closes_takes_last_and_single_refuses() -> None:
    closes = derived(
        "open from January 2027 up to March 2027", predicate="exam.registration_closes"
    )
    opens = derived("open from January 2027 up to March 2027", predicate="exam.registration_opens")
    single = derived("open from January 2027 up to March 2027", predicate="exam.date")

    assert closes.value == "2027-03"
    assert closes.date_text == "March 2027"
    assert opens.value == "2027-01"
    assert single.value is None
    assert single.reason == "unparseable_value"


def test_derivation_version_is_9() -> None:
    """The stamp forces re-extraction of pre-v9 wrongly derived dates.

    v7 adds the registration neighbourhood guards: a scrutiny-fee window
    and a counselling-schedule window quoted while ``exam_name``
    abstained reject the registration predicates coded. v8 makes the
    counselling cross-guard fire at real distances: a counselling token
    within ±200 alone suffices when ``exam_name`` abstained, and a
    counselling-schedule heading in the document head counts too. v9
    makes the cycle_year weak-span guard see OCR-spaced slashes
    (``/ 2026/ 43115``, ``… /2026``). v10 closes composite-duration evasion
    (sub-span quote before a followed-by/& internship component derives
    from the sentence-extended span) and glued number words (``offour``).
    v11 makes the exam.state guard require a canonical standalone state
    token (doc351 composite ``राज.सरकार`` shape). v12 fires the counselling
    head prong regardless of the exam_name outcome (docs 564/638) and
    rejects admission demand-draft amounts as exam.fee (doc450 2622).
    v13 allows OCR-spaced slashes in date tokens and derives sitting_dates
    as parsed ISO dates, never the prose sentence (2619 shape). v14
    suppresses every sibling ``exam.*`` claim coded ``non_exam_document``
    when ``exam_name`` abstained or was guard-rejected and the document
    head prints non-examination notice wording (docs 658/732/156). v15
    types single-year ``exam.cycle_year`` spans as int (``वर्ष-2025`` ->
    2025; claim 2666), range forms staying the printed string. v16
    requires exam-binding wording beside the exam.state token
    (``exam_state_unbound``, claim 2753 council shape) and canonical
    registry ``value_terms`` for exam.scope (claim 2117 institution-name
    shape).
    """

    assert DERIVATION_VERSION == "18"


# ------------------------------------------------- exam.state guard (ratified rule)
#
# One deterministic rule replaces the verifier's inconsistent verdicts on
# the same institution-name/head inference (2344 absent + 2350 repair
# rejects vs 2355/2360 supported): a state claim is valid iff a state-name
# candidate token (Titlecase, non-generic institution vocabulary) appears
# in the state's quote, the extractor-cited context for this field, or a
# sibling head quote (exam_name/scope).


def _state_document(**overrides) -> ExamNotification:
    values = {
        "exam_name": field("MHT-CET (PCB) 2027"),
        "cycle_year": field("2027"),
        "scope": None,
        "state": field("Maharashtra"),
        "registration_opens": None,
        "registration_closes": None,
        "exam_date": None,
        "sitting_dates": None,
        "requires_travel": None,
        "fee_amount": None,
    }
    values.update(overrides)
    return ExamNotification(**values)


def test_exam_state_minimal_state_token_passes() -> None:
    text = "Maharashtra State Common Entrance Test Cell\nMHT-CET (PCB) 2027\n"

    result = validate(_state_document(), text)

    assert [c.predicate for c in result.claims if c.predicate == "exam.state"] == ["exam.state"]


def test_exam_state_institution_name_carrying_the_token_passes() -> None:
    """2355-shape: state inferred from the institution name itself."""

    name = "Maharashtra State Common Entrance Test Cell, Government of Maharashtra"
    text = f"{name}\nMHT-CET (PCB) 2027\n"
    document = _state_document(state=field(name))

    result = validate(document, text)

    states = [c for c in result.claims if c.predicate == "exam.state"]
    assert len(states) == 1
    assert "Maharashtra" in states[0].value


def test_exam_state_token_in_cited_context_passes() -> None:
    """2355/2360-shape: generic quote, state token in the cited context."""

    text = "Maharashtra State Common Entrance Test Cell\nMHT-CET (PCB) 2027\n"
    document = _state_document(
        state=ExtractedField(
            quote="State Common Entrance Test Cell",
            context="Maharashtra State Common Entrance Test Cell",
            confidence=0.9,
        )
    )

    result = validate(document, text)

    assert any(c.predicate == "exam.state" for c in result.claims)
    assert not any(r.predicate == "exam.state" for r in result.rejections)


def test_exam_state_token_in_sibling_head_passes() -> None:
    text = "Maharashtra Entrance Test 2027\nState Common Entrance Test Cell\n"
    document = _state_document(
        exam_name=field("Maharashtra Entrance Test 2027"),
        state=field("State Common Entrance Test Cell"),
    )

    result = validate(document, text)

    assert any(c.predicate == "exam.state" for c in result.claims)


def test_exam_state_generic_name_with_no_token_rejects_coded() -> None:
    """2344-shape: bare generic institution name states no state."""

    text = "State Common Entrance Test Cell\nMHT-CET (PCB) 2027\n"
    document = _state_document(state=field("State Common Entrance Test Cell"))

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "exam_state_token_missing"


def test_exam_state_guard_record_carries_searched_for_canonical_patterns() -> None:
    """Absence-guard reporting: the record carries the canonical token
    patterns searched (``tokens=[]`` / ``distance=null`` retained), so the
    rejection reconstructs without reopening the code or the document."""
    text = "State Common Entrance Test Cell\nMHT-CET (PCB) 2027\n"
    document = _state_document(state=field("State Common Entrance Test Cell"))

    result = validate(document, text)

    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    evidence = rejections[0].guard_evidence
    assert evidence is not None
    assert evidence["tokens"] == []
    assert evidence["distance_chars"] is None
    searched = evidence["searched_for"]
    # Generic value: the whole canonical vocabulary was searched.
    assert "canonical_state_name_en:maharashtra" in searched
    assert "canonical_state_name_hi:महाराष्ट्र" in searched
    assert "canonical_state_code:MH" in searched
    # The standalone-abbreviation pattern that defines a token match.
    assert any("A-Z" in pattern for pattern in searched)


# ------------------------------------------------- Hindi wrong-field guards
#
# doc192 shape (falsely supported) and doc146 shape (verifier-rejected):
# the Hindi scrutiny-fee window must reject coded at extraction for BOTH
# spellings, and a result-declaration span must never become sitting dates.


def _minimal_notification(**overrides) -> ExamNotification:
    values = {
        "exam_name": None,
        "cycle_year": None,
        "scope": None,
        "state": None,
        "registration_opens": None,
        "registration_closes": None,
        "exam_date": None,
        "sitting_dates": None,
        "requires_travel": None,
        "fee_amount": None,
    }
    values.update(overrides)
    return ExamNotification(**values)


def test_hindi_scrutiny_fee_window_rejects_registration_dates_coded() -> None:
    for spelling in ("स्कूटनी", "स्क्यूटनी"):
        quote = f"{spelling} शुल्क जमा करने की अंतिम तिथि 18.10.2026"
        text = f"प्रवेश सूचना\n{quote} है।\n"
        document = _minimal_notification(
            registration_opens=field(quote),
            registration_closes=field(quote),
        )

        result = validate(document, text)

        assert not any(c.predicate.startswith("exam.registration") for c in result.claims), spelling
        guards = {
            r.predicate: r.guard
            for r in result.rejections
            if r.predicate.startswith("exam.registration")
        }
        assert guards == {
            "exam.registration_opens": "quote_rejects:exam.registration_opens",
            "exam.registration_closes": "quote_rejects:exam.registration_closes",
        }, spelling
        assert all(r.reason == "guard_violation" for r in result.rejections)


def test_result_declaration_rejects_sitting_dates_coded() -> None:
    quote = "परीक्षा परिणाम घोषित किया जाएगा 22 अप्रैल 2027"
    text = f"सूचना\n{quote} को।\n"
    document = _minimal_notification(sitting_dates=field(quote))

    result = validate(document, text)

    assert not any(c.predicate == "exam.sitting_dates" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.sitting_dates"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "quote_rejects:exam.sitting_dates"


# ------------------------------------------- spaced slashes + sitting ISO (v13)
#
# OCR-spaced slashes ("30 / 09/2026") previously parsed as month 2026-09
# (the unspaced tail matched a month pattern) or refused. Every date
# predicate shares the parser, so opens/closes/valid_until/sitting all
# take the spaced token exactly. Sitting values are the parsed ISO list,
# never the prose sentence (2619 shape); dateless prose refuses coded.


def test_spaced_slash_dates_parse_exact_for_every_date_predicate() -> None:
    opens = derived("registration opens 30 / 09/2026", predicate="exam.registration_opens")
    assert opens.value == "2026-09-30"
    assert opens.date_text == "30 / 09/2026"
    assert opens.reason is None

    closes = derived("closes 30 / 09/2026", predicate="exam.registration_closes")
    assert closes.value == "2026-09-30"
    assert closes.reason is None

    valid_until = derived("valid until 30 / 09/2026", predicate="accreditation.valid_until")
    assert valid_until.value == "2026-09-30"
    assert valid_until.reason is None

    sitting = derived("conducted on 30 / 09/2026", predicate="exam.sitting_dates")
    assert sitting.value == ["2026-09-30"]
    assert sitting.reason is None


def test_spaced_slash_window_opens_first_closes_last() -> None:
    span = "window: 01 / 10/2026 to 30 / 10/2026"
    assert derived(span, predicate="exam.registration_opens").value == "2026-10-01"
    assert derived(span, predicate="exam.registration_closes").value == "2026-10-30"


def test_sitting_prose_span_derives_iso_list_not_the_sentence() -> None:
    """2619 shape: a full Hindi sentence containing the date derives the
    parsed ISO date(s), not the sentence as the claim value."""
    quote = "परीक्षा का आयोजन 22 अप्रैल 2027 को किया जाएगा"
    text = f"सूचना\n{quote}।\n"
    document = _minimal_notification(sitting_dates=field(quote))

    result = validate(document, text)

    sittings = [c for c in result.claims if c.predicate == "exam.sitting_dates"]
    assert len(sittings) == 1
    assert sittings[0].value == ["2027-04-22"]
    assert sittings[0].qualifier["date_text"] == "22 अप्रैल 2027"


def test_dateless_sitting_prose_refuses_coded() -> None:
    quote = "परीक्षा का आयोजन शीघ्र किया जाएगा"
    text = f"सूचना\n{quote}।\n"
    document = _minimal_notification(sitting_dates=field(quote))

    result = validate(document, text)

    assert not any(c.predicate == "exam.sitting_dates" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.sitting_dates"]
    assert len(rejections) == 1
    assert rejections[0].reason == "unparseable_value"


# ------------------------------------------------- exam.state tightened rule
#
# A specific derived value passes only on a token matching ITSELF (word or
# abbreviation-aware); an unrelated Titlecase token ("Lucknow") in the
# context never saves it. Generic values keep the any-candidate rule above.


def test_exam_state_abbreviation_passes_via_its_own_token() -> None:
    """The abbreviation token matches the value (token prong), but a board
    heading over a separate exam-title line prints no shared binding
    phrase, so derivation v17 abstains coded (verify-phase2 Fix 3 supersedes
    the v16 proximity pass)."""
    text = "U.P. Technical Education Board\nXYZ Entrance 2027\n"
    document = _state_document(
        exam_name=field("XYZ Entrance 2027"),
        cycle_year=field("2027"),
        state=ExtractedField(quote="U.P.", context="u.p. technical board", confidence=0.9),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_state_unbound"


def test_exam_state_specific_value_not_saved_by_unrelated_token() -> None:
    """U.P.-via-Lucknow shape: the only candidate in the cited context is an
    unrelated city token; the derived value's own tokens appear nowhere as
    Titlecase candidates, so the guard rejects coded."""
    text = "uttar pradesh entrance cell, lucknow\nXYZ Entrance 2027\n"
    document = _state_document(
        exam_name=field("XYZ Entrance 2027"),
        cycle_year=field("2027"),
        state=ExtractedField(
            quote="uttar pradesh", context="Lucknow Entrance Cell", confidence=0.9
        ),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "exam_state_token_missing"
    # Specific value: searched_for narrows to that state's canonical forms.
    evidence = rejections[0].guard_evidence
    assert evidence is not None
    assert evidence["tokens"] == []
    assert evidence["distance_chars"] is None
    assert "canonical_state_name_en:uttar pradesh" in evidence["searched_for"]
    assert "canonical_state_code:UP" in evidence["searched_for"]
    assert "canonical_state_name_en:maharashtra" not in evidence["searched_for"]


def test_exam_state_abbreviation_in_context_matches_specific_value() -> None:
    """Abbreviation-aware: "Uttar Pradesh" passes on a cited "U.P." token
    even though no Titlecase word candidate matches the value."""
    text = "uttar pradesh entrance cell\nXYZ Entrance 2027\n"
    document = _state_document(
        exam_name=field("XYZ Entrance 2027"),
        cycle_year=field("2027"),
        state=ExtractedField(quote="uttar pradesh", context="U.P. Technical Board", confidence=0.9),
    )

    result = validate(document, text)

    assert any(c.predicate == "exam.state" for c in result.claims)
    assert not any(r.predicate == "exam.state" for r in result.rejections)


# ------------------------------------------- canonical state token (v11)
#
# Doc351 shape: the derived value ``राज.सरकार`` was published because the
# abbreviation fragment ``राज.`` inside the composite signature-block token
# matched. The guard now requires a canonical standalone token (full
# English/Hindi name or standard abbreviation from config/countries.yaml);
# a non-canonical specific value abstains coded.


def test_exam_state_composite_signature_token_rejects_coded() -> None:
    """Doc351 shape: ``राज.सरकार`` in the signature block is not a state."""

    text = "चिकित्सा एवं स्वास्थ्य सेवायें, राज.सरकार, जयपुर\nXYZ Entrance 2027\n"
    document = _state_document(
        exam_name=field("XYZ Entrance 2027"),
        cycle_year=field("2027"),
        state=field("राज.सरकार"),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "exam_state_token_missing"


def test_exam_state_hindi_full_name_passes() -> None:
    """Derivation v17: the Hindi state name inside a university name, with
    only a separate exam-title line nearby, prints no binding phrase —
    abstains coded (the 1399/1465 institution-name class)."""
    text = "राजस्थान स्वास्थ्य विज्ञान विश्वविद्यालय, जयपुर\nXYZ Entrance 2027\n"
    document = _state_document(
        exam_name=field("XYZ Entrance 2027"),
        cycle_year=field("2027"),
        state=field("राजस्थान"),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_state_unbound"


def test_exam_state_full_name_not_saved_by_composite_fragment() -> None:
    """Token-boundary: ``राज`` inside ``राज.सरकार`` never matches राजस्थान —
    a generic value whose only cited context is the composite rejects."""

    text = "State Entrance Cell, राज.सरकार, जयपुर\nXYZ Entrance 2027\n"
    document = _state_document(
        exam_name=field("XYZ Entrance 2027"),
        cycle_year=field("2027"),
        state=ExtractedField(
            quote="State Entrance Cell", context="राज.सरकार, जयपुर", confidence=0.9
        ),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.state" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.state"]
    assert len(rejections) == 1
    assert rejections[0].guard == "exam_state_token_missing"


def test_exam_state_standalone_uppercase_code_passes() -> None:
    """Run-8 behaviour: a bare standard code token ("UP") certifies UP."""

    text = "uttar pradesh entrance cell\nUP Technical Education Board\nXYZ Entrance 2027\n"
    document = _state_document(
        exam_name=field("XYZ Entrance 2027"),
        cycle_year=field("2027"),
        state=ExtractedField(quote="uttar pradesh", context="UP Technical Board", confidence=0.9),
    )

    result = validate(document, text)

    assert any(c.predicate == "exam.state" for c in result.claims)
    assert not any(r.predicate == "exam.state" for r in result.rejections)


# ------------------------------------------- repeated bare date (doc29 shape)
#
# A bare date quoted for a window end occurs twice in one notification
# (window line + summary line): every occurrence parses (predicate-aware)
# to the SAME date, so the value cannot depend on location and the quote
# resolves value_neutral instead of ambiguous_span.


def test_repeated_bare_close_date_resolves_value_neutral_on_last_occurrence() -> None:
    # Exam-named shape: the counselling-schedule heading with an abstained
    # exam_name now abstains the registration pair coded (derivation v7/v8),
    # so the value-neutral rung is pinned on a document that names its exam.
    text = (
        "NEET UG 2026 — online registration notification\n"
        "Online registration window: 10.10.2026 to 18.10.2026.\n"
        "Summary: registration closes on 18.10.2026.\n"
    )
    document = _minimal_notification(
        exam_name=field("NEET UG 2026"),
        registration_closes=field("18.10.2026"),
    )

    result = validate(document, text)

    closes = [c for c in result.claims if c.predicate == "exam.registration_closes"]
    assert len(closes) == 1
    assert closes[0].value == "2026-10-18"
    assert closes[0].qualifier["disambiguation"] == "value_neutral"
    # Predicate-aware choice: the LAST occurrence for a closes predicate.
    assert closes[0].char_start == text.rindex("18.10.2026")
    assert text[closes[0].char_start : closes[0].char_end] == closes[0].quote


def test_repeated_bare_open_date_resolves_value_neutral_on_first_occurrence() -> None:
    text = (
        "NEET UG 2026 — online registration notification\n"
        "Registration opens on 10.10.2026.\n"
        "Window: 10.10.2026 to 18.10.2026.\n"
    )
    document = _minimal_notification(
        exam_name=field("NEET UG 2026"),
        registration_opens=field("10.10.2026"),
    )

    result = validate(document, text)

    opens = [c for c in result.claims if c.predicate == "exam.registration_opens"]
    assert len(opens) == 1
    assert opens[0].value == "2026-10-10"
    assert opens[0].qualifier["disambiguation"] == "value_neutral"
    # Predicate-aware choice: the FIRST occurrence for an opens predicate.
    assert opens[0].char_start == text.index("10.10.2026")


def test_repeated_multi_date_span_for_single_date_predicate_stays_ambiguous() -> None:
    """Disagreement/undecidability is not papered over: a repeated range
    span quoted for the single-date exam.date predicate derives to no one
    date at any occurrence, so it stays ambiguous."""
    text = (
        "NEET UG counselling schedule 2026\n"
        "Sitting window: 10.10.2026 to 18.10.2026.\n"
        "Reminder: 10.10.2026 to 18.10.2026.\n"
    )
    document = _minimal_notification(exam_date=field("10.10.2026 to 18.10.2026"))

    result = validate(document, text)

    assert not any(c.predicate == "exam.date" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.date"]
    assert len(rejections) == 1
    assert rejections[0].reason == "ambiguous_span"


# ------------------------------------------- neighbourhood guards (derivation v7)
#
# doc192 shape: the proposed registration quotes are bare date fragments
# ("दिनांक 12.11.2026 से") with the scrutiny-fee sentence ~1 sentence
# OUTSIDE the span, so the schema's quote-only rejects never fired and
# the claims lived supported. doc146 shape: the 500 scrutiny fee became
# ``exam.fee``. doc29 shape: a counselling-schedule window whose
# ``exam_name`` abstained still produced one supported and one rejected
# registration date (2406/2407).


def test_doc192_bare_date_fragment_rejects_on_scrutiny_neighbourhood() -> None:
    for spelling in ("स्कूटनी", "स्क्यूटनी"):
        text = (
            "प्रवेश सूचना\n"
            f"{spelling} शुल्क जमा करने हेतु आवेदन आमंत्रित किए जाते हैं।\n"
            "दिनांक 12.11.2026 से 18.11.2026 तक शुल्क जमा किया जा सकता है।\n"
        )
        document = _minimal_notification(
            registration_opens=field("दिनांक 12.11.2026 से"),
            registration_closes=field("दिनांक 12.11.2026 से 18.11.2026 तक"),
        )

        result = validate(document, text)

        assert not any(c.predicate.startswith("exam.registration") for c in result.claims), spelling
        guards = {
            r.predicate: r.guard
            for r in result.rejections
            if r.predicate.startswith("exam.registration")
        }
        assert guards == {
            "exam.registration_opens": "scrutiny_window",
            "exam.registration_closes": "scrutiny_window",
        }, spelling
        assert all(r.reason == "guard_violation" for r in result.rejections)


def test_doc146_scrutiny_fee_rejects_exam_fee_on_neighbourhood() -> None:
    text = "प्रवेश सूचना\nस्कूटनी शुल्क जमा करने का विवरण निम्नानुसार है।\nआवेदन शुल्क: INR 500\n"
    # The fee quote itself is a bare amount fragment next to the scrutiny
    # sentence: the amount is the scrutiny fee, never the exam fee.
    document = _minimal_notification(fee_amount=field("आवेदन शुल्क: INR 500"))

    result = validate(document, text)

    assert not any(c.predicate == "exam.fee" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.fee"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "scrutiny_window"


def test_doc450_counselling_demand_draft_rejects_exam_fee_coded() -> None:
    """Doc450 shape: the admission demand draft (``रुपये 01 लाख का डिमांड
    ड्राफ्ट``) quoted as the exam fee, in a counselling notice with
    ``exam_name`` abstained. The counselling cross-guard now covers
    ``exam.fee`` (scrutiny already did, doc146 above), so it rejects coded
    instead of publishing a counselling DD as the exam fee."""
    text = "काउंसलिंग प्रवेश सूचना\nउक्त राशि रुपये 01 लाख का डिमांड ड्राफ्ट जमा करें।\n"
    document = _minimal_notification(
        fee_amount=field("रुपये 01 लाख का डिमांड ड्राफ्ट"),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.fee" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.fee"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "counselling_schedule_without_exam_name"


def test_admission_demand_draft_rejects_exam_fee_coded() -> None:
    """Doc450 2622 shape (derivation v12): a lakh-scale admission demand
    draft for a constituent college quoted as ``exam.fee`` rejects coded —
    an admission payment is not the exam fee. No counselling wording and
    no abstained exam_name: the DD prong fires on its own."""
    text = "संविधानिक महाविद्यालय में प्रवेश हेतु प्रवेश राशि रुपये 01 लाख का डिमांड ड्राफ्ट जमा करें।\n"
    document = _minimal_notification(
        fee_amount=field("रुपये 01 लाख का डिमांड ड्राफ्ट"),
    )

    result = validate(document, text)

    assert not any(c.predicate == "exam.fee" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.fee"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "admission_dd_fee"


def test_genuine_exam_fee_payable_by_draft_without_admission_context_passes() -> None:
    """The DD prong needs admission context: a genuine application fee that
    merely states it is payable by demand draft still passes."""
    text = "XYZ Entrance Test 2027\nApplication fee: INR 500, payable by demand draft\n"
    document = _minimal_notification(
        exam_name=field("XYZ Entrance Test 2027"),
        fee_amount=field("Application fee: INR 500, payable by demand draft"),
    )

    result = validate(document, text)

    fees = [c for c in result.claims if c.predicate == "exam.fee"]
    assert len(fees) == 1
    assert fees[0].value == 500


def test_genuine_exam_fee_without_counselling_nearby_passes() -> None:
    """The counselling fee prong is local and gated like the date prong: a
    genuine application fee with no counselling wording nearby passes even
    when ``exam_name`` abstained."""
    text = "प्रवेश सूचना\nआवेदन शुल्क: INR 500 प्रति वर्ष\n"
    document = _minimal_notification(fee_amount=field("आवेदन शुल्क: INR 500 प्रति वर्ष"))

    result = validate(document, text)

    fees = [c for c in result.claims if c.predicate == "exam.fee"]
    assert len(fees) == 1
    assert fees[0].value == 500
    assert fees[0].unit == "INR"


def test_genuine_registration_window_without_scrutiny_nearby_passes() -> None:
    text = (
        "XYZ Entrance Test 2027 — registration notification\n"
        "Online registration opens on 12.11.2026 and closes on 18.11.2026.\n"
    )
    document = _minimal_notification(
        exam_name=field("XYZ Entrance Test 2027"),
        registration_opens=field("registration opens on 12.11.2026"),
        registration_closes=field("closes on 18.11.2026"),
    )

    result = validate(document, text)

    predicates = {c.predicate for c in result.claims}
    assert "exam.registration_opens" in predicates
    assert "exam.registration_closes" in predicates


def test_scrutiny_beyond_the_neighbourhood_does_not_block_a_genuine_window() -> None:
    """The guard is local (±200 chars): scrutiny wording further away than
    the neighbourhood never owned this window, so the dates pass."""
    filler = "Information line for candidates. " * 12  # >200 chars of separation
    text = (
        "XYZ Entrance Test 2027\n"
        "स्कूटनी शुल्क जमा करने हेतु आवेदन आमंत्रित किए जाते हैं।\n"
        f"{filler}\n"
        "Online registration opens on 12.11.2026 and closes on 18.11.2026.\n"
    )
    document = _minimal_notification(
        exam_name=field("XYZ Entrance Test 2027"),
        registration_opens=field("registration opens on 12.11.2026"),
        registration_closes=field("closes on 18.11.2026"),
    )

    result = validate(document, text)

    predicates = {c.predicate for c in result.claims}
    assert "exam.registration_opens" in predicates
    assert "exam.registration_closes" in predicates


def test_doc29_counselling_window_with_abstained_exam_name_abstains_both_dates() -> None:
    text = (
        "NEET UG counselling schedule 2026\n"
        "Online registration window: 10.10.2026 to 18.10.2026 for eligible candidates.\n"
    )
    # exam_name abstained (None): no exam is named for this window, so the
    # pair abstains coded — never one supported date and one rejection.
    document = _minimal_notification(
        registration_opens=field("Online registration window: 10.10.2026 to 18.10.2026"),
        registration_closes=field("Online registration window: 10.10.2026 to 18.10.2026"),
    )

    result = validate(document, text)

    assert not any(c.predicate.startswith("exam.registration") for c in result.claims)
    guards = {
        r.predicate: r.guard
        for r in result.rejections
        if r.predicate.startswith("exam.registration")
    }
    assert guards == {
        "exam.registration_opens": "counselling_schedule_without_exam_name",
        "exam.registration_closes": "counselling_schedule_without_exam_name",
    }
    assert all(r.reason == "guard_violation" for r in result.rejections)


def test_counselling_head_rejects_dates_even_when_exam_name_resolved() -> None:
    """Derivation v12 (docs 564/638): the head prong fires regardless of the
    ``exam_name`` outcome — a counselling-schedule heading in the document
    head is schedule evidence for the whole window even when the model
    emitted a (counselling-titled) exam name. The nearby-token prong keeps
    its abstained gate; this shape fires on the head alone."""
    text = (
        "NEET UG 2026 counselling schedule\n"
        "Online registration window: 10.10.2026 to 18.10.2026 for eligible candidates.\n"
    )
    document = _minimal_notification(
        exam_name=field("NEET UG 2026"),
        registration_opens=field("Online registration window: 10.10.2026 to 18.10.2026"),
        registration_closes=field("Online registration window: 10.10.2026 to 18.10.2026"),
    )

    result = validate(document, text)

    assert not any(c.predicate.startswith("exam.registration") for c in result.claims)
    guards = {
        r.predicate: r.guard
        for r in result.rejections
        if r.predicate.startswith("exam.registration")
    }
    assert guards == {
        "exam.registration_opens": "counselling_schedule_without_exam_name",
        "exam.registration_closes": "counselling_schedule_without_exam_name",
    }
    assert all(r.reason == "guard_violation" for r in result.rejections)


def test_counselling_title_as_exam_name_rejects_dates_and_fee_coded() -> None:
    """Docs 564/638 shape: the model emits the counselling title AS
    ``exam_name``; the head prong rejects the registration dates AND the
    fee at extraction instead of letting them reach the verifier."""
    text = (
        "State Counselling (3rd Round) Schedule 2026\n"
        "Registration-cum-counselling window: 10.10.2026 to 18.10.2026.\n"
        "Counselling fee: INR 2000 per round\n"
    )
    document = _minimal_notification(
        exam_name=field("State Counselling (3rd Round) Schedule 2026"),
        registration_opens=field("Registration-cum-counselling window: 10.10.2026 to 18.10.2026"),
        registration_closes=field("Registration-cum-counselling window: 10.10.2026 to 18.10.2026"),
        fee_amount=field("Counselling fee: INR 2000 per round"),
    )

    result = validate(document, text)

    predicates = {c.predicate for c in result.claims}
    assert "exam.registration_opens" not in predicates
    assert "exam.registration_closes" not in predicates
    assert "exam.fee" not in predicates
    guards = {
        r.predicate: r.guard
        for r in result.rejections
        if r.predicate in ("exam.registration_opens", "exam.registration_closes", "exam.fee")
    }
    assert guards == {
        "exam.registration_opens": "counselling_schedule_without_exam_name",
        "exam.registration_closes": "counselling_schedule_without_exam_name",
        "exam.fee": "counselling_schedule_without_exam_name",
    }


# ------------------------------------------- counselling guard at real distances (v8)
#
# doc29 measured shape: heading "Counseling and Allotment Schedule" at
# chars 452-495, opens span at 807 (330 chars after the heading end),
# closes span at 1089 (612 after), intervening table rows between. The
# v7 fixture placed the heading immediately above one quote and never
# exercised those distances, so the schedule conjunct silently failed.


def _doc29_real_distance_text() -> tuple[str, str, str]:
    heading = "Counseling and Allotment Schedule"
    prefix = (
        "State admission authority notice\nNEET UG 2026\n"
        + "General information for candidates. " * 10
    )
    opens_quote = "Online registration opens on 10.10.2026"
    closes_quote = "Online registration closes on 18.10.2026"

    def _rows(length: int) -> str:
        row = "Display row for candidates.\n"
        return (row * (length // len(row) + 1))[:length]

    # Heading end -> opens start == 330; heading end -> closes start == 612.
    rows_before_opens = _rows(330 - 1)
    rows_before_closes = _rows(612 - 330 - len(opens_quote) - 1)
    text = (
        prefix
        + heading
        + "\n"
        + rows_before_opens
        + opens_quote
        + "\n"
        + rows_before_closes
        + closes_quote
        + "\n"
    )
    return text, opens_quote, closes_quote


def test_doc29_real_distances_fire_counselling_guard_via_head_heading() -> None:
    text, opens_quote, closes_quote = _doc29_real_distance_text()
    heading_end = text.index("Counseling and Allotment Schedule") + len(
        "Counseling and Allotment Schedule"
    )
    assert heading_end - len("Counseling and Allotment Schedule") < 1500
    assert text.index(opens_quote) - heading_end == 330
    assert text.index(closes_quote) - heading_end == 612

    document = _minimal_notification(
        registration_opens=field(opens_quote),
        registration_closes=field(closes_quote),
    )

    result = validate(document, text)

    assert not any(c.predicate.startswith("exam.registration") for c in result.claims)
    guards = {
        r.predicate: r.guard
        for r in result.rejections
        if r.predicate.startswith("exam.registration")
    }
    assert guards == {
        "exam.registration_opens": "counselling_schedule_without_exam_name",
        "exam.registration_closes": "counselling_schedule_without_exam_name",
    }
    assert all(r.reason == "guard_violation" for r in result.rejections)


def test_counselling_token_nearby_without_schedule_word_fires_when_exam_name_abstained() -> None:
    """Prong 1 alone: counselling within ±200, no schedule/allotment/table
    word anywhere, ``exam_name`` abstained — the pair abstains coded (v8
    dropped the schedule conjunct for the abstained branch)."""
    text = (
        "Admission notice for eligible candidates\n"
        "Counselling for eligible candidates will be conducted as per the details below.\n"
        "Online registration opens on 10.10.2026.\n"
        "Online registration closes on 18.10.2026.\n"
    )
    assert "schedule" not in text.casefold()
    document = _minimal_notification(
        registration_opens=field("Online registration opens on 10.10.2026"),
        registration_closes=field("Online registration closes on 18.10.2026"),
    )

    result = validate(document, text)

    assert not any(c.predicate.startswith("exam.registration") for c in result.claims)
    guards = {
        r.predicate: r.guard
        for r in result.rejections
        if r.predicate.startswith("exam.registration")
    }
    assert guards == {
        "exam.registration_opens": "counselling_schedule_without_exam_name",
        "exam.registration_closes": "counselling_schedule_without_exam_name",
    }


def test_genuine_registration_passes_when_exam_name_abstained_without_counselling() -> None:
    """Negative control: ``exam_name`` abstained for unrelated reasons but
    a genuine registration window with no counselling wording nearby and
    no counselling-schedule heading in the head still passes its dates."""
    text = (
        "XYZ Entrance Test — online registration notification\n"
        "Online registration opens on 12.11.2026.\n"
        "Online registration closes on 18.11.2026.\n"
    )
    document = _minimal_notification(
        registration_opens=field("Online registration opens on 12.11.2026"),
        registration_closes=field("Online registration closes on 18.11.2026"),
    )

    result = validate(document, text)

    assert not any(r.predicate.startswith("exam.registration") for r in result.rejections)
    by_predicate = {c.predicate: c for c in result.claims}
    assert by_predicate["exam.registration_opens"].value == "2026-11-12"
    assert by_predicate["exam.registration_closes"].value == "2026-11-18"


def test_exam_named_dates_reject_at_real_counselling_distances() -> None:
    """Doc29 distances under derivation v12: ``exam_name`` resolved does not
    save the dates — the head counselling-schedule heading (312+ chars
    away, intervening rows) rejects both coded via the head prong."""
    text, opens_quote, closes_quote = _doc29_real_distance_text()
    document = _minimal_notification(
        exam_name=field("NEET UG 2026"),
        registration_opens=field(opens_quote),
        registration_closes=field(closes_quote),
    )

    result = validate(document, text)

    assert not any(c.predicate.startswith("exam.registration") for c in result.claims)
    guards = {
        r.predicate: r.guard
        for r in result.rejections
        if r.predicate.startswith("exam.registration")
    }
    assert guards == {
        "exam.registration_opens": "counselling_schedule_without_exam_name",
        "exam.registration_closes": "counselling_schedule_without_exam_name",
    }


# ------------------------------------------- non-exam sibling suppression (v14)
#
# Docs 658/732 shapes (2736/2738/2739/2745): a guest-faculty / reappointment
# notice whose extractor itself abstained (or guard-rejected) ``exam_name``
# as a non-exam title, yet emitted sibling cycle/registration claims that
# verified "supported" span-by-span. No exam exists in these documents for
# ``exam.*`` predicates to attach to, so every sibling suppresses coded.


def _non_exam_siblings(**overrides):
    values = {
        "cycle_year": field("Cycle 2026"),
        "registration_opens": field("Online registration opens on 12.11.2026"),
        "registration_closes": field("Online registration closes on 18.11.2026"),
        "sitting_dates": field("conducted on 22 April 2027"),
        "fee_amount": field("Application fee: INR 800"),
        "requires_travel": field("no remote attempt is provided"),
        "state": field("Maharashtra"),
        "scope": field("State Common Entrance Test Cell"),
    }
    values.update(overrides)
    return _minimal_notification(**values)


_NON_EXAM_TEXT = (
    "Guest Faculty Recruitment Notice\n"
    "Applications are invited for guest faculty positions in this college.\n"
    "Cycle 2026.\n"
    "Online registration opens on 12.11.2026.\n"
    "Online registration closes on 18.11.2026.\n"
    "The examination will be conducted on 22 April 2027 at the centre.\n"
    "Application fee: INR 800\n"
    "Maharashtra\n"
    "State Common Entrance Test Cell\n"
    "Candidates must appear in person; no remote attempt is provided.\n"
)

_NON_EXAM_PREDICATES = {
    "exam.cycle_year",
    "exam.registration_opens",
    "exam.registration_closes",
    "exam.sitting_dates",
    "exam.fee",
    "exam.requires_travel",
    "exam.state",
    "exam.scope",
}


def test_non_exam_head_with_abstained_exam_name_suppresses_all_siblings() -> None:
    """Doc658 shape: ``exam_name`` abstained, guest-faculty/recruitment head
    — every sibling ``exam.*`` claim suppresses coded, zero claims."""
    result = validate(_non_exam_siblings(), _NON_EXAM_TEXT)

    assert result.claims == []
    guards = {r.predicate: r.guard for r in result.rejections if r.guard}
    assert set(guards) == _NON_EXAM_PREDICATES
    assert set(guards.values()) == {"non_exam_document"}
    assert all(r.reason == "guard_violation" for r in result.rejections if r.guard)
    fee = next(r for r in result.rejections if r.predicate == "exam.fee")
    assert fee.guard_evidence is not None
    assert any("guest" in token.casefold() for token in fee.guard_evidence["tokens"])


def test_non_exam_head_with_guard_rejected_exam_name_suppresses_siblings() -> None:
    """Doc732/658 guard shape: the faculty title quoted AS ``exam_name``
    rejects coded as a non-exam title, and the siblings suppress with it."""
    document = _non_exam_siblings(exam_name=field("Guest Faculty Recruitment Notice"))

    result = validate(document, _NON_EXAM_TEXT)

    assert result.claims == []
    guards = {r.predicate: r.guard for r in result.rejections if r.guard}
    assert guards["exam.name"] == "quote_rejects:exam.name"
    sibling_guards = {p: g for p, g in guards.items() if p != "exam.name"}
    assert set(sibling_guards) == _NON_EXAM_PREDICATES
    assert set(sibling_guards.values()) == {"non_exam_document"}


def test_non_exam_hindi_head_suppresses_siblings() -> None:
    """Hindi print of the same shapes (अतिथि शिक्षक भर्ती / पुनर्नियुक्ति):
    the head tokens fire identically with ``exam_name`` abstained."""
    text = (
        "अतिथि शिक्षक भर्ती सूचना\n"
        "पुनर्नियुक्ति हेतु आवेदन आमंत्रित किए जाते हैं।\n"
        "Cycle 2026.\n"
        "Online registration opens on 12.11.2026.\n"
        "Online registration closes on 18.11.2026.\n"
    )
    document = _minimal_notification(
        cycle_year=field("Cycle 2026"),
        registration_opens=field("Online registration opens on 12.11.2026"),
        registration_closes=field("Online registration closes on 18.11.2026"),
    )

    result = validate(document, text)

    assert result.claims == []
    guards = {r.predicate: r.guard for r in result.rejections if r.guard}
    assert guards == {
        "exam.cycle_year": "non_exam_document",
        "exam.registration_opens": "non_exam_document",
        "exam.registration_closes": "non_exam_document",
    }


def test_resolved_exam_name_is_not_suppressed_by_non_exam_head_wording() -> None:
    """Negative control: ``exam_name`` resolved on a genuine exam document
    whose head zone mentions a faculty — siblings pass untouched."""
    text = (
        "Faculty of Medicine\n"
        "XYZ Entrance Test 2027\n"
        "Online registration opens on 12.11.2026 and closes on 18.11.2026.\n"
        "Application fee: INR 800\n"
    )
    document = _minimal_notification(
        exam_name=field("XYZ Entrance Test 2027"),
        cycle_year=field("XYZ Entrance Test 2027"),
        registration_opens=field("Online registration opens on 12.11.2026"),
        registration_closes=field("Online registration closes on 18.11.2026"),
        fee_amount=field("Application fee: INR 800"),
    )

    result = validate(document, text)

    assert not any(r.guard == "non_exam_document" for r in result.rejections)
    predicates = {c.predicate for c in result.claims}
    assert {
        "exam.cycle_year",
        "exam.registration_opens",
        "exam.registration_closes",
        "exam.fee",
    } <= predicates


def test_faculty_of_institution_head_does_not_suppress_genuine_siblings() -> None:
    """Precision control (scripted boundary shape): ``Faculty of …`` heading
    a genuine exam notification is an institution name, not a faculty
    notice — even when that title was quoted AS ``exam_name`` and rejected,
    the genuine siblings pass."""
    text = (
        "Faculty of Paramedical Sciences\n"
        "XYZ Entrance Test 2027\n"
        "Online registration closes on 18.11.2026.\n"
    )
    document = _minimal_notification(
        exam_name=field("Faculty of Paramedical Sciences"),
        cycle_year=field("XYZ Entrance Test 2027"),
        registration_closes=field("Online registration closes on 18.11.2026"),
    )

    result = validate(document, text)

    assert not any(r.guard == "non_exam_document" for r in result.rejections)
    predicates = {c.predicate for c in result.claims}
    assert {"exam.cycle_year", "exam.registration_closes"} <= predicates


def test_abstained_exam_name_without_non_exam_head_wording_keeps_siblings() -> None:
    """Negative control: ``exam_name`` abstained on a genuine exam document
    with no non-exam head wording — siblings pass (only the abstention
    alone never suppresses)."""
    text = (
        "XYZ Entrance Test — online registration notification\n"
        "Cycle 2026.\n"
        "Online registration opens on 12.11.2026.\n"
        "Online registration closes on 18.11.2026.\n"
        "Application fee: INR 800\n"
    )
    document = _non_exam_siblings(
        sitting_dates=None,
        requires_travel=None,
        state=None,
        scope=None,
    )

    result = validate(document, text)

    assert not any(r.guard == "non_exam_document" for r in result.rejections)
    predicates = {c.predicate for c in result.claims}
    assert {
        "exam.cycle_year",
        "exam.registration_opens",
        "exam.registration_closes",
        "exam.fee",
    } <= predicates


# ------------------------------------------- cycle_year weak-span guard
#
# 2462 shape: the ``2026`` digits sit inside the compact document date
# ``12112026``; 2458 was the identical shape and the verifier rejected
# it while 2462 was supported — the inconsistency a deterministic guard
# removes. 2444 shape: the bare file-reference segment ``/2026/43115``.


def test_cycle_year_inside_long_digit_sequence_rejects_coded() -> None:
    text = "Notice dated 12112026\nXYZ Entrance Test notification\n"
    for quote in ("2026", "12112026"):
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        assert not any(c.predicate == "exam.cycle_year" for c in result.claims), quote
        rejections = [r for r in result.rejections if r.predicate == "exam.cycle_year"]
        assert len(rejections) == 1, quote
        assert rejections[0].reason == "guard_violation"
        assert rejections[0].guard == "cycle_year_weak_span"
        assert "longer digit sequence" in rejections[0].detail


def test_cycle_year_bare_file_reference_segment_rejects_coded() -> None:
    text = "Reference /2026/43115\nXYZ Entrance Test notification\n"
    for quote in ("2026", "/2026/43115"):
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        assert not any(c.predicate == "exam.cycle_year" for c in result.claims), quote
        rejections = [r for r in result.rejections if r.predicate == "exam.cycle_year"]
        assert len(rejections) == 1, quote
        assert rejections[0].reason == "guard_violation"
        assert rejections[0].guard == "cycle_year_weak_span"
        assert "file-reference" in rejections[0].detail


def _weak_span_for(text: str, fragment: str, token: str):
    start = text.index(fragment) + fragment.index(token)
    return _cycle_year_weak_span(text, start, start + len(token))


def test_cycle_year_spaced_slash_file_reference_rejects_coded() -> None:
    """2479 shape: ``/ 2025/ 11608`` evaded the unspaced guard exactly as
    ``/2025/11608`` would not; with no cycle wording nearby it rejects,
    while the ``2025-26`` title span beside it still passes."""
    text = "XYZ Entrance Test 2025-26\nReference / 2025/ 11608\n"
    document = _minimal_notification(cycle_year=field("/ 2025/ 11608"))

    result = validate(document, text)

    assert not any(c.predicate == "exam.cycle_year" for c in result.claims)
    rejections = [r for r in result.rejections if r.predicate == "exam.cycle_year"]
    assert len(rejections) == 1
    assert rejections[0].reason == "guard_violation"
    assert rejections[0].guard == "cycle_year_weak_span"
    assert "file-reference" in rejections[0].detail
    # The token span itself is weak; the adjacent title range is not.
    assert _weak_span_for(text, "/ 2025", "2025") == (
        "2025",
        "file_reference",
        text.index("/ 2025") + 2,
        text.index("/ 2025") + 6,
    )
    assert _weak_span_for(text, "2025-26", "2025") is None


def test_cycle_year_spaced_slash_rescued_by_academic_year_wording() -> None:
    """2472 shape: ``/ 2026/ 43115`` beside an ``Academic Year-2026-27``
    line within ±200 still passes — the rescue is unchanged by spacing."""
    text = "XYZ Entrance Test\nAcademic Year-2026-27\nReference / 2026/ 43115\n"
    document = _minimal_notification(cycle_year=field("/ 2026/ 43115"))

    result = validate(document, text)

    assert not any(r.predicate == "exam.cycle_year" for r in result.rejections)
    years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
    assert len(years) == 1
    assert _weak_span_for(text, "/ 2026", "2026") is None


def test_cycle_year_year_after_spaced_slash_rejects_coded() -> None:
    """2488 shape: a year after ``… /2026`` (space before and/or after the
    slash) is a bare path segment when no cycle wording is nearby."""
    for text, quote in (
        ("Allotment list /2026 published\n", "2026"),
        ("Allotment list / 2026 published\n", "/ 2026"),
        ("Ref 43115 / 2026\n", "2026"),
    ):
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        assert not any(c.predicate == "exam.cycle_year" for c in result.claims), text
        rejections = [r for r in result.rejections if r.predicate == "exam.cycle_year"]
        assert len(rejections) == 1, text
        assert rejections[0].guard == "cycle_year_weak_span", text
        assert "file-reference" in rejections[0].detail, text


def test_cycle_year_devanagari_file_reference_rejects_coded() -> None:
    """2524 shape: the segment before ``/2026`` is Devanagari with combining
    marks (``20816परीक्षा``, ``चिवि0``). An ASCII-alnum walk stopped at the
    first vowel sign and measured a 1-char segment; the Unicode-aware walk
    reaches the true segment start, so the bare path segment rejects
    regardless of script."""
    for text, quote in (
        ("पत्रांक :20816परीक्षा/2026\nXYZ Entrance Test notification\n", "2026"),
        ("संदर्भ चिवि0/2026\nXYZ Entrance Test notification\n", "2026"),
    ):
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        assert not any(c.predicate == "exam.cycle_year" for c in result.claims), text
        rejections = [r for r in result.rejections if r.predicate == "exam.cycle_year"]
        assert len(rejections) == 1, text
        assert rejections[0].guard == "cycle_year_weak_span", text
        assert "file-reference" in rejections[0].detail, text
        assert _weak_span_for(text, quote, "2026") == (
            "2026",
            "file_reference",
            text.index(quote),
            text.index(quote) + 4,
        ), text


def test_cycle_year_batch_row_bare_year_rejects_coded() -> None:
    """2533/2527 shapes determinised: ``(2025 Batch)`` and ``Batch 2023``
    row-label years are not cycle evidence — both reject coded (the
    verifier rejected 2527 and supported 2533 on the same shape)."""
    for text, quote in (
        ("XYZ Entrance Test\n(2025 Batch)\n", "(2025 Batch)"),
        ("XYZ Entrance Test\nBatch 2023\n", "Batch 2023"),
        ("XYZ Entrance Test\n2023 Batch list\n", "2023"),
    ):
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        assert not any(c.predicate == "exam.cycle_year" for c in result.claims), text
        rejections = [r for r in result.rejections if r.predicate == "exam.cycle_year"]
        assert len(rejections) == 1, text
        assert rejections[0].guard == "cycle_year_weak_span", text
        assert "batch" in rejections[0].detail, text


def test_cycle_year_batch_context_genuine_forms_pass() -> None:
    """The batch prong never fires on genuine cycle evidence: a bare year
    with session wording nearby, a range form, and a standalone title year
    with no batch wording all pass (value-neutral repeats are covered by
    ``test_cycle_year_repeated_standalone_year_resolves_value_neutral``)."""
    for text, quote, expected in (
        ("2026 session batch list\n", "2026", 2026),
        ("Batch 2025-27\n", "2025-27", "2025-27"),
        ("XYZ Entrance Test 2027\n", "2027", 2027),
    ):
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        assert not any(r.predicate == "exam.cycle_year" for r in result.rejections), text
        years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
        assert len(years) == 1, text
        assert years[0].value == expected, text


def test_cycle_year_spaced_slash_ranges_and_dates_are_not_weak() -> None:
    """Spacing must not tighten the guard onto legitimate forms: standalone
    years, ``2026-27`` / ``2026/27`` / ``2026 / 27`` ranges and spaced
    numeric dates stay non-weak."""
    for text, token in (
        ("XYZ Entrance Test 2027\n", "2027"),
        ("Session 2026-27\n", "2026"),
        ("Session 2026/27\n", "2026"),
        ("Session 2026 / 27\n", "2026"),
        ("closes 12 / 03 / 2027\n", "2027"),
        ("a /2026 notice\n", "2026"),
    ):
        assert _weak_span_for(text, token, token) is None, text


def test_cycle_year_academic_year_forms_pass() -> None:
    for quote in ("2026-27", "Academic Year-2026-27"):
        text = f"XYZ Entrance Test {quote}\nOnline registration notification\n"
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        assert not any(r.predicate == "exam.cycle_year" for r in result.rejections), quote
        years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
        assert len(years) == 1
        assert years[0].value == quote


def test_cycle_year_repeated_standalone_year_resolves_value_neutral() -> None:
    """The value-neutral repeated bare-year resolution is unchanged when
    every occurrence is a standalone token."""
    text = "XYZ Entrance Test 2027\nAdmission notification for 2027.\n"
    document = _minimal_notification(cycle_year=field("2027"))

    result = validate_document(
        document,
        text,
        extraction_id=3,
        entity_id=9,
        observed_at=OBSERVED,
        pages=[PageSpan(page=1, char_start=0, char_end=len(text))],
    )

    assert not any(r.predicate == "exam.cycle_year" for r in result.rejections)
    years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
    assert len(years) == 1
    assert years[0].value == 2027  # v15: typed int, same year value
    assert years[0].qualifier["disambiguation"] == "value_neutral"


# ------------------------------------------- cycle_year typed value (v15)
#
# 2666 shape: ``वर्ष-2025`` derived the raw printed phrase as the value
# while sibling cycle claims carried the bare year. A single-year span
# now derives the int year; ranges stay the printed string; the span
# (provenance) is the full printed phrase either way.


def test_cycle_year_hindi_single_year_derives_int() -> None:
    import json

    text = "XYZ Entrance Test\nवर्ष-2025\n"
    document = _minimal_notification(cycle_year=field("वर्ष-2025"))

    result = validate(document, text)

    years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
    assert len(years) == 1
    assert years[0].value == 2025
    assert isinstance(years[0].value, int)
    assert json.dumps(years[0].value) == "2025"  # JSON number, not a string
    # Provenance unchanged: the span is still the full printed phrase.
    assert years[0].quote == "वर्ष-2025"
    assert text[years[0].char_start : years[0].char_end] == "वर्ष-2025"


def test_cycle_year_bare_year_derives_int_unchanged_value() -> None:
    text = "XYZ Entrance Test\nYear 2026\n"
    document = _minimal_notification(cycle_year=field("2026"))

    result = validate(document, text)

    years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
    assert len(years) == 1
    assert years[0].value == 2026
    assert isinstance(years[0].value, int)


def test_cycle_year_range_stays_printed_string() -> None:
    for quote in ("2026-27", "2026/27"):
        text = f"XYZ Entrance Test {quote}\n"
        document = _minimal_notification(cycle_year=field(quote))

        result = validate(document, text)

        years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
        assert len(years) == 1, quote
        assert years[0].value == quote
        assert isinstance(years[0].value, str)


def test_cycle_year_title_phrase_derives_int_with_full_span() -> None:
    text = "MHT-CET (PCB) 2027\n"
    document = _minimal_notification(cycle_year=field("MHT-CET (PCB) 2027"))

    result = validate(document, text)

    years = [c for c in result.claims if c.predicate == "exam.cycle_year"]
    assert len(years) == 1
    assert years[0].value == 2027
    assert years[0].quote == "MHT-CET (PCB) 2027"
    assert text[years[0].char_start : years[0].char_end] == "MHT-CET (PCB) 2027"


# ------------------------------------------- guard evidence (trigger record)
#
# A guard rejection record must reconstruct its trigger from stored
# fields alone: matched token(s), a bounded neighbourhood excerpt
# around the span, and the distance from the span to the nearest token.


def test_counselling_guard_rejection_carries_trigger_evidence() -> None:
    text, opens_quote, closes_quote = _doc29_real_distance_text()
    document = _minimal_notification(
        registration_opens=field(opens_quote),
        registration_closes=field(closes_quote),
    )

    result = validate(document, text)

    by_predicate = {
        r.predicate: r for r in result.rejections if r.predicate.startswith("exam.registration")
    }
    expected_distance = {
        "exam.registration_opens": 330,
        "exam.registration_closes": 612,
    }
    expected_quote = {
        "exam.registration_opens": opens_quote,
        "exam.registration_closes": closes_quote,
    }
    for predicate, rejection in by_predicate.items():
        evidence = rejection.guard_evidence
        assert evidence is not None, predicate
        tokens = {token.casefold() for token in evidence["tokens"]}
        assert "counseling" in tokens
        assert "schedule" in tokens
        assert evidence["distance_chars"] == expected_distance[predicate]
        assert evidence["span_char_start"] == text.index(expected_quote[predicate])
        assert evidence["span_char_end"] == evidence["span_char_start"] + len(
            expected_quote[predicate]
        )
        assert expected_quote[predicate] in evidence["excerpt"]
        assert len(evidence["excerpt"]) <= 500
        # The serialised record carries the same evidence (DB/QS source).
        assert rejection.as_dict()["guard_evidence"] == evidence


def test_scrutiny_guard_rejection_carries_trigger_evidence() -> None:
    text = (
        "प्रवेश सूचना\n"
        "स्कूटनी शुल्क जमा करने हेतु आवेदन आमंत्रित किए जाते हैं।\n"
        "दिनांक 12.11.2026 से 18.11.2026 तक शुल्क जमा किया जा सकता है।\n"
    )
    document = _minimal_notification(
        registration_opens=field("दिनांक 12.11.2026 से"),
        registration_closes=field("दिनांक 12.11.2026 से 18.11.2026 तक"),
    )

    result = validate(document, text)

    rejections = [r for r in result.rejections if r.predicate.startswith("exam.registration")]
    assert rejections
    for rejection in rejections:
        evidence = rejection.guard_evidence
        assert evidence is not None
        assert "स्कूटनी" in evidence["tokens"]
        assert evidence["distance_chars"] is not None
        assert evidence["distance_chars"] <= 200
        assert "स्कूटनी" in evidence["excerpt"]
        assert len(evidence["excerpt"]) <= 500
