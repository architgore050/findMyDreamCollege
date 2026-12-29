"""Exam notification family: registration windows are time-critical claims.

v3 fields (``scope``, ``state``, ``sitting_dates``) extend the v1/v2 field set;
every field stays nullable so the older prompt versions remain valid against
this schema (missing keys default to null, nothing is removed). Two dates are
deliberately distinct and must never be conflated:

* ``registration_opens`` / ``registration_closes`` — the window that gates the
  hard filter (brief §12 filter 5);
* ``sitting_dates`` / ``exam_date`` — informational sitting evidence, never a
  filter input.

A printed month ("March 2027") is quoted verbatim and parsed downstream with
``precision: month``; the extractor never fabricates a day.
"""

from __future__ import annotations

from fmd.extract.schemas.base import ExtractedField, FamilyDocument, FieldSpec

#: Hard field boundaries (prompt v6, enforced deterministically here so a
#: wrong-field quote rejects coded at extraction instead of travelling to
#: the verifier, where the same shape was judged inconsistently).
#: ``exam_name`` is the exam, not its owner or process: a faculty title or a
#: process/schedule title quoted as the exam name is a wrong-field shape.
_EXAM_NAME_REJECTS = (
    r"(?i)\bfaculty\b",
    r"(?i)\b(?:admission|counselling|counseling|application|spot|reporting|"
    r"verification|document\s+verification)\s+(?:process|schedule|procedure)\b",
    r"(?i)\bprocess\s+(?:schedule|procedure)\b",
)
#: ``sitting_dates`` is when the exam is held, not reporting/verification
#: and not a result declaration ("परीक्षा परिणाम … घोषित" — the result is
#: declared, the exam is not thereby held on the result date).
_SITTING_REJECTS = (
    r"(?i)\breporting\b",
    r"(?i)\bdocument\s+verification\b",
    r"(?i)\bverification\s+of\s+documents?\b",
    r"(?i)\bdocuments?\s+verification\b",
    r"परीक्षा\s+परिणाम[^\n]{0,60}घोषित",
    r"घोषित[^\n]{0,60}परीक्षा\s+परिणाम",
)
#: The registration window is not a scrutiny-fee (or fee-payment) window —
#: English ``scrutiny`` or the Hindi scrutiny-fee window (स्कूटनी/स्क्यूटनी
#: with शुल्क in the same span, either order; doc192/doc146 shapes).
_REGISTRATION_REJECTS = (
    r"(?i)\bscrutiny\b",
    r"(?:स्कूटनी|स्क्यूटनी)[^\n]{0,60}शुल्क",
    r"शुल्क[^\n]{0,60}(?:स्कूटनी|स्क्यूटनी)",
)


class ExamNotification(FamilyDocument):
    FAMILY = "exam_notification"
    SPECS = {
        "exam_name": FieldSpec(
            "exam.name", unit_kind="text", context=True, quote_rejects=_EXAM_NAME_REJECTS
        ),
        # Prompt v6 quotes the short year token only ("2027"), which recurs
        # across a notification: every occurrence parses to the same value,
        # so the field is value-neutral (an ambiguous token resolves only
        # when all its occurrences agree, recorded as such).
        "cycle_year": FieldSpec("exam.cycle_year", context=True, value_neutral=True),
        "scope": FieldSpec("exam.scope", unit_kind="text"),
        "state": FieldSpec("exam.state", unit_kind="text"),
        "registration_opens": FieldSpec(
            "exam.registration_opens", unit_kind="date", quote_rejects=_REGISTRATION_REJECTS
        ),
        "registration_closes": FieldSpec(
            "exam.registration_closes", unit_kind="date", quote_rejects=_REGISTRATION_REJECTS
        ),
        "exam_date": FieldSpec("exam.date", unit_kind="date"),
        "sitting_dates": FieldSpec(
            "exam.sitting_dates", unit_kind="text", quote_rejects=_SITTING_REJECTS
        ),
        "requires_travel": FieldSpec("exam.requires_travel", unit_kind="boolean"),
        "fee_amount": FieldSpec(
            "exam.fee", unit_required=True, unit_kind="money", period="one_time"
        ),
    }

    exam_name: ExtractedField | None = None
    cycle_year: ExtractedField | None = None
    scope: ExtractedField | None = None
    state: ExtractedField | None = None
    registration_opens: ExtractedField | None = None
    registration_closes: ExtractedField | None = None
    exam_date: ExtractedField | None = None
    sitting_dates: ExtractedField | None = None
    requires_travel: ExtractedField | None = None
    fee_amount: ExtractedField | None = None
