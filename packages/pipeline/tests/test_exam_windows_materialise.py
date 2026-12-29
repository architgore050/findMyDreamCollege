"""Exam-window materialisation: supported claims -> exam_windows rows (offline).

No database and no network: the repo is an in-memory fake, so the contract is
pinned directly - which claims may fill a window, how the exam is identified,
month precision never becoming a day, the printed day staying open, merging
across extractions and idempotence.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

from fmd.db.repositories import ExamWindowRecord
from fmd.ingest.exam_windows import (
    match_exam,
    match_exam_in_text,
    materialise_exam_windows,
    plan_exam_windows,
    skip_counts,
)

NOW = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
IST = timezone(timedelta(hours=5, minutes=30), "Asia/Kolkata")

CATALOGUE = [
    SimpleNamespace(id="mht_cet_pcb", name="MHT CET (PCB)"),
    SimpleNamespace(id="kcet", name="KCET"),
    SimpleNamespace(id="cuet_ug", name="CUET-UG"),
]

#: The admission catalogue with the state health-university exams.
RUHS_CATALOGUE = [
    *CATALOGUE,
    SimpleNamespace(
        id="ruhs_cuet",
        name="RUHS CUET",
        aliases=["RUHS CUET-UG", "RUHS Common University Entrance Test"],
    ),
    SimpleNamespace(id="ruhs_pg_entrance", name="RUHS PG Entrance Examination", aliases=[]),
]


def claim(
    claim_id: int,
    extraction_id: int,
    predicate: str,
    value,
    *,
    qualifier: dict | None = None,
    status: str = "supported",
    superseded_by: int | None = None,
    method: str = "extracted",
    observed_at: datetime | None = None,
    quote: str = "printed evidence",
    document_url: str | None = None,
) -> dict:
    return {
        "id": claim_id,
        "extraction_id": extraction_id,
        "entity_id": 1,
        "predicate": predicate,
        "value": value,
        "unit": None,
        "qualifier": qualifier or {},
        "confidence": 0.9,
        "observed_at": observed_at or NOW,
        "method": method,
        "superseded_by": superseded_by,
        "quote": quote,
        "verification_status": status,
        "document_url": document_url,
    }


def notification(
    extraction_id: int,
    *,
    name: str = "MHT CET (PCB) 2027",
    cycle: str = "MHT CET (PCB) 2027",
    opens: str | None = "2027-01-12",
    closes: str | None = "2027-03-12",
    sit: str | None = "22 April 2027 and 23 April 2027",
    base: int = 0,
) -> list[dict]:
    rows = [
        claim(base + 1, extraction_id, "exam.name", name),
        claim(base + 2, extraction_id, "exam.cycle_year", cycle),
    ]
    if opens is not None:
        rows.append(claim(base + 3, extraction_id, "exam.registration_opens", opens))
    if closes is not None:
        rows.append(claim(base + 4, extraction_id, "exam.registration_closes", closes))
    if sit is not None:
        rows.append(claim(base + 5, extraction_id, "exam.sitting_dates", sit))
    return rows


class FakeExams:
    """In-memory stand-in for ExamsRepo's window methods."""

    def __init__(self, rows: list[ExamWindowRecord] | None = None) -> None:
        self.rows: dict[tuple[str, int], ExamWindowRecord] = {
            (row.exam_id, row.cycle_year): row for row in rows or []
        }
        self.written: list = []

    def list_windows(self, exam_id: str) -> list[ExamWindowRecord]:
        return [row for row in self.rows.values() if row.exam_id == exam_id]

    def upsert_window(self, window) -> ExamWindowRecord:
        record = ExamWindowRecord(id=len(self.rows) + 1, **window.model_dump())
        self.rows[(window.exam_id, window.cycle_year)] = record
        self.written.append(window)
        return record


# ------------------------------------------------------------------ identity


def test_exam_name_matches_the_catalogue_exactly_or_by_token_prefix() -> None:
    assert match_exam("MHT CET (PCB) 2027", CATALOGUE) == ("mht_cet_pcb", "")
    assert match_exam("mht-cet (pcb)", CATALOGUE) == ("mht_cet_pcb", "")
    assert match_exam("KCET 2026", CATALOGUE) == ("kcet", "")
    assert match_exam("RUHS CUET-2026", CATALOGUE) == (None, "exam_not_in_catalogue")


def test_an_alias_identifies_the_same_exam() -> None:
    # The printed expanded name and the older acronym both denote RUHS CUET.
    assert match_exam("RUHS Common University Entrance Test 2026", RUHS_CATALOGUE) == (
        "ruhs_cuet",
        "",
    )
    assert match_exam("RUHS CUET-UG 2026", RUHS_CATALOGUE) == ("ruhs_cuet", "")
    assert match_exam("RUHS PG Entrance Examination-2025", RUHS_CATALOGUE) == (
        "ruhs_pg_entrance",
        "",
    )


def test_context_matching_keeps_whole_tokens_and_prefers_the_specific_exam() -> None:
    # "RUHS CUET-UG" names the state exam; the national CUET-UG is the generic
    # token sequence inside it and must not make the match ambiguous.
    assert match_exam_in_text("RUHS CUET-UG 2026 notice", RUHS_CATALOGUE) == ("ruhs_cuet", "")
    assert match_exam_in_text("CUET-UG 2026 notice", RUHS_CATALOGUE) == ("cuet_ug", "")
    # A token only counts whole: "MKCET" is not KCET.
    assert match_exam_in_text("MKCET 2026", CATALOGUE) == (None, "no_exam_name")
    # Two equally specific exams named in one text stay ambiguous.
    assert match_exam_in_text("KCET and MHT CET (PCB) 2026", CATALOGUE) == (
        None,
        "ambiguous_exam_name",
    )


def test_a_devanagari_name_is_normalised_in_its_own_script() -> None:
    hindi = "फिजियोथेरेपी पाठ्यक्रम (बी.पी.टी.) में रिक्त सीट्स"
    # Not silently empty: the Devanagari letters and marks survive, so the
    # catalogue is genuinely consulted and the name is reported as unknown.
    assert match_exam(hindi, CATALOGUE) == (None, "exam_not_in_catalogue")
    # A catalogue that carries the Hindi name matches it like any other name.
    catalogue = [*CATALOGUE, SimpleNamespace(id="ruhs_hindi", name=hindi)]
    assert match_exam(hindi + " 2026", catalogue) == ("ruhs_hindi", "")
    # Only a genuinely empty (punctuation/space) name is `empty_exam_name`.
    assert match_exam("!!!", CATALOGUE) == (None, "empty_exam_name")


# ------------------------------------------------------------------ materialise


def test_windows_materialise_from_supported_claims() -> None:
    exams = FakeExams()
    result = materialise_exam_windows(exams, notification(1), CATALOGUE)

    assert result.written == 1
    entry = result.entries[0]
    assert (entry.exam_id, entry.cycle_year) == ("mht_cet_pcb", 2027)
    assert entry.action == "create"
    assert entry.registration_opens == datetime(2027, 1, 12, tzinfo=IST)
    # A date-only close is the printed day itself (00:00 IST): the API decides
    # the day boundary from the claim, so no time is invented here.
    assert entry.registration_closes == datetime(2027, 3, 12, tzinfo=IST)
    assert entry.sitting_dates == ("22 April 2027 and 23 April 2027",)
    assert entry.source_claim_id == 4  # the close decides
    row = exams.rows[("mht_cet_pcb", 2027)]
    assert row.cycle_year == 2027
    assert row.source_claim_id == 4


def test_unsupported_or_superseded_claims_never_materialise() -> None:
    rows = notification(1)
    rows[0] = {**rows[0], "verification_status": "rejected"}
    rows[1] = {**rows[1], "superseded_by": 99}
    rows[3] = {**rows[3], "method": "modelled"}

    exams = FakeExams()
    result = materialise_exam_windows(exams, rows, CATALOGUE)

    # The name was rejected and the cycle superseded: no identity, no row.
    assert result.entries == ()
    assert exams.written == []
    assert result.skipped and result.skipped[0]["reason"] == "no_exam_name"


def test_month_precision_is_never_a_day() -> None:
    rows = notification(
        1,
        opens=None,
        closes="2027-03",
        sit=None,
    )
    closes = next(row for row in rows if row["predicate"] == "exam.registration_closes")
    closes["qualifier"] = {"precision": "month", "date_text": "March 2027"}

    exams = FakeExams()
    result = materialise_exam_windows(exams, rows, CATALOGUE)

    entry = result.entries[0]
    assert entry.registration_closes is None  # no day is invented
    assert entry.source_claim_id == closes["id"]  # the claim carries precision: month
    assert exams.rows[("mht_cet_pcb", 2027)].registration_closes is None


def test_unmatched_exam_name_is_skipped_with_a_reason() -> None:
    exams = FakeExams()
    result = materialise_exam_windows(exams, notification(1, name="RUHS CUET-2026"), CATALOGUE)

    assert result.entries == ()
    assert exams.written == []
    assert result.skipped == (
        {
            "extraction_id": 1,
            "reason": "exam_not_in_catalogue",
            "exam_name": "RUHS CUET-2026",
            "normalised_exam_name": "ruhs cuet 2026",
            "claim_ids": [1, 2, 3, 4, 5],
            "document_url": None,
        },
    )
    assert result.accounted == result.claims == 5


def test_a_catalogued_admission_exam_materialises_a_window() -> None:
    # The RUHS CUET is an admission exam: once catalogued, its window is written.
    exams = FakeExams()
    rows = notification(1, name="RUHS CUET-2026", cycle="RUHS CUET-2026", closes="2026-03-12")
    result = materialise_exam_windows(exams, rows, RUHS_CATALOGUE)

    assert result.skipped == ()
    entry = result.entries[0]
    assert (entry.exam_id, entry.cycle_year) == ("ruhs_cuet", 2026)
    assert entry.registration_closes == datetime(2026, 3, 12, tzinfo=IST)
    assert exams.rows[("ruhs_cuet", 2026)].cycle_year == 2026


def test_a_non_admission_event_is_skipped_not_catalogued() -> None:
    # A Ph.D. viva is an institution-internal event, not an admission exam:
    # the admission catalogue does not name it, so it is refused by name.
    rows = notification(1, name="Ph.D. Viva Voce Examination", cycle="2026")
    result = materialise_exam_windows(FakeExams(), rows, RUHS_CATALOGUE)

    assert result.entries == ()
    skipped = result.skipped[0]
    assert skipped["reason"] == "exam_not_in_catalogue"
    assert skipped["exam_name"] == "Ph.D. Viva Voce Examination"
    assert result.accounted == result.claims == 5


def test_a_missing_name_is_recovered_from_the_extractions_own_text() -> None:
    rows = [
        claim(1, 1, "exam.cycle_year", "2026"),
        claim(
            2,
            1,
            "exam.registration_closes",
            "2026-07-31",
            quote="RUHS CUET 2026: last date for registration 31 July 2026",
            document_url="https://ruhsraj.org/main/cuet-notice.pdf",
        ),
    ]
    exams = FakeExams()
    result = materialise_exam_windows(exams, rows, RUHS_CATALOGUE)

    assert result.skipped == ()
    assert result.entries[0].exam_id == "ruhs_cuet"
    assert result.entries[0].cycle_year == 2026


def test_a_name_absent_from_the_extraction_is_skipped_and_accounted() -> None:
    # No name claim and no catalogue name anywhere in the extraction's text or
    # URL: the skip is kept with its reason, and every claim is still accounted.
    rows = [
        claim(1, 1, "exam.cycle_year", "2026"),
        claim(2, 1, "exam.registration_closes", "2026-07-31", quote="last date 31.07.2026"),
    ]
    result = materialise_exam_windows(FakeExams(), rows, RUHS_CATALOGUE)

    assert result.entries == ()
    skipped = result.skipped[0]
    assert skipped["reason"] == "no_exam_name"
    assert skipped["claim_ids"] == [1, 2]
    assert result.accounted == result.claims == 2


def test_a_claim_without_a_window_field_is_skipped_and_accounted() -> None:
    rows = [
        claim(1, 1, "exam.cycle_year", "2026"),
        claim(2, 1, "exam.scope", "state"),
    ]
    result = materialise_exam_windows(FakeExams(), rows, RUHS_CATALOGUE)

    assert result.entries == ()
    skipped = result.skipped[0]
    assert skipped["reason"] == "no_window_field"
    assert skipped["claim_ids"] == [1, 2]
    assert result.accounted == result.claims == 2


def test_named_but_dateless_uncatalogued_exam_reports_catalogue_not_window() -> None:
    """Precedence pinned: catalogue check before has_window when named."""
    rows = [
        claim(1, 1, "exam.name", "RUHS CUET-2026"),
        claim(2, 1, "exam.cycle_year", "2026"),
    ]
    result = materialise_exam_windows(FakeExams(), rows, CATALOGUE)

    assert result.entries == ()
    assert result.skipped[0]["reason"] == "exam_not_in_catalogue"
    assert result.skipped[0]["claim_ids"] == [1, 2]
    assert result.accounted == result.claims == 2


def test_named_but_dateless_catalogued_exam_still_reports_no_window_field() -> None:
    rows = [
        claim(1, 1, "exam.name", "KCET 2026"),
        claim(2, 1, "exam.cycle_year", "2026"),
    ]
    result = materialise_exam_windows(FakeExams(), rows, CATALOGUE)

    assert result.entries == ()
    assert result.skipped[0]["reason"] == "no_window_field"
    assert result.accounted == result.claims == 2


def test_unnamed_dateless_exam_keeps_no_window_field_semantics() -> None:
    rows = [
        claim(1, 1, "exam.cycle_year", "2026"),
        claim(2, 1, "exam.cycle_year", "2026"),
    ]
    result = materialise_exam_windows(FakeExams(), rows, CATALOGUE)

    assert result.entries == ()
    assert result.skipped[0]["reason"] == "no_window_field"
    assert result.accounted == result.claims == 2


def test_a_devanagari_exam_name_is_skipped_with_its_normalised_form() -> None:
    hindi = "फिजियोथेरेपी पाठ्यक्रम (बी.पी.टी.) में रिक्त सीट्स पर प्रवेश हेतु काउंसलिंग सूचना"
    exams = FakeExams()
    result = materialise_exam_windows(exams, notification(1, name=hindi), CATALOGUE)

    assert result.entries == ()
    assert exams.written == []
    skipped = result.skipped[0]
    assert skipped["reason"] == "exam_not_in_catalogue"
    assert skipped["exam_name"] == hindi
    # The match key keeps the Devanagari letters and marks: it was considered,
    # not dropped as an "empty" name.
    assert skipped["normalised_exam_name"]
    assert "फिजियोथेरेपी" in skipped["normalised_exam_name"]


def test_skip_counts_group_by_reason() -> None:
    skipped = [
        {"reason": "exam_not_in_catalogue"},
        {"reason": "no_exam_name"},
        {"reason": "no_window_field"},
        {"reason": "exam_not_in_catalogue"},
        {"reason": None},
    ]
    assert skip_counts(skipped) == {
        "exam_not_in_catalogue": 2,
        "no_exam_name": 1,
        "no_window_field": 1,
        "unknown": 1,
    }


def test_no_cycle_year_is_skipped_with_a_reason() -> None:
    rows = [row for row in notification(1, cycle="no year printed") if row["id"] != 2]
    rows[0]["value"] = "MHT CET (PCB)"

    exams = FakeExams()
    result = materialise_exam_windows(exams, rows, CATALOGUE)

    assert result.entries == ()
    assert result.skipped[0]["reason"] == "no_cycle_year"


def test_extractions_for_the_same_exam_and_cycle_merge() -> None:
    first = notification(1, closes=None, sit=None, base=0)
    second = notification(2, opens=None, sit=None, base=10)
    closes = next(row for row in second if row["predicate"] == "exam.registration_closes")
    closes["value"] = "2027-03-12"  # the close arrives in a later window

    exams = FakeExams()
    result = materialise_exam_windows(exams, [*first, *second], CATALOGUE)

    assert len(result.entries) == 1
    entry = result.entries[0]
    assert entry.registration_opens == datetime(2027, 1, 12, tzinfo=IST)
    assert entry.registration_closes == datetime(2027, 3, 12, tzinfo=IST)
    assert entry.source_claim_id == closes["id"]


def test_sitting_dates_iso_list_values_extend_the_window() -> None:
    """Derivation v13 claims carry the parsed ISO list; materialisation
    extends the sitting tuple with each ISO date (legacy prose values in
    the accumulate test below still read verbatim)."""
    exams = FakeExams()
    rows = notification(1, opens=None, closes=None, sit=["2027-04-22", "2027-04-23"])  # type: ignore[arg-type]

    result = materialise_exam_windows(exams, rows, CATALOGUE)

    assert result.entries[0].sitting_dates == ("2027-04-22", "2027-04-23")


def test_sitting_dates_accumulate_and_a_rerun_is_unchanged() -> None:
    exams = FakeExams()
    first = notification(1, opens=None, closes=None, sit="22 April 2027", base=0)
    materialise_exam_windows(exams, first, CATALOGUE)

    second = notification(2, opens=None, closes=None, sit="23 April 2027", base=10)
    result = materialise_exam_windows(exams, [*first, *second], CATALOGUE)

    entry = result.entries[0]
    assert entry.sitting_dates == ("22 April 2027", "23 April 2027")
    assert entry.action == "update"

    again = materialise_exam_windows(exams, [*first, *second], CATALOGUE)
    assert again.entries[0].action == "unchanged"
    assert again.written == 0


def test_a_newer_close_updates_the_window() -> None:
    exams = FakeExams()
    materialise_exam_windows(exams, notification(1, closes="2027-03-12"), CATALOGUE)

    extended = notification(2, opens=None, sit=None, closes="2027-03-20", base=10)
    result = materialise_exam_windows(exams, extended, CATALOGUE)

    entry = result.entries[0]
    assert entry.action == "update"
    assert entry.registration_closes == datetime(2027, 3, 20, tzinfo=IST)


def test_an_older_extraction_never_overwrites_a_newer_window() -> None:
    newer = notification(1, closes="2027-03-20", base=0)
    older = notification(2, closes="2027-03-12", base=10)
    for row in older:
        row["observed_at"] = NOW - timedelta(days=5)

    exams = FakeExams()
    result = materialise_exam_windows(exams, [*newer, *older], CATALOGUE)

    assert result.entries[0].registration_closes == datetime(2027, 3, 20, tzinfo=IST)


def test_dry_run_plans_without_writing() -> None:
    exams = FakeExams()
    result = materialise_exam_windows(exams, notification(1), CATALOGUE, dry_run=True)

    assert result.entries[0].action == "create"
    assert result.entries[0].written is False
    assert result.written == 0
    assert exams.written == []


def test_plan_groups_by_extraction_not_by_document_entity() -> None:
    drafts, skipped = plan_exam_windows(notification(1), CATALOGUE)

    assert skipped == []
    assert [(draft.exam_id, draft.cycle_year) for draft in drafts] == [("mht_cet_pcb", 2027)]


def test_every_claim_is_accounted_for_exactly_once() -> None:
    """claims == entries' claim_ids + skip claim_ids, whatever the outcome.

    One extraction per outcome: a materialised window, a catalogued admission
    exam, a non-admission event, a claim with no window field, and a window
    claim with no recoverable name.
    """
    rows = [
        *notification(1, base=0),
        *notification(
            2, name="RUHS CUET-2026", cycle="RUHS CUET-2026", closes="2026-03-12", base=10
        ),
        *notification(3, name="Ph.D. Viva Voce Examination", cycle="2026", base=20),
        claim(31, 4, "exam.cycle_year", "2026"),
        claim(32, 5, "exam.registration_closes", "2026-08-01", quote="last date 01.08.2026"),
    ]
    result = materialise_exam_windows(FakeExams(), rows, RUHS_CATALOGUE)

    assert result.claims == len(rows) == 17
    assert result.accounted == result.claims
    assert {(entry.exam_id, entry.cycle_year) for entry in result.entries} == {
        ("mht_cet_pcb", 2027),
        ("ruhs_cuet", 2026),
    }
    assert skip_counts(result.skipped) == {
        "exam_not_in_catalogue": 1,
        "no_exam_name": 1,
        "no_window_field": 1,
    }
    accounted_ids = [
        *[claim_id for entry in result.entries for claim_id in entry.claim_ids],
        *[claim_id for item in result.skipped for claim_id in item["claim_ids"]],
    ]
    assert sorted(accounted_ids) == [*range(1, 6), *range(11, 16), *range(21, 26), 31, 32]
