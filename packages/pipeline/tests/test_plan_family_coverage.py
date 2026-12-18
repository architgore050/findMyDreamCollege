"""W5 family coverage: the representative set of the 83 abstained documents.

The measured problem (2026-11-19): of 135 crawled snapshots, 83 abstained with
``family_undetected`` — predominantly annual reports, prospectuses and NIRF
submissions that *do* carry accreditation, placement and fee evidence. This
module pins the intended classification of every document type in that set at
the planner level (Phase A deferral → Phase B decision → persistence-ready
state), the negative corpus that must never classify, and the precedence
invariants that the new signals must not disturb.

Offline and deterministic: fixture text only, a fixed candidate universe, the
deterministic blocking backend, embeddings disabled.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from fmd.er import EntityCandidate, ERConfig
from fmd.plan import DocumentPlanner, detect_family
from fmd.plan.roles import family_hints_from_structure
from fmd.plan.rules import score_families

FIXTURES = Path(__file__).parent / "fixtures" / "plan"
ENTITY = "Demo Institute of Health Sciences"
ENTITY_UNIVERSITY = "Demo University of Health Sciences"
NEUTRAL_URL = "https://example.ac.in/uploads/doc.pdf"


def _config() -> ERConfig:
    return ERConfig.from_mapping(
        {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
    )


def _planner(entity: str = ENTITY) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: [EntityCandidate(entity_id=7, canonical_name=entity)],
        er_config=_config(),
    )


def _document(url: str = NEUTRAL_URL) -> SimpleNamespace:
    return SimpleNamespace(id=1, url=url, source_id=None, extraction_family=None, entity_id=None)


def _text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# ------------------------------------------------- the representative positives
# Each row is a document shape measured in the 83-abstained corpus.


@pytest.mark.parametrize(
    ("fixture", "url", "expected"),
    [
        # Annual reports → accreditation, placement sections recorded as a hint.
        (
            "annual_report.txt",
            "https://example.ac.in/sites/Annual-Report-2023-24.pdf",
            "accreditation",
        ),
        # Prospectus chains resolve by their own tables.
        (
            "prospectus_fees.txt",
            "https://example.ac.in/admissions/Prospectus-2025-26.pdf",
            "fee_structure",
        ),
        (
            "prospectus_intake.txt",
            "https://example.ac.in/admissions/prospectus-2025.pdf",
            "seat_matrix",
        ),
        (
            "prospectus_general.txt",
            "https://example.ac.in/admissions/prospectus-2025.pdf",
            "curriculum",
        ),
        # NIRF / AQAR / SSR / IQAC submissions → accreditation.
        ("nirf_submission.txt", "https://example.ac.in/sites/NIRF-2024.pdf", "accreditation"),
        ("aqar_report.txt", "https://example.ac.in/iqac/AQAR-2023-24.pdf", "accreditation"),
        # Fee circulars / fee structures → fee_structure.
        (
            "fee_circular.txt",
            "https://example.ac.in/uploads/Fee-Circular-03-2025.pdf",
            "fee_structure",
        ),
        # Seat matrix / intake statements → seat_matrix.
        (
            "seat_intake_statement.txt",
            "https://example.ac.in/uploads/Seat-Matrix-2025-26.pdf",
            "seat_matrix",
        ),
    ],
)
def test_abstained_corpus_now_classifies(fixture: str, url: str, expected: str) -> None:
    """Acceptance 5: every representative shape classifies; the plan is linked.

    Every fixture in this table names its institution on the cover, because a
    plan is only extractable when the entity also resolves. Bare-detection
    coverage for fixtures without a cover line lives in ``test_plan.py``.
    """
    plan = _planner(ENTITY_UNIVERSITY if "university" in fixture else ENTITY).plan(
        _document(url), text_sample=_text(fixture), phase="b"
    )

    assert plan.family == expected
    assert plan.family_source == "heuristic"
    assert plan.state == "linked"
    assert plan.extractable is True
    assert plan.abstain_reason is None


def test_annual_report_carries_the_placement_hint_in_the_plan() -> None:
    plan = _planner().plan(
        _document("https://example.ac.in/sites/Annual-Report-2023-24.pdf"),
        text_sample=_text("annual_report.txt"),
        phase="b",
    )

    assert plan.family == "accreditation"
    assert plan.signals["secondary_hint"] == 1
    assert plan.signals["secondary_hint_family_score"] > 0


def test_annual_report_without_placement_sections_has_no_hint_in_the_plan() -> None:
    plan = _planner().plan(
        _document("https://example.ac.in/sites/Annual-Report-2022-23.pdf"),
        text_sample=_text("annual_report_no_placement.txt"),
        phase="b",
    )

    assert plan.family == "accreditation"
    assert "secondary_hint" not in plan.signals


def test_nirf_data_sheet_with_placement_metrics_routes_to_placement() -> None:
    """A NIRF data sheet whose body is a placement table is placement evidence.

    The cover names the ranking framework, so the title channel would decide
    accreditation and the placement table would never be extracted.
    """
    plan = _planner().plan(
        _document("https://example.ac.in/nirf/NIRF-2024-Institute-Data.pdf"),
        text_sample=_text("nirf_placement_data_sheet.txt"),
        phase="b",
    )

    assert plan.family == "placement_report"
    assert plan.family_source == "heuristic"
    assert plan.state == "linked"
    assert plan.signals["document_scope"] == "institution"
    assert plan.signals["nirf_placement_metrics"] >= 2


def test_nirf_submission_without_placement_metrics_stays_accreditation() -> None:
    """A NIRF mention plus 'placement details are enclosed' is not a placement table."""
    family, _confidence, signals, _reason = detect_family(
        url="https://example.ac.in/sites/NIRF-2024.pdf",
        text_sample=_text("nirf_submission.txt"),
    )

    assert family == "accreditation"
    assert "nirf_placement_metrics" not in signals


def test_exam_registration_notification_is_extractable_not_a_schedule() -> None:
    plan = _planner(ENTITY_UNIVERSITY).plan(
        _document("https://example.ac.in/uploads/exam-registration-2025.pdf"),
        text_sample=_text("exam_registration_notification.txt"),
        phase="b",
    )

    assert plan.family == "exam_notification"
    assert plan.state == "linked"


# ------------------------------------------------------------- negative corpus


@pytest.mark.parametrize(
    ("fixture", "url"),
    [
        ("staff_circular.txt", "https://example.ac.in/uploads/office-order-17119.pdf"),
        ("tender_notice.txt", "https://example.ac.in/tenders/Tender-Notice-07-2025.pdf"),
        ("event_news_page.txt", "https://example.ac.in/events/annual-day-2025.pdf"),
        ("convocation_notice.txt", "https://example.ac.in/uploads/Convocation-Notice-2025.pdf"),
        ("exam_schedule.txt", "https://example.ac.in/exam/Exam-Schedule-2025.pdf"),
        ("fee_admin_order.txt", "https://example.ac.in/main/Guidelines-Fee-for-recognition.pdf"),
        ("fee_structure_cover.txt", "https://example.ac.in/main/Fee-Other-details.pdf"),
        ("noise_office_order.txt", "https://example.ac.in/uploads/office-order-99.pdf"),
    ],
)
def test_negative_corpus_stays_family_undetected(fixture: str, url: str) -> None:
    """Acceptance 2: guards are non-negotiable; every negative abstains."""
    plan = _planner().plan(_document(url), text_sample=_text(fixture), phase="b")

    assert plan.family is None
    assert plan.state == "abstained"
    assert plan.abstain_reason == "family_undetected_text"
    assert plan.extractable is False


# ------------------------------------------------- MLT programme evidence (drained13i)


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        # A B.Sc. MLT syllabus table (semesters, credits, clinical hours).
        ("mlt_syllabus.txt", "curriculum"),
        # A programme catalogue cover ("ACADEMIC INFORMATION BOOKLET",
        # "Degrees and Programs in a Nutshell").
        ("mlt_academic_booklet.txt", "curriculum"),
    ],
)
def test_mlt_programme_evidence_classifies(fixture: str, expected: str) -> None:
    """Read MLT syllabus/booklet shapes are curriculum, not undetected.

    Measured 2026-12-17 (drained13i): B.Sc. allied-health syllabus tables and
    academic information booklets were converted, read and then abstained as
    ``family_undetected_text`` because the cover vocabulary was missing.
    """
    plan = _planner().plan(_document(NEUTRAL_URL), text_sample=_text(fixture), phase="b")

    assert plan.family == expected
    assert plan.family_source == "heuristic"
    assert plan.state == "linked"
    assert plan.abstain_reason is None


def test_hostel_rules_are_recorded_as_non_programme_evidence() -> None:
    """A non-programme document is an answer, not a family-detection failure."""
    plan = _planner().plan(
        _document("https://example.ac.in/files/Rules_Hostels_2026.pdf"),
        text_sample=_text("hostel_rules.txt"),
        phase="b",
    )

    assert plan.family is None
    assert plan.state == "abstained"
    assert plan.abstain_reason == "not_programme_evidence"
    assert plan.signals["non_programme_shape"] == "hostel_rules"
    assert plan.extractable is False


def test_non_programme_identity_is_read_from_the_cover_only() -> None:
    """A body mention does not make the document that shape."""
    sample = (
        f"{ENTITY}\n"
        + ("The accounts of the Institute are enclosed herewith and audited. " * 30)
        + "\nHOSTEL RULES\n1. Residents must carry their identity card.\n"
    )

    plan = _planner().plan(_document(NEUTRAL_URL), text_sample=sample, phase="b")

    assert plan.family is None
    assert plan.abstain_reason == "family_undetected_text"
    assert "non_programme_shape" not in plan.signals


def test_a_family_outranks_a_non_programme_mention() -> None:
    """The non-programme reason only applies when no family was found."""
    sample = _text("mlt_syllabus.txt") + "\nHOSTEL RULES\nResidents must carry an identity card.\n"

    plan = _planner().plan(_document(NEUTRAL_URL), text_sample=sample, phase="b")

    assert plan.family == "curriculum"
    assert plan.abstain_reason is None


# ------------------------------------------------- administrative document shapes
# Cover snippets taken from the documents measured in drained13aa (2026-12-18):
# acts, rules, notifications, forms, allotment lists, handbooks and contact
# pages that were read and re-read every cycle as ``family_undetected_text``.


@pytest.mark.parametrize(
    ("cover", "expected"),
    [
        (
            "THE CENTRAL UNIVERSITIES (AMENDMENT) ACT, 2022\n"
            "An Act further to amend the Central Universities Act, 2009.\n"
            "BE it enacted by Parliament in the Seventy-third Year of the Republic of India",
            "statutory_act",
        ),
        (
            "GOVERNMENT OF KERALA\nNOTIFICATION\n"
            "In exercise of the powers conferred by sub-section (1) of Section 68, "
            "the Government hereby makes the following rules, namely:-",
            "statutory_rules",
        ),
        (
            "GOVERNMENT OF ODISHA\nHEALTH & FAMILY WELFARE DEPARTMENT\nNOTIFICATION\n"
            "In exercise of the powers conferred by section 22 of the National Commission "
            "for Allied and Healthcare Professions Act, 2021",
            "government_notification",
        ),
        (
            "THE ASSAM GAZETTE\nEXTRAORDINARY\nPUBLISHED BY AUTHORITY",
            "gazette_notification",
        ),
        (
            "NATIONAL SPORTS UNIVERSITY\nApplication Form for Ph.D. Supervisor approval",
            "application_form",
        ),
        (
            "ATAL MEDICAL & RESEARCH UNIVERSITY, H.P.\nNOTICE\n"
            "Provisional Seat Allocation of BAMS/BHMS 3rd round counselling 2026",
            "seat_allocation",
        ),
        (
            "A Handbook on Basics of Cyber Hygiene for Higher Education Institutions\n"
            "University Grants Commission",
            "handbook",
        ),
        (
            "SRI CHANDRASEKHARENDRA SARASWATHI VISWA MAHAVIDYALAYA\n"
            "ENATHUR, KANCHIPURAM\nContact us :",
            "contact_page",
        ),
        (
            "AMRITA INSTITUTE OF MEDICAL SCIENCES, KOCHI\n"
            "ADMISSION CANCELLATION AND FEE REFUND POLICY 2026-2027",
            "admission_policy",
        ),
    ],
)
def test_administrative_document_shapes_are_not_programme_evidence(
    cover: str, expected: str
) -> None:
    """A statute, form or allotment list is an answer about the document."""
    plan = _planner().plan(_document(NEUTRAL_URL), text_sample=cover, phase="b")

    assert plan.family is None
    assert plan.state == "abstained"
    assert plan.abstain_reason == "not_programme_evidence"
    assert plan.signals["non_programme_shape"] == expected


def test_mlt_prospectus_with_a_contact_footer_still_gets_a_family() -> None:
    """A real programme document is decided by its family before any shape."""
    sample = _text("mlt_syllabus.txt") + "\nCONTACT US\nadmissions@example.ac.in\n"

    plan = _planner().plan(_document(NEUTRAL_URL), text_sample=sample, phase="b")

    assert plan.family == "curriculum"
    assert plan.abstain_reason is None
    assert "non_programme_shape" not in plan.signals


# ------------------------------------------------------------------ precedence


def test_registry_family_wins_over_annual_report_text() -> None:
    """Acceptance 4: new signals can never override a declared family."""
    plan = _planner().plan(
        _document("https://example.ac.in/sites/Annual-Report-2023-24.pdf"),
        source={"params": {"extraction_family": "fee_structure"}},
        text_sample=_text("annual_report.txt"),
        phase="b",
    )

    assert plan.family == "fee_structure"
    assert plan.family_source == "registry"
    assert plan.signals["declared"] == "fee_structure"


def test_text_evidence_outranks_the_filename_hint() -> None:
    """Precedence: text > structure. A misnamed file is decided by its text."""
    # Filename says "fee structure"; the document is an annual report.
    url = "https://example.ac.in/uploads/Fee-Structure-2025.pdf"
    hints = family_hints_from_structure(url=url, content_type="application/pdf")
    assert hints == ("fee_structure",)

    fee = next(
        item
        for item in score_families(url=url, text_sample=_text("annual_report.txt"))
        if item.family == "fee_structure"
    )
    # The URL token fires, but every text-derived fee channel is silent (the
    # annual report's "research centre" line vetoes the fee body).
    assert fee.signals["url"] == 1
    assert fee.signals["text"] == 0
    assert fee.signals["title"] == 0

    plan = _planner().plan(_document(url), text_sample=_text("annual_report.txt"), phase="b")
    assert plan.family == "accreditation"
    assert plan.family_source == "heuristic"


def test_phase_b_text_outranks_url_tokens_at_equal_scope() -> None:
    # URL says "placement"; the document is a fee structure (existing invariant).
    plan = _planner().plan(
        _document("https://example.ac.in/uploads/placement-circular.pdf"),
        text_sample=_text("fee_circular.txt"),
        phase="b",
    )

    assert plan.family == "fee_structure"


# ------------------------------------------------------ structure-hint fallback


def test_silent_text_with_annual_report_filename_links_accreditation() -> None:
    """The weakest tier: cover text silent, filename names the family."""
    # The sample has the institution name (for ER) but no family vocabulary.
    url = "https://example.ac.in/sites/Annual-Report-2023-24.pdf"
    sample = f"{ENTITY}\nThe accounts of the Institute are enclosed herewith."

    plan = _planner().plan(_document(url), text_sample=sample, phase="b")

    assert plan.family == "accreditation"
    assert plan.family_source == "heuristic"
    assert plan.signals["fallback"] == "structure_hint"
    assert plan.signals["structure_family"] == "accreditation"
    assert plan.state == "linked"


def test_phase_a_defers_instead_of_abstaining_on_a_single_hint() -> None:
    """A single filename hint is worth one T0 read: defer, never abstain."""
    url = "https://example.ac.in/sites/Annual-Report-2023-24.pdf"

    phase_a = _planner().plan(_document(url), phase="a")

    assert phase_a.family is None  # the hint never declares a family
    assert phase_a.state == "defer_for_text"
    assert phase_a.signals["structure_hint"] == "accreditation"


def test_two_structure_hints_are_a_refusal_not_a_guess() -> None:
    """A filename naming two families never classifies from structure."""
    url = "https://example.ac.in/uploads/prospectus-fee-structure-2025.pdf"
    sample = f"{ENTITY}\nThe accounts of the Institute are enclosed herewith."

    plan = _planner().plan(_document(url), text_sample=sample, phase="b")

    assert plan.family is None
    assert plan.state == "abstained"
    assert plan.abstain_reason == "family_undetected_text"
    assert len(plan.signals["structure_hints"]) == 2
    assert plan.signals["structure_hints_ambiguous"] == 1


def test_administrative_filename_never_gains_a_hint() -> None:
    for url in (
        "https://example.ac.in/tenders/Tender-Notice-2025.pdf",
        "https://example.ac.in/uploads/Convocation-Notice-2025.pdf",
        "https://example.ac.in/exam/Exam-Schedule-April-2025.pdf",
        "https://example.ac.in/main/Guidelines-Fee-for-recognition-of-Institution.pdf",
    ):
        assert family_hints_from_structure(url=url, content_type="application/pdf") == ()

        phase_b = _planner().plan(
            _document(url), text_sample=_text("noise_office_order.txt"), phase="b"
        )
        assert phase_b.family is None
        assert phase_b.state == "abstained"


def test_structure_hints_do_not_fire_for_non_documents() -> None:
    """An inventory payload or a nav page is not evidence, whatever its name."""
    assert (
        family_hints_from_structure(
            url="https://example.ac.in/reports/Annual-Report-2024.xlsx",
            content_type="application/vnd.ms-excel",
        )
        == ()
    )
    assert (
        family_hints_from_structure(
            url="https://example.ac.in/news/annual-report-2024",
            content_type="text/html",
        )
        == ()
    )


# ------------------------------------------------------- ambiguity is a refusal


def test_planner_returns_needs_review_for_an_ambiguous_family() -> None:
    text = "tuition fee per annum as approved\nsanctioned intake number of seats as notified"

    plan = _planner().plan(_document(), text_sample=text, phase="b")

    assert plan.family is None
    assert plan.state == "needs_review"
    assert plan.abstain_reason == "ambiguous_family"


def test_ambiguous_family_is_stable_across_signal_channels() -> None:
    """Acceptance 3: the margin refusal holds whichever channels tie."""
    # URL-level tie (the original pinned case).
    family, _, _, reason = detect_family(url="https://example.ac.in/naac-accredit-placement-career")
    assert (family, reason) == (None, "ambiguous_family")

    # Text-level tie with richer channels.
    text = "tuition fee per annum as approved\nsanctioned intake number of seats as notified"
    family, _, _, reason = detect_family(url=NEUTRAL_URL, text_sample=text)
    assert (family, reason) == (None, "ambiguous_family")


# ------------------------------------------------------------- explainability


def test_every_decision_records_which_signals_fired() -> None:
    """Acceptance 3: signals name the channels and their counts, every time."""
    text = _text("annual_report.txt")
    family, confidence, signals, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "accreditation"
    for channel in ("url", "anchor", "text", "heading", "recurring", "title"):
        assert channel in signals
    assert signals["heading"] >= 1
    assert signals["title"] >= 1
    assert 0.0 < confidence <= 1.0
    assert sum(signals.values()) > 0


def test_runner_up_is_recorded_for_auditability() -> None:
    text = _text("nirf_submission.txt")
    _family, _, signals, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert signals["runner_up_family_score"] >= 0  # the audit trail keeps the runner-up


# ------------------------------------------------------- W8 outline headings


def test_outline_headings_feed_the_heading_and_title_channels() -> None:
    """W8: the persisted tree's titles are classification signals."""
    # A sample whose bounded T0 window missed the cover line: the tree still
    # carries "Annual Report 2023-24" as its first heading.
    sample = "Audit observations follow the report body.\n" + ("Numbers 12345 appear.\n" * 10)
    without_tree = detect_family(url=NEUTRAL_URL, text_sample=sample)
    with_tree = detect_family(
        url=NEUTRAL_URL,
        text_sample=sample,
        outline_headings=("Annual Report 2023-24", "IQAC", "5. PLACEMENTS"),
    )

    assert without_tree[0] is None  # the sample alone cannot classify
    assert with_tree[0] == "accreditation"
    assert with_tree[2]["title_decisive"] == 1  # the tree's cover line decides


def test_outline_headings_absent_keeps_behaviour_byte_identical() -> None:
    """Precedence is unchanged: no tree, no difference."""
    text = _text("annual_report.txt")
    baseline = score_families(url=NEUTRAL_URL, text_sample=text)
    explicit_none = score_families(url=NEUTRAL_URL, text_sample=text, outline_headings=None)
    assert [(item.family, item.score, item.signals) for item in baseline] == [
        (item.family, item.score, item.signals) for item in explicit_none
    ]


def test_tree_cover_that_names_no_family_leaves_the_sample_in_charge() -> None:
    """A tree cover that names no family leaves the sample cover rules as-is."""
    text = _text("annual_report.txt")
    family, confidence, signals, reason = detect_family(
        url=NEUTRAL_URL,
        text_sample=text,
        outline_headings=("Appendix of Tables",),
    )
    baseline = detect_family(url=NEUTRAL_URL, text_sample=text)
    assert (family, confidence, reason) == (baseline[0], baseline[1], baseline[3])
    assert signals["title"] >= 1  # the sample-derived title decided
