"""Document-shape gates: navigation pages and MLT relevance (offline).

The measured problem (run 48a23a0a…): three of five extracted documents were
irrelevant. An HTML menu page was planned as an exam notification because its
menu repeated "examination"; a surgical syllabus and a board-of-studies member
list were planned as MLT evidence because a keyword matched without context.
These tests pin the three gates that answer those shapes: a menu is navigation,
one keyword is not a family, and an unrelated document is not MLT evidence.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from test_orchestrate_support import MemoryDocuments

from fmd.db.repositories import DocumentUpsert
from fmd.er import EntityCandidate, ERConfig
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.plan import PlanStage
from fmd.plan import (
    DEFAULT_RULES,
    DocumentPlanner,
    FamilyRule,
    PlanRules,
    SignalWeights,
    detect_family,
    navigation_verdict,
    relevance_verdict,
)
from fmd.plan.gates import (
    DEFAULT_HEALTH_INSTITUTION_TOKENS,
    DEFAULT_INSTITUTION_LEVEL_FAMILIES,
    DEFAULT_MLT_RELEVANCE_PROGRAMME_TOKENS,
    DEFAULT_MLT_RELEVANCE_SUBJECT_TOKENS,
    MLT_RELEVANCE_AMBIGUOUS,
    NavigationThresholds,
    ProgrammeEvidence,
    RelevanceRules,
    mlt_programme_verdict,
)
from fmd.plan.vocabulary import _normalised_chars, normalise, source_offset

FIXTURES = Path(__file__).parent / "fixtures" / "plan"
ENTITY_NAME = "Demo Institute of Health Sciences"


def _config() -> ERConfig:
    return ERConfig.from_mapping(
        {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
    )


def _planner(*, candidates: list[EntityCandidate] | None = None) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: list(candidates or []),
        er_config=_config(),
    )


def _document(url: str = "https://example.ac.in/uploads/doc.pdf") -> SimpleNamespace:
    return SimpleNamespace(id=1, url=url, source_id=None, extraction_family=None, entity_id=None)


#: A university menu page as text extraction sees it: a long run of short labels
#: with no prose and no data rows. "Examination" recurs exactly as it did on the
#: page that was planned as an exam notification.
MENU_PAGE = "\n".join(
    [
        "Affiliated Colleges",
        "Home",
        "About Us",
        "Administration",
        "Chancellor",
        "Vice-Chancellor",
        "Registrar",
        "Controller of Examinations",
        "Examination Committee",
        "Examination",
        "Examinations",
        "Examination Portal",
        "Examination Results",
        "Examination Schedule",
        "Examination Fee",
        "Examination Guidelines",
        "Examination Form",
        "Examination Hall Ticket",
        "Examination Notification",
        "Examination Registration",
        "Examination Contact",
        "Academics",
        "Faculties",
        "Medicine",
        "Nursing",
        "Physiotherapy",
        "Paramedical Sciences",
        "Admissions",
        "Courses",
        "Fellowships",
        "Research",
        "Contact Us",
        "YouTube",
        "Instagram",
        "LinkedIn",
        "Twitter",
    ]
    * 2
)

#: A board-of-studies member list: a real document with names, degrees, phone
#: numbers and e-mail addresses. It is not a menu, and it is not MLT evidence.
BOARD_OF_STUDIES = """\
21. BOARD OF STUDIES FOR PG AHS COURSES
 FOR THE PERIOD FROM 26.08.2025 TO 25.08.2028
S.NoName & CollegePosition
1.Dr. Jaya M.Sc (Speech & Hearing), Ph.D.,
Course Co -Ordinator,
Madras Medical College,
Chennai -600 003.
Mobile No : 9445326014
E mail : vjayashree70@gmail.com
CHAIRMAN
2.Dr. Timothy Peace S, M.Sc (Physics), Ph.D.,
Co -Ordinator
Christian Medical College,
Vellore -632 002.
Mobile No :9843982384
E mail : timothy@cmcvellore.ac.in
MEMBER
3Dr. V. Smitha Ruckmani, M.Phil
Associate Professor
Department of Clinical Psychology,
Institute of Mental Health,
Kilpauk,
Chennai - 600 010.
Mobil No: 9840971945
E mail : cpdeptimh@gmail.com
MEMBER
4.Dr. Hemalatha K, MD.,
MEMBER
Deputy Director/Associate Professor,
King Institute of Preventive Medicine &
Research,
Guindy,Chennai - 600 032.
Mobile No: 8825960349
E mail: kingsdpt@gmail.com
5Mr. Karthikeyan S, M.Sc. M.Phil (Clnical
 Psychology), Ph.D.,
Associate Professor & HOD,
MEMBER
National Institute for Empowerment of Persons
with Multiple Disabilities(NIEPMD),
East Coast Road, Muttukadu,
KovalamPost,
Chennai -603 112.
Mobile No: 6383579802
E mail :s.karthikeyan@niepmd.tn.nic.in
 Dr. K. NARAYANASAMY
 VICE-CHANCELLOR
"""

#: A fellowship syllabus for joint-replacement surgery: prose, bullet lists and
#: "replacement" everywhere. It is a document, not a menu, and it says nothing
#: about an MLT programme.
ARTHROPLASTY = """\
FELLOWSHIP IN ARTHROPLASTY
(TRAINING SCHEDULE AND SYLLABUS)
Duration of Fellowship : 1yr
Eligibility : MS (Ortho) / DNB (Ortho)
Objectives
To develop a systemic approach to the patients' problem and decision
making skills in management.
To develop and sharpen skills in examination and assessment of patients with
arthritis and related problems requiring joint replacement surgery.
To attain basic surgical skills and techniques in arthroplasty.
To obtain experience in scientific data collection, analysis interpretation,
publication and surgical audit.
Schedule:
•General OPD postings. – 1 Months.
•Ward & Theatre postings. – 6 Months (3 Days/Week).
OPD,Pre op planning and post op follow up, assessment & documentation
– 6 Months (3 Days/Week).
•Research postings. – 1 Months.
•Peripheral postings. – 3 Months.
Surgical training:
•Assisting arthroplasty surgeries :
•Hip arthroplasty :
•Hemi arthroplasty.
•Total hip arthroplasty – Cemented and Uncemented.
•Resurfacing arthroplasty.
•Revision hip replacement.
•Knee arthroplasty :
•Primary total knee arthroplasty.
•Revision knee arthroplasty.
•Shoulder arthroplasty :
•Total shoulder arthroplasty.
•Reverse shoulder arthroplasty.
•Total elbow arthroplasty.
"""

#: The same document shape, but about the programme this product inventories.
MLT_PLACEMENT = """\
Demo Institute of Health Sciences
B.Sc. Medical Laboratory Technology
Placement Report 2024-25
Eligible students: 120
Students placed: 96
Placement rate: 80%
Median salary: INR 420000 per annum
Internships are included in the placement count.
"""


# ------------------------------------------------------------------ navigation


def test_menu_page_is_navigation() -> None:
    verdict = navigation_verdict(MENU_PAGE)

    assert verdict.is_navigation is True
    assert verdict.signals["navigation"] == 1
    assert verdict.signals["navigation_label_ratio"] >= 0.7


def test_member_list_is_not_navigation() -> None:
    # Short lines, but the rows carry numbers (phones, pins, degrees): a list.
    verdict = navigation_verdict(BOARD_OF_STUDIES)

    assert verdict.is_navigation is False
    assert verdict.signals["navigation_data_ratio"] > 0.3


def test_prose_syllabus_is_not_navigation() -> None:
    assert navigation_verdict(ARTHROPLASTY).is_navigation is False


def test_short_sample_is_never_judged_navigation() -> None:
    assert navigation_verdict("Home\nAbout Us\nContact").is_navigation is False


def test_navigation_thresholds_are_configurable() -> None:
    sample = "Home\nAbout Us\nContact\nExamination\nResults"
    relaxed = NavigationThresholds(min_lines=3, min_label_ratio=0.9, max_prose_ratio=0.0)

    assert navigation_verdict(sample).is_navigation is False
    assert navigation_verdict(sample, relaxed).is_navigation is True


def test_menu_page_is_not_applicable_even_with_a_family_hint() -> None:
    plan = _planner().plan(
        _document("https://example.ac.in/affiliated-colleges/"),
        family_hint="exam_notification",
        text_sample=MENU_PAGE,
        phase="b",
    )

    assert plan.state == "not_applicable"
    assert plan.role == "navigation"
    assert plan.family is None
    assert plan.abstain_reason is None  # an answer, not an abstention


def test_menu_page_overrides_a_registry_declared_family() -> None:
    plan = _planner().plan(
        _document("https://example.ac.in/affiliated-colleges/"),
        source={"params": {"extraction_family": "exam_notification"}},
        text_sample=MENU_PAGE,
        phase="b",
    )

    assert plan.state == "not_applicable"
    assert plan.role == "navigation"


def test_menu_page_role_is_persisted_by_the_plan_stage() -> None:
    documents = MemoryDocuments()
    row = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/affiliated-colleges/",
            domain="example.ac.in",
            plan_state="planned",
            plan_reason="defer_for_text",
        )
    )

    class _Snapshots:
        def list_without_extraction(self, tool_version=None, limit=100):
            return [
                SimpleNamespace(id=1, document_id=row.id, sha256="a" * 64, content_type="text/html")
            ]

    class _Store:
        def get(self, sha: str) -> bytes:
            return MENU_PAGE.encode()

    stage = PlanStage(
        planner=_planner(),
        documents=documents,
        snapshots=_Snapshots(),
        store=_Store(),
        acquire=lambda data, *, content_type=None, policy=None, snapshot_sha256=None: (
            SimpleNamespace(text=data.decode(), page_map=[object()])
        ),
    )
    stage.run(summary=RunSummary(run_id="nav", stage="extract", started_at=utcnow()))

    stored = documents.get(row.id)
    assert stored.role == "navigation"  # the plan's role, not the stored one
    assert stored.plan_state == "not_applicable"


# ----------------------------------------------------------- independent signals


def _single_rule(**channels: tuple[str, ...]) -> PlanRules:
    return PlanRules(
        families=(FamilyRule(family="custom_family", **channels),),
        weights=SignalWeights(min_score=0.2),
    )


def test_one_keyword_is_not_a_family() -> None:
    rules = _single_rule(text_tokens=("placement",))

    family, _, signals, reason = detect_family(
        text_sample="This chapter discusses implant placement techniques.",
        rules=rules,
    )

    assert family is None
    assert reason == "ambiguous_family"
    assert signals["required_independent_signals"] == 2


def test_the_same_token_through_two_channels_is_one_signal() -> None:
    rules = _single_rule(
        url_tokens=("placement",), anchor_tokens=("placement",), text_tokens=("placement",)
    )

    family, _, signals, reason = detect_family(
        url="https://example.ac.in/placement/",
        anchor_text="Placement report",
        text_sample="Placement details follow.",
        rules=rules,
    )

    assert family is None
    assert signals["independent_tokens"] == 1
    assert reason == "ambiguous_family"


def test_two_distinct_tokens_declare_the_family() -> None:
    rules = _single_rule(url_tokens=("placement", "career"))

    family, _, signals, reason = detect_family(
        url="https://example.ac.in/placement-career/", rules=rules
    )

    assert family == "custom_family"
    assert signals["independent_tokens"] == 2
    assert reason is None


# --------------------------------------------------------------- MLT relevance


def _relevance_planner(*, enabled: bool, programme_evidence=None) -> DocumentPlanner:
    planner = DocumentPlanner(
        candidates_provider=lambda: [],
        er_config=_config(),
        programme_evidence=programme_evidence,
    )
    planner.thresholds = replace(
        planner.thresholds,
        relevance=RelevanceRules(enabled=enabled),
    )
    return planner


def test_relevance_verdict_matches_programme_vocabulary() -> None:
    verdict = relevance_verdict("B.Sc. Medical Laboratory Technology (MLT)")

    assert verdict.relevant is True
    assert "medical laboratory" in verdict.hits
    assert verdict.signal_class == "programme"
    assert verdict.ambiguous is False


def test_relevance_vocabulary_is_configurable() -> None:
    rules = RelevanceRules.from_mapping(
        {
            "enabled": True,
            "programme_tokens": ["arthroplasty"],
            "subject_tokens": ["microbiology"],
            "min_hits": 1,
        }
    )

    verdict = relevance_verdict(ARTHROPLASTY, rules)

    assert verdict.enabled is True
    assert verdict.relevant is True
    assert verdict.hits == ("arthroplasty",)


def test_min_hits_counts_programme_tokens_not_subjects() -> None:
    rules = RelevanceRules.from_mapping(
        {
            "enabled": True,
            "programme_tokens": ["mlt"],
            "subject_tokens": ["microbiology"],
            "min_hits": 2,
        }
    )

    verdict = relevance_verdict("MLT microbiology", rules)

    assert verdict.hits == ("mlt",)
    assert verdict.subject_hits == ("microbiology",)
    assert verdict.relevant is False


#: A botany PhD syllabus as text extraction sees it: it teaches the subjects an
#: MLT course also teaches, but it names no MLT programme (drained9 doc 117:
#: microbiology 6, biochemistry 9, pathology 5, medical laboratory 0).
BOTANY_PHD_SYLLABUS = """\
Ph.D. BOTANY
Syllabus 2024
Paper I: Research Methodology
Paper II: Microbiology and Plant Pathology
Unit 1: Microbiology - 6 credits
Unit 2: Biochemistry - 9 credits
Unit 3: Plant Pathology - 5 credits
Unit 4: Plant Anatomy and Taxonomy
"""

#: A generic microbiology syllabus: subject vocabulary only, no programme name.
MICROBIOLOGY_SYLLABUS = """\
M.Sc. MICROBIOLOGY
Semester I
Paper 1: General Microbiology
Paper 2: Biochemistry
Paper 3: Pathology and Immunology
"""

#: The programme this product inventories, with the same subject words.
MLT_SYLLABUS = """\
B.Sc. Medical Laboratory Technology
Syllabus 2024-25
Paper I: Clinical Biochemistry
Paper II: Haematology and Blood Bank
Paper III: Microbiology and Pathology
"""


def test_mlt_syllabus_is_relevant() -> None:
    verdict = relevance_verdict(MLT_SYLLABUS)

    assert verdict.relevant is True
    assert "medical laboratory" in verdict.hits


def test_botany_phd_syllabus_is_not_relevant() -> None:
    """Shared subjects do not make a botany syllabus MLT evidence."""
    verdict = relevance_verdict(BOTANY_PHD_SYLLABUS)

    assert verdict.relevant is False
    assert verdict.hits == ()
    assert "microbiology" in verdict.subject_hits
    assert "biochemistry" in verdict.subject_hits
    # Ambiguous, not irrelevant: review may decide, extraction may not.
    assert verdict.ambiguous is True


def test_generic_microbiology_document_is_not_relevant() -> None:
    verdict = relevance_verdict(MICROBIOLOGY_SYLLABUS)

    assert verdict.relevant is False
    assert verdict.hits == ()
    assert "microbiology" in verdict.subject_hits
    assert verdict.ambiguous is True


def test_subject_only_document_is_parked_for_review_and_records_the_subject_signal() -> None:
    plan = _relevance_planner(enabled=True).plan(
        _document(),
        family_hint="curriculum",
        entity_id_hint=1,
        text_sample=BOTANY_PHD_SYLLABUS,
        phase="b",
    )

    # Not a terminal abstain: an MLT-adjacent subject without a programme token,
    # institution-level family or health institution is a question for review.
    assert plan.state == "needs_review"
    assert plan.abstain_reason == MLT_RELEVANCE_AMBIGUOUS
    assert plan.signals["relevance_hits"] == 0
    assert plan.signals["relevance_subject_hits"] >= 1
    assert plan.signals["relevance_ambiguous"] == 1


def test_institution_level_family_admits_a_subject_only_document() -> None:
    """A NAAC/UGC result never prints "MLT"; a subject term is enough there."""
    verdict = relevance_verdict(BOTANY_PHD_SYLLABUS, family="accreditation")

    assert verdict.relevant is True
    assert verdict.signal_class == "subject"
    assert verdict.hits == ()
    assert "microbiology" in verdict.subject_hits


def test_programme_family_keeps_the_strict_programme_token_gate() -> None:
    """Curriculum/seat-matrix documents still need an MLT programme token."""
    for family in ("curriculum", "seat_matrix"):
        verdict = relevance_verdict(BOTANY_PHD_SYLLABUS, family=family)
        assert verdict.relevant is False, family
        assert verdict.signal_class is None, family
        assert verdict.ambiguous is True, family


#: A NAAC result/grade sheet: institution-level, no MLT and no subject terms.
NAAC_RESULT_TEXT = """\
National Assessment and Accreditation Council
Certificate of Accreditation
Grade A++ CGPA 3.51
Peer Team Report
"""


def test_naac_result_of_a_health_institution_is_admitted() -> None:
    verdict = relevance_verdict(
        NAAC_RESULT_TEXT, institution_name="Rajasthan University of Health Sciences"
    )

    assert verdict.relevant is True
    assert verdict.signal_class == "institution"
    assert verdict.hits == ()
    assert "health" in verdict.institution_hits


#: RUHS Ordinance 80: paramedical/allied-health vocabulary, no MLT token.
RUHS_ORDINANCE = """\
RUHS Ordinance 80
Regulations for the Paramedical and Allied Health courses
Consent of affiliation for paramedical institutions
"""


def test_ruhs_ordinance_with_paramedical_is_admitted() -> None:
    verdict = relevance_verdict(
        RUHS_ORDINANCE,
        family="curriculum",
        institution_name="Rajasthan University of Health Sciences",
    )

    assert verdict.relevant is True
    assert verdict.signal_class == "subject"
    assert verdict.hits == ()
    assert "paramedical" in verdict.subject_hits


def test_naac_result_from_a_health_institution_is_planned() -> None:
    planner = _relevance_planner(
        enabled=True,
        programme_evidence=lambda _entity_id: ProgrammeEvidence(
            institution_name="Rajasthan University of Health Sciences"
        ),
    )

    plan = planner.plan(
        _document(),
        family_hint="accreditation",
        entity_id_hint=1,
        text_sample=NAAC_RESULT_TEXT,
        phase="b",
    )

    assert plan.state == "linked"
    assert plan.abstain_reason is None
    assert plan.signals["relevance_signal_class"] == "institution"
    assert plan.signals["relevance_institution_terms"] == ["health"]


def test_mlt_document_is_unchanged_by_the_institution_exception() -> None:
    verdict = relevance_verdict(MLT_SYLLABUS, family="accreditation")

    assert verdict.relevant is True
    assert verdict.signal_class == "programme"
    assert verdict.ambiguous is False
    assert "medical laboratory" in verdict.hits


def test_unrelated_document_abstains_with_a_recorded_reason() -> None:
    plan = _relevance_planner(enabled=True).plan(
        _document("https://example.ac.in/uploads/arthroplasty.pdf"),
        family_hint="placement_report",
        entity_id_hint=1,
        text_sample=ARTHROPLASTY,
        phase="b",
    )

    assert plan.state == "abstained"
    assert plan.abstain_reason == "not_mlt_relevant"
    assert plan.confidence == 0.0
    assert plan.signals["relevance_hits"] == 0


def test_mlt_document_passes_the_relevance_gate() -> None:
    plan = _relevance_planner(enabled=True).plan(
        _document(),
        family_hint="placement_report",
        entity_id_hint=1,
        text_sample=MLT_PLACEMENT,
        phase="b",
    )

    assert plan.state == "linked"
    assert plan.abstain_reason is None
    assert plan.signals["relevance_hits"] >= 1


def test_relevance_gate_is_optional() -> None:
    plan = _relevance_planner(enabled=False).plan(
        _document("https://example.ac.in/uploads/arthroplasty.pdf"),
        family_hint="placement_report",
        entity_id_hint=1,
        text_sample=ARTHROPLASTY,
        phase="b",
    )

    assert plan.abstain_reason != "not_mlt_relevant"
    assert "relevance_enabled" not in plan.signals


def test_relevance_gate_does_not_override_an_undetected_family() -> None:
    plan = _relevance_planner(enabled=True).plan(
        _document(), text_sample=BOARD_OF_STUDIES, phase="b"
    )

    assert plan.abstain_reason == "family_undetected_text"


#: Filler that carries no programme vocabulary, longer than the 4,000-char
#: family sample window; the MLT word sits past it.
_DEEP_MLT_TEXT = ("General institutional policy paragraph without programme words.\n" * 200)[
    :5000
] + "\nB.Sc. Medical Laboratory Technology\n"


def _prospectus_with_mlt_at(offset: int) -> str:
    """An admission-fee prospectus whose first MLT token starts exactly at ``offset``.

    The shape that was dropped (drained10 doc 471): a long fee table of
    unrelated programmes, with the M.L.T. row far past any prefix window.
    """
    head = "HNBGU Admission Prospectus 2026-27\nFee structure\n"
    row = "B.A. History 1200\nB.Sc. Botany 1500\n"
    filler = (row * (offset // len(row) + 1))[: offset - len(head) - 1]
    text = head + filler + " " + "M.L.T. 4500\nM.Sc. (MLT) 6000\n"
    assert text.index("M.L.T.") == offset
    return text


def test_relevance_reads_past_the_family_sample_window() -> None:
    plan = _relevance_planner(enabled=True).plan(
        _document(),
        family_hint="placement_report",
        entity_id_hint=1,
        text_sample=_DEEP_MLT_TEXT,
        phase="b",
    )

    # Family detection still reads the cover (4,000 chars), but the relevance
    # gate must see the programme name deeper in the body.
    assert plan.abstain_reason != "not_mlt_relevant"
    assert plan.signals["relevance_hits"] >= 1


def test_programme_token_far_past_the_old_prefix_window_is_relevant() -> None:
    """Doc-471 shape: first MLT token at 35,473 of ~287k chars is still a hit."""
    text = _prospectus_with_mlt_at(35_473)

    verdict = relevance_verdict(text)

    assert verdict.relevant is True
    assert "mlt" in verdict.hits
    assert verdict.first_hit_offset == 35_473


def test_relevance_gate_reads_the_whole_supplied_text_and_records_the_offset() -> None:
    head = "Placement Report 2024-25\n"
    line = "General institutional policy paragraph without programme words.\n"
    filler = (line * (35_473 // len(line) + 1))[: 35_473 - len(head) - 1]
    text = head + filler + " " + "M.L.T. students placed\n"
    assert text.index("M.L.T.") == 35_473

    plan = _relevance_planner(enabled=True).plan(
        _document(),
        family_hint="placement_report",
        entity_id_hint=1,
        text_sample=text,
        phase="b",
    )

    assert plan.abstain_reason != "not_mlt_relevant"
    assert plan.signals["relevance_first_hit_offset"] == 35_473


#: The RUHS exam-notice shape (drained10 docs 2-5): a real notice for the
#: "Nursing, Pharmacy, Physiotherapy and Paramedical Faculty". Its only
#: relevance word is the faculty name; that is not an MLT programme.
PARAMEDICAL_FACULTY_NOTICE = """\
RUHS EXAMINATION NOTICE
Examinations for Nursing, Pharmacy, Physiotherapy and Paramedical Faculty
All candidates of the paramedical faculty must carry their admit card.
Examination centre: RUHS College Campus, Jaipur
Reporting time: 9:00 AM
"""


def test_paramedical_faculty_notice_is_not_relevant() -> None:
    verdict = relevance_verdict(PARAMEDICAL_FACULTY_NOTICE)

    assert verdict.relevant is False
    assert verdict.hits == ()
    assert "paramedical" in verdict.subject_hits


def test_devanagari_paramedical_alone_is_not_relevant() -> None:
    verdict = relevance_verdict("पैरामेडिकल संकाय परीक्षा सूचना")

    assert verdict.relevant is False
    assert verdict.hits == ()
    assert "पैरामेडिकल" in verdict.subject_hits


def test_source_offset_maps_a_normalised_hit_back_to_the_text() -> None:
    text = "  Cover\n\nM.L.T. -- seat   matrix\n"
    position = normalise(text).index("mlt")

    assert source_offset(text, position) == text.index("M.L.T.")


@pytest.mark.parametrize(
    "value",
    [
        "  M.L.T.  ",
        "B.Sc. (M.L.T.)\nSeat-Matrix",
        "पैरामेडिकल   मेडिकल लेबोरेटरी",
        "a_b - c\t\td",
        "",
    ],
)
def test_normalised_chars_reproduce_normalise(value: str) -> None:
    """The offset walker and the fast normaliser must agree, or offsets lie."""
    assert "".join(char for char, _ in _normalised_chars(value)) == normalise(value)


def test_default_rules_keep_the_two_signal_floor() -> None:
    assert DEFAULT_RULES.weights.min_independent_signals == 2


# ------------------------------------------------- Devanagari + dotted vocabulary
# Measured on the fresh53 corpus: the relevance gate accepted "B.Sc. MLT" and
# "DMLT" but silently rejected every Devanagari form, though T2 OCR recognises
# Devanagari. A Hindi syllabus/seat matrix is the same evidence as its English
# counterpart.

DEVANAGARI_MLT_FORMS = (
    "मेडिकल लेबोरेटरी टेक्नोलॉजी",
    "एम.एल.टी.",
    "बी.एससी. एमएलटी",
    "डीएमएलटी",
    "मेडिकल लैब टेक्नोलॉजी",
    "मेडिकल लेबोरेटरी साइंस",
)


@pytest.mark.parametrize("form", DEVANAGARI_MLT_FORMS)
def test_devanagari_mlt_forms_are_relevant(form: str) -> None:
    verdict = relevance_verdict(form)

    assert verdict.relevant is True, form
    assert verdict.hits


@pytest.mark.parametrize("form", ["M.L.T.", "B.Sc. (M.L.T.)", "Lab Technology"])
def test_dotted_acronyms_and_bare_lab_technology_match(form: str) -> None:
    assert relevance_verdict(form).relevant is True


@pytest.mark.parametrize("form", ["B.MLS", "BMLS"])
def test_bmls_acronym_is_relevant(form: str) -> None:
    """``B.MLS`` normalises to ``bmls``; the left boundary keeps ``mls`` from firing inside it."""
    verdict = relevance_verdict(form)

    assert verdict.relevant is True, form
    assert "bmls" in verdict.hits


def test_bmls_vocabulary_does_not_make_an_unrelated_document_relevant() -> None:
    assert relevance_verdict(ARTHROPLASTY).relevant is False


#: A Hindi administrative document: real words, no MLT signal. It deliberately
#: contains "स्नातक" (graduate) and "परीक्षा" (examination): neither is relevance
#: vocabulary, because either alone would match almost every Hindi document.
HINDI_LEAVE_POLICY = """\
कर्मचारी अवकाश नीति
सभी स्थायी कर्मचारियों को वर्ष में तीस दिन का अवकाश मिलेगा।
स्नातक स्तर के पदों पर नियुक्ति हेतु आवेदन पत्र कार्यालय में जमा करें।
अवकाश की स्वीकृति विभागाध्यक्ष द्वारा दी जाएगी।
"""


def test_hindi_non_mlt_document_is_not_relevant() -> None:
    verdict = relevance_verdict(HINDI_LEAVE_POLICY)

    assert verdict.relevant is False
    assert verdict.hits == ()


def test_devanagari_mlt_document_passes_the_relevance_gate() -> None:
    plan = _relevance_planner(enabled=True).plan(
        _document(),
        family_hint="curriculum",
        entity_id_hint=1,
        text_sample="बी.एससी. एमएलटी\nपाठ्यक्रम विवरण\n",
        phase="b",
    )

    assert plan.state == "linked"
    assert plan.signals["relevance_hits"] >= 1


def test_devanagari_programme_name_is_programme_evidence() -> None:
    verdict = mlt_programme_verdict(ProgrammeEvidence(programme_names=("बी.एससी. एमएलटी",)))

    assert verdict.has_mlt is True
    assert "name:एमएलटी" in verdict.hits


def test_committed_plan_config_lists_the_default_vocabulary(config_dir: Path) -> None:
    """config/plan.yaml is the registry copy of the default vocabulary: no drift."""
    plan = yaml.safe_load((config_dir / "plan.yaml").read_text(encoding="utf-8"))
    relevance = plan["phase_b"]["relevance"]

    assert tuple(relevance["programme_tokens"]) == DEFAULT_MLT_RELEVANCE_PROGRAMME_TOKENS
    assert tuple(relevance["subject_tokens"]) == DEFAULT_MLT_RELEVANCE_SUBJECT_TOKENS
    assert tuple(relevance["institution_families"]) == DEFAULT_INSTITUTION_LEVEL_FAMILIES
    assert tuple(relevance["institution_tokens"]) == DEFAULT_HEALTH_INSTITUTION_TOKENS
    # No prefix window: the gate reads the whole supplied text.
    assert "sample_chars" not in relevance
