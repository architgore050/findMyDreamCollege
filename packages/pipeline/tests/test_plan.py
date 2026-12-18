"""Planner unit tests: family detection, entity linking, abstention codes.

Offline and deterministic: fixture text only, a fixed candidate universe, the
deterministic blocking backend and embeddings disabled.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from fmd.db.repositories import DocumentUpsert
from fmd.er import Alias, EntityCandidate, ERConfig
from fmd.extract.schemas import FAMILIES
from fmd.plan import DocumentPlan, DocumentPlanner, detect_family
from fmd.plan.rules import DEFAULT_RULES, PlanRules, SignalWeights, normalise, score_families

FIXTURES = Path(__file__).parent / "fixtures" / "plan"
NEUTRAL_URL = "https://example.ac.in/notice-2025"
ENTITY_NAME = "Demo Institute of Health Sciences"


def _config() -> ERConfig:
    return ERConfig.from_mapping(
        {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
    )


def _document(url: str = NEUTRAL_URL, *, domain: str = "example.ac.in") -> DocumentUpsert:
    return DocumentUpsert(url=url, domain=domain)


def _planner(
    candidates: list[EntityCandidate] | None = None, *, plan_config: object | None = None
) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: list(candidates or []),
        er_config=_config(),
        plan_config=plan_config,
    )


def _plan_config(*, text_sample_chars: int = 4000) -> object:
    """The plan.yaml shape the planner reads (cover sample; relevance is full-text)."""
    from types import SimpleNamespace

    return SimpleNamespace(
        phase_a=SimpleNamespace(min_score=0.5, margin=0.1, acquire_floor=0.15),
        phase_b=SimpleNamespace(
            text_sample_chars=text_sample_chars,
            max_headings=8,
            min_score=0.5,
            margin=0.1,
            relevance={"enabled": True},
        ),
    )


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("placement_report.txt", "placement_report"),
        ("fee_structure.txt", "fee_structure"),
        ("seat_matrix.txt", "seat_matrix"),
        ("accreditation.txt", "accreditation"),
        ("curriculum.txt", "curriculum"),
        ("exam_notification.txt", "exam_notification"),
    ],
)
def test_family_detection_on_fixtures(fixture: str, expected: str) -> None:
    text = (FIXTURES / fixture).read_text(encoding="utf-8")

    family, confidence, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == expected
    assert reason is None
    assert 0.0 < confidence <= 1.0
    assert sum(signals.values()) > 0


def test_detection_abstains_when_no_signal_fires() -> None:
    family, confidence, signals, reason = detect_family(url=NEUTRAL_URL, text_sample="hello")

    assert family is None
    assert confidence == 0.0
    assert signals == {}
    assert reason == "family_undetected"


def test_detection_abstains_on_a_tie() -> None:
    # Two configured families score identically; picking either would be a guess.
    family, _, _, reason = detect_family(url="https://example.ac.in/naac-accredit-placement-career")

    assert family is None
    assert reason == "ambiguous_family"


# --- W5 family coverage: signal channels (2026-11-19) -------------------------
# The 83-abstained measurement (135 snapshots) was dominated by annual reports,
# prospectuses and NIRF submissions whose text vocabulary never scored. The
# channels below are the new evidence: heading-shaped lines, the cover-title
# line, and tokens that recur across the sample.


def test_heading_and_title_channels_are_recorded() -> None:
    text = (FIXTURES / "annual_report.txt").read_text(encoding="utf-8")

    family, confidence, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "accreditation"
    assert reason is None
    assert signals["heading"] >= 1  # "Annual Report 2023-24" is heading-shaped
    assert signals["title"] >= 1  # the cover names the document type
    assert signals["title_decisive"] == 1  # cover identity decides the document
    assert confidence > 0


def test_recurring_channel_fires_on_repetition() -> None:
    text = "\n".join(
        ["Fee particulars of the B.Sc. MLT programme are:", "Tuition fee: Rs. 95000"]
        + [f"Special fee {n}: Rs. {n}000" for n in range(1, 5)]
    )

    _, _, signals, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert signals["recurring"] >= 1  # "fee"/"fees" occur far beyond recurring_min


def test_recurring_channel_does_not_count_single_mentions() -> None:
    # A single "fee" mention is not a fee structure: below recurring_min.
    text = "The prospectus explains that one special fee is charged at admission."

    _, _, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert signals.get("recurring", 0) == 0
    assert reason == "family_undetected"


def test_secondary_hint_marks_placement_sections_in_an_annual_report() -> None:
    text = (FIXTURES / "annual_report.txt").read_text(encoding="utf-8")

    family, _, signals, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "accreditation"
    assert signals["secondary_hint"] == 1
    assert signals["secondary_hint_family_score"] > 0


def test_annual_report_without_placement_sections_has_no_hint() -> None:
    text = (FIXTURES / "annual_report_no_placement.txt").read_text(encoding="utf-8")

    family, _, signals, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "accreditation"
    assert "secondary_hint" not in signals


def test_prospectus_with_fee_tables_resolves_fee_structure() -> None:
    text = (FIXTURES / "prospectus_fees.txt").read_text(encoding="utf-8")

    family, confidence, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "fee_structure"
    assert reason is None
    assert signals["prospectus_fee_table_rows"] >= 3
    assert signals["prospectus_intake_table_rows"] == 0
    assert confidence > 0


def test_prospectus_with_intake_tables_resolves_seat_matrix() -> None:
    text = (FIXTURES / "prospectus_intake.txt").read_text(encoding="utf-8")

    family, _, signals, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "seat_matrix"
    assert signals["prospectus_intake_table_rows"] >= 3
    assert signals["prospectus_fee_table_rows"] == 0


def test_prospectus_without_tables_falls_back_to_text_signals() -> None:
    # A prospectus whose own tables name neither fees nor intake gets no family
    # from the shape chain; the ordinary text rules still decide (this one has
    # real curriculum vocabulary). Identity alone is never a default family.
    text = (FIXTURES / "prospectus_general.txt").read_text(encoding="utf-8")

    family, _, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "curriculum"
    assert reason is None
    assert "prospectus_fee_table_rows" not in signals
    assert "prospectus_intake_table_rows" not in signals
    assert signals["text"] >= 1  # decided by its text, not by being a prospectus


def test_prospectus_identity_alone_abstains() -> None:
    # Cover says "Prospectus" but its tables say nothing: no default family.
    text = "Demo Institute of Health Sciences\nProspectus 2025-26\nAdmission Brochure\n"

    family, _, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family is None
    assert reason == "family_undetected"
    assert "prospectus_fee_table_rows" not in signals


def test_prospectus_pseudo_family_never_escapes_detection() -> None:
    text = (FIXTURES / "prospectus_fees.txt").read_text(encoding="utf-8")

    for _ in range(2):
        family, _, _, _ = detect_family(url=NEUTRAL_URL, text_sample=text)
        assert family in FAMILIES  # the shape chain must emit a real schema family


def test_nirf_submission_classifies_accreditation_despite_body_noise() -> None:
    # NIRF submissions carry fee and placement tables; the cover identity wins.
    text = (FIXTURES / "nirf_submission.txt").read_text(encoding="utf-8")

    family, _, signals, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "accreditation"
    assert signals["title_decisive"] == 1


# --- W5 precision guards: the negative corpus must stay abstained -------------


@pytest.mark.parametrize(
    "fixture",
    [
        "staff_circular.txt",
        "tender_notice.txt",
        "event_news_page.txt",
        "convocation_notice.txt",
        "exam_schedule.txt",
        "noise_office_order.txt",
        "fee_admin_order.txt",
    ],
)
def test_negative_documents_never_classify(fixture: str) -> None:
    text = (FIXTURES / fixture).read_text(encoding="utf-8")

    family, _, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family is None
    assert reason == "family_undetected"
    assert signals.get("title_decisive") is None


def test_exam_registration_notification_still_classifies() -> None:
    # Acceptance 2: examination schedules abstain *unless* they are
    # registration notifications — the registration shape keeps its family.
    text = (FIXTURES / "exam_registration_notification.txt").read_text(encoding="utf-8")

    family, _, _, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == "exam_notification"


# --- Devanagari family vocabulary ---------------------------------------------
# The corpus is India-wide and OCR recognises Devanagari; a Hindi syllabus,
# seat matrix, fee table or exam notice must reach the same family as its
# English counterpart.


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("बी.एससी. एमएलटी\nपाठ्यक्रम\nसिलेबस\n", "curriculum"),
        ("एमएलटी प्रवेश\nसीट मैट्रिक्स\nप्रवेश क्षमता\n", "seat_matrix"),
        ("एमएलटी\nशुल्क विवरण\nवार्षिक शुल्क\n", "fee_structure"),
        ("एमएलटी\nपरीक्षा अधिसूचना\nप्रवेश परीक्षा\n", "exam_notification"),
    ],
)
def test_devanagari_family_headings_detect(text: str, expected: str) -> None:
    family, _, _, _ = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family == expected


def test_devanagari_token_needs_a_left_boundary() -> None:
    # "प्रशुल्क" (pricing) carries the letters of "शुल्क" (fee) but is not the
    # word: the boundary is Unicode-aware, not ASCII-only.
    fee = next(
        item
        for item in score_families(url=NEUTRAL_URL, text_sample="प्रशुल्क निर्धारण समिति")
        if item.family == "fee_structure"
    )

    assert fee.score == 0.0


def test_normalise_joins_dotted_acronyms() -> None:
    # "M.L.T." and "एम.एल.टी." are the same abbreviation as "MLT"/"एमएलटी";
    # joining dots never turns a sentence boundary into a word.
    assert normalise("B.Sc. (M.L.T.)") == "bsc. (mlt.)"
    assert normalise("एम.एल.टी. पाठ्यक्रम") == "एमएलटी. पाठ्यक्रम"
    assert normalise("Seat-Matrix") == "seat matrix"


def test_fee_veto_cancels_every_text_derived_channel() -> None:
    # The administrative-fee cover names "Fee Details" and "Annual fee" — all
    # text-derived fee channels must be cancelled, not just the body tokens.
    text = (FIXTURES / "fee_structure_cover.txt").read_text(encoding="utf-8")

    fee = next(
        item
        for item in score_families(url=NEUTRAL_URL, text_sample=text)
        if item.family == "fee_structure"
    )

    assert fee.score == 0.0
    assert fee.signals["text_vetoed"] >= 1
    assert fee.signals["text"] == 0
    assert fee.signals["heading"] == 0
    assert fee.signals["recurring"] == 0
    assert fee.signals["title"] == 0


def test_fee_refund_policy_is_not_a_fee_structure() -> None:
    """A refund policy discusses fees but never prints a fee structure."""
    url = "https://example.ac.in/uploads/Fee-Refund-Policy-2026.pdf"
    text = (
        "FEE REFUND POLICY\n"
        "Refund of fees is governed by the following rules. A student who "
        "withdraws may claim a refund of fees within the semester.\n"
    )

    family, _, _, _ = detect_family(url=url, text_sample=text)

    fee = next(
        item for item in score_families(url=url, text_sample=text) if item.family == "fee_structure"
    )
    assert family is None
    assert fee.score == 0.0
    assert fee.signals["url_vetoed"] >= 1
    assert fee.signals["text_vetoed"] >= 1


def test_ambiguous_text_above_the_floor_returns_ambiguous_family() -> None:
    # Two families tie above the floor with no cover identity: never a guess.
    text = "tuition fee per annum as approved\nsanctioned intake number of seats as notified"

    family, _, signals, reason = detect_family(url=NEUTRAL_URL, text_sample=text)

    assert family is None
    assert reason == "ambiguous_family"
    assert signals["runner_up_family_score"] > 0


def test_detection_is_deterministic_across_the_whole_corpus() -> None:
    # Every decision, including the signal dict, is byte-stable across runs.
    fixtures = sorted(FIXTURES.glob("*.txt"))
    assert len(fixtures) >= 20

    def decide() -> dict[str, tuple]:
        out: dict[str, tuple] = {}
        for fixture in fixtures:
            text = fixture.read_text(encoding="utf-8")
            out[fixture.name] = detect_family(url=NEUTRAL_URL, text_sample=text)
        return out

    first = decide()
    second = decide()
    assert first == second


def test_rules_are_injectable_data() -> None:
    rules = PlanRules(
        families=(
            type(DEFAULT_RULES.families[0])(family="custom_family", url_tokens=("annual-day",)),
        ),
        weights=SignalWeights(url=0.9, min_score=0.5, min_independent_signals=1),
    )
    family, confidence, _, reason = detect_family(
        url="https://example.ac.in/annual-day", rules=rules
    )

    assert (family, reason) == ("custom_family", None)
    assert confidence == pytest.approx(0.9)


def test_registry_declared_family_wins_over_heuristics() -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    planner = _planner()
    plan = planner.plan(
        _document(),
        source={"params": {"extraction_family": "fee_structure"}},
        text_sample=text,
    )

    assert plan.family == "fee_structure"
    assert plan.family_source == "registry"
    assert plan.confidence > 0
    assert plan.entity_id is None
    assert plan.abstain_reason == "entity_undetected"


def test_reference_hint_fills_family_when_registry_is_silent() -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")

    plan = _planner().plan(_document(), family_hint="placement_report", text_sample=text)

    assert plan.family == "placement_report"
    assert plan.family_source == "reference"


def test_unknown_declared_family_abstains_instead_of_guessing() -> None:
    plan = _planner().plan(_document(), source={"params": {"extraction_family": "not_a_family"}})

    assert plan.family is None
    assert plan.state == "abstained"
    assert plan.abstain_reason == "unsupported_family:not_a_family"


# --- a registry declaration is URL-scoped when the source says so (2026-12) --
# A counselling portal publishes everything: RUHS had 84 administrative PDFs
# (fee notices, schedules, results, recruitment, board elections) tagged
# seat_matrix by one blanket source-level declaration. The declaration now
# carries URL patterns and everything else is decided by the document itself.

RUHS_SEAT_SCOPE = {
    "params": {
        "extraction_family": "seat_matrix",
        "extraction_family_url_patterns": [
            r"(?i)seat[-_ ]?matrix",
            r"(?i)sanctioned[-_ ]?intake",
        ],
    }
}
RUHS_FEE_NOTICE_URL = "https://ruhsraj.org/main/Affiliation-Fee-Calendar-2026-27.pdf"
RUHS_SEAT_MATRIX_URL = "https://ruhsraj.org/main/Seat-Matrix-MLT-2025-26.pdf"


def test_scoped_registry_family_does_not_tag_a_fee_notice() -> None:
    text = (FIXTURES / "fee_admin_order.txt").read_text(encoding="utf-8")

    plan = _planner().plan(
        _document(url=RUHS_FEE_NOTICE_URL), source=RUHS_SEAT_SCOPE, text_sample=text
    )

    assert plan.family is None
    assert plan.family != "seat_matrix"
    assert plan.family_source == "none"
    assert plan.signals["declared_family_scope"] == "url_unmatched"


def test_scoped_registry_family_still_applies_to_a_seat_matrix_url() -> None:
    text = (FIXTURES / "seat_matrix.txt").read_text(encoding="utf-8")

    plan = _planner().plan(
        _document(url=RUHS_SEAT_MATRIX_URL), source=RUHS_SEAT_SCOPE, text_sample=text
    )

    assert plan.family == "seat_matrix"
    assert plan.family_source == "registry"
    assert plan.signals["declared_family_scope"] == "url_matched"


def test_unscoped_registry_declaration_still_applies_to_every_url() -> None:
    # Backward compatibility: no patterns means the declaration is unchanged.
    plan = _planner().plan(
        _document(url=RUHS_FEE_NOTICE_URL),
        source={"params": {"extraction_family": "seat_matrix"}},
        text_sample="hello",
    )

    assert plan.family == "seat_matrix"
    assert plan.family_source == "registry"
    assert "declared_family_scope" not in plan.signals


def test_source_without_a_declaration_is_unaffected_by_scoping() -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")

    plan = _planner().plan(
        _document(url="https://example.ac.in/uploads/notice-2025.pdf"),
        source={"params": {}},
        text_sample=text,
    )

    assert plan.family == "placement_report"
    assert plan.family_source == "heuristic"
    assert "declared_family_scope" not in plan.signals


# --- administrative-fee negative case (W1 2026-11-18) -------------------------
# Observed on RUHS (2026-11-17): "Guidelines … Fee for recognition of Institution
# as Research Centre for Ph.D. Course" — an administrative order whose URL token
# "fee" is an institution-paid charge. It must never classify as fee_structure.

ADMIN_FEE_URL = (
    "https://ruhsraj.org/main/Guidelines-Fee-for-recognition-of-"
    "Institution-as-Research-Centre-for-Ph.D-Course.pdf"
)


def test_admin_fee_order_is_vetoed_as_fee_structure() -> None:
    text = (FIXTURES / "fee_admin_order.txt").read_text(encoding="utf-8")

    fee = next(
        item
        for item in score_families(url=ADMIN_FEE_URL, text_sample=text)
        if item.family == "fee_structure"
    )
    assert fee.score == 0.0
    assert fee.signals["url_vetoed"] >= 1
    assert fee.signals["text_vetoed"] >= 1

    family, confidence, _signals, reason = detect_family(url=ADMIN_FEE_URL, text_sample=text)
    assert family is None
    assert confidence == 0.0
    assert reason == "family_undetected"


def test_admin_fee_order_planner_abstains_without_a_family() -> None:
    text = (FIXTURES / "fee_admin_order.txt").read_text(encoding="utf-8")

    plan = _planner().plan(_document(url=ADMIN_FEE_URL), text_sample=text)

    assert plan.family is None
    assert plan.family_source == "none"
    assert plan.state == "abstained"
    assert plan.abstain_reason == "family_undetected_text"


def test_fee_fixture_still_detects_fee_structure() -> None:
    text = (FIXTURES / "fee_structure.txt").read_text(encoding="utf-8")

    family, confidence, _signals, reason = detect_family(
        url="https://example.ac.in/files/fee/Fee-Structure-2025-26.pdf", text_sample=text
    )

    assert family == "fee_structure"
    assert reason is None
    assert confidence > 0


def test_reference_hint_carries_fee_structure_and_registry_outranks_it() -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")

    hinted = _planner().plan(_document(), family_hint="fee_structure", text_sample=text)
    assert hinted.family == "fee_structure"
    assert hinted.family_source == "reference"

    registry = _planner().plan(
        _document(),
        source={"params": {"extraction_family": "placement_report"}},
        family_hint="fee_structure",
        text_sample=text,
    )
    assert registry.family == "placement_report"
    assert registry.family_source == "registry"


def test_single_confident_candidate_is_linked() -> None:
    text = f"{ENTITY_NAME}\nPlacement Report 2024-25\nStudents placed: 96\n"
    planner = _planner(
        [
            EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME, state="Delhi"),
            EntityCandidate(entity_id=8, canonical_name="Another College", state="Kerala"),
        ]
    )

    plan = planner.plan(_document(), family_hint="placement_report", text_sample=text)

    assert plan.entity_id == 7
    assert plan.state == "linked"
    assert plan.extractable is True
    assert plan.abstain_reason is None
    assert plan.entity_candidates[0].entity_id == 7


def test_entity_mention_past_the_cover_sample_is_found() -> None:
    """The mention window is the planner's full text window, not 2000 chars.

    An institution named in a header deep in the PDF was invisible to entity
    linking while mentions.py kept its own 2000-char cap; it must be found in
    the same window the relevance gate reads.
    """
    planner = _planner(
        [EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME, state="Delhi")],
        plan_config=_plan_config(),
    )
    filler = "\n".join(f"Annexure {n}: general information" for n in range(500))
    text = f"Placement Report 2024-25\nMedical Laboratory Technology\n{filler}\n{ENTITY_NAME}\n"
    assert len(text) - len(ENTITY_NAME) > 2000

    plan = planner.plan(_document(), family_hint="placement_report", text_sample=text)

    assert plan.entity_id == 7
    assert plan.state == "linked"


def test_ambiguous_entity_is_never_guessed() -> None:
    text = f"{ENTITY_NAME}\nPlacement Report 2024-25\n"
    planner = _planner(
        [
            EntityCandidate(entity_id=1, canonical_name=ENTITY_NAME, state="Delhi"),
            EntityCandidate(entity_id=2, canonical_name=ENTITY_NAME, state="Delhi"),
        ]
    )

    plan = planner.plan(_document(), family_hint="placement_report", text_sample=text)

    assert plan.entity_id is None
    assert plan.state == "needs_review"
    assert plan.abstain_reason == "entity_ambiguous"
    assert plan.extractable is False
    assert {item.entity_id for item in plan.entity_candidates} == {1, 2}


def test_manual_alias_is_authoritative() -> None:
    text = f"{ENTITY_NAME}\nPlacement Report 2024-25\n"
    planner = _planner(
        [
            EntityCandidate(entity_id=1, canonical_name=ENTITY_NAME, state="Delhi"),
            EntityCandidate(
                entity_id=2,
                canonical_name="Renamed Health University",
                state="Delhi",
                aliases=[Alias(alias=ENTITY_NAME, alias_type="manual")],
            ),
        ]
    )

    plan = planner.plan(_document(), family_hint="placement_report", text_sample=text)

    assert plan.entity_id == 2
    assert plan.state == "linked"


def test_no_candidate_universe_is_an_honest_abstention() -> None:
    text = f"{ENTITY_NAME}\nPlacement Report 2024-25\n"
    plan = _planner().plan(_document(), family_hint="placement_report", text_sample=text)

    assert plan.entity_id is None
    assert plan.abstain_reason == "entity_unresolved"
    assert plan.state == "abstained"


def test_plan_is_serialisable_for_the_run_ledger() -> None:
    plan = DocumentPlan(family="placement_report", entity_id=3, state="linked", confidence=0.9)

    payload = plan.as_dict()

    assert payload["family"] == "placement_report"
    assert payload["state"] == "linked"
    assert payload["entity_id"] == 3


# --- institution-domain soft hint --------------------------------------------


class _DomainHints:
    """The ``entity_for_host`` surface the planner reads from institution_domains."""

    def __init__(self, by_host: dict[str, int | None], *, forbidden: bool = False) -> None:
        self.by_host = by_host
        self.forbidden = forbidden
        self.calls: list[str] = []

    def entity_for_host(self, host: str) -> int | None:
        if self.forbidden:
            raise AssertionError("the domain hint must not be consulted")
        self.calls.append(host)
        return self.by_host.get(host)


class _EntityRows:
    def __init__(self, rows: dict[int, object]) -> None:
        self.rows = rows

    def get(self, entity_id: int) -> object | None:
        return self.rows.get(entity_id)


def _hinted_planner(
    candidates: list[EntityCandidate],
    domains: _DomainHints,
    entities: _EntityRows | None = None,
) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: list(candidates),
        institution_domains=domains,
        entities=entities,
        er_config=_config(),
    )


def test_institution_domain_hint_is_reference_identity_for_the_host() -> None:
    candidate = EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")
    document = _document("https://example.ac.in/office-order.pdf")
    text = "Institute of Health Sciences Demo\nPlacement Report 2024-25\n"

    # The mention shares no blocking key with the candidate (different first
    # token and soundex), so ER alone finds no pair at all.
    plain = _planner([candidate]).plan(document, family_hint="placement_report", text_sample=text)
    assert plain.entity_id is None
    assert plain.abstain_reason == "entity_unresolved"

    hinted = _hinted_planner([candidate], _DomainHints({"example.ac.in": 7})).plan(
        document, family_hint="placement_report", text_sample=text
    )
    assert hinted.entity_id == 7
    assert hinted.state == "linked"
    # The unique domain mapping is reference provenance, the same identity
    # crawl stamps on a discovered ref - not an ER acceptance.
    assert hinted.signals["entity_source"] == "institution_domains"
    assert hinted.signals["entity_hint_source"] == "institution_domains"
    assert hinted.signals["entity_hint_id"] == 7
    assert hinted.signals["entity_hint_accepted"] is True


def test_institution_domain_hint_wins_over_unrelated_mentions() -> None:
    """A document naming many colleges cannot talk ER out of its host's owner."""
    candidate = EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")
    plan = _hinted_planner([candidate], _DomainHints({"example.ac.in": 7})).plan(
        _document("https://example.ac.in/office-order.pdf"),
        family_hint="placement_report",
        text_sample="College of Unrelated Studies\nAnother College of Arts\n",
    )

    assert plan.entity_id == 7
    assert plan.state == "linked"
    assert plan.signals["entity_source"] == "institution_domains"


def test_institution_domain_tie_is_not_forced_by_the_planner() -> None:
    """A tie reaches the planner as ``entity_for_host -> None``: ER still decides.

    ``best_entity_match`` returns ``None`` for a host split between two
    institutions (test_domains pins that); the planner must not invent one.
    """
    candidate = EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")
    plan = _hinted_planner([candidate], _DomainHints({"example.ac.in": None})).plan(
        _document("https://example.ac.in/office-order.pdf"),
        family_hint="placement_report",
        text_sample="Institute of Health Sciences Demo\n",
    )

    assert plan.entity_id is None
    assert "entity_hint_source" not in plan.signals
    assert "entity_source" not in plan.signals


def test_explicit_entity_wins_over_the_institution_domain_hint() -> None:
    domains = _DomainHints({"example.ac.in": 7}, forbidden=True)
    planner = _hinted_planner(
        [EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")],
        domains,
    )

    plan = planner.plan(
        _document("https://example.ac.in/office-order.pdf"),
        family_hint="placement_report",
        entity_id_hint=99,
        text_sample="Institute of Health Sciences Demo\n",
    )

    assert plan.entity_id == 99
    assert plan.signals["entity_source"] == "reference"
    assert "entity_hint_source" not in plan.signals
    assert domains.calls == []


def test_unknown_institution_host_leaves_er_unseeded() -> None:
    candidate = EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")
    domains = _DomainHints({})
    plan = _hinted_planner([candidate], domains).plan(
        _document("https://unknown.example.org/office-order.pdf", domain="unknown.example.org"),
        family_hint="placement_report",
        text_sample="Institute of Health Sciences Demo\n",
    )

    assert plan.entity_id is None
    assert "entity_hint_source" not in plan.signals
    assert domains.calls == ["unknown.example.org"]


def test_institution_domain_hint_supplies_state_context_to_er() -> None:
    name = "Twin Institute of Health Sciences"
    delhi = EntityCandidate(entity_id=1, canonical_name=name, state="Delhi")
    kerala = EntityCandidate(entity_id=2, canonical_name=name, state="Kerala")
    entities = _EntityRows({1: SimpleNamespace(state="Delhi", city="Delhi")})

    plan = _hinted_planner([delhi, kerala], _DomainHints({"example.ac.in": 1}), entities).plan(
        _document("https://example.ac.in/office-order.pdf"),
        family_hint="placement_report",
        text_sample=f"{name}\nPlacement Report 2024-25\n",
    )

    assert plan.entity_id == 1
    assert plan.state == "linked"


# --- token boundaries ---------------------------------------------------------


def test_a_family_token_never_matches_inside_a_longer_word() -> None:
    # The observed bug: "replacement" in a fellowship syllabus URL matched the
    # placement token and planned the document as a placement report.
    _, _, signals, reason = detect_family(
        url="https://example.ac.in/uploads/replacement-fellowship-policy",
        text_sample="Replacement fellowship policy for faculty members.",
    )

    assert signals.get("url", 0) == 0
    assert reason == "family_undetected"

    # The same token at a word start still matches.
    _, _, positives, _ = detect_family(
        url="https://example.ac.in/uploads/placement-report-2024",
        text_sample="",
    )
    assert positives["url"] == 1
