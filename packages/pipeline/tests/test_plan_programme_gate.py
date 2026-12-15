"""Institution-level programme gate (offline).

The measured gap: inventory planned MLT extraction for an institution that does
not offer MLT at all. A document-shaped PDF from such an institution is not
worth a model call, so the planner abstains with ``no_mlt_programme`` instead of
linking a family to it. The gate is evidence-driven and inert without evidence:
a pure planner run (no institution graph) keeps its historical behaviour.
"""

from __future__ import annotations

from dataclasses import replace

from fmd.db.repositories import DocumentUpsert
from fmd.er import EntityCandidate, ERConfig
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.plan import bump_programme_gate
from fmd.plan import DocumentPlanner
from fmd.plan.gates import ProgrammeEvidence, RelevanceRules, mlt_programme_verdict

ENTITY = "Demo Institute of Health Sciences"
TEXT = f"{ENTITY}\nPlacement Report 2024-25\nStudents placed: 96\nMedian salary: 4.2 LPA\n"


def _config() -> ERConfig:
    return ERConfig.from_mapping(
        {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
    )


def _planner(evidence=None, name: str = ENTITY) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: [EntityCandidate(entity_id=1, canonical_name=name)],
        er_config=_config(),
        programme_evidence=evidence,
    )


def _document() -> DocumentUpsert:
    return DocumentUpsert(
        url="https://example.ac.in/files/placement-report-2024-25.pdf", domain="example.ac.in"
    )


def _plan(planner: DocumentPlanner, text: str = TEXT):
    return planner.plan(_document(), family_hint="placement_report", text_sample=text)


# ------------------------------------------------------------------ pure verdict


def test_verdict_needs_at_least_one_of_the_three_signals() -> None:
    assert mlt_programme_verdict(ProgrammeEvidence()).has_mlt is False
    assert mlt_programme_verdict(None).has_mlt is False

    seat = mlt_programme_verdict(ProgrammeEvidence(seat_matrix=True))
    assert seat.has_mlt is True
    assert "seat_matrix" in seat.hits

    named = mlt_programme_verdict(ProgrammeEvidence(programme_names=("B.Sc. MLT",)))
    assert named.has_mlt is True
    assert "name:mlt" in named.hits

    printed = mlt_programme_verdict(
        ProgrammeEvidence(), document_text="BSc Medical Laboratory Technology"
    )
    assert printed.has_mlt is True
    assert "document:medical laboratory" in printed.hits


def test_verdict_does_not_treat_an_unrelated_programme_as_mlt() -> None:
    verdict = mlt_programme_verdict(
        ProgrammeEvidence(institution_name="Auro University", programme_names=("B.Sc. Nursing",))
    )

    assert verdict.has_mlt is False
    assert verdict.hits == ()


def test_verdict_treats_an_empty_document_text_as_no_text() -> None:
    """``""`` is "nothing to read", not evidence: no crash, no hit, same as None."""
    evidence = ProgrammeEvidence()

    assert mlt_programme_verdict(evidence, document_text="") == mlt_programme_verdict(
        evidence, document_text=None
    )
    assert mlt_programme_verdict(evidence, document_text="   ").has_mlt is False


# ------------------------------------------------------------------ planner gate


def test_no_mlt_programme_evidence_abstains_with_a_recorded_reason() -> None:
    plan = _plan(
        _planner(
            lambda _entity_id: ProgrammeEvidence(
                institution_name="Auro University", programme_names=("B.Sc. Nursing",)
            )
        )
    )

    assert plan.state == "abstained"
    assert plan.abstain_reason == "no_mlt_programme"
    assert plan.family == "placement_report"
    assert plan.signals["mlt_programme"] == 0
    assert plan.extractable is False


def test_a_materialised_mlt_programme_keeps_the_plan_linked() -> None:
    plan = _plan(
        _planner(
            lambda _entity_id: ProgrammeEvidence(
                institution_name=ENTITY,
                programme_names=("B.Sc. Medical Laboratory Technology",),
            )
        )
    )

    assert plan.state == "linked"
    assert plan.abstain_reason is None
    assert plan.signals["mlt_programme"] == 1


def test_seat_matrix_claim_or_institution_name_is_programme_evidence() -> None:
    seat = _plan(
        _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY, seat_matrix=True))
    )
    assert seat.state == "linked"

    named = _plan(
        _planner(
            lambda _entity_id: ProgrammeEvidence(
                institution_name="Institute of Medical Laboratory Technology"
            ),
            name="Institute of Medical Laboratory Technology",
        ),
        text="Institute of Medical Laboratory Technology\nPlacement Report 2024-25\n",
    )
    assert named.state == "linked"
    assert any(hit.startswith("name:") for hit in named.signals["mlt_programme_signals"])


def test_document_text_naming_an_mlt_programme_is_evidence() -> None:
    """A syllabus/placement page can print the programme before any DB row exists."""
    plan = _plan(
        _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY)),
        text=(
            f"{ENTITY}\nBSc Medical Laboratory Technology\n"
            "Placement Report 2024-25\nStudents placed: 96\n"
        ),
    )

    assert plan.state == "linked"
    assert any(hit.startswith("document:") for hit in plan.signals["mlt_programme_signals"])


# ------------------------------------------------------- fresh institution (bootstrap)


def _relevant_planner(evidence=None, name: str = ENTITY) -> DocumentPlanner:
    """A planner whose relevance gate is on, like the committed deployment.

    The documents below say "Lab Technology": relevance-programme vocabulary
    that the programme-evidence vocabulary does not treat as proof of an MLT
    programme, which is exactly the gap the advisory branch fills.
    """
    planner = _planner(evidence, name=name)
    planner.thresholds = replace(planner.thresholds, relevance=RelevanceRules(enabled=True))
    return planner


def test_first_document_at_a_fresh_institution_is_advisory() -> None:
    """No programme row yet: the gate is advisory, and the plan records why.

    Extraction is the only producer of programme name claims, so an institution
    with no programme evidence must not be locked out of the extraction that
    would create it. The document is still MLT-relevant (the relevance gate
    passed); only the institution-level evidence is missing.
    """
    plan = _plan(
        _relevant_planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY)),
        text=f"{ENTITY}\nLab Technology\nPlacement Report 2024-25\n",
    )

    assert plan.state == "linked"
    assert plan.abstain_reason is None
    assert plan.signals["mlt_programme"] == 0
    assert plan.signals["programme_gate"] == "advisory_fresh"
    assert plan.signals["programme_gate_reason"] == "no_programme_evidence_yet"


def test_advisory_ends_once_the_institution_has_programme_evidence() -> None:
    """A programme row that is not MLT is evidence: the gate answers normally."""
    plan = _plan(
        _relevant_planner(
            lambda _entity_id: ProgrammeEvidence(
                institution_name=ENTITY, programme_names=("B.Sc. Nursing",)
            )
        ),
        text=f"{ENTITY}\nLab Technology\nPlacement Report 2024-25\n",
    )

    assert plan.state == "abstained"
    assert plan.abstain_reason == "no_mlt_programme"
    assert "programme_gate" not in plan.signals


def test_a_live_seat_matrix_claim_also_ends_the_advisory_state() -> None:
    evidence = ProgrammeEvidence(institution_name=ENTITY, seat_matrix=True)

    assert evidence.has_programme_evidence is True
    assert ProgrammeEvidence(institution_name=ENTITY).has_programme_evidence is False
    assert mlt_programme_verdict(evidence).has_mlt is True


def test_non_mlt_document_is_still_blocked_at_a_fresh_institution() -> None:
    """Freshness never overrides the relevance gate: unrelated text abstains."""
    plan = _plan(
        _relevant_planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY)),
        text=f"{ENTITY}\nArthroplasty surgical techniques\n",
    )

    assert plan.state == "abstained"
    assert plan.abstain_reason == "not_mlt_relevant"
    assert "programme_gate" not in plan.signals


def test_advisory_outcome_is_counted_in_the_run_summary() -> None:
    plan = _plan(
        _relevant_planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY)),
        text=f"{ENTITY}\nLab Technology\nPlacement Report 2024-25\n",
    )
    summary = RunSummary(run_id="test-advisory", stage="crawl", started_at=utcnow())

    bump_programme_gate(summary, plan)

    assert summary.counts["plan.programme_gate.advisory_fresh"] == 1
    assert summary.counts["plan.programme_gate.reason.no_programme_evidence_yet"] == 1


def test_phase_a_judges_the_url_before_acquiring_text() -> None:
    """A non-MLT PDF abstains early; a syllabus URL naming MLT is still acquired."""
    planner = _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY))

    syllabus = planner.plan(
        DocumentUpsert(
            url="https://example.ac.in/files/BSc-MLT-Syllabus.pdf", domain="example.ac.in"
        ),
        family_hint="curriculum",
        entity_id_hint=1,
        phase="a",
    )
    assert syllabus.abstain_reason != "no_mlt_programme"

    annual = planner.plan(
        DocumentUpsert(
            url="https://example.ac.in/files/annual-report-2024.pdf", domain="example.ac.in"
        ),
        family_hint="accreditation",
        entity_id_hint=1,
        phase="a",
    )
    assert annual.abstain_reason == "no_mlt_programme"

    # A live seat-matrix claim is institution evidence even with a neutral URL.
    seat_planner = _planner(lambda _entity_id: ProgrammeEvidence(seat_matrix=True))
    neutral = seat_planner.plan(
        DocumentUpsert(url="https://example.ac.in/files/report-2024.pdf", domain="example.ac.in"),
        family_hint="accreditation",
        entity_id_hint=1,
        phase="a",
    )
    assert neutral.abstain_reason != "no_mlt_programme"


def test_empty_text_sample_falls_back_to_the_url() -> None:
    """A textless (scanned) document is judged by its URL, not by ``""``.

    ``"" is not None`` used to discard the URL, so the gate could only rely on
    claims/programmes -- circular on a fresh DB where none exist yet.
    """
    planner = _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY))

    plan = planner.plan(
        DocumentUpsert(
            url="https://example.ac.in/files/BSc-MLT-Syllabus.pdf", domain="example.ac.in"
        ),
        family_hint="curriculum",
        entity_id_hint=1,
        text_sample="",
    )

    assert plan.abstain_reason != "no_mlt_programme"
    assert any(hit.startswith("document:") for hit in plan.signals["mlt_programme_signals"])


def test_empty_text_sample_falls_back_to_the_anchor_text() -> None:
    planner = _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY))

    plan = planner.plan(
        DocumentUpsert(url="https://example.ac.in/files/report.pdf", domain="example.ac.in"),
        family_hint="curriculum",
        entity_id_hint=1,
        text_sample="",
        anchor_text="Medical Laboratory Technology syllabus",
    )

    assert plan.abstain_reason != "no_mlt_programme"
    assert any(hit.startswith("document:") for hit in plan.signals["mlt_programme_signals"])


def test_url_only_document_without_mlt_tokens_still_abstains() -> None:
    planner = _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY))

    plan = planner.plan(
        DocumentUpsert(
            url="https://example.ac.in/files/annual-report-2024.pdf", domain="example.ac.in"
        ),
        family_hint="accreditation",
        entity_id_hint=1,
        text_sample="",
    )

    assert plan.state == "abstained"
    assert plan.abstain_reason == "no_mlt_programme"


def test_non_empty_text_sample_still_wins_over_the_url() -> None:
    planner = _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY))

    plan = planner.plan(
        DocumentUpsert(
            url="https://example.ac.in/files/BSc-MLT-Syllabus.pdf", domain="example.ac.in"
        ),
        family_hint="placement_report",
        entity_id_hint=1,
        text_sample="Placement summary without programme vocabulary.\n",
    )

    assert plan.abstain_reason == "no_mlt_programme"


def test_normal_text_sample_naming_mlt_keeps_the_plan_linked() -> None:
    planner = _planner(lambda _entity_id: ProgrammeEvidence(institution_name=ENTITY))

    plan = planner.plan(
        DocumentUpsert(url="https://example.ac.in/files/report.pdf", domain="example.ac.in"),
        family_hint="curriculum",
        entity_id_hint=1,
        text_sample="BSc Medical Laboratory Technology\nSemester I syllabus\n",
    )

    assert plan.state == "linked"
    assert plan.abstain_reason is None


def test_gate_is_inert_without_a_provider() -> None:
    plan = _plan(_planner())

    assert plan.state == "linked"
    assert "mlt_programme" not in plan.signals


def test_gate_is_inert_when_no_entity_is_resolved() -> None:
    planner = DocumentPlanner(
        candidates_provider=lambda: [],
        er_config=_config(),
        programme_evidence=lambda _entity_id: ProgrammeEvidence(),
    )

    plan = _plan(planner)

    assert plan.abstain_reason != "no_mlt_programme"
