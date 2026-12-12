"""Document-kind scope gate: one family per document only when scope fits.

The measured problem (swarm on a real run): documents were assigned a
programme-scoped family they cannot satisfy (NIRF reports, IQAC
minutes/constitutions, annual reports, multi-programme prospectuses), which
produced UNKNOWN field values and institution-wide numbers in programme slots.

The gate is content-based, never a source/URL declaration: institution-level
cover identity admits only institution-scoped families, and a multi-programme
table refuses a family that cannot attribute a value to one programme. A
registry-declared family is still never reconsidered.

Offline and deterministic: fixture text only, fixed candidate universe,
deterministic blocking backend, embeddings disabled.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fmd.er import EntityCandidate, ERConfig
from fmd.plan import DocumentPlanner, document_scope, programme_table_rows

FIXTURES = Path(__file__).parent / "fixtures" / "plan"
ENTITY = "Demo Institute of Health Sciences"
NEUTRAL_URL = "https://example.ac.in/uploads/doc.pdf"

#: A NIRF cover whose body is a placement report: without the gate the body
#: would be free to carry a programme-scoped placement family.
NIRF_WITH_PLACEMENT = """\
Demo Institute of Health Sciences
NIRF 2024 Institute Data
PLACEMENT REPORT
Students placed: 96
Median salary: INR 420000 per annum
Campus placement drives were conducted with 24 recruiters visiting the Institute.
Highest salary: INR 1200000 per annum
Placement cell coordinated the campus placement report.
"""

#: A prospectus whose fee table prices each programme separately: a fee family
#: cannot say which programme an amount belongs to.
MULTI_PROGRAMME_FEES = """\
Demo Institute of Health Sciences
Prospectus 2025-26
Admission Brochure
FEE STRUCTURE
B.Sc. MLT tuition fee: Rs. 1,00,000 per annum
B.Sc. OTT tuition fee: Rs. 80,000 per annum
B.Sc. MIT tuition fee: Rs. 90,000 per annum
"""


def _config() -> ERConfig:
    return ERConfig.from_mapping(
        {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
    )


def _planner() -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: [EntityCandidate(entity_id=7, canonical_name=ENTITY)],
        er_config=_config(),
    )


def _document(url: str = NEUTRAL_URL) -> SimpleNamespace:
    return SimpleNamespace(id=1, url=url, source_id=None, extraction_family=None, entity_id=None)


def _text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# --------------------------------------------------------------- scope reading


def test_cover_identity_decides_scope_not_a_body_mention() -> None:
    """A placement report that mentions an annual report stays programme-scoped."""
    sample = (
        "Demo Institute of Health Sciences\n"
        "Placement Report 2024-25\n"
        "As required by the annual report format, the figures below are enclosed.\n"
        "Students placed: 96\n"
    )
    assert document_scope(sample) == "programme"
    assert document_scope(_text("annual_report.txt")) == "institution"
    assert document_scope(_text("prospectus_fees.txt")) == "multi_programme"


def test_programme_table_rows_counts_label_plus_number_lines() -> None:
    assert programme_table_rows(_text("prospectus_fees.txt")) == 0
    assert programme_table_rows(MULTI_PROGRAMME_FEES) == 3
    assert programme_table_rows("no labels or numbers here") == 0


# ------------------------------------------------------------------ the gate


def test_reference_programme_hint_on_annual_report_is_regated_to_accreditation() -> None:
    """A discovery hint is not a declaration: institution content wins."""
    plan = _planner().plan(
        _document("https://example.ac.in/sites/Annual-Report-2023-24.pdf"),
        family_hint="fee_structure",
        text_sample=_text("annual_report.txt"),
        phase="b",
    )

    assert plan.family == "accreditation"
    assert plan.family_source == "heuristic"
    assert plan.state == "linked"
    assert plan.signals["document_scope"] == "institution"
    assert plan.signals["scope_gate"] == "institution_report"
    assert plan.signals["scope_gated_family"] == "fee_structure"


def test_placement_hint_on_an_institution_report_is_kept() -> None:
    """Placement claims are entity-scoped: an institution report may carry them.

    The measured loss this pins: an institution-level NIRF/annual report with a
    placement table was rerouted to accreditation, so its placed counts and
    median salary were never extracted.
    """
    plan = _planner().plan(
        _document("https://example.ac.in/sites/Annual-Report-2023-24.pdf"),
        family_hint="placement_report",
        text_sample=_text("annual_report.txt"),
        phase="b",
    )

    assert plan.family == "placement_report"
    assert plan.family_source == "reference"
    assert plan.state == "linked"
    assert plan.signals["document_scope"] == "institution"
    assert "scope_gate" not in plan.signals


def test_phase_a_keeps_the_hint_but_defers_for_text_then_regates() -> None:
    """A hint can only be gated once the document's content is read."""
    document = _document("https://example.ac.in/sites/Annual-Report-2023-24.pdf")
    phase_a = _planner().plan(document, family_hint="fee_structure", phase="a")
    assert phase_a.family == "fee_structure"
    assert phase_a.state == "defer_for_text"

    phase_b = _planner().plan(
        document,
        family_hint="fee_structure",
        text_sample=_text("annual_report.txt"),
        phase="b",
    )
    assert phase_b.family == "accreditation"
    assert phase_b.signals["scope_gate"] == "institution_report"


def test_registry_declared_family_is_never_regated() -> None:
    """Precedence invariant: a registry declaration is not a hint."""
    plan = _planner().plan(
        _document("https://example.ac.in/sites/Annual-Report-2023-24.pdf"),
        source={"params": {"extraction_family": "seat_matrix"}},
        text_sample=_text("annual_report.txt"),
        phase="b",
    )

    assert plan.family == "seat_matrix"
    assert plan.family_source == "registry"
    assert plan.state == "linked"
    assert "scope_gate" not in plan.signals


def test_multi_programme_fee_table_abstains() -> None:
    """A fee family cannot attribute per-programme amounts to one programme."""
    plan = _planner().plan(
        _document("https://example.ac.in/admissions/Prospectus-2025-26.pdf"),
        text_sample=MULTI_PROGRAMME_FEES,
        phase="b",
    )

    assert plan.family is None
    assert plan.state == "abstained"
    assert plan.abstain_reason == "multi_programme_document"
    assert plan.signals["document_scope"] == "multi_programme"
    assert plan.signals["programme_table_rows"] == 3
    assert plan.signals["scope_gated_family"] == "fee_structure"


def test_multi_programme_seat_table_keeps_the_attributable_family() -> None:
    """seat_matrix names its programme row, so a prospectus stays extractable."""
    plan = _planner().plan(
        _document("https://example.ac.in/admissions/prospectus-2025.pdf"),
        text_sample=_text("prospectus_intake.txt"),
        phase="b",
    )

    assert plan.family == "seat_matrix"
    assert plan.state == "linked"
    assert plan.signals["document_scope"] == "multi_programme"


def test_institution_wide_fee_prospectus_is_not_gated() -> None:
    """One printed fee set (no programme-labelled rows) is still one fee record."""
    plan = _planner().plan(
        _document("https://example.ac.in/admissions/Prospectus-2025-26.pdf"),
        text_sample=_text("prospectus_fees.txt"),
        phase="b",
    )

    assert plan.family == "fee_structure"
    assert plan.state == "linked"
    assert plan.signals["document_scope"] == "multi_programme"
    assert plan.signals["programme_table_rows"] == 0
