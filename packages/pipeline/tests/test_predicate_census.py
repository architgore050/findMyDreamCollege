"""Producer census contract (ARCH-04 / CR-04, CR-44).

Every registry predicate is classified exactly once: it has an extraction
``FieldSpec`` producer, a materialiser/derived producer, or it is declared
unimplemented here with a reason. Every predicate consumed by the hard
filters, the gaming flags or the sub-scores must be classified — a new
consumer predicate that appears undeclared fails this test, as does a stale
declaration whose producer has landed.

Two directions, both enforced:

* declared tuples -> census: ``FILTER_PREDICATES`` /
  ``FLAGS_CONSUMED_PREDICATES`` (plus registry component predicates) must be
  classified and registry-known;
* source -> declared tuples: an AST scan of ``fmd/filters/impl.py`` and
  ``fmd/score/flags.py`` collects predicate literals/constants actually fed
  to consumer helpers (``_latest_for``/``_claims_for``/``index.all``/
  comparisons against canonical names, ...); every scanned literal must be
  in the declared tuple for its file and must classify. An undeclared
  literal introduced in source therefore fails here even if nobody adds it
  to the declared tuple.

Counts frozen from the counter-B census at ca454f0: 104 registry predicates,
61 with a FieldSpec producer, 43 without (8 of those have a derived producer,
35 are declared unimplemented). No extract producer is added by this wave.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

import fmd.filters.impl
import fmd.score.flags
from fmd.extract.schemas import predicate_specs
from fmd.filters.impl import FILTER_PREDICATES
from fmd.score.flags import FLAGS_CONSUMED_PREDICATES
from fmd.score.predicates import PredicateRegistry

OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)

#: Predicates with a derived (non-FieldSpec) producer: a programme-row
#: classification/bridge or a value computed by the cost model. A derived
#: *value* is not a derived *claim* where the justification says so.
DERIVED_PRODUCERS: dict[str, str] = {
    "credential_level": (
        "programme-row classification: ingest/programmes.py credential_level_for "
        "derives it from the programme-name claim (no credential_level claim)"
    ),
    "medium_of_instruction": (
        "programme-row bridge: ingest/programmes.py carries curriculum.medium "
        "(a FieldSpec producer) onto programmes.medium (no claim of this name)"
    ),
    "tcoa": (
        "derived value: fmd.cost.compute CostSnapshot.tcoa money band; "
        "no tcoa claim is written (ARCH-06 residual)"
    ),
    "tcoa_lo": (
        "derived value: fmd.cost.compute CostSnapshot.tcoa.lo; no tcoa_lo claim "
        "is written, so the budget filter's claim path is still producerless"
    ),
    "tcoa_hi": (
        "derived value: fmd.cost.compute CostSnapshot.tcoa.hi; "
        "no tcoa_hi claim is written (ARCH-06 residual)"
    ),
    "net_price": (
        "derived value: fmd.cost.compute CostSnapshot.net_price; "
        "no net_price claim is written (ARCH-06 residual)"
    ),
    "dsr25": (
        "derived value: fmd.cost.compute CostSnapshot.dsr25, consumed "
        "snapshot-first by affordability_roi; no dsr25 claim is written"
    ),
    "affordability_gap": (
        "derived value: fmd.cost.compute CostSnapshot.affordability_gap, "
        "consumed snapshot-first by affordability_roi; no claim is written"
    ),
}

#: Registry predicates with no producer of any kind. Each entry names the
#: consumer that therefore cannot fire on real extracted claims yet.
DECLARED_UNIMPLEMENTED: dict[str, str] = {
    "applicants_per_seat": "sub-score component (admission_realism decay); no producer",
    "autonomous": "registry row with no FieldSpec, materialiser or consumer producer",
    "autonomous_status": "sub-score component (academic_quality); no producer",
    "city_safety_index": "sub-score component (student_life_safety); no producer",
    "collateral_free_available": "sub-score component (financing_feasibility); no producer",
    "cutoff_pct": "sub-score component (admission_realism margin); no producer",
    "departments_rotated": "sub-score component (clinical_training); no producer",
    "eligibility_max_age": "filter input (eligibility); no producer",
    "eligibility_min_aggregate_pct": "filter input + sub-score component; no producer",
    "eligibility_min_pcb_pct": "filter input (eligibility); no producer",
    "eligibility_requires_subjects": "filter input (eligibility); no producer",
    "exam_registration_closes": (
        "legacy filter-input row superseded in filters by exam.registration_closes "
        "(FieldSpec); no producer writes this predicate"
    ),
    "exam_registration_opens": (
        "legacy filter-input row superseded in filters by exam.registration_opens "
        "(FieldSpec); no producer writes this predicate"
    ),
    "exam_required": (
        "legacy filter-input row superseded in filters by exam.name (FieldSpec); "
        "api.py still reads it (outside this wave's files)"
    ),
    "exam_requires_travel": (
        "legacy filter-input row superseded in filters by exam.requires_travel "
        "(FieldSpec); no producer writes this predicate"
    ),
    "faculty_count": "sub-score component (academic_quality); no producer",
    "gender_safety_measures": "sub-score component (student_life_safety); no producer",
    "hostel_available": "sub-score component (student_life_safety); no producer",
    "intake_cycles": "filter input (intake_year_available, count semantics); no producer",
    "internship_to_offer_conversion_12m": "sub-score component + flag input; no producer",
    "lab_equipment_verified": "sub-score component (clinical_training); no producer",
    "language_min_score": "filter input (language); no producer",
    "language_test_required": "filter input (language); no producer",
    "loan_terms_published": "sub-score component (financing_feasibility); no producer",
    "nabh_hospital": "sub-score component (clinical_training); no producer",
    "nabl_accredited_lab": "sub-score component (clinical_training); no producer",
    "nirf_rank_institution": "sub-score component (academic_quality); no producer",
    "p25_first_year_salary": "flag + cost input; no producer (quantiles unwired)",
    "p25_salary_to_col_ratio": "sub-score component (outcomes saturating); no producer",
    "registration_conversion_12m": "sub-score component + flag input; no producer",
    "review_aspect_safety": "sub-score component (student_life_safety); no producer",
    "salary_growth_3y": "sub-score component + flag input; no producer",
    "student_work_legal_hours": "sub-score component (financing_feasibility); no producer",
    "subsidy_eligible": "sub-score component (financing_feasibility); no producer",
    "support_services_count": "sub-score component (student_life_safety); no producer",
}


def _registry(registry) -> PredicateRegistry:
    return PredicateRegistry.from_config(registry.predicates)


def test_registry_census_partitions_every_predicate(registry) -> None:
    pred_registry = _registry(registry)
    produced = set(predicate_specs())
    derived = set(DERIVED_PRODUCERS)
    declared = set(DECLARED_UNIMPLEMENTED)

    # Frozen counter-B counts at ca454f0: 104 = 61 produced + 8 derived + 35 declared.
    assert len(pred_registry.all_predicates()) == 104
    assert len(produced) == 61
    assert len(derived) == 8
    assert len(declared) == 35

    assert produced.isdisjoint(derived)
    assert produced.isdisjoint(declared)
    assert derived.isdisjoint(declared)
    assert produced | derived | declared == set(pred_registry.all_predicates())
    assert all(reason.strip() for reason in DECLARED_UNIMPLEMENTED.values())
    assert all(reason.strip() for reason in DERIVED_PRODUCERS.values())


def test_every_consumed_predicate_is_classified(registry) -> None:
    pred_registry = _registry(registry)
    produced = set(predicate_specs())
    classified = produced | set(DERIVED_PRODUCERS) | set(DECLARED_UNIMPLEMENTED)

    sub_score_consumed = {
        predicate
        for predicates in pred_registry.component_predicates().values()
        for predicate in predicates
    }
    consumed = set(FILTER_PREDICATES) | set(FLAGS_CONSUMED_PREDICATES) | sub_score_consumed

    undeclared = consumed - classified
    assert not undeclared, (
        "consumer predicates with no producer and no census declaration: "
        f"{sorted(undeclared)} — add a FieldSpec/materialiser producer or "
        "declare the predicate unimplemented above with a reason"
    )
    # Every consumed name must at least be a registry predicate (or an alias
    # of one): consumers never invent vocabulary outside the registry.
    for predicate in consumed:
        assert pred_registry.canonical_for(predicate) is not None, predicate

    # The eligibility filter requires the whole registry eligibility_* family
    # (CR-26): a new family member must join FILTER_PREDICATES explicitly.
    family = {
        predicate
        for predicate in pred_registry.all_predicates()
        if predicate.startswith("eligibility_")
    }
    assert family <= set(FILTER_PREDICATES)


# ---------------------------------------------------------------------------
# Source -> declared-tuples direction: AST scan of the consumer modules.
# ---------------------------------------------------------------------------

#: Consumer helpers and the 0-based positional index of the predicate
#: argument fed to them. ``all``/``latest``/``resolve`` are ClaimIndex /
#: PredicateRegistry methods.
_CONSUMER_HELPER_ARGS: dict[str, tuple[int, ...]] = {
    "_latest_for": (2,),  # (index, registry, canonical, ...)
    "_claims_for": (2,),  # (index, registry, canonical)
    "_names_for": (1,),  # (registry, canonical)
    "all": (0,),
    "latest": (0,),
    "resolve": (0,),
}


def _string_values(node: ast.AST, constants: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (node.value,)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return tuple(v for elt in node.elts for v in _string_values(elt, constants))
    if isinstance(node, ast.Starred):
        return _string_values(node.value, constants)
    if isinstance(node, ast.Name):
        return constants.get(node.id, ())
    if isinstance(node, ast.Call):
        return tuple(v for arg in node.args for v in _string_values(arg, constants))
    return ()


def _module_string_constants(tree: ast.Module) -> dict[str, tuple[str, ...]]:
    constants: dict[str, tuple[str, ...]] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            values = _string_values(node.value, constants)
            if values:
                constants[node.targets[0].id] = values
    return constants


def _arg_strings(node: ast.AST, constants: dict[str, tuple[str, ...]]) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return set(constants.get(node.id, ()))
    return set()


def _scanned_predicates(module: object) -> set[str]:
    """Predicate literals/constants fed to consumer helpers in ``module``'s source."""

    source = Path(module.__file__).read_text(encoding="utf-8")  # type: ignore[attr-defined]
    tree = ast.parse(source)
    constants = _module_string_constants(tree)
    found = {value for name, values in constants.items() if "PREDICATE" in name for value in values}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            func_name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            for position in _CONSUMER_HELPER_ARGS.get(func_name or "", ()):
                if position < len(node.args):
                    found.update(_arg_strings(node.args[position], constants))
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            names = {operand.id for operand in operands if isinstance(operand, ast.Name)}
            if names & {"canonical", "predicate"}:
                found.update(
                    operand.value
                    for operand in operands
                    if isinstance(operand, ast.Constant) and isinstance(operand.value, str)
                )
    return found


def test_consumer_source_literals_are_declared(registry) -> None:
    """Source-scan direction: literals fed to consumer helpers in
    ``filters/impl.py`` / ``score/flags.py`` must be declared in that file's
    declared tuple and classified in the census."""

    pred_registry = _registry(registry)
    produced = set(predicate_specs())
    classified = produced | set(DERIVED_PRODUCERS) | set(DECLARED_UNIMPLEMENTED)

    filter_literals = _scanned_predicates(fmd.filters.impl)
    flag_literals = _scanned_predicates(fmd.score.flags)

    undeclared_filters = filter_literals - set(FILTER_PREDICATES)
    assert not undeclared_filters, (
        "predicate literals/constants fed to filter consumer helpers but "
        f"missing from FILTER_PREDICATES: {sorted(undeclared_filters)} — "
        "declare them in fmd/filters/impl.py FILTER_PREDICATES"
    )
    undeclared_flags = flag_literals - set(FLAGS_CONSUMED_PREDICATES)
    assert not undeclared_flags, (
        "predicate literals/constants fed to flag consumer helpers but "
        f"missing from FLAGS_CONSUMED_PREDICATES: {sorted(undeclared_flags)} — "
        "declare them via OUTCOME_PREDICATES / *_PREDICATE in fmd/score/flags.py"
    )
    for literal in filter_literals | flag_literals:
        canonical = pred_registry.canonical_for(literal)
        assert canonical is not None, f"scanned literal {literal!r} is not a registry predicate"
        assert canonical in classified, (
            f"scanned literal {literal!r} (canonical {canonical!r}) has no census classification"
        )


def test_seats_intake_plausibility_band_rejects_out_of_band() -> None:
    """CR-44: seats.intake carries the sibling seat bands' sanity range.

    Evidence class: VERIFY — bounds follow the sibling seat bands
    (seats.total/admitted/quotas at 1-5000 / 0-5000) and the observed
    drained13 claims (11 claims, values 15-20). 5000 is a plausibility
    ceiling, not an expected range; tighten only on corpus evidence.
    """

    from fmd.extract.schemas import SeatMatrix
    from fmd.extract.schemas.base import ExtractedField
    from fmd.extract.validate import Bands, validate_document

    bands = Bands.load()
    band = bands.band("seats.intake")
    assert band is not None
    assert band.contains(20)
    assert not band.contains(99_999)
    assert not band.contains(0)

    text = "Sanctioned intake: 99999\n"
    document = SeatMatrix(intake=ExtractedField(quote="Sanctioned intake: 99999"))
    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)
    rejection = next(item for item in result.rejections if item.field == "intake")
    assert rejection.reason == "out_of_band"
