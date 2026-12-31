from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fmd.score.config import ScoringConfig
from fmd.score.evidence import ClaimIndex
from fmd.score.sub_scores import (
    SUB_SCORE_IDS,
    ScoreContext,
    apply_transform,
    compute_sub_scores,
    evidence_tier,
)

FIXTURE = Path(__file__).parent / "fixtures" / "score" / "sample_claims.json"


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scoring(registry) -> ScoringConfig:
    return ScoringConfig.from_config(registry.weights)


@pytest.fixture(scope="module")
def context(scoring, registry, fixture) -> ScoreContext:
    return ScoreContext(
        config=scoring,
        cost_rules=registry.cost_rules,
        profile=fixture["profile"],
    )


def test_extracted_evidence_sub_scores_are_known_and_modelled_only_one_is_unknown(
    fixture: dict, context: ScoreContext
) -> None:
    # The fixture's affordability inputs are modelled claims; under the
    # publishable boundary (ARCH-02) they are not score inputs, so
    # affordability_roi is UNKNOWN while every extracted-evidence
    # sub-score is known. UNKNOWN is a value: full [0, 100] interval.
    index = ClaimIndex.build(fixture["claims"])
    assert index.excluded_counts() == {"modelled_claim": 3}
    sub_scores = compute_sub_scores(index, context, profile=fixture["profile"])
    assert list(sub_scores) == list(SUB_SCORE_IDS)
    assert set(sub_scores) == set(context.config.weights)

    affordability = sub_scores["affordability_roi"]
    assert affordability.point is None
    assert (affordability.lo, affordability.hi) == (0.0, 100.0)
    assert affordability.n_claims == 0

    for name, score in sub_scores.items():
        if name == "affordability_roi":
            continue
        assert score.point is not None, name
        assert score.lo <= score.point <= score.hi, name
        assert score.n_claims >= context.config.min_claims_for_score
        assert score.evidence_tier in {
            "well_evidenced",
            "partial",
            "thin",
            "insufficient",
        }
        payload = score.as_dict()
        assert {"point", "lo", "hi", "n_claims", "n_sources", "evidence_tier"} <= set(payload)
        assert payload["measured"] is not None
        assert payload["prior_adjusted"] is not None


def test_unknown_is_zero_to_hundred_never_zero_or_fifty(
    scoring: ScoringConfig,
) -> None:
    context = ScoreContext(config=scoring, profile={})
    sub_scores = compute_sub_scores(ClaimIndex.build([]), context, profile={})
    for score in sub_scores.values():
        assert score.point is None
        assert score.lo == 0.0
        assert score.hi == 100.0
        assert score.evidence_tier == "insufficient"
        assert score.unknown_reason


def test_single_claim_is_scored_but_widened(scoring: ScoringConfig) -> None:
    # min_claims_for_score is 1: one strong claim is real evidence, but it is
    # never a complete score. The interval widens by sqrt(k/n).
    claim = {
        "predicate": "internship_to_offer_conversion_12m",
        "value": 0.7,
        "unit": "rate",
        "verification_status": "supported",
        "qualifier": {"denominator": 40},
        "claim_id": 1,
        "source_id": 1,
    }
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["outcomes"]
    assert score.point is not None
    assert score.n_claims == 1
    assert score.evidence_tier == "thin"
    assert score.widened is True
    assert score.lo < score.point < score.hi
    assert (score.lo, score.hi) != (0.0, 100.0)


def test_namespaced_predicate_reaches_the_component(scoring: ScoringConfig) -> None:
    claim = {
        "predicate": "seats.intake",
        "value": 100,
        "unit": "count",
        "verification_status": "supported",
        "claim_id": 1,
        "source_id": 1,
    }
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["admission_realism"]
    assert score.point is not None
    assert [component.name for component in score.components] == ["intake"]


def test_unit_mismatch_is_rejected_not_coerced(scoring: ScoringConfig) -> None:
    claim = {
        "predicate": "seats.intake",
        "value": 100,
        "unit": "months",
        "verification_status": "supported",
        "claim_id": 1,
        "source_id": 1,
    }
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["admission_realism"]
    assert score.point is None
    assert any("unit" in item["reason"] for item in score.rejected)


def test_unknown_predicate_is_reported(scoring: ScoringConfig) -> None:
    claim = {
        "predicate": "mystery.predicate",
        "value": 42,
        "verification_status": "supported",
        "claim_id": 1,
        "source_id": 1,
    }
    context = ScoreContext(config=scoring, profile={})
    assert context.config.predicates is not None
    assert context.config.predicates.unknown_predicates([claim]) == ("mystery.predicate",)
    scores = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})
    assert all(score.point is None for score in scores.values())


def test_shrinkage_keeps_measured_and_prior_adjusted_separate(
    scoring: ScoringConfig,
) -> None:
    claims = [
        {
            "predicate": "internship_to_offer_conversion_12m",
            "value": 0.72,
            "unit": "rate",
            "verification_status": "supported",
            "qualifier": {"denominator": 100},
            "claim_id": 1,
            "source_id": 1,
        },
        {
            "predicate": "registration_conversion_12m",
            "value": 0.65,
            "unit": "rate",
            "verification_status": "supported",
            "qualifier": {"denominator": 100},
            "claim_id": 2,
            "source_id": 2,
        },
    ]
    context = ScoreContext(config=scoring, peer_prior={"outcomes": 20.0}, profile={})
    score = compute_sub_scores(ClaimIndex.build(claims), context, profile={})["outcomes"]
    assert score.measured == pytest.approx(68.5)
    assert score.prior_adjusted is not None
    assert score.point == score.prior_adjusted
    assert 20.0 < score.prior_adjusted < score.measured
    assert score.widened is True
    # shrinkage weight n/(n+k) with k = min_claims_for_confidence
    expected = (2 / 7) * 68.5 + (5 / 7) * 20.0
    assert score.prior_adjusted == pytest.approx(expected, abs=0.01)


def test_no_shrinkage_when_evidence_is_sufficient(scoring: ScoringConfig) -> None:
    claims = [
        {
            "predicate": predicate,
            "value": value,
            "verification_status": "supported",
            "claim_id": index,
            "source_id": index,
        }
        for index, (predicate, value) in enumerate(
            [
                ("city_safety_index", 70),
                ("hostel_available", True),
                ("gender_safety_measures", True),
                ("support_services_count", 4),
                ("review_aspect_safety", 65),
            ],
            start=1,
        )
    ]
    context = ScoreContext(config=scoring, peer_prior={"student_life_safety": 20.0}, profile={})
    score = compute_sub_scores(ClaimIndex.build(claims), context, profile={})["student_life_safety"]
    assert score.n_claims == 5
    assert score.widened is False
    assert score.prior_adjusted == score.measured


def test_absent_prior_is_explicit_not_silent(scoring: ScoringConfig) -> None:
    claims = [
        {
            "predicate": "city_safety_index",
            "value": 70,
            "verification_status": "supported",
            "claim_id": 1,
            "source_id": 1,
        },
        {
            "predicate": "hostel_available",
            "value": True,
            "verification_status": "supported",
            "claim_id": 2,
            "source_id": 2,
        },
    ]
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build(claims), context, profile={})["student_life_safety"]
    assert score.shrinkage_inactive is True
    assert score.prior_adjusted == score.measured
    assert score.as_dict()["shrinkage_inactive"] is True


def test_configured_naac_transform_is_monotone(scoring: ScoringConfig) -> None:
    spec = scoring.transforms["naac_grade"]
    assert apply_transform("A++", spec) == 100.0
    assert apply_transform("A+", spec) == 90.0
    assert apply_transform("a +", spec) == 90.0
    assert apply_transform("A", spec) == 80.0
    # A+ and A are different bands: truncating the '+' is a wrong score.
    assert apply_transform("A+", spec) != apply_transform("A", spec)
    assert apply_transform("B++", spec) == 68.0
    assert apply_transform("B+", spec) == 60.0
    assert apply_transform("B", spec) == 52.0
    assert apply_transform("B+", spec) != apply_transform("B", spec)
    assert apply_transform("D", spec) == 10.0
    assert apply_transform("unknown-grade", spec) is None

    recognition = scoring.transforms["recognition_status"]
    assert apply_transform("recognised", recognition) == 100.0
    assert apply_transform("unrecognised", recognition) == 0.0
    assert apply_transform("unknown", recognition) is None

    hours = scoring.transforms["internship_hours"]
    assert apply_transform(900, hours) == pytest.approx(50.0)
    assert apply_transform(1800, hours) == 100.0


def _recognition_claim(value: str, **extra) -> dict:
    return {
        "predicate": "accreditation.institution_recognition_status",
        "value": value,
        "unit": "text",
        "verification_status": "supported",
        "claim_id": 1,
        "source_id": 1,
        **extra,
    }


def test_ugc_recognition_wording_is_parsed_before_the_transform(
    scoring: ScoringConfig,
) -> None:
    claim = _recognition_claim("2(f) & 12B", qualifier={"raw_value": "2(f) & 12B"})
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["academic_quality"]
    component = next(c for c in score.components if c.name == "institution_recognition_status")
    assert component.score == 100.0
    assert component.method == "config_transform:recognition_status"
    # The raw wording is never replaced by the parsed token.
    assert component.value == "2(f) & 12B"


def test_naac_grade_wording_uses_the_grade_transform(scoring: ScoringConfig) -> None:
    claim = _recognition_claim("Accredited by the NAAC with a 'B+' Grade")
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["academic_quality"]
    component = next(c for c in score.components if c.name == "institution_recognition_status")
    assert component.score == 60.0  # weights.yaml: B+ -> 60
    assert component.method == "config_transform:naac_grade"


def test_unreadable_recognition_wording_is_rejected_with_a_reason(
    scoring: ScoringConfig,
) -> None:
    claim = _recognition_claim("नैक ने संस्थान को 'ए' ग्रेड प्रदान किया है।")
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["academic_quality"]
    assert score.point is None
    assert score.lo == 0.0 and score.hi == 100.0
    assert any(
        rejected["reason"] == "value cannot be scored under the configured method"
        for rejected in score.rejected
    )


def test_latest_grade_does_not_shadow_an_older_ugc_status(scoring: ScoringConfig) -> None:
    """The newest status claim may be a grade; an older 12B claim still scores.

    Entity 279 (drained13ad): the latest institution recognition claim was a
    bare "A++" and the older "Section-III & 12B" claim under the same predicate
    was never tried, so academic quality rejected the entity. A grade never
    outranks a status whatever the recency (fmd.recognition).
    """
    older = _recognition_claim("Section-III & 12B", claim_id=1, observed_at="2024-01-01T00:00:00Z")
    newer = _recognition_claim("A++", claim_id=2, observed_at="2025-01-01T00:00:00Z")
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([older, newer]), context, profile={})[
        "academic_quality"
    ]
    component = next(c for c in score.components if c.name == "institution_recognition_status")
    assert component.claim_id == 1
    assert component.score == 100.0
    assert component.method == "config_transform:recognition_status"


def test_all_unreadable_recognition_claims_stay_unknown_and_are_rejected_per_claim(
    scoring: ScoringConfig,
) -> None:
    """UNKNOWN is a value with a reason; every unusable claim keeps its own entry."""
    claims = [
        _recognition_claim("Established under the State Universities Act", claim_id=1),
        _recognition_claim("NAAC accredited", claim_id=2),
    ]
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build(claims), context, profile={})["academic_quality"]
    assert score.point is None
    assert score.unknown_reason
    assert {entry["claim_id"] for entry in score.rejected} == {"1", "2"}
    assert all(
        entry["reason"] == "value cannot be scored under the configured method"
        for entry in score.rejected
    )


def test_bare_grade_in_a_recognition_slot_contributes_the_naac_transform(
    scoring: ScoringConfig,
) -> None:
    """A bare "A++" is the NAAC grade fact, scored by the grade map, never as a status."""
    claim = _recognition_claim("A++", claim_id=7)
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["academic_quality"]
    component = next(c for c in score.components if c.name == "institution_recognition_status")
    assert component.score == 100.0  # weights.yaml: A++ -> 100
    assert component.method == "config_transform:naac_grade"


def test_evidence_tier_thresholds_follow_config(scoring: ScoringConfig) -> None:
    tiers = scoring.evidence_tiers
    assert evidence_tier(10, 4, 0.1, tiers) == "well_evidenced"
    assert evidence_tier(4, 2, 0.5, tiers) == "partial"
    assert evidence_tier(1, 1, 1.0, tiers) == "thin"
    assert evidence_tier(0, 0, 0.0, tiers) == "insufficient"
    # modelled share above the well-evidenced ceiling demotes the tier
    assert evidence_tier(10, 4, 0.9, tiers) == "thin"


def test_flag_penalty_widens_the_component_interval(scoring: ScoringConfig) -> None:
    claims = [
        {
            "predicate": "p25_salary_to_col_ratio",
            "value": 2.4,
            "unit": "ratio",
            "verification_status": "supported",
            "claim_id": 9,
            "source_id": 1,
        },
        {
            "predicate": "registration_conversion_12m",
            "value": 0.65,
            "unit": "rate",
            "verification_status": "supported",
            "qualifier": {"denominator": 100},
            "claim_id": 10,
            "source_id": 2,
        },
    ]
    clean = ScoreContext(config=scoring, profile={})
    penalised = ScoreContext(config=scoring, flag_penalties={"9": 0.4}, profile={})
    index = ClaimIndex.build(claims)
    clean_score = compute_sub_scores(index, clean, profile={})["outcomes"]
    penalised_score = compute_sub_scores(index, penalised, profile={})["outcomes"]
    assert clean_score.point is not None
    assert penalised_score.point is not None
    # Compare component intervals: both sub-scores are sample-size widened.
    clean_component = next(c for c in clean_score.components if c.name == "p25_salary_to_col_ratio")
    penalised_component = next(
        c for c in penalised_score.components if c.name == "p25_salary_to_col_ratio"
    )
    assert penalised_component.lo < clean_component.lo
    assert penalised_component.hi > clean_component.hi


def _claim(predicate: str, value: object, **overrides: object) -> dict:
    payload: dict = {
        "predicate": predicate,
        "value": value,
        "verification_status": "supported",
        "claim_id": 1,
        "source_id": 1,
    }
    payload.update(overrides)
    return payload


def test_percent_scale_guard_does_not_inflate_percent_values(scoring: ScoringConfig) -> None:
    """CR-27: 0.5 with unit '%' is 0.5%, never 50%."""

    claim = _claim("salary_growth_3y", 0.5, unit="%")
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["outcomes"]
    component = next(c for c in score.components if c.name == "salary_growth_3y")
    assert component.score == pytest.approx(0.5)


def test_percent_scale_guard_converts_fraction_units(scoring: ScoringConfig) -> None:
    """CR-27: producer-shaped placement.rate (0.8, unit ratio) scores 80."""

    claim = _claim("placement.rate", 0.8, unit="ratio", qualifier={"denominator": 100}, claim_id=3)
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile={})["outcomes"]
    component = next(c for c in score.components if c.name == "rate")
    assert component.score == pytest.approx(80.0)
    assert component.claim_id == 3


def test_percentile_or_fraction_cutoff_yields_no_component(scoring: ScoringConfig) -> None:
    """CR-27: a percentile/fraction cutoff is never subtracted from aggregate %."""

    profile = {"marks": {"class12_aggregate_pct": 78}}
    context = ScoreContext(config=scoring, profile=profile)
    for unit, value in (("percentile", 70), ("ratio", 0.7)):
        claim = _claim("cutoff_pct", value, unit=unit, qualifier={"sd": 5})
        score = compute_sub_scores(ClaimIndex.build([claim]), context, profile=profile)[
            "admission_realism"
        ]
        assert all(c.name != "cutoff_pct" for c in score.components), unit

    # Same-scale aggregate-% eligibility still scores against the profile.
    claim = _claim("eligibility_min_aggregate_pct", 55, unit="percent")
    score = compute_sub_scores(ClaimIndex.build([claim]), context, profile=profile)[
        "admission_realism"
    ]
    assert any(c.name == "eligibility_min_aggregate_pct" for c in score.components)


def test_latest_claim_uses_numeric_id_order(scoring: ScoringConfig) -> None:
    """CR-35: ids 2 and 10 at one instant — numeric 10 is the latest."""

    claims = [
        _claim(
            "placement.rate",
            0.2,
            unit="ratio",
            qualifier={"denominator": 100},
            claim_id=2,
            observed_at="2026-01-01T00:00:00Z",
        ),
        _claim(
            "placement.rate",
            0.8,
            unit="ratio",
            qualifier={"denominator": 100},
            claim_id=10,
            observed_at="2026-01-01T00:00:00Z",
        ),
    ]
    context = ScoreContext(config=scoring, profile={})
    score = compute_sub_scores(ClaimIndex.build(claims), context, profile={})["outcomes"]
    component = next(c for c in score.components if c.name == "rate")
    assert component.claim_id == 10
    assert component.score == pytest.approx(80.0)


def test_cost_bands_read_snapshot_affordability_gap(scoring: ScoringConfig, registry) -> None:
    """CR-34: flag_above comes from snapshot.affordability_gap, not a missing attr."""

    from fmd.score.sub_scores import affordability_roi

    snapshot = SimpleNamespace(
        bands={
            "comfortable": {"max": 0.20},
            "manageable": {"max": 0.30},
            "stressed": {"max": 0.40},
        },
        dsr25=SimpleNamespace(value=0.22),
        affordability_gap=SimpleNamespace(value=2.0, flag_above=2.5),
    )
    context = ScoreContext(config=scoring, cost_rules=registry.cost_rules, profile={})
    score = affordability_roi(ClaimIndex.build([]), context, cost=snapshot)
    gap = next(c for c in score.components if c.name == "affordability_gap")
    # flag_above=2.5: value 2.0 sits 80% toward the bound -> score 20.
    # The old getattr(cost, "affordability") defaulted the bound to 1.0 -> 0.
    assert gap.score == pytest.approx(20.0)
    # No actual claim behind a snapshot-only component: no invented confidence.
    assert gap.lo == 0.0
    assert gap.hi == 100.0
