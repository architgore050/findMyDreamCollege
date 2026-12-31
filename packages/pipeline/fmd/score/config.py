"""Typed, immutable view of the scoring registry.

Scoring and cost code never read YAML directly: they receive this object built
from the validated :class:`fmd.config.models.WeightsConfig`, so a test can
supply the committed registry or a synthetic typed config and prove behaviour
is registry-driven. There is exactly one raw loader — ``load_registry`` — and
no ``extras`` passthrough.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from fmd.config.models import WeightsConfig
from fmd.score.predicates import PredicateRegistry, PredicateRegistryError
from fmd.score.quantiles import QuantileRules


@dataclass(frozen=True)
class InsightRules:
    method: str = "greedy_max_coverage"
    max_insights: int = 5
    require_predicate_diversity: bool = True
    always_include: tuple[str, ...] = ("filter_failures", "gaming_flags", "recognition_status")
    min_marginal_gain: float = 0.0


@dataclass(frozen=True)
class ScoringConfig:
    """Everything the scorer needs, and nothing about an applicant."""

    weights: Mapping[str, float]
    weights_version: str
    scorer_version: str
    min_claims_for_score: int
    min_claims_for_confidence: int
    min_components_for_composite: int
    single_claim_interval_half_width: float
    transforms: Mapping[str, Any]
    evidence_tiers: Mapping[str, Mapping[str, Any]]
    confidence_penalty_weights: Mapping[str, float]
    salary: QuantileRules
    insights: InsightRules
    predicates: PredicateRegistry | None = None
    filter_policy: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls, weights: WeightsConfig, predicates: Any | None = None
    ) -> ScoringConfig:
        """Build from the typed ``WeightsConfig`` (no second YAML/mapping parse).

        ``predicates`` is the ninth registry file. When omitted it is read from
        the same registry (``WeightsConfig`` carries no predicate map); a
        caller that supplies synthetic weights must pass it explicitly.
        """

        if not isinstance(weights, WeightsConfig):
            raise TypeError(
                "ScoringConfig.from_config requires a typed WeightsConfig; "
                "load config/*.yaml through fmd.config.load_registry"
            )

        registry: PredicateRegistry | None = None
        candidate = predicates
        if candidate is None:
            try:
                from fmd.config import get_registry

                candidate = get_registry().predicates
            except (PredicateRegistryError, RuntimeError, ValueError):
                # Validation reports the missing registry; scoring stays
                # unavailable rather than guessing bare predicate names.
                candidate = None
        if candidate is not None:
            registry = PredicateRegistry.from_config(candidate)

        return cls(
            weights=dict(weights.weights),
            weights_version=weights.weights_version,
            scorer_version=weights.scorer_version,
            min_claims_for_score=weights.min_claims_for_score,
            min_claims_for_confidence=weights.min_claims_for_confidence,
            min_components_for_composite=weights.min_components_for_composite,
            single_claim_interval_half_width=weights.single_claim_interval_half_width,
            transforms=dict(weights.transforms),
            evidence_tiers={
                name: {
                    "min_sources": tier.min_sources,
                    "min_claims": tier.min_claims,
                    "max_modelled_share": tier.max_modelled_share,
                }
                for name, tier in weights.evidence_tiers.items()
            },
            confidence_penalty_weights=dict(weights.confidence_penalties),
            salary=QuantileRules.from_config(weights.salary),
            insights=InsightRules(
                method=weights.insights.method,
                max_insights=weights.insights.max_insights,
                require_predicate_diversity=weights.insights.require_predicate_diversity,
                always_include=tuple(weights.insights.always_include),
                min_marginal_gain=weights.insights.min_marginal_gain,
            ),
            predicates=registry,
            filter_policy=weights.filter_policy.model_dump(),
        )

    def validate(self) -> list[str]:
        """Return problems instead of silently renormalising anything."""

        problems: list[str] = []
        if self.predicates is None:
            problems.append(
                "no predicate registry: config/predicates.yaml must be loaded so "
                "namespaced claims map to sub-score components"
            )
        total = sum(self.weights.values())
        if abs(total - 100.0) > 1e-6:
            problems.append(f"sub-score weights sum to {total:g}, expected 100")
        if any(weight < 0 for weight in self.weights.values()):
            problems.append("sub-score weights must be non-negative")
        if self.min_claims_for_score < 1:
            problems.append("min_claims_for_score must be >= 1")
        if self.min_components_for_composite < 1:
            problems.append("min_components_for_composite must be >= 1")
        if not 0.0 < self.single_claim_interval_half_width <= 50.0:
            problems.append("single_claim_interval_half_width must be within (0, 50]")
        if self.salary.min_n_for_empirical_quantile < 2:
            problems.append("salary.min_n_for_empirical_quantile must be >= 2")
        if self.salary.widen_interval_when_n_lt < 1:
            problems.append("salary.widen_interval_when_n_lt must be >= 1")
        if not 0.5 < self.salary.confidence < 1.0:
            problems.append("salary confidence must be between 0.5 and 1")
        for flag_id, penalty in self.confidence_penalty_weights.items():
            if not 0.0 <= float(penalty) < 1.0:
                problems.append(
                    f"confidence_penalties[{flag_id!r}] must satisfy 0 <= w < 1, "
                    f"got {penalty!r} (it is a multiplier penalty, not a share)"
                )
        return problems
