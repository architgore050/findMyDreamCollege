"""Scoring entrypoint: claims -> sub-scores -> composite -> insights (brief §11).

Numbers are computed here; the model router never emits a score. A score is
reproducible from ``(claims_hash, scorer_version, weights_version)``: identical
evidence and versions produce an identical payload apart from ``computed_at``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fmd.score.aggregate import (
    Composite,
    OutOfScopeProgramme,
    compare,
    composite,
    dominates,
    ensure_scoreable,
    is_scoreable,
    pareto_matrix,
)
from fmd.score.config import InsightRules, ScoringConfig
from fmd.score.evidence import (
    ClaimIndex,
    canonical_value,
    claims_hash,
)
from fmd.score.flags import GamingFlag, confidence_penalties, detect
from fmd.score.insights import (
    Insight,
    InsightSelection,
    from_filter_failures,
    from_gaming_flags,
    has_seats_evidence,
    recognition_insight,
    seats_thin_insight,
    select,
)
from fmd.score.quantiles import (
    QuantileEstimate,
    QuantileRules,
    estimate,
    from_mean_median,
    from_mean_only,
    from_median_iqr,
    from_median_range,
)
from fmd.score.sub_scores import (
    ComponentScore,
    ScoreContext,
    SubScore,
    best_recognition_claim,
    compute_sub_scores,
)

__all__ = [
    "ComponentScore",
    "Composite",
    "GamingFlag",
    "Insight",
    "InsightRules",
    "InsightSelection",
    "OutOfScopeProgramme",
    "QuantileEstimate",
    "QuantileRules",
    "ScoreContext",
    "ScoreResult",
    "ScoringConfig",
    "SubScore",
    "compare",
    "composite",
    "dominance_matrix",
    "dominates",
    "ensure_scoreable",
    "estimate",
    "from_mean_median",
    "from_mean_only",
    "from_median_iqr",
    "from_median_range",
    "is_scoreable",
    "score_programme",
]


@dataclass(frozen=True)
class ScoreResult:
    entity_id: int | None
    scorer_version: str
    weights_version: str
    claims_hash: str
    sub_scores: Mapping[str, SubScore]
    composite: Composite
    evidence_tier: str
    computed_at: datetime
    insights: InsightSelection | None = None
    gaming_flags: tuple[GamingFlag, ...] = ()
    assumptions: tuple[str, ...] = field(default_factory=tuple)
    unknown_predicates: tuple[str, ...] = ()
    alias_predicates: tuple[str, ...] = ()
    predicate_registry_version: str | None = None
    #: Claims the verifier did not support, kept out of every sub-score with
    #: a short-code reason (``verification_rejected`` /
    #: ``verification_unverified``). Audit trail only: they fed nothing.
    excluded_claims: tuple[Mapping[str, Any], ...] = ()
    #: sha256 of the canonical profile this score was computed under (the
    #: profile itself is never persisted). ``cutoff_margin`` components read
    #: profile marks, so a score must name the profile it was computed for.
    profile_hash: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "scorer_version": self.scorer_version,
            "weights_version": self.weights_version,
            "claims_hash": self.claims_hash,
            "sub_scores": {key: value.as_dict() for key, value in self.sub_scores.items()},
            "composite": self.composite.as_dict(),
            "evidence_tier": self.evidence_tier,
            "computed_at": self.computed_at.isoformat(),
            "insights": None if self.insights is None else self.insights.as_dict(),
            "gaming_flags": [flag.as_dict() for flag in self.gaming_flags],
            "assumptions": list(self.assumptions),
            "unknown_predicates": list(self.unknown_predicates),
            "alias_predicates": list(self.alias_predicates),
            "predicate_registry_version": self.predicate_registry_version,
            "excluded_claims": [dict(item) for item in self.excluded_claims],
            "profile_hash": self.profile_hash,
        }

    def to_score_create(self) -> dict[str, Any]:
        """Payload compatible with :class:`fmd.db.repositories.ScoreCreate`.

        ``result`` carries the full :meth:`as_dict` payload (composite
        bounds and components, gaming flags, assumptions, unknown/alias
        predicates, predicate-registry version, excluded claims,
        ``profile_hash``) into ``scores.result_json``: nothing the API or
        an auditor can read from a live result is silently dropped at
        persistence. The flat columns remain the queryable identity/summary
        (entity, versions, claims_hash, composite, tier) plus the
        ``sub_scores`` mapping the API serves.
        """

        return {
            "entity_id": self.entity_id,
            "scorer_version": self.scorer_version,
            "weights_version": self.weights_version,
            "claims_hash": self.claims_hash,
            "sub_scores": {key: value.as_dict() for key, value in self.sub_scores.items()},
            "evidence_tier": self.evidence_tier,
            "composite": self.composite.point,
            "composite_lo": self.composite.lo,
            "composite_hi": self.composite.hi,
            "computed_at": self.computed_at,
            "result": self.as_dict(),
        }


def score_programme(
    entity_id: int | None,
    programme: Any,
    profile: Any,
    claims: Sequence[Any],
    *,
    config: ScoringConfig | None = None,
    cost: Any = None,
    cost_rules: Any = None,
    peer_prior: Mapping[str, float] | None = None,
    filter_decisions: Sequence[Any] = (),
    insight_candidates: Sequence[Insight] = (),
    now: datetime | None = None,
    repo_excluded_claims: Sequence[Mapping[str, Any]] = (),
) -> ScoreResult:
    """Score one programme from its claims.

    ``entity_id`` is the id of the institution entity the programme belongs to
    (``programme.institution_id``), never the programme row id: scores and
    insight sets reference ``entities(id)``, and the idempotency lookups key on
    the entity.

    ``cost`` is an optional :class:`fmd.cost.CostSnapshot`; when supplied it
    feeds ``affordability_roi`` without recomputation.

    ``repo_excluded_claims`` carries repository-side exclusion summaries
    (``claim_id``/``predicate``/``verification_status``/``reason``) for
    claims the publishable SQL load already kept out — merged into the
    result's ``excluded_claims`` audit trail so counting survives the
    boundary (patch-review M1). They feed no sub-score.
    """

    if config is None:
        from fmd.config import get_registry

        registry = get_registry()
        scoring = ScoringConfig.from_config(registry.weights, registry.predicates)
        if cost_rules is None:
            cost_rules = registry.cost_rules
    else:
        scoring = config
    # W9/D38 guard, independent of the orchestration loop: an out-of-scope
    # programme (rule-excluded, semantic `no`, or `uncertain` awaiting review)
    # or one whose materialisation still needs review must never be scored,
    # whoever the caller is. `in_scope` is absent on pre-W9 rows and test
    # views, which stay scoreable. Callers pass a row object *or* its
    # `model_dump` mapping, so both shapes are read.
    ensure_scoreable(programme, entity_id)
    index = ClaimIndex.build(claims)

    problems = scoring.validate()
    if problems:
        raise ValueError("invalid scoring config: " + "; ".join(problems))

    predicate_registry = scoring.predicates
    assert predicate_registry is not None  # validate() guarantees it
    unknown_predicates = predicate_registry.unknown_predicates(index)
    alias_predicates = predicate_registry.alias_predicates(index)

    flags = detect(index, scoring.confidence_penalty_weights)
    penalties = confidence_penalties(flags)

    context = ScoreContext(
        config=scoring,
        peer_prior=dict(peer_prior or {}),
        flag_penalties=penalties,
        profile=profile,
        cost_rules=cost_rules,
    )
    sub_scores = compute_sub_scores(index, context, profile=profile, cost=cost)
    aggregate = composite(sub_scores, scoring, programme=programme)

    mandatory: list[Insight] = []
    mandatory.extend(from_filter_failures(filter_decisions))
    mandatory.extend(from_gaming_flags(flags))
    # Most specific first: programme recognition, then the institution
    # recognition a materialised programme row inherits from its institute.
    # The newest readable claim wins; an unreadable newer claim never shadows
    # an older readable one (see fmd.recognition.choose_recognition_claim).
    recognition_claim = best_recognition_claim(
        index,
        (
            ("accreditation.recognition_status", "recognition_status"),
            ("accreditation.institution_recognition_status",),
        ),
    )
    status = (
        getattr(programme, "recognition_status", None)
        if not isinstance(programme, Mapping)
        else programme.get("recognition_status")
    )
    mandatory.append(recognition_insight(recognition_claim, status))
    # A programme with no seats.intake claim is an evidence shell: it must not
    # look identical to a backed one. The mandatory insight names the absence
    # (thin/no-seats, UNKNOWN) without changing any score — seats are never
    # scored as 0 or 50.
    if not has_seats_evidence(programme, index):
        mandatory.append(seats_thin_insight())

    selection = select(
        tuple(insight_candidates),
        mandatory=tuple(mandatory),
        max_insights=scoring.insights.max_insights,
        min_marginal_gain=scoring.insights.min_marginal_gain,
        require_predicate_diversity=scoring.insights.require_predicate_diversity,
    )

    tier = aggregate.evidence_tier
    # Sanity: a programme with zero claims cannot be better than insufficient.
    if not index:
        tier = "insufficient"

    return ScoreResult(
        entity_id=entity_id,
        scorer_version=scoring.scorer_version,
        weights_version=scoring.weights_version,
        claims_hash=claims_hash(index),
        sub_scores=sub_scores,
        composite=aggregate,
        evidence_tier=tier,
        computed_at=now or datetime.now(UTC),
        insights=selection,
        gaming_flags=flags,
        assumptions=(
            "sub-score component weights are equal within a sub-score; "
            "sub-score weights come from config/weights.yaml",
            "predicate -> component mapping comes from config/predicates.yaml; "
            "unknown predicates are reported, never guessed",
            "a subset composite is partial: its interval carries the full [0,100] "
            "mass of every unknown component",
        ),
        unknown_predicates=unknown_predicates,
        alias_predicates=alias_predicates,
        predicate_registry_version=predicate_registry.version,
        # Reasons come from the index's stored partition reasons, aligned
        # with excluded_claims — recomputing the predicate here would lose
        # the supersedes-qualifier retirement set and record None (M2).
        excluded_claims=tuple(
            {
                "claim_id": claim.claim_id,
                "predicate": claim.predicate,
                "verification_status": claim.verification_status,
                "reason": reason,
            }
            for claim, reason in zip(index.excluded_claims, index.excluded_reasons, strict=True)
        )
        + tuple(dict(item) for item in repo_excluded_claims),
        profile_hash=_profile_hash(profile),
    )


def _profile_hash(profile: Any) -> str:
    """Stable sha256 of a canonical profile projection (profile never stored)."""

    payload = json.dumps(
        canonical_value(profile),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dominance_matrix(
    results: Mapping[str, ScoreResult],
) -> dict[str, dict[str, Any]]:
    """Pareto matrix over sub-score points, with explicit non-comparability."""

    rows = {
        key: {name: score.as_dict() for name, score in result.sub_scores.items()}
        for key, result in results.items()
    }
    return pareto_matrix(rows)
