"""Seven sub-scores from extracted claims (brief §11).

Each sub-score returns ``{point, lo, hi, n_claims, n_sources, evidence_tier}``
plus the diagnostics the UI needs. Nothing here calls a model, and nothing here
turns missing evidence into a value: a sub-score with too few usable claims is
``UNKNOWN`` with interval ``[0, 100]`` and ``point=None``.

Monotone maps (NAAC grade, recognition status, internship hours, seats) come from
``config/weights.yaml:transforms``. Where the registry has no map for a needed
quantity the component records ``method="modelled_*"`` and the gap is listed in
the final report; no tuned numeric weight is hardcoded.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

from fmd.recognition import (
    choose_recognition_claim,
    parse_recognition_value,
    recognition_grade,
    recognition_rank,
)
from fmd.score.config import ScoringConfig
from fmd.score.evidence import (
    ClaimIndex,
    ClaimView,
    denominator,
    is_rate_claim,
    numeric,
)
from fmd.score.predicates import PredicateRegistry, PredicateRuleView, period_present

TIER_ORDER = ("well_evidenced", "partial", "thin", "insufficient")
SUB_SCORE_IDS = (
    "outcomes",
    "clinical_training",
    "academic_quality",
    "affordability_roi",
    "financing_feasibility",
    "student_life_safety",
    "admission_realism",
)
ZERO_TO_HUNDRED = (0.0, 100.0)


# --------------------------------------------------------------------------- models


@dataclass(frozen=True)
class ComponentScore:
    name: str
    label: str
    value: Any
    score: float
    lo: float
    hi: float
    method: str
    claim_id: int | str | None = None
    source_id: str | int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "value": self.value,
            "score": round(self.score, 2),
            "lo": round(self.lo, 2),
            "hi": round(self.hi, 2),
            "method": self.method,
            "claim_id": self.claim_id,
            "source_id": self.source_id,
        }


@dataclass(frozen=True)
class SubScore:
    point: float | None
    lo: float
    hi: float
    n_claims: int
    n_sources: int
    evidence_tier: str
    measured: float | None = None
    prior_adjusted: float | None = None
    components: tuple[ComponentScore, ...] = ()
    unknown_reason: str | None = None
    modelled_share: float = 0.0
    widened: bool = False
    shrinkage_inactive: bool = False
    rejected: tuple[dict[str, str], ...] = ()

    @property
    def known(self) -> bool:
        return self.point is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "point": None if self.point is None else round(self.point, 2),
            "lo": round(self.lo, 2),
            "hi": round(self.hi, 2),
            "n_claims": self.n_claims,
            "n_sources": self.n_sources,
            "evidence_tier": self.evidence_tier,
            "measured": None if self.measured is None else round(self.measured, 2),
            "prior_adjusted": (
                None if self.prior_adjusted is None else round(self.prior_adjusted, 2)
            ),
            "components": [c.as_dict() for c in self.components],
            "unknown_reason": self.unknown_reason,
            "modelled_share": round(self.modelled_share, 4),
            "widened": self.widened,
            "shrinkage_inactive": self.shrinkage_inactive,
            "rejected": list(self.rejected),
        }


@dataclass(frozen=True)
class ScoreContext:
    config: ScoringConfig
    peer_prior: Mapping[str, float] = field(default_factory=dict)
    flag_penalties: Mapping[str, float] = field(default_factory=dict)
    profile: Any = None
    cost_rules: Any = None

    def penalty_for(self, claim: ClaimView) -> float:
        if claim.claim_id is None:
            return 0.0
        try:
            return max(0.0, float(self.flag_penalties.get(str(claim.claim_id), 0.0)))
        except (TypeError, ValueError):
            return 0.0


def unknown_sub_score(reason: str, *, n_claims: int = 0, n_sources: int = 0) -> SubScore:
    return SubScore(
        point=None,
        lo=ZERO_TO_HUNDRED[0],
        hi=ZERO_TO_HUNDRED[1],
        n_claims=n_claims,
        n_sources=n_sources,
        evidence_tier="insufficient",
        unknown_reason=reason,
        shrinkage_inactive=True,
    )


# --------------------------------------------------------------------------- transforms


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def apply_transform(raw: Any, spec: Mapping[str, Any] | None) -> float | None:
    """Apply a configured monotone transform to a raw value."""

    if spec is None:
        return None
    kind = str(spec.get("type", "")).strip()
    if kind == "ordinal":
        mapping = spec.get("map") or {}
        value = str(raw)
        if value in mapping:
            mapped = mapping[value]
        else:
            normalised = value.strip().upper().replace(" ", "")
            lookup = {str(k).strip().upper().replace(" ", ""): v for k, v in mapping.items()}
            mapped = lookup.get(normalised)
        if mapped is None:
            return None
        return clamp(float(mapped))
    number = numeric(raw)
    if number is None:
        return None
    raw = number
    if kind == "piecewise":
        points = sorted((float(x), float(y)) for x, y in spec.get("points") or [])
        if not points:
            return None
        if raw <= points[0][0]:
            return clamp(points[0][1])
        if raw >= points[-1][0]:
            return clamp(points[-1][1])
        for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
            if x0 <= raw <= x1:
                if x1 == x0:
                    return clamp(y1)
                share = (raw - x0) / (x1 - x0)
                return clamp(y0 + share * (y1 - y0))
        return None
    if kind == "log":
        scale = float(spec.get("scale", 0) or 0)
        if scale <= 0:
            return None
        return clamp(100.0 * math.log1p(max(raw, 0.0)) / math.log1p(scale))
    if kind == "linear":
        low = float(spec.get("min", 0.0))
        high = float(spec.get("max", 100.0))
        if high <= low:
            return None
        return clamp(100.0 * (raw - low) / (high - low))
    return None


def evidence_tier(
    n_claims: int,
    n_sources: int,
    modelled_share: float,
    tiers: Mapping[str, Mapping[str, Any]],
) -> str:
    """Classify evidence using ``weights.yaml:evidence_tiers`` thresholds."""

    for name in TIER_ORDER:
        spec = tiers.get(name)
        if spec is None:
            continue
        if (
            n_sources >= int(spec.get("min_sources", 0))
            and n_claims >= int(spec.get("min_claims", 0))
            and modelled_share <= float(spec.get("max_modelled_share", 1.0))
        ):
            return name
    return "insufficient"


# --------------------------------------------------------------------------- components


@dataclass(frozen=True)
class ComponentSpec:
    """How one registry predicate becomes a 0..100 component."""

    name: str
    predicate: str
    label: str
    kind: str
    unit_kind: str | None = None
    transform: str | None = None
    scale: float = 1.0
    requires_denominator: bool = False
    requires_period: bool = False
    factor: float = 1.0


def _registry(context: ScoreContext) -> PredicateRegistry:
    registry = context.config.predicates
    if registry is None:
        raise ValueError("scoring config has no predicate registry; load config/predicates.yaml")
    return registry


def _specs_for(registry: PredicateRegistry, component: str) -> tuple[ComponentSpec, ...]:
    """Build component specs from the registry, never from hardcoded names."""

    specs: list[ComponentSpec] = []
    for rule in registry.rules_for(component):
        if rule.kind == "cost_band":
            continue  # affordability_roi bands are applied in its own function
        specs.append(
            ComponentSpec(
                name=rule.predicate.rsplit(".", 1)[-1],
                predicate=rule.predicate,
                label=rule.label,
                kind=str(rule.kind),
                unit_kind=rule.unit_kind,
                transform=rule.transform,
                scale=rule.scale,
                requires_denominator=rule.requires_denominator,
                requires_period=rule.requires_period,
                factor=rule.factor,
            )
        )
    return tuple(specs)


def _claim_id_order(claim_id: object) -> tuple[float, str]:
    """Numeric claim-id order (CR-35): ids 2 and 10 sort as 2 < 10, not "10" < "2"."""

    if isinstance(claim_id, bool) or claim_id is None:
        numeric = float("-inf")
    else:
        try:
            numeric = float(claim_id)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            numeric = float("-inf")
    return (numeric, str(claim_id))


def _claim_order(claim: ClaimView) -> tuple[str, float, str]:
    """Recency order: observed date, then numeric claim id (latest-claim order)."""

    observed = claim.observed_at.isoformat() if claim.observed_at else ""
    numeric, textual = _claim_id_order(claim.claim_id)
    return (observed, numeric, textual)


def _latest_for_rule(
    registry: PredicateRegistry, index: ClaimIndex, rule: PredicateRuleView
) -> ClaimView | None:
    """Latest claim for a canonical predicate, including declared aliases."""

    names = [rule.predicate, *registry.aliases_for(rule.predicate)]
    candidates = [claim for name in names for claim in index.all(name)]
    if not candidates:
        return None
    return max(candidates, key=_claim_order)


def _recognition_claim_for_rule(
    registry: PredicateRegistry,
    index: ClaimIndex,
    rule: PredicateRuleView,
    rejected: list[dict[str, str]],
) -> ClaimView | None:
    """Best readable claim for one recognition rule; every unusable claim is recorded.

    Recognition wording accumulates: the newest claim can be unreadable while
    an older one still proves the status, so the walk never stops at the first
    claim. Each claim the registry refuses, or that reads as no configured
    value, keeps its own ``rejected`` entry; the entity is scored from the best
    readable claim (a real status outranks a NAAC grade, see
    :func:`fmd.recognition.choose_recognition_claim`).
    """

    names = (rule.predicate, *registry.aliases_for(rule.predicate))
    claims = [claim for name in names for claim in index.all(name)]
    if not claims:
        return None

    def rank(claim: ClaimView) -> int | None:
        if registry.rejects(claim, rule) is not None:
            return None
        return recognition_rank(claim.value)

    best, _ = choose_recognition_claim(
        ((claims, names),),
        predicate_of=lambda claim: claim.predicate,
        order=_claim_order,
        rank=rank,
    )
    for claim in claims:
        reason = registry.rejects(claim, rule)
        if reason is None and rank(claim) is None:
            reason = "value cannot be scored under the configured method"
        if reason is not None:
            rejected.append(
                {
                    "predicate": claim.predicate,
                    "claim_id": str(claim.claim_id),
                    "reason": reason,
                }
            )
    return best


def best_recognition_claim(index: ClaimIndex, pools: Sequence[Sequence[str]]) -> ClaimView | None:
    """Best readable recognition claim across predicate pools, in priority order.

    Pools are predicate-name groups ordered most specific first (programme
    recognition before institution recognition). The first readable claim wins;
    when every claim is unreadable the first pool's best claim is kept so the
    caller still names a real claim id instead of None.
    """

    grouped = tuple(
        ([claim for name in names for claim in index.all(name)], tuple(names)) for names in pools
    )
    best, fallback = choose_recognition_claim(
        grouped,
        predicate_of=lambda claim: claim.predicate,
        order=_claim_order,
        rank=lambda claim: recognition_rank(claim.value),
    )
    return best if best is not None else fallback


def _profile_get(profile: Any, path: str, default: Any = None) -> Any:
    node = profile
    for part in path.split("."):
        if node is None:
            return default
        node = node.get(part) if isinstance(node, Mapping) else getattr(node, part, None)
    return default if node is None else node


#: Unit spellings that declare a fraction scale (0.8 means 80%).
_FRACTION_UNITS = frozenset({"rate", "ratio", "fraction", "unitless"})

#: Unit spellings that declare an already-percent scale (0.5 means 0.5%).
_PERCENT_UNITS = frozenset({"%", "percent", "pct", "percentage"})


def _is_fraction_scaled(claim: ClaimView, unit_kind: str | None = None) -> bool:
    """True when the claim's *declared* scale is a fraction, never by magnitude.

    CR-27: conversion is decided by the declared unit (or a registry
    ``ratio`` unit kind when no unit is declared), never by ``value <= 1`` —
    a 0.5% growth claim must stay 0.5, not become 50.
    """

    unit = (claim.unit or "").strip().lower()
    if unit in _FRACTION_UNITS:
        return True
    if unit:
        return False
    value = claim.number
    return unit_kind == "ratio" and value is not None and value <= 1.0


def _percent_value(
    claim: ClaimView, factor: float = 1.0, *, unit_kind: str | None = None
) -> float | None:
    value = claim.number
    if value is None:
        return None
    if _is_fraction_scaled(claim, unit_kind):
        value *= 100.0
    return clamp(value * factor)


def _cutoff_scale_mismatch(claim: ClaimView) -> bool:
    """True when a cutoff claim is not on the profile's aggregate-% scale (CR-27).

    Percentile/marks scales and fraction scales cannot be subtracted from a
    class-12 aggregate percentage: the margin component is refused instead
    of scoring a meaningless difference.
    """

    unit = (claim.unit or "").strip().lower()
    if unit in _FRACTION_UNITS:
        return True
    if unit in {"percentile", "percentile_rank", "pctl", "rank", "marks", "mark"}:
        return True
    for key in ("scale", "cutoff_scale", "value_scale"):
        declared = str(claim.qualifier.get(key) or "").strip().lower()
        if "percentile" in declared or "mark" in declared:
            return True
    return False


def _presence_value(claim: ClaimView) -> float | None:
    value = claim.value
    if isinstance(value, bool):
        return 100.0 if value else 0.0
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"yes", "true", "available", "present", "published"}:
            return 100.0
        if normalised in {"no", "false", "none", "absent", "not available"}:
            return 0.0
        return None
    number = numeric(value)
    if number is None:
        return None
    return 100.0 if number > 0 else 0.0


def _saturating_value(raw: float, scale: float) -> float:
    """Monotone 0..100 curve for unbounded counts: ``100 * (1 - exp(-x/scale))``."""

    if raw <= 0:
        return 0.0
    if scale <= 0:
        return None  # type: ignore[return-value]
    return clamp(100.0 * (1.0 - math.exp(-raw / scale)))


def _decay_value(raw: float, scale: float) -> float | None:
    if raw < 0 or scale <= 0:
        return None
    return clamp(100.0 * math.exp(-raw / scale))


def _margin_value(margin: float, scale: float) -> float | None:
    if scale <= 0:
        return None
    return clamp(100.0 * NormalDist().cdf(margin / scale))


def _component_score(
    spec: ComponentSpec,
    claim: ClaimView,
    context: ScoreContext,
    *,
    profile: Any,
) -> ComponentScore | None:
    if spec.requires_period and not period_present(claim):
        return None
    if spec.requires_denominator and is_rate_claim(claim) and denominator(claim) is None:
        return None

    raw = claim.number
    if spec.kind == "percent":
        score = _percent_value(claim, spec.factor, unit_kind=spec.unit_kind)
        method = "unit_rate" if _is_fraction_scaled(claim, spec.unit_kind) else "unit_percent"
    elif spec.kind == "presence":
        score = _presence_value(claim)
        method = "presence"
    elif spec.kind == "transform":
        # Recognition claims carry the regulator's wording, not a vocabulary
        # token: parse it first (fmd.recognition) and score the parsed value
        # with the transform that can read it. The raw wording is never
        # mutated; it stays the claim's value (and, when extraction
        # normalised it, qualifier_json.raw_value).
        transform = spec.transform or ""
        value = claim.value
        if transform == "recognition_status":
            # A bare grade token has no context word for the parser but is
            # still the NAAC grade fact: it is scored by the grade map, never
            # as a status (a grade is quality evidence, not recognition).
            grade = recognition_grade(value)
            if grade is not None:
                value, transform = grade, "naac_grade"
            else:
                parsed = parse_recognition_value(value)
                if parsed.transform is None:
                    return None
                value, transform = parsed.value, parsed.transform
        score = apply_transform(value, context.config.transforms.get(transform))
        method = f"config_transform:{transform}"
    elif spec.kind == "saturating":
        score = None if raw is None else _saturating_value(raw, spec.scale)
        method = f"modelled_saturating:scale={spec.scale:g}"
    elif spec.kind == "decay":
        score = None if raw is None else _decay_value(raw, spec.scale)
        method = f"modelled_decay:scale={spec.scale:g}"
    elif spec.kind == "cutoff_margin" or spec.kind == "eligibility_margin":
        if raw is None or _cutoff_scale_mismatch(claim):
            return None
        marks = numeric(_profile_get(profile, "marks.class12_aggregate_pct"))
        if marks is None:
            return None
        scale = numeric(claim.qualifier.get("sd")) or spec.scale
        score = _margin_value(marks - raw, scale)
        method = f"modelled_margin:sd={scale:g}"
    else:  # pragma: no cover - spec table is closed
        return None

    if score is None:
        return None

    confidence = claim.effective_confidence * (1.0 - min(1.0, context.penalty_for(claim)))
    confidence = min(1.0, max(0.0, confidence))
    lo = clamp(score - (1.0 - confidence) * score)
    hi = clamp(score + (1.0 - confidence) * (100.0 - score))
    return ComponentScore(
        name=spec.name,
        label=spec.label,
        value=claim.value,
        score=score,
        lo=lo,
        hi=hi,
        method=method,
        claim_id=claim.claim_id,
        source_id=claim.source_id,
    )


def _collect(
    specs: Sequence[ComponentSpec],
    index: ClaimIndex,
    context: ScoreContext,
    *,
    profile: Any,
    extra_claims: Sequence[ClaimView] = (),
) -> tuple[list[ComponentScore], list[ClaimView], list[dict[str, str]]]:
    registry = _registry(context)
    components: list[ComponentScore] = []
    used: list[ClaimView] = []
    rejected: list[dict[str, str]] = []
    for spec in specs:
        rule = registry.resolve(spec.predicate)
        if rule is None:  # pragma: no cover - registry validated at load time
            continue
        if spec.kind == "transform" and spec.transform == "recognition_status":
            found = _recognition_claim_for_rule(registry, index, rule, rejected)
        else:
            found = _latest_for_rule(registry, index, rule)
        if found is None:
            continue
        reason = registry.rejects(found, rule)
        if reason is not None:
            rejected.append(
                {
                    "predicate": found.predicate,
                    "claim_id": str(found.claim_id),
                    "reason": reason,
                }
            )
            continue
        component = _component_score(spec, found, context, profile=profile)
        if component is None:
            rejected.append(
                {
                    "predicate": found.predicate,
                    "claim_id": str(found.claim_id),
                    "reason": "value cannot be scored under the configured method",
                }
            )
            continue
        components.append(component)
        used.append(found)
    for claim in extra_claims:
        used.append(claim)
    return components, used, rejected


def _finalise(
    components: Sequence[ComponentScore],
    used: Sequence[ClaimView],
    context: ScoreContext,
    sub_score_id: str,
    *,
    extra_claims: Sequence[ClaimView] = (),
    rejected: Sequence[Mapping[str, str]] = (),
) -> SubScore:
    config = context.config
    rejected_tuple = tuple(dict(item) for item in rejected)
    claims_pair = list(used) + list(extra_claims)
    n_claims = len({str(c.claim_id) if c.claim_id is not None else id(c) for c in claims_pair})
    n_sources = len({str(c.source_id) for c in claims_pair if c.source_id is not None})
    modelled = sum(1 for c in claims_pair if c.method == "modelled")
    modelled_share = (modelled / n_claims) if n_claims else 0.0
    tier = evidence_tier(n_claims, n_sources, modelled_share, config.evidence_tiers)

    if not components:
        unknown = unknown_sub_score(
            f"no usable evidence for {sub_score_id}", n_claims=n_claims, n_sources=n_sources
        )
        return SubScore(
            point=unknown.point,
            lo=unknown.lo,
            hi=unknown.hi,
            n_claims=unknown.n_claims,
            n_sources=unknown.n_sources,
            evidence_tier=unknown.evidence_tier,
            unknown_reason=unknown.unknown_reason,
            shrinkage_inactive=True,
            rejected=rejected_tuple,
        )
    if n_claims < config.min_claims_for_score:
        return SubScore(
            point=None,
            lo=0.0,
            hi=100.0,
            n_claims=n_claims,
            n_sources=n_sources,
            evidence_tier="insufficient",
            measured=None,
            components=tuple(components),
            unknown_reason=(
                f"{n_claims} usable claims < min_claims_for_score={config.min_claims_for_score}"
            ),
            modelled_share=modelled_share,
            shrinkage_inactive=True,
            rejected=rejected_tuple,
        )

    weights = [1.0 for _ in components]
    total = sum(weights)
    measured = sum(c.score * w for c, w in zip(components, weights, strict=True)) / total
    lo = sum(c.lo * w for c, w in zip(components, weights, strict=True)) / total
    hi = sum(c.hi * w for c, w in zip(components, weights, strict=True)) / total

    prior = context.peer_prior.get(sub_score_id)
    threshold = config.min_claims_for_confidence
    widened = False
    shrinkage_inactive = prior is None
    if n_claims < threshold:
        # A single strong claim is real evidence but a wide one. Widen the
        # interval by sqrt(k/n) whether or not a peer prior exists; never
        # invent a central value.
        widen = math.sqrt(threshold / max(n_claims, 1))
        if prior is not None:
            shrink = n_claims / (n_claims + threshold) if (n_claims + threshold) else 0.0
            adjusted = shrink * measured + (1.0 - shrink) * float(prior)
            lo = clamp(adjusted - (adjusted - lo) * widen)
            hi = clamp(adjusted + (hi - adjusted) * widen)
        else:
            adjusted = measured
            # Claim confidence can be 1.0 for a single perfectly-copied span;
            # that is not sample representativeness. Widen from the larger
            # existing half-width, with the configured floor so n=1 is visibly
            # uncertain rather than falsely precise.
            half = max(adjusted - lo, hi - adjusted)
            if half <= 0.0:
                half = context.config.single_claim_interval_half_width
            lo = clamp(adjusted - half * widen)
            hi = clamp(adjusted + half * widen)
        widened = True
    else:
        # No suppliable prior: never invent one. Report measured unchanged.
        adjusted = measured

    return SubScore(
        point=adjusted,
        lo=lo,
        hi=hi,
        n_claims=n_claims,
        n_sources=n_sources,
        evidence_tier=tier,
        measured=measured,
        prior_adjusted=adjusted,
        components=tuple(components),
        modelled_share=modelled_share,
        widened=widened,
        shrinkage_inactive=shrinkage_inactive,
        rejected=rejected_tuple,
    )


# --------------------------------------------------------------------------- sub-scores


def outcomes(
    index: ClaimIndex, context: ScoreContext, *, profile: Any = None, cost: Any = None
) -> SubScore:
    registry = _registry(context)
    components, used, rejected = _collect(
        _specs_for(registry, "outcomes"), index, context, profile=profile
    )
    return _finalise(components, used, context, "outcomes", rejected=rejected)


def clinical_training(
    index: ClaimIndex, context: ScoreContext, *, profile: Any = None, cost: Any = None
) -> SubScore:
    registry = _registry(context)
    components, used, rejected = _collect(
        _specs_for(registry, "clinical_training"), index, context, profile=profile
    )
    return _finalise(components, used, context, "clinical_training", rejected=rejected)


def academic_quality(
    index: ClaimIndex, context: ScoreContext, *, profile: Any = None, cost: Any = None
) -> SubScore:
    registry = _registry(context)
    components, used, rejected = _collect(
        _specs_for(registry, "academic_quality"), index, context, profile=profile
    )
    return _finalise(components, used, context, "academic_quality", rejected=rejected)


def _band_score(value: float, bands: Mapping[str, Any]) -> float | None:
    """Monotone 0..100 score anchored on configured upper band bounds.

    Score is 100 at 0 and falls linearly to 0 at the last configured bound;
    the intermediate bands are equally spaced. No numeric cut-off is invented.
    """

    bounds = sorted(float(spec["max"]) for spec in bands.values() if spec.get("max") is not None)
    if not bounds:
        return None
    if bounds[0] <= 0:
        return 0.0 if value >= bounds[0] else 100.0
    knots: list[tuple[float, float]] = [(0.0, 100.0)]
    count = len(bounds)
    for position, bound in enumerate(bounds, start=1):
        knots.append((bound, 100.0 * (count - position) / count))
    if value <= 0:
        return 100.0
    if value >= bounds[-1]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(knots, knots[1:], strict=False):
        if x0 <= value <= x1:
            share = (value - x0) / (x1 - x0) if x1 != x0 else 1.0
            return clamp(y0 + share * (y1 - y0))
    return 0.0


def _cost_bands(context: ScoreContext, cost: Any) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """DSR25 bands and affordability threshold from a snapshot or the registry.

    CR-34: the threshold lives on ``affordability_gap.flag_above`` of the
    snapshot — there is no ``affordability`` attribute to read.
    """

    bands = getattr(cost, "dsr_bands", None) or getattr(cost, "bands", None)
    gap = getattr(cost, "affordability_gap", None)
    flag_above = (
        gap.get("flag_above") if isinstance(gap, Mapping) else getattr(gap, "flag_above", None)
    )
    flag: dict[str, Any] = {}
    if flag_above is not None:
        flag = {"flag_above": float(flag_above)}
    if bands:
        return bands, flag
    if context.cost_rules is not None:
        from fmd.cost import CostRules

        rules = CostRules.from_config(context.cost_rules)
        return rules.dsr_bands, {"flag_above": rules.affordability_flag_above}
    return {}, flag


def affordability_roi(
    index: ClaimIndex,
    context: ScoreContext,
    *,
    profile: Any = None,
    cost: Any = None,
) -> SubScore:
    """DSR25 and affordability gap, scored against configured bands."""

    components: list[ComponentScore] = []
    used: list[ClaimView] = []

    # CR-34: component names/labels come from the registry rules where
    # available; claim lookup resolves canonical names plus declared aliases.
    registry = context.config.predicates
    dsr_rule = registry.resolve("dsr25") if registry is not None else None
    gap_rule = registry.resolve("affordability_gap") if registry is not None else None
    dsr_claim = (
        _latest_for_rule(registry, index, dsr_rule)
        if registry is not None and dsr_rule is not None
        else index.latest("dsr25")
    )
    gap_claim = (
        _latest_for_rule(registry, index, gap_rule)
        if registry is not None and gap_rule is not None
        else index.latest("affordability_gap")
    )
    dsr_bands, gap_spec = _cost_bands(context, cost)

    dsr_value = None
    if cost is not None and getattr(cost, "dsr25", None) is not None:
        dsr_value = getattr(cost.dsr25, "value", None)
    if dsr_value is None and dsr_claim is not None:
        dsr_value = dsr_claim.number
    if dsr_value is not None and dsr_bands:
        band_score = _band_score(float(dsr_value), dsr_bands)
        if band_score is None:
            raise ValueError("DSR25 bands are not configured; cannot score affordability")
        score = band_score
        # CR-34: confidence comes from the actual claim; a snapshot-only
        # value with no claim behind it claims no invented confidence.
        confidence = dsr_claim.effective_confidence if dsr_claim is not None else 0.0
        components.append(
            ComponentScore(
                name=dsr_rule.predicate.rsplit(".", 1)[-1] if dsr_rule else "dsr25",
                label=dsr_rule.label if dsr_rule else "DSR25 (first-year EMI / P25 salary)",
                value=dsr_value,
                score=score,
                lo=clamp(score - (1 - confidence) * score),
                hi=clamp(score + (1 - confidence) * (100 - score)),
                method="cost_band:dsr25",
                claim_id=dsr_claim.claim_id if dsr_claim is not None else None,
                source_id=dsr_claim.source_id if dsr_claim is not None else None,
            )
        )
        if dsr_claim is not None:
            used.append(dsr_claim)

    gap_value = None
    if cost is not None and getattr(cost, "affordability_gap", None) is not None:
        gap_value = getattr(cost.affordability_gap, "value", None)
    if gap_value is None and gap_claim is not None:
        gap_value = gap_claim.number
    flag_above = float((gap_spec or {}).get("flag_above", 1.0) or 1.0)
    if gap_value is not None:
        gap_score = _band_score(float(gap_value), {"flag": {"max": flag_above}})
        if gap_score is None:
            raise ValueError("affordability_gap.flag_above is not configured")
        score = gap_score
        confidence = gap_claim.effective_confidence if gap_claim is not None else 0.0
        components.append(
            ComponentScore(
                name=gap_rule.predicate.rsplit(".", 1)[-1] if gap_rule else "affordability_gap",
                label=(gap_rule.label if gap_rule else "Family out-of-pocket / annual income"),
                value=gap_value,
                score=score,
                lo=clamp(score - (1 - confidence) * score),
                hi=clamp(score + (1 - confidence) * (100 - score)),
                method=f"config_band:affordability_gap:flag_above={flag_above:g}",
                claim_id=gap_claim.claim_id if gap_claim is not None else None,
                source_id=gap_claim.source_id if gap_claim is not None else None,
            )
        )
        if gap_claim is not None:
            used.append(gap_claim)

    return _finalise(components, used, context, "affordability_roi")


def financing_feasibility(
    index: ClaimIndex, context: ScoreContext, *, profile: Any = None, cost: Any = None
) -> SubScore:
    registry = _registry(context)
    components, used, rejected = _collect(
        _specs_for(registry, "financing_feasibility"), index, context, profile=profile
    )
    return _finalise(components, used, context, "financing_feasibility", rejected=rejected)


def student_life_safety(
    index: ClaimIndex, context: ScoreContext, *, profile: Any = None, cost: Any = None
) -> SubScore:
    registry = _registry(context)
    components, used, rejected = _collect(
        _specs_for(registry, "student_life_safety"), index, context, profile=profile
    )
    return _finalise(components, used, context, "student_life_safety", rejected=rejected)


def admission_realism(
    index: ClaimIndex, context: ScoreContext, *, profile: Any = None, cost: Any = None
) -> SubScore:
    registry = _registry(context)
    components, used, rejected = _collect(
        _specs_for(registry, "admission_realism"), index, context, profile=profile
    )
    return _finalise(components, used, context, "admission_realism", rejected=rejected)


IMPLEMENTATIONS: Mapping[str, Any] = {
    "outcomes": outcomes,
    "clinical_training": clinical_training,
    "academic_quality": academic_quality,
    "affordability_roi": affordability_roi,
    "financing_feasibility": financing_feasibility,
    "student_life_safety": student_life_safety,
    "admission_realism": admission_realism,
}


def compute_sub_scores(
    index: ClaimIndex,
    context: ScoreContext,
    *,
    profile: Any = None,
    cost: Any = None,
) -> dict[str, SubScore]:
    """Run every configured sub-score implementation."""

    results: dict[str, SubScore] = {}
    for sub_score_id, implementation in IMPLEMENTATIONS.items():
        results[sub_score_id] = implementation(index, context, profile=profile, cost=cost)
    return results
