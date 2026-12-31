"""Gaming / red-flag detectors (brief §11 "gaming resistance").

Flags attach to the *claim*, never to the university, and reduce that claim's
confidence. They are displayed verbatim. Penalties come from
``config/weights.yaml:confidence_penalties``; a detector with no configured
weight is still reported via :data:`MISSING_DETECTORS` rather than silently
ignored.

Each configured value is a per-flag multiplier penalty (``0 <= w < 1``), never a
share. Penalties on one claim compose multiplicatively::

    remaining = max(MIN_CONFIDENCE, prod(1 - w_i))
    penalty   = 1 - remaining

Every detector is pure: claims in, flags out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from fmd.score.evidence import (
    ClaimIndex,
    ClaimView,
    denominator,
    is_rate_claim,
    numeric,
)

# Composition floor: repeated flags may never drive claim confidence below this.
MIN_CONFIDENCE = 0.05

# Detectors implemented in code; validated against the config keys.
DETECTORS: tuple[str, ...] = (
    "missing_denominator",
    "no_distribution",
    "headline_is_highest_package",
    "round_numbers",
    "yoy_jump_gt_2sigma",
    "aggregated_across_degrees",
    "recruiters_without_counts",
    "offers_not_joinings",
    "internship_counted_as_placement",
    "no_cohort_year",
)

#: Canonical registry outcome predicates (CR-29). Legacy spellings such as
#: ``placement_rate`` resolve here through the registry alias map, exactly as
#: sub-scores resolve them; bare names with no registry row (``employment_rate``,
#: ``mean_salary``) are not outcomes.
OUTCOME_PREDICATES = (
    "placement.rate",
    "internship_to_offer_conversion_12m",
    "registration_conversion_12m",
    "salary.median",
    "p25_first_year_salary",
    "salary.highest_package",
    "salary_growth_3y",
)

RECRUITERS_PREDICATE = "placement.recruiters_count"
INTERNSHIP_COUNTED_PREDICATE = "placement.internship_counted_as_employment"

#: Every canonical predicate a detector reads (producer-census contract).
FLAGS_CONSUMED_PREDICATES: tuple[str, ...] = tuple(
    sorted({*OUTCOME_PREDICATES, RECRUITERS_PREDICATE, INTERNSHIP_COUNTED_PREDICATE})
)

_SALARY_PREDICATES = frozenset({"salary.median", "salary.highest_package", "p25_first_year_salary"})

_PREDICATES_CACHE: Any = None


def _default_predicates() -> Any:
    """The registry-backed predicate map (cached; loaded once per process)."""

    global _PREDICATES_CACHE
    if _PREDICATES_CACHE is None:
        from fmd.config import get_registry
        from fmd.score.predicates import PredicateRegistry

        _PREDICATES_CACHE = PredicateRegistry.from_config(get_registry().predicates)
    return _PREDICATES_CACHE


def _canonical(claim: ClaimView, predicates: Any = None) -> str:
    """Registry-canonical name for a claim predicate (aliases resolved)."""

    registry = predicates if predicates is not None else _default_predicates()
    resolved = registry.resolve(claim.predicate)
    return resolved.predicate if resolved is not None else claim.predicate


def _claim_id_order(claim_id: object) -> tuple[float, str]:
    """Numeric claim-id order (CR-35): 2 < 10, never lexicographic."""

    if isinstance(claim_id, bool) or claim_id is None:
        numeric = float("-inf")
    else:
        try:
            numeric = float(claim_id)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            numeric = float("-inf")
    return (numeric, str(claim_id))


def _claim_order(claim: ClaimView) -> tuple[str, float, str]:
    observed = claim.observed_at.isoformat() if claim.observed_at else ""
    numeric, textual = _claim_id_order(claim.claim_id)
    return (observed, numeric, textual)


INTERNSHIP_MARKERS = re.compile(r"\bintern(ship)?s?\b", re.IGNORECASE)
OFFER_MARKERS = re.compile(r"\boffers?\b", re.IGNORECASE)
JOINING_MARKERS = re.compile(r"\bjoin(ing|ed|ings)?\b", re.IGNORECASE)


@dataclass(frozen=True)
class GamingFlag:
    flag_id: str
    weight: float
    claim_id: int | str | None
    predicate: str
    evidence: str
    detail: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "flag_id": self.flag_id,
            "weight": self.weight,
            "claim_id": self.claim_id,
            "predicate": self.predicate,
            "evidence": self.evidence,
            "detail": dict(self.detail),
        }


def _is_outcome_claim(claim: ClaimView, predicates: Any = None) -> bool:
    canonical = _canonical(claim, predicates)
    return canonical in OUTCOME_PREDICATES or canonical.endswith(
        ("_package", "_salary", "_rate", "_conversion_12m", ".rate")
    )


def _is_rate_like(claim: ClaimView, predicates: Any = None) -> bool:
    """Rate claims need a denominator: registry rule or legacy rate unit/suffix."""

    if is_rate_claim(claim):
        return True
    registry = predicates if predicates is not None else _default_predicates()
    rule = registry.resolve(claim.predicate)
    return bool(rule is not None and rule.requires_denominator)


def _flag(
    flag_id: str,
    weight: float,
    claim: ClaimView,
    evidence: str,
    **detail: Any,
) -> GamingFlag:
    return GamingFlag(
        flag_id=flag_id,
        weight=weight,
        claim_id=claim.claim_id,
        predicate=claim.predicate,
        evidence=evidence,
        detail=detail,
    )


def missing_denominator(
    claim: ClaimView, weight: float, *, predicates: Any = None
) -> GamingFlag | None:
    if not _is_rate_like(claim, predicates) or denominator(claim) is not None:
        return None
    return _flag(
        "missing_denominator",
        weight,
        claim,
        "rate published without a cohort denominator",
        unit=claim.unit,
    )


def no_distribution(
    claim: ClaimView, weight: float, *, predicates: Any = None
) -> GamingFlag | None:
    canonical = _canonical(claim, predicates)
    if canonical not in _SALARY_PREDICATES and not canonical.endswith(("salary", "package", "ctc")):
        return None
    qualifier = claim.qualifier
    has_spread = any(
        qualifier.get(key) is not None for key in ("q25", "q1", "q75", "q3", "iqr", "range")
    )
    if has_spread or canonical.startswith("p25_"):
        return None
    return _flag(
        "no_distribution",
        weight,
        claim,
        "salary published as a single figure with no distribution",
    )


def headline_is_highest_package(
    claim: ClaimView, weight: float, *, predicates: Any = None
) -> GamingFlag | None:
    canonical = _canonical(claim, predicates)
    qualifier = claim.qualifier
    if canonical != "salary.highest_package" and not (
        qualifier.get("headline") and canonical.endswith(("package", "salary", "ctc"))
    ):
        return None
    return _flag(
        "headline_is_highest_package",
        weight,
        claim,
        "headline figure is the highest package, not a central tendency",
    )


def round_numbers(claim: ClaimView, weight: float, *, predicates: Any = None) -> GamingFlag | None:
    value = claim.number
    if value is None or value < 10_000:
        return None
    if value % 10_000 != 0:
        return None
    return _flag(
        "round_numbers",
        weight,
        claim,
        f"suspiciously round figure {value:g}",
        value=value,
    )


def yoy_jump_gt_2sigma(
    claim: ClaimView,
    weight: float,
    *,
    peer_sigma: float | None = None,
    previous: ClaimView | None = None,
) -> GamingFlag | None:
    sigma = numeric(claim.qualifier.get("peer_sigma"))
    if sigma is None:
        sigma = peer_sigma
    if sigma is None or sigma <= 0 or previous is None:
        return None
    current, prior = claim.number, previous.number
    if current is None or prior is None:
        return None
    if abs(current - prior) <= 2.0 * sigma:
        return None
    return _flag(
        "yoy_jump_gt_2sigma",
        weight,
        claim,
        "year-on-year jump exceeds 2 peer standard deviations",
        current=current,
        previous=prior,
        peer_sigma=sigma,
    )


def aggregated_across_degrees(
    claim: ClaimView, weight: float, *, predicates: Any = None
) -> GamingFlag | None:
    qualifier = claim.qualifier
    if not _is_outcome_claim(claim, predicates):
        return None
    if qualifier.get("credential_level") is None or qualifier.get("aggregated_across_degrees"):
        return _flag(
            "aggregated_across_degrees",
            weight,
            claim,
            "programme-level outcome not separated by credential level",
            credential_level=qualifier.get("credential_level"),
        )
    return None


def recruiters_without_counts(
    claim: ClaimView, weight: float, *, predicates: Any = None
) -> GamingFlag | None:
    if _canonical(claim, predicates) != RECRUITERS_PREDICATE:
        return None
    if claim.qualifier.get("count") is not None or claim.qualifier.get("n") is not None:
        return None
    if claim.number is not None:
        return None
    if isinstance(claim.value, (list, tuple)) and not claim.value:
        return None
    return _flag(
        "recruiters_without_counts",
        weight,
        claim,
        "recruiter list published without counts",
    )


def offers_not_joinings(
    claim: ClaimView, weight: float, *, predicates: Any = None
) -> GamingFlag | None:
    if _canonical(claim, predicates) != "placement.rate":
        return None
    outcome = str(claim.qualifier.get("outcome_type", "")).lower()
    if outcome == "joining":
        return None
    evidence = claim.quote or str(claim.value)
    if outcome != "offer" and not OFFER_MARKERS.search(evidence):
        return None
    if JOINING_MARKERS.search(evidence):
        return None
    return _flag(
        "offers_not_joinings",
        weight,
        claim,
        "offer letters presented as joinings",
        outcome_type=outcome or "offer",
    )


def internship_counted_as_placement(
    claim: ClaimView, weight: float, *, predicates: Any = None
) -> GamingFlag | None:
    canonical = _canonical(claim, predicates)
    if canonical == INTERNSHIP_COUNTED_PREDICATE:
        # CR-29: read the dedicated producer boolean directly.
        value = claim.value
        counted = value is True or (
            isinstance(value, str) and value.strip().lower() in {"true", "yes"}
        )
        if not counted:
            return None
        return _flag(
            "internship_counted_as_placement",
            weight,
            claim,
            "internship counted as employment/placement (NCAHP: internship is part of the degree)",
            outcome_type="internship",
        )
    outcome = str(claim.qualifier.get("outcome_type", "")).lower()
    evidence = claim.quote or str(claim.value)
    if canonical.startswith("internship_to_offer"):
        # internship-to-offer conversion legitimately mentions interns
        return None
    if outcome == "internship" or (
        _is_outcome_claim(claim, predicates) and INTERNSHIP_MARKERS.search(evidence)
    ):
        return _flag(
            "internship_counted_as_placement",
            weight,
            claim,
            "internship counted as employment/placement (NCAHP: internship is part of the degree)",
            outcome_type=outcome or "internship",
        )
    return None


def no_cohort_year(claim: ClaimView, weight: float, *, predicates: Any = None) -> GamingFlag | None:
    if not _is_outcome_claim(claim, predicates):
        return None
    qualifier = claim.qualifier
    if qualifier.get("cohort_year") is not None or qualifier.get("year") is not None:
        return None
    return _flag(
        "no_cohort_year",
        weight,
        claim,
        "outcome published without a cohort year",
    )


SIMPLE_DETECTORS: dict[str, Any] = {
    "missing_denominator": missing_denominator,
    "no_distribution": no_distribution,
    "headline_is_highest_package": headline_is_highest_package,
    "round_numbers": round_numbers,
    "aggregated_across_degrees": aggregated_across_degrees,
    "recruiters_without_counts": recruiters_without_counts,
    "offers_not_joinings": offers_not_joinings,
    "internship_counted_as_placement": internship_counted_as_placement,
    "no_cohort_year": no_cohort_year,
}

MISSING_DETECTORS: tuple[str, ...] = tuple(
    flag_id
    for flag_id in DETECTORS
    if flag_id not in SIMPLE_DETECTORS and flag_id != "yoy_jump_gt_2sigma"
)


def detect(
    claims: Iterable[Any],
    flag_weights: Mapping[str, float],
    *,
    peer_sigma: float | None = None,
    predicates: Any = None,
) -> tuple[GamingFlag, ...]:
    """Run every configured detector over every claim.

    Predicates resolve through the registry (canonical names plus declared
    aliases, CR-29); ``predicates`` may supply a synthetic registry in tests.
    """

    index = ClaimIndex.build(claims)
    flags: list[GamingFlag] = []

    for claim in index:
        for flag_id, detector in SIMPLE_DETECTORS.items():
            weight = flag_weights.get(flag_id)
            if weight is None:
                continue
            found = detector(claim, float(weight), predicates=predicates)
            if found is not None:
                flags.append(found)
        if "yoy_jump_gt_2sigma" in flag_weights:
            # Pool by canonical predicate plus declared registry aliases (same
            # resolver as _canonical), so an alias-spelled previous claim
            # (e.g. median_salary) still compares against a canonical current
            # claim (salary.median) and vice versa.
            canonical = _canonical(claim, predicates)
            registry = predicates if predicates is not None else _default_predicates()
            names = (canonical, *registry.aliases_for(canonical))
            previous_claims = [
                other
                for name in names
                for other in index.all(name)
                if other is not claim
                and other.observed_at is not None
                and claim.observed_at is not None
                and other.observed_at < claim.observed_at
            ]
            previous = max(previous_claims, key=_claim_order) if previous_claims else None
            found = yoy_jump_gt_2sigma(
                claim,
                float(flag_weights["yoy_jump_gt_2sigma"]),
                peer_sigma=peer_sigma,
                previous=previous,
            )
            if found is not None:
                flags.append(found)

    return tuple(
        sorted(flags, key=lambda f: (f.flag_id, *_claim_id_order(f.claim_id), f.predicate))
    )


def confidence_penalties(
    flags: Iterable[GamingFlag], *, floor: float = MIN_CONFIDENCE
) -> dict[str, float]:
    """Per-claim multiplicative penalty: ``1 - max(floor, prod(1 - weight))``.

    A floor keeps a pile-up of low-weight flags from reducing confidence to
    zero (which would silently erase a claim instead of displaying it).
    """

    by_claim: dict[str, float] = {}
    for flag in flags:
        if flag.claim_id is None:
            continue
        key = str(flag.claim_id)
        remaining = by_claim.get(key, 1.0) * (1.0 - min(1.0, max(0.0, flag.weight)))
        by_claim[key] = remaining
    return {
        key: min(1.0, max(0.0, 1.0 - max(floor, remaining))) for key, remaining in by_claim.items()
    }
