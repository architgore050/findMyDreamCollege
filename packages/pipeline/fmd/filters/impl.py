"""Hard-filter implementations (brief §12).

Each filter is a pure function ``(programme, profile, *, context) -> FilterDecision``.
``unknown`` is a first-class outcome: a missing claim is never a pass, and a
stale exam window renders "unverified", never "open".

``programme`` may be a ``ProgrammeRecord``, a mapping, or any object exposing
``credential_level``, ``recognition_status`` plus a ``claims`` sequence. Claims
carry the deciding evidence and its ``observed_at``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, time, timedelta, timezone
from typing import Any, Literal

from fmd.score.evidence import ClaimIndex, ClaimView, claim_view, numeric

# ---------------------------------------------------------------------------
# Canonical registry predicates consumed by the hard filters (ARCH-04/CR-04).
#
# Filters resolve canonical names plus declared registry aliases — the same
# approach sub-scores use — never bare legacy spellings by exact match.
# ``FILTER_PREDICATES`` is the consumer side of the producer census
# (tests/test_predicate_census.py); every name here must be classified there.
# ---------------------------------------------------------------------------

CREDENTIAL_LEVEL_PREDICATE = "credential_level"
RECOGNITION_PREDICATES = (
    "accreditation.recognition_status",
    "accreditation.institution_recognition_status",
)
#: Required eligibility criteria, in decision order: the registry
#: ``eligibility_*`` family (aggregate first, so an unevidenced aggregate is
#: the named reason). Any further registry ``eligibility_*`` predicate is
#: required too — see :func:`_required_eligibility_predicates`.
ELIGIBILITY_PREDICATES = (
    "eligibility_min_aggregate_pct",
    "eligibility_min_pcb_pct",
    "eligibility_max_age",
    "eligibility_requires_subjects",
)
LANGUAGE_TEST_REQUIRED_PREDICATE = "language_test_required"
LANGUAGE_MIN_SCORE_PREDICATE = "language_min_score"
MEDIUM_OF_INSTRUCTION_PREDICATE = "medium_of_instruction"
EXAM_NAME_PREDICATE = "exam.name"
EXAM_REGISTRATION_CLOSES_PREDICATE = "exam.registration_closes"
EXAM_REQUIRES_TRAVEL_PREDICATE = "exam.requires_travel"
INTAKE_CYCLES_PREDICATE = "intake_cycles"
TCOA_LO_PREDICATE = "tcoa_lo"

FILTER_PREDICATES: tuple[str, ...] = (
    CREDENTIAL_LEVEL_PREDICATE,
    *RECOGNITION_PREDICATES,
    *ELIGIBILITY_PREDICATES,
    LANGUAGE_TEST_REQUIRED_PREDICATE,
    LANGUAGE_MIN_SCORE_PREDICATE,
    MEDIUM_OF_INSTRUCTION_PREDICATE,
    EXAM_NAME_PREDICATE,
    EXAM_REGISTRATION_CLOSES_PREDICATE,
    EXAM_REQUIRES_TRAVEL_PREDICATE,
    INTAKE_CYCLES_PREDICATE,
    TCOA_LO_PREDICATE,
)

_PREDICATES_CACHE: Any = None


def _default_predicates() -> Any:
    """The registry predicate map from committed config (cached)."""

    global _PREDICATES_CACHE
    if _PREDICATES_CACHE is None:
        from fmd.config import get_registry
        from fmd.score.predicates import PredicateRegistry

        _PREDICATES_CACHE = PredicateRegistry.from_config(get_registry().predicates)
    return _PREDICATES_CACHE


def _predicates_for(context: FilterContext | None) -> Any:
    if context is not None and context.predicates is not None:
        return context.predicates
    return _default_predicates()


def _names_for(registry: Any, canonical: str) -> tuple[str, ...]:
    """Canonical predicate plus its declared registry aliases."""

    return (canonical, *registry.aliases_for(canonical))


def _claims_for(index: ClaimIndex, registry: Any, canonical: str) -> tuple[ClaimView, ...]:
    return tuple(claim for name in _names_for(registry, canonical) for claim in index.all(name))


def _claim_id_order(claim_id: object) -> tuple[float, str]:
    """Numeric claim-id order (CR-35): 2 < 10, never lexicographic."""

    if isinstance(claim_id, bool) or claim_id is None:
        numeric_id = float("-inf")
    else:
        try:
            numeric_id = float(claim_id)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            numeric_id = float("-inf")
    return (numeric_id, str(claim_id))


def _claim_order(claim: ClaimView) -> tuple[str, float, str]:
    observed = claim.observed_at.isoformat() if claim.observed_at else ""
    numeric_id, textual = _claim_id_order(claim.claim_id)
    return (observed, numeric_id, textual)


def _latest_for(
    index: ClaimIndex,
    registry: Any,
    canonical: str,
    *,
    exam_id: str | None = None,
) -> ClaimView | None:
    """Latest claim for a canonical predicate, honouring numeric-id order."""

    candidates = _claims_for(index, registry, canonical)
    if exam_id is not None:
        candidates = tuple(
            claim for claim in candidates if str(claim.qualifier.get("exam_id", "")) == str(exam_id)
        )
    if not candidates:
        return None
    return max(candidates, key=_claim_order)


FilterResult = Literal["pass", "fail", "unknown"]

#: Printed Indian deadlines are Asia/Kolkata (no DST). A date-only close is
#: honoured through the whole printed IST day; a naive printed time is IST.
_IST = timezone(timedelta(hours=5, minutes=30), "Asia/Kolkata")
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTH_VALUE = re.compile(r"^(\d{4})-(\d{2})$")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _profile(profile: Any, path: str, default: Any = None) -> Any:
    node = profile
    for part in path.split("."):
        if node is None:
            return default
        node = _get(node, part, None)
    return default if node is None else node


@dataclass(frozen=True)
class FilterContext:
    """Registry-derived constants plus the evaluation clock."""

    stale_exam_window_ttl_days: int = 3
    budget_uses: str = "tcoa_lo"
    currency: str | None = None
    exams: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    now: datetime | None = None
    # Deferred owner decision (ARCH-05): loaded from config, deliberately not
    # enforced by any filter yet — do not flip silently.
    unknown_blocks_ranking: bool = False
    #: Registry predicate map for canonical-name resolution; ``None`` lazily
    #: loads the committed registry (see :func:`_predicates_for`).
    predicates: Any = None

    @classmethod
    def from_registry(cls, registry: Any, *, now: datetime | None = None) -> FilterContext:
        from fmd.score.predicates import PredicateRegistry

        policy = registry.weights.filter_policy
        exams = {
            exam.id: {
                "name": exam.name,
                "names": [exam.name, *(exam.aliases or [])],
                "requires_travel": bool(exam.requires_travel),
                "requires_exam": bool(exam.requires_exam),
                "remote_options": bool(exam.remote_options),
            }
            for exam in registry.exams.exams
        }
        return cls(
            stale_exam_window_ttl_days=int(policy.stale_exam_window_ttl_days),
            budget_uses=str(policy.budget_uses),
            currency=str(registry.cost_rules.currency.base),
            exams=exams,
            now=now,
            unknown_blocks_ranking=bool(policy.unknown_blocks_ranking),
            predicates=PredicateRegistry.from_config(registry.predicates),
        )

    def clock(self) -> datetime:
        return self.now if self.now is not None else datetime.now(UTC)


def default_context(now: datetime | None = None) -> FilterContext:
    """Context from the validated registry (cached config load)."""

    from fmd.config import get_registry

    return FilterContext.from_registry(get_registry(), now=now)


@dataclass(frozen=True)
class FilterDecision:
    filter_id: str
    result: FilterResult
    claim_id: int | str | None = None
    reason: str = ""
    observed_at: datetime | None = None
    stale: bool = False
    detail: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "filter_id": self.filter_id,
            "result": self.result,
            "claim_id": self.claim_id,
            "reason": self.reason,
            "observed_at": self.observed_at.isoformat() if self.observed_at else None,
            "stale": self.stale,
            "detail": dict(self.detail),
        }


def _claims(programme: Any) -> ClaimIndex:
    index = _get(programme, "claim_index", None)
    if isinstance(index, ClaimIndex):
        return index
    return ClaimIndex.build(_get(programme, "claims", ()) or ())


def _decide(
    filter_id: str,
    result: FilterResult,
    reason: str,
    claim: ClaimView | None = None,
    *,
    stale: bool = False,
    **detail: Any,
) -> FilterDecision:
    return FilterDecision(
        filter_id=filter_id,
        result=result,
        claim_id=claim.claim_id if claim is not None else None,
        reason=reason,
        observed_at=claim.observed_at if claim is not None else None,
        stale=stale,
        detail=detail,
    )


def _norm(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _age_days(now: datetime, observed: datetime) -> float:
    """Age in days, tolerating one naive and one aware timestamp."""

    if (now.tzinfo is None) != (observed.tzinfo is None):
        if now.tzinfo is None:
            observed = observed.astimezone(UTC).replace(tzinfo=None)
        else:
            now = now.astimezone(UTC).replace(tzinfo=None)
    return (now - observed).total_seconds() / 86_400.0


# --------------------------------------------------------------------------- 1


def credential_level(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    claim = None
    level = _get(programme, "credential_level", None)
    if level is None:
        claim = _latest_for(
            _claims(programme), _predicates_for(context), CREDENTIAL_LEVEL_PREDICATE
        )
        level = claim.value if claim is not None else None
    if level is None:
        return _decide("credential_level", "unknown", "credential level not established", claim)
    allowed = _profile(profile, "credential_levels", None)
    if not allowed:
        return _decide(
            "credential_level",
            "unknown",
            "profile does not state accepted credential levels",
            claim,
            programme_level=level,
        )
    allowed_normalised = {_norm(item) for item in allowed}
    if _norm(level) in allowed_normalised:
        return _decide("credential_level", "pass", f"credential level {level} is accepted", claim)
    return _decide(
        "credential_level",
        "fail",
        f"credential level {level} is not in the profile's accepted levels",
        claim,
        accepted=sorted(allowed_normalised),
    )


# --------------------------------------------------------------------------- 2


def recognition_status(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    claim = None
    status = _get(programme, "recognition_status", None)
    if status is None or _norm(status) == "unknown":
        # ARCH-05: canonical claim fallback — programme predicate first, then
        # the institution predicate, aliases resolved, readable wording parsed
        # exactly as scoring parses it. A NAAC grade is not a status.
        from fmd.recognition import (
            choose_recognition_claim,
            parse_recognition_value,
            recognition_rank,
        )

        registry = _predicates_for(context)
        index = _claims(programme)
        pools = tuple(
            (_claims_for(index, registry, canonical), _names_for(registry, canonical))
            for canonical in RECOGNITION_PREDICATES
        )
        best, fallback = choose_recognition_claim(
            pools,
            predicate_of=lambda item: item.predicate,
            order=_claim_order,
            rank=lambda item: recognition_rank(item.value),
        )
        claim = best if best is not None else fallback
        if best is not None:
            parsed = parse_recognition_value(best.value)
            status = parsed.value
            if parsed.transform != "recognition_status":
                return _decide(
                    "recognition_status",
                    "unknown",
                    "recognition claim is a NAAC grade, not a recognition status",
                    claim,
                )
    if status is None or _norm(status) == "unknown":
        return _decide(
            "recognition_status",
            "unknown",
            "recognition chain not resolvable from current evidence",
            claim,
        )
    if _norm(status) == "recognised":
        return _decide("recognition_status", "pass", "institute is recognised", claim)
    if _norm(status) == "unrecognised":
        return _decide("recognition_status", "fail", "institute is not recognised", claim)
    return _decide(
        "recognition_status",
        "unknown",
        f"recognition status {status!r} is not a full recognition",
        claim,
    )


# --------------------------------------------------------------------------- 3


def _required_eligibility_predicates(registry: Any) -> tuple[str, ...]:
    """Required eligibility criteria enumerated from the registry (CR-26).

    The ``eligibility_*`` registry family, aggregate first so the deciding
    UNKNOWN names it. Every criterion is required: unevidenced means UNKNOWN,
    never a pass on the evidenced subset.
    """

    family = sorted(
        predicate for predicate in registry.all_predicates() if predicate.startswith("eligibility_")
    )
    ordered = [name for name in ELIGIBILITY_PREDICATES if name in family]
    ordered.extend(name for name in family if name not in ordered)
    return tuple(ordered)


def eligibility(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    index = _claims(programme)
    registry = _predicates_for(context)
    checks: list[tuple[str, FilterResult, ClaimView | None, str]] = []

    aggregate = numeric(_profile(profile, "marks.class12_aggregate_pct"))
    pcb = numeric(_profile(profile, "marks.pcb_pct"))
    age = numeric(_profile(profile, "age"))

    for predicate in _required_eligibility_predicates(registry):
        claim = _latest_for(index, registry, predicate)
        if claim is None:
            checks.append(
                (
                    predicate,
                    "unknown",
                    None,
                    f"required eligibility criterion {predicate} not evidenced",
                )
            )
            continue
        if predicate == "eligibility_min_aggregate_pct":
            required = claim.number
            if required is None:
                checks.append(("aggregate", "unknown", claim, "threshold unparseable"))
            elif aggregate is None:
                checks.append(("aggregate", "unknown", claim, "profile marks not supplied"))
            else:
                verdict: FilterResult = "pass" if aggregate >= required else "fail"
                checks.append(
                    (
                        "aggregate",
                        verdict,
                        claim,
                        f"aggregate {aggregate:g} vs minimum {required:g}",
                    )
                )
        elif predicate == "eligibility_min_pcb_pct":
            required = claim.number
            if required is None:
                checks.append(("pcb", "unknown", claim, "threshold unparseable"))
            elif pcb is None:
                checks.append(("pcb", "unknown", claim, "profile PCB marks not supplied"))
            else:
                verdict = "pass" if pcb >= required else "fail"
                checks.append(("pcb", verdict, claim, f"PCB {pcb:g} vs minimum {required:g}"))
        elif predicate == "eligibility_max_age":
            limit = claim.number
            if limit is None:
                checks.append(("age", "unknown", claim, "age limit unparseable"))
            elif age is None:
                checks.append(("age", "unknown", claim, "profile age not supplied"))
            else:
                verdict = "pass" if age <= limit else "fail"
                checks.append(("age", verdict, claim, f"age {age:g} vs maximum {limit:g}"))
        elif predicate == "eligibility_requires_subjects":
            required_subjects = {_norm(item) for item in _as_list(claim.value)}
            if "pcb" not in required_subjects:
                checks.append(
                    (
                        "subjects",
                        "pass",
                        claim,
                        "subject requirement evidenced; no PCB demand in the wording",
                    )
                )
            elif pcb is None:
                checks.append(
                    ("subjects", "unknown", claim, "PCB subject requirement, marks absent")
                )
            else:
                checks.append(("subjects", "pass", claim, "10+2 PCB requirement met"))
        else:
            checks.append(
                (
                    predicate,
                    "unknown",
                    claim,
                    f"eligibility criterion {predicate} evidenced but not checkable",
                )
            )

    if any(verdict == "fail" for _, verdict, _, _ in checks):
        failed = next(item for item in checks if item[1] == "fail")
        return _decide("eligibility", "fail", failed[3], failed[2], checks=_checks(checks))
    if any(verdict == "unknown" for _, verdict, _, _ in checks):
        unknown = next(item for item in checks if item[1] == "unknown")
        return _decide("eligibility", "unknown", unknown[3], unknown[2], checks=_checks(checks))
    deciding = checks[0]
    return _decide("eligibility", "pass", deciding[3], deciding[2], checks=_checks(checks))


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _checks(checks: Sequence[tuple[str, str, ClaimView | None, str]]) -> list[dict[str, Any]]:
    return [
        {
            "check": name,
            "result": verdict,
            "claim_id": claim.claim_id if claim is not None else None,
            "reason": reason,
        }
        for name, verdict, claim, reason in checks
    ]


# --------------------------------------------------------------------------- 4


def language(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    index = _claims(programme)
    registry = _predicates_for(context)
    required = _latest_for(index, registry, LANGUAGE_TEST_REQUIRED_PREDICATE)
    medium_claim = _latest_for(index, registry, MEDIUM_OF_INSTRUCTION_PREDICATE)
    medium = _get(programme, "medium", None)
    if medium is None and medium_claim is not None:
        medium = medium_claim.value

    profile_mediums = {_norm(item) for item in _as_list(_profile(profile, "medium_of_instruction"))}
    if medium is not None and _norm(medium) in profile_mediums:
        return _decide(
            "language",
            "pass",
            f"medium-of-instruction exemption ({medium})",
            medium_claim,
        )

    if required is None:
        return _decide(
            "language",
            "unknown",
            "no language requirement extracted; cannot infer that none applies",
            medium_claim,
        )

    required_norm = _norm(required.value)
    if required_norm in {"none", "false", "no", "not_required"} or required.value is False:
        return _decide("language", "pass", "programme states no language test", required)

    minimum = _latest_for(index, registry, LANGUAGE_MIN_SCORE_PREDICATE)
    min_score = minimum.number if minimum is not None else None
    test = _profile(profile, "english_test", None) or {}
    declared_type = _norm(_get(test, "type", "") or required.qualifier.get("test", ""))
    declared_score = numeric(_get(test, "score"))
    required_test = _norm(required.qualifier.get("test", "")) or required_norm

    if required_test not in {"", "any"} and declared_type and declared_type != required_test:
        return _decide(
            "language",
            "unknown",
            f"programme wants {required_test}, profile records {declared_type}",
            required,
        )
    if min_score is None:
        return _decide(
            "language",
            "unknown",
            "test required but no minimum score extracted",
            required,
        )
    if declared_score is None:
        return _decide(
            "language",
            "unknown",
            "profile has no language-test score",
            required,
            minimum=min_score,
        )
    if declared_score >= min_score:
        return _decide(
            "language",
            "pass",
            f"score {declared_score:g} meets minimum {min_score:g}",
            required,
        )
    return _decide(
        "language",
        "fail",
        f"score {declared_score:g} below minimum {min_score:g}",
        required,
        minimum=min_score,
    )


# --------------------------------------------------------------------------- 5


def _required_exams(programme: Any, context: FilterContext | None) -> tuple[ClaimView, ...]:
    """Entrance-exam requirements from canonical ``exam.name`` claims."""

    return _claims_for(_claims(programme), _predicates_for(context), EXAM_NAME_PREDICATE)


def _exam_name_key(value: Any) -> str:
    """Normalised printed exam name for catalogue matching."""

    text = re.sub(r"[^0-9a-z]+", " ", str(value or "").casefold())
    return " ".join(text.split())


def _exam_id_for(requirement: ClaimView, ctx: FilterContext) -> str:
    """Catalogue id for one requirement claim.

    Order: an explicit ``exam_id`` qualifier, then a catalogue match on the
    printed ``exam.name`` value (name or alias), then the raw value.
    """

    qualifier_id = requirement.qualifier.get("exam_id")
    if qualifier_id:
        return str(qualifier_id)
    wanted = _exam_name_key(requirement.value)
    if wanted:
        for exam_id, spec in ctx.exams.items():
            names = [spec.get("name", ""), *(spec.get("names") or [])]
            if any(_exam_name_key(name) == wanted for name in names if name):
                return str(exam_id)
    return str(requirement.value)


def exam_registration_open(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    ctx = context or default_context()
    index = _claims(programme)
    requirements = _required_exams(programme, ctx)
    if not requirements:
        return _decide(
            "exam_registration_open",
            "unknown",
            "no entrance-exam requirement extracted; registration state unverified",
        )

    # Supersession: only claims whose evidence still stands may decide. The DB
    # layer filters ``superseded_by IS NULL`` before the index is built; raw
    # claims (fixtures, replays) are filtered here so a superseded window can
    # never decide, and a reopened/extended window flips the verdict on the
    # next run without manual edits (spec 17 §5).
    live = ClaimIndex(_live_claims(programme, index))
    now = ctx.clock()
    target_cycle = _target_cycle(profile)
    outcomes: list[tuple[str, FilterResult, ClaimView | None, str, bool]] = []
    for requirement in requirements:
        exam_id = _exam_id_for(requirement, ctx)
        closes, cycle_note = _deciding_window(
            live, _predicates_for(ctx), requirement, exam_id, target_cycle
        )
        if closes is None:
            outcomes.append(
                (
                    exam_id,
                    "unknown",
                    requirement,
                    cycle_note or f"no registration window extracted for {exam_id}",
                    False,
                )
            )
            continue
        if closes.observed_at is None:
            outcomes.append(
                (
                    exam_id,
                    "unknown",
                    closes,
                    f"{exam_id} window has no observed_at",
                    True,
                )
            )
            continue
        age = _age_days(now, closes.observed_at)
        if age > ctx.stale_exam_window_ttl_days:
            outcomes.append(
                (
                    exam_id,
                    "unknown",
                    closes,
                    (
                        f"{exam_id} window observed {age:.1f}d ago exceeds TTL "
                        f"{ctx.stale_exam_window_ttl_days}d"
                    ),
                    True,
                )
            )
            continue
        outcomes.append(_window_outcome(exam_id, closes, now))

    decision = _combine("exam_registration_open", outcomes)
    if decision.result == "fail":
        # Machine-readable exclusion code: the shortlist cites
        # exam_registration_closed (with the deciding claim) for a programme
        # whose required exam can no longer be entered this cycle.
        decision = replace(
            decision, detail={**decision.detail, "exclusion_reason": "exam_registration_closed"}
        )
    return decision


def _live_claims(programme: Any, index: ClaimIndex) -> tuple[ClaimView, ...]:
    """Claims not retired by append-only supersession.

    A claim is dead when its own ``superseded_by`` is set (the DB convention:
    the old row points at its replacement) or when another live claim names it
    via a ``supersedes`` qualifier. Both rows are kept in storage; only the
    deciding view here filters them.
    """

    raw = _get(programme, "claims", None)
    if raw is None:
        # The programme supplied a ready-made index; supersession was applied
        # upstream (the API loads claims with ``superseded_by IS NULL``).
        return tuple(index)
    parsed: list[tuple[ClaimView, Any]] = []
    retired: set[str] = set()
    for item in raw:
        view = claim_view(item)
        own = _get(item, "superseded_by", None)
        if own is None:
            own = view.qualifier.get("superseded_by")
        parsed.append((view, own))
        supersedes = view.qualifier.get("supersedes")
        if supersedes is not None:
            retired.add(str(supersedes))
    live: list[ClaimView] = []
    for view, own in parsed:
        if own is not None:
            continue
        if view.claim_id is not None and str(view.claim_id) in retired:
            continue
        live.append(view)
    return tuple(live)


def _target_cycle(profile: Any) -> int | None:
    """The profile's target intake year, when stated (2027 → 2027)."""

    target = _profile(profile, "target_intake_year", None)
    text = str(target) if target is not None else ""
    return int(text[:4]) if text[:4].isdigit() else None


def _cycle_of(claim: ClaimView) -> int | None:
    cycle = claim.qualifier.get("cycle_year")
    text = str(cycle) if cycle is not None else ""
    return int(text[:4]) if text[:4].isdigit() else None


def _deciding_window(
    live: ClaimIndex,
    registry: Any,
    requirement: ClaimView,
    exam_id: str,
    target_cycle: int | None,
) -> tuple[ClaimView | None, str | None]:
    """Pick the window that decides this exam, honouring cycle separation.

    Windows for different cycles coexist (a 2026 late round next to a 2027
    main). When any window is cycle-tagged, a profile with a target intake year
    is decided by that cycle only — a 2026 window says nothing about 2027
    admission. With no target year the latest observed tagged window decides
    and its cycle is reported in the decision detail.

    A window belongs to the requirement by ``exam_id`` qualifier, or — for
    producer-shaped claims from one exam notification, which carry no
    qualifier — by sharing the requirement claim's source (extraction).
    """

    windows = []
    for claim in _claims_for(live, registry, EXAM_REGISTRATION_CLOSES_PREDICATE):
        qualifier_id = str(claim.qualifier.get("exam_id", ""))
        if qualifier_id:
            if qualifier_id == exam_id:
                windows.append(claim)
        elif (
            requirement.source_id is not None
            and claim.source_id is not None
            and str(claim.source_id) == str(requirement.source_id)
        ):
            windows.append(claim)
    if not windows:
        return None, None
    tagged = [claim for claim in windows if _cycle_of(claim) is not None]
    if not tagged:
        return _latest(windows), None
    if target_cycle is not None:
        matching = [claim for claim in tagged if _cycle_of(claim) == target_cycle]
        if matching:
            return _latest(matching), None
        observed_cycles = sorted({_cycle_of(claim) for claim in tagged})
        return (
            None,
            (
                f"{exam_id} windows observed for cycle(s) {observed_cycles}; "
                f"profile targets {target_cycle} and no window for it is extracted"
            ),
        )
    return _latest(tagged), None


def _latest(claims: Sequence[ClaimView]) -> ClaimView:
    """The most recently observed claim (superseded rows never reach here)."""

    return max(claims, key=_claim_order)


def _window_outcome(
    exam_id: str, closes: ClaimView, now: datetime
) -> tuple[str, FilterResult, ClaimView | None, str, bool]:
    """One exam's verdict from its deciding window claim.

    Precision discipline: a month-only window ("March 2027") never fabricates a
    day — the verdict is pass before the month starts, unknown inside it, fail
    after it ends. A day-precision close never shifts the printed day: a
    date-only close stays open through that whole IST day, and a printed time
    of day is read as IST (Asia/Kolkata has no DST, so the UTC instant lands on
    the same printed day for any same-day clock time).
    """

    precision = _norm(closes.qualifier.get("precision") or "day")
    if precision == "month":
        bounds = _month_bounds(closes.value)
        if bounds is None:
            return (
                exam_id,
                "unknown",
                closes,
                f"{exam_id} month-precision window {closes.value!r} unparseable",
                False,
            )
        start, end = bounds
        if _compare(now, end) >= 0:
            return (
                exam_id,
                "fail",
                closes,
                f"{exam_id} registration closed by end of {closes.value} (month precision)",
                False,
            )
        if _compare(now, start) >= 0:
            return (
                exam_id,
                "unknown",
                closes,
                (
                    f"{exam_id} closes sometime in {closes.value} (month precision); "
                    "no day is printed — verify with the authority"
                ),
                False,
            )
        return (
            exam_id,
            "pass",
            closes,
            (
                f"{exam_id} registration closes sometime in {closes.value} "
                "(month precision), after now"
            ),
            False,
        )

    close_at = _close_instant(closes.value)
    if close_at is None:
        return (exam_id, "unknown", closes, f"{exam_id} closing date unparseable", False)
    if _compare(now, close_at) < 0:
        return (
            exam_id,
            "pass",
            closes,
            f"{exam_id} registration closes {close_at.date().isoformat()}",
            False,
        )
    return (
        exam_id,
        "fail",
        closes,
        f"{exam_id} registration closed {close_at.date().isoformat()}",
        False,
    )


def _close_instant(value: Any) -> datetime | None:
    """The instant after which a day-precision window is closed, or None.

    A date-only close ("2027-03-12") becomes the *start of the next IST day*:
    the printed day is still open, and no deadline is moved across midnight by
    a timezone conversion. A datetime without an offset is read as IST; an
    aware datetime (the validator stores UTC plus the printed text) is used
    as-is.
    """

    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=_IST)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if _DATE_ONLY.match(text):
        try:
            day = datetime.strptime(text, "%Y-%m-%d").date()
        except ValueError:
            return None
        return datetime.combine(day + timedelta(days=1), time(0, 0), tzinfo=_IST)
    parsed = _as_datetime(text)
    if parsed is None:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=_IST)


def _month_bounds(value: Any) -> tuple[datetime, datetime] | None:
    """(start, end-exclusive) of a ``YYYY-MM`` month-precision window, in IST."""

    match = _MONTH_VALUE.match(str(value).strip())
    if match is None:
        return None
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        return None
    start = datetime(year, month, 1, tzinfo=_IST)
    end = datetime(year + (month == 12), (month % 12) + 1, 1, tzinfo=_IST)
    return start, end


def _compare(now: datetime, when: datetime) -> int:
    """Instant comparison tolerating one naive and one aware timestamp."""

    if (now.tzinfo is None) != (when.tzinfo is None):
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        else:
            when = when.replace(tzinfo=UTC)
    if now < when:
        return -1
    return 0 if now == when else 1


def _as_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip().replace("/", "-")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _combine(
    filter_id: str, outcomes: Sequence[tuple[str, FilterResult, ClaimView | None, str, bool]]
) -> FilterDecision:
    if any(item[1] == "fail" for item in outcomes):
        chosen = next(item for item in outcomes if item[1] == "fail")
        result: FilterResult = "fail"
    elif any(item[1] == "unknown" for item in outcomes):
        chosen = next(item for item in outcomes if item[1] == "unknown")
        result = "unknown"
    else:
        chosen = outcomes[0]
        result = "pass"
    return _decide(
        filter_id,
        result,
        chosen[3],
        chosen[2],
        stale=chosen[4],
        exams=[
            {
                "exam_id": exam_id,
                "result": verdict,
                "claim_id": claim.claim_id if claim is not None else None,
                "observed_at": (
                    claim.observed_at.isoformat()
                    if claim is not None and claim.observed_at
                    else None
                ),
                "precision": claim.qualifier.get("precision") if claim is not None else None,
                "cycle_year": claim.qualifier.get("cycle_year") if claim is not None else None,
                "reason": reason,
                "stale": stale,
            }
            for exam_id, verdict, claim, reason, stale in outcomes
        ],
    )


# --------------------------------------------------------------------------- 6


def exam_travel(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    ctx = context or default_context()
    index = _claims(programme)
    requirements = _required_exams(programme, ctx)
    preference = _profile(profile, "travel_for_exams", None)

    if not requirements:
        return _decide(
            "exam_travel",
            "unknown",
            "no entrance-exam requirement extracted; travel requirement unverified",
        )
    if preference is None:
        return _decide("exam_travel", "unknown", "profile does not state travel tolerance")

    forbids_travel = _norm(preference) in {"no", "false", "none", "not_allowed", "avoids"}
    outcomes: list[tuple[str, FilterResult, ClaimView | None, str, bool]] = []
    for requirement in requirements:
        exam_id = _exam_id_for(requirement, ctx)
        catalogue = ctx.exams.get(exam_id) or {}
        travel_claim = _latest_for(
            index, _predicates_for(ctx), EXAM_REQUIRES_TRAVEL_PREDICATE, exam_id=exam_id
        )
        if catalogue:
            requires_travel = bool(catalogue.get("requires_travel", False))
            remote = bool(catalogue.get("remote_options", False))
            basis = "config/exams.yaml"
        elif travel_claim is not None:
            requires_travel = bool(travel_claim.value)
            remote = bool(travel_claim.qualifier.get("remote_options", False))
            basis = "claim"
        else:
            outcomes.append(
                (
                    exam_id,
                    "unknown",
                    requirement,
                    f"{exam_id} travel requirement unknown (not in registry, no claim)",
                    False,
                )
            )
            continue
        if not requires_travel or remote:
            outcomes.append(
                (
                    exam_id,
                    "pass",
                    travel_claim or requirement,
                    f"{exam_id} does not require physical travel ({basis})",
                    False,
                )
            )
        elif forbids_travel:
            outcomes.append(
                (
                    exam_id,
                    "fail",
                    travel_claim or requirement,
                    f"{exam_id} requires travel and the profile forbids it ({basis})",
                    False,
                )
            )
        else:
            outcomes.append(
                (
                    exam_id,
                    "pass",
                    travel_claim or requirement,
                    f"{exam_id} requires travel but the profile allows it ({basis})",
                    False,
                )
            )
    return _combine("exam_travel", outcomes)


# --------------------------------------------------------------------------- 7


def _intake_count(value: Any) -> int | None:
    """A registry intake count: a non-negative integer, never a year list."""

    if isinstance(value, (bool, list, tuple, set, Mapping)):
        return None
    number = numeric(value)
    if number is None or number < 0 or number != int(number):
        return None
    return int(number)


def intake_year_available(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    """CR-28 count semantics: the registry defines ``intake_cycles`` as the
    number of admission intakes per year. A positive count covers the target
    intake year; zero does not. (Which specific years have intakes would be a
    different predicate — the registry is the contract.)
    """

    target = _profile(profile, "target_intake_year", None)
    if target is None:
        return _decide(
            "intake_year_available", "unknown", "profile does not state a target intake year"
        )
    claim = _latest_for(_claims(programme), _predicates_for(context), INTAKE_CYCLES_PREDICATE)
    count = _intake_count(claim.value) if claim is not None else None
    if count is None:
        count = _intake_count(_get(programme, "intake_cycles", None))
    if count is None:
        return _decide(
            "intake_year_available",
            "unknown",
            "no intake count per year extracted for this programme"
            if claim is None
            else "intake count per year unparseable",
            claim,
        )
    try:
        wanted = int(target)
    except (TypeError, ValueError):
        return _decide("intake_year_available", "unknown", "target intake year unparseable", claim)
    detail = {"intake_cycles_per_year": count, "target": wanted}
    if count >= 1:
        return _decide(
            "intake_year_available",
            "pass",
            f"programme runs {count} intake(s) per year; target intake {wanted} is covered",
            claim,
            **detail,
        )
    return _decide(
        "intake_year_available",
        "fail",
        f"programme states no intakes per year; target intake {wanted} is not offered",
        claim,
        **detail,
    )


# --------------------------------------------------------------------------- 8


def budget_ceiling(
    programme: Any, profile: Any, *, context: FilterContext | None = None
) -> FilterDecision:
    ctx = context or default_context()
    ceiling = _profile(profile, "budget.total_ceiling", None)
    annual_ceiling = _profile(profile, "budget.annual_ceiling", None)
    currency = _profile(profile, "budget.currency", None)
    if ctx.currency is None:
        return _decide(
            "budget_ceiling",
            "unknown",
            "cost currency is not configured; refusing to assume one",
        )
    if currency is None:
        return _decide(
            "budget_ceiling",
            "unknown",
            "profile does not state a budget currency",
        )
    if ceiling is None:
        if annual_ceiling is not None:
            return _decide(
                "budget_ceiling",
                "unknown",
                "only an annual ceiling is stated; TCOA is a whole-programme figure",
            )
        return _decide("budget_ceiling", "unknown", "profile does not state a budget ceiling")
    if _norm(currency) != _norm(ctx.currency):
        return _decide(
            "budget_ceiling",
            "unknown",
            f"budget currency {currency} differs from cost currency {ctx.currency}; "
            "no FX comparison inside a hard filter",
        )

    index = _claims(programme)
    claim = _latest_for(index, _predicates_for(ctx), TCOA_LO_PREDICATE)
    tcoa_lo = claim.number if claim is not None else None
    if tcoa_lo is None:
        tcoa_lo = numeric(_get(programme, "tcoa_lo", None))
    if tcoa_lo is None:
        return _decide(
            "budget_ceiling",
            "unknown",
            "TCOA lower bound unavailable; cannot compare with the ceiling",
            claim,
        )
    try:
        ceiling_value = float(ceiling)
    except (TypeError, ValueError):
        return _decide("budget_ceiling", "unknown", "budget ceiling unparseable", claim)

    detail = {"tcoa_lo": tcoa_lo, "ceiling": ceiling_value, "uses": "tcoa_lo"}
    if tcoa_lo > ceiling_value:
        return _decide(
            "budget_ceiling",
            "fail",
            f"TCOA lower bound {tcoa_lo:g} exceeds ceiling {ceiling_value:g}",
            claim,
            **detail,
        )
    return _decide(
        "budget_ceiling",
        "pass",
        f"TCOA lower bound {tcoa_lo:g} is within ceiling {ceiling_value:g}",
        claim,
        **detail,
    )
