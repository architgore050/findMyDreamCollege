"""Score orchestration: reuse the existing ``fmd score`` implementation.

The scoring maths lives in :mod:`fmd.score`. This module is the loop that was
previously inline in the CLI: select programmes, load their claims, evaluate the
hard filters, score, and persist only when the evidence changed. It is factored
out so ``fmd score`` and the worker run the *same* code, and so an offline test
can inject fake repositories.

Identity is entity-keyed, not programme-keyed: ``scores.entity_id`` references
``entities(id)`` and the evidence is loaded per institution entity, so several
programmes of one institution share one score. One row per
``(entity_id, claims_hash, scorer_version, weights_version)`` is written per
run; a second programme of the same entity is skipped even under ``--force``.
Across runs the latest non-stale row for the entity is reused when its
``claims_hash`` and versions match. The table carries no unique constraint (the
existing rows already contain duplicates written by forced reruns, so adding
one would require deleting audit rows); the writer enforces the identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fmd.db.repositories import (
    ClaimsRepo,
    ProgrammeFilter,
    ProgrammesRepo,
    ScoresRepo,
)
from fmd.filters import evaluate_all
from fmd.score import OutOfScopeProgramme, score_programme
from fmd.score.config import ScoringConfig
from fmd.score.persist import persist_score


class ScoreError(RuntimeError):
    pass


@dataclass
class ScoreOutcome:
    written: int = 0
    skipped: int = 0
    unknown: int = 0
    programmes: int = 0
    #: Programme rows selected for this run, before the scope and review gates.
    #: Zero is a drained table, not a failed run; recorded so the real-work gate
    #: can tell "nothing offered" from "offered and lost".
    selected: int = 0
    #: Programmes the W9 scoping tiers excluded (``in_scope=false``): kept in
    #: the database for audit, never scored, never ranked. Reported so an
    #: MBBS silently vanishing from a ranked set is explainable.
    out_of_scope: int = 0
    #: In-scope rows held out of scoring because materialisation flagged them
    #: ``needs_review`` (defaulted credential, ambiguous attributes, possible
    #: duplicate name, ...). Their rows and claims stay for the review queue;
    #: they are never ranked until a human clears the flag.
    needs_review: int = 0
    #: Selected rows whose scoring raised. A recorded outcome of the selection
    #: (the detail is in `failures`), never a silent loss.
    failed: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "written": self.written,
            "skipped": self.skipped,
            "unknown": self.unknown,
            "programmes": self.programmes,
            "selected": self.selected,
            "out_of_scope": self.out_of_scope,
            "needs_review": self.needs_review,
            "failed": self.failed,
            "failures": self.failures,
        }


def score_programmes(
    *,
    registry: Any,
    profile: dict[str, Any] | None = None,
    programmes: ProgrammesRepo | Any,
    claims: ClaimsRepo | Any,
    scores: ScoresRepo | Any,
    limit: int = 500,
    dry_run: bool = False,
    force: bool = False,
    persist: Any = None,
) -> ScoreOutcome:
    config = ScoringConfig.from_config(registry.weights)
    problems = config.validate()
    if problems:
        raise ScoreError("invalid scoring config: " + "; ".join(problems))

    persist_fn = persist or persist_score
    database = getattr(scores, "db", None)
    if not dry_run and persist is None and database is None:
        raise ScoreError("score persistence requires a database-backed ScoresRepo")

    profile = profile or {}
    outcome = ScoreOutcome()
    rows = programmes.list(ProgrammeFilter(limit=max(1, limit), offset=0))
    outcome.selected = len(rows)
    # W9 scoping gate: out-of-scope programmes (rule-excluded MBBS/Agriculture,
    # semantic `no`, and `uncertain` rows awaiting review) are skipped before
    # any scoring work and counted, so an out-of-scope row can never enter a
    # ranked set. The scorer itself re-checks (fmd/score/aggregate.py) as a
    # second, independent guard.
    scoped_rows = [row for row in rows if getattr(row, "in_scope", True)]
    outcome.out_of_scope = len(rows) - len(scoped_rows)
    # needs_review gate: a row whose materialisation is unresolved (credential
    # defaulted, attribute ambiguous, name possibly duplicated) is kept in the
    # database and the review queue, but it is never scored or ranked until a
    # human clears it. Scoping and review are independent: an in-scope row can
    # still be unresolved, and a review row is not silently dropped.
    rows = []
    for row in scoped_rows:
        if getattr(row, "needs_review", False):
            outcome.needs_review += 1
            reasons = ",".join(getattr(row, "review_reasons", None) or ()) or "needs_review"
            outcome.lines.append(
                f"[needs-review] programme={getattr(row, 'id', None)} not scored: {reasons}"
            )
            continue
        rows.append(row)
    # Identity of a persisted score row. Scores are entity-keyed, so two
    # programmes of the same institution produce the same identity and the
    # second must not append a duplicate row (and insight set).
    seen: set[tuple[int, str, str, str]] = set()
    for programme in rows:
        try:
            entity_claims = claims.list_for_entity(programme.institution_id)
            view = programme.model_dump(mode="json")
            view["claims"] = entity_claims
            summary = evaluate_all(view, profile)
            result = score_programme(
                programme.institution_id,
                view,
                profile,
                entity_claims,
                config=config,
                cost_rules=registry.cost_rules,
                filter_decisions=list(summary.decisions.values()),
            )
        except OutOfScopeProgramme as exc:
            # The scorer's independent guard: never count this as a failure.
            outcome.out_of_scope += 1
            outcome.lines.append(f"[out-of-scope] programme={programme.id} not scored: {exc}")
            continue
        except Exception as exc:  # one bad programme must not abort the run
            outcome.failed += 1
            outcome.failures.append(
                {
                    "programme_id": getattr(programme, "id", None),
                    "reason": type(exc).__name__,
                    "detail": str(exc),
                }
            )
            continue
        outcome.programmes += 1
        if result.composite.point is None:
            outcome.unknown += 1
        if dry_run:
            point = result.composite.point
            rendered = "UNKNOWN" if point is None else f"{point:.2f}"
            outcome.lines.append(
                f"[dry-run] programme={programme.id} composite={rendered} "
                f"tier={result.evidence_tier} claims={len(entity_claims)}"
            )
            continue
        identity = (
            programme.institution_id,
            result.claims_hash,
            result.scorer_version,
            result.weights_version,
        )
        if identity in seen:
            outcome.skipped += 1
            continue
        latest = scores.latest_for_entity(programme.institution_id)
        if (
            not force
            and latest is not None
            and latest.claims_hash == result.claims_hash
            and latest.scorer_version == result.scorer_version
            and latest.weights_version == result.weights_version
        ):
            outcome.skipped += 1
            continue
        persist_fn(database, result)
        seen.add(identity)
        outcome.written += 1

    return outcome
