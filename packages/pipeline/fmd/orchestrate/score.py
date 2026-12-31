"""Score orchestration: reuse the existing ``fmd score`` implementation.

The scoring maths lives in :mod:`fmd.score`. This module is the loop that was
previously inline in the CLI: select programmes, load their claims, evaluate the
hard filters, score, and persist only when the evidence changed. It is factored
out so ``fmd score`` and the worker run the *same* code, and so an offline test
can inject fake repositories.

The selection is a queue, not a fixed window: out-of-scope and ``needs_review``
rows are excluded by the query (they are gated anyway, so they must not consume
the budget), rows without a current score are offered first, and the queue is
walked with keyset pagination (``after_id``). ``limit`` bounds how many
programmes are *evaluated* per call, not how many rows are read: a programme
whose latest score already matches its claims and versions is skipped before the
expensive scoring work, so unchanged rows can never starve the tail. Because
only writes change the queue's state, a call that stops at the budget resumes
where it left off on the next call (or next process) without carrying a cursor.

Identity is entity-keyed, not programme-keyed: ``scores.entity_id`` references
``entities(id)`` and the evidence is loaded per institution entity, so several
programmes of one institution share one score. One row per score identity is
written per run; a second programme of the same entity is skipped even under
``--force``. Across runs the latest non-stale row for the entity is reused
only when its full identity matches: ``claims_hash``, scorer/weights
versions, the predicate-registry version and the profile hash carried in
``result_json`` (CR-31) — a predicates.yaml-only bump or a different profile
rescores instead of silently reusing a stale score, and a pre-0034 row with
``result_json`` NULL rescores once because its identity is UNKNOWN.
Migration 0036 backs the same identity with a unique index and
``persist_score`` writes score+insight in one transaction, so the writer
and the schema enforce one row per identity (CR-59).

Evidence is loaded only through ``ClaimsRepo.list_publishable_for_entity``
(ARCH-02): supported, non-modelled, live claims. The score boundary no
longer loads rejected/unverified/modelled/superseded rows to discover they
are inadmissible — the repository predicate and the ClaimIndex predicate
(:func:`fmd.score.evidence.publishable_exclusion_reason`) are the same rule
on the DB and raw paths.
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
from fmd.score import _profile_hash as _score_profile_hash
from fmd.score.config import ScoringConfig
from fmd.score.evidence import ClaimIndex, claims_hash
from fmd.score.persist import persist_score


class ScoreError(RuntimeError):
    pass


@dataclass
class ScoreOutcome:
    written: int = 0
    skipped: int = 0
    unknown: int = 0
    programmes: int = 0
    #: Programme rows read from the queue for this run, across keyset pages.
    #: Every selected row is accounted for by ``programmes`` (evaluated),
    #: ``out_of_scope``, ``needs_review`` or ``failed``; zero is a drained
    #: table, not a failed run.
    selected: int = 0
    #: Programmes the W9 scoping tiers excluded (``in_scope=false``): kept in
    #: the database for audit, never scored, never ranked. The queue query
    #: excludes them, so this is only non-zero for a repository or a race that
    #: still offers one; the scorer re-checks independently.
    out_of_scope: int = 0
    #: In-scope rows held out of scoring because materialisation flagged them
    #: ``needs_review`` (defaulted credential, ambiguous attributes, possible
    #: duplicate name, ...). Their rows and claims stay for the review queue;
    #: they are never ranked until a human clears the flag. Like
    #: ``out_of_scope``, the queue query excludes them and this counts only a
    #: row that slipped through.
    needs_review: int = 0
    #: Selected rows whose scoring raised. A recorded outcome of the selection
    #: (the detail is in `failures`), never a silent loss.
    failed: int = 0
    #: Claims kept out of scoring, counted by short-code reason
    #: (``verification_rejected``, ``verification_unverified``,
    #: ``modelled_claim``, ``superseded_claim``, ``retired_claim``). On
    #: the DB path the counts come from the repository exclusion
    #: summaries (patch-review M1) plus any rows the index itself refused;
    #: exclusion only ever moves an entity toward UNKNOWN, never toward
    #: a point estimate.
    claims_excluded: dict[str, int] = field(default_factory=dict)
    #: Entities a new score row was written for, in evaluation order: the
    #: stage log names what was newly scored even when every other row was an
    #: idempotent skip.
    scored_entities: list[int] = field(default_factory=list)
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
            "claims_excluded": dict(self.claims_excluded),
            "scored_entities": self.scored_entities,
            "failures": self.failures,
        }


def score_programmes(
    *,
    registry: Any,
    profile: dict[str, Any] | None = None,
    programmes: ProgrammesRepo | Any,
    claims: ClaimsRepo | Any,
    scores: ScoresRepo | Any,
    limit: int | None = None,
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
    # limit=None drains the programme queue (ARCH-21): the page size below
    # is a fetch page, never a total cap. An explicit limit bounds selection.
    budget = None if limit is None else max(1, int(limit))
    page_size = 500 if limit is None else max(1, int(limit))
    after_id = 0
    # One evaluation per entity per call: every programme of an institution
    # shares its claims, so the second row must not repeat the work (and a
    # duplicate score row is never appended, even under ``--force``).
    handled: set[int] = set()

    while budget is None or budget > 0:
        # Keyset page of the queue: in-scope, review-clear rows, unscored
        # entities first (a programme with a current score is cheap to skip,
        # but it must never be offered before one without any score).
        page = programmes.list(
            ProgrammeFilter(
                in_scope=True,
                needs_review=False,
                unscored_first=True,
                after_id=after_id,
                limit=page_size,
            )
        )
        if not page:
            break
        for programme in page:
            after_id = int(programme.id)
            outcome.selected += 1
            # W9 scoping gate: out-of-scope programmes (rule-excluded
            # MBBS/Agriculture, semantic `no`, and `uncertain` rows awaiting
            # review) are skipped before any scoring work and counted, so an
            # out-of-scope row can never enter a ranked set. The scorer itself
            # re-checks (fmd/score/aggregate.py) as a second, independent guard.
            if not getattr(programme, "in_scope", True):
                outcome.out_of_scope += 1
                continue
            # needs_review gate: a row whose materialisation is unresolved is
            # kept in the database and the review queue, but never scored or
            # ranked until a human clears it.
            if getattr(programme, "needs_review", False):
                outcome.needs_review += 1
                reasons = (
                    ",".join(getattr(programme, "review_reasons", None) or ()) or "needs_review"
                )
                outcome.lines.append(
                    f"[needs-review] programme={getattr(programme, 'id', None)} "
                    f"not scored: {reasons}"
                )
                continue
            entity_id = int(programme.institution_id)
            if entity_id in handled:
                outcome.programmes += 1
                outcome.skipped += 1
                continue
            try:
                entity_claims = claims.list_publishable_for_entity(entity_id)
                # Patch-review M1: exclusion observability survives the
                # publishable-only load — repository-side exclusion
                # summaries are counted by reason here and carried into
                # the result's excluded_claims audit trail below.
                repo_excluded = claims.list_excluded_for_entity(entity_id)
                index = ClaimIndex.build(entity_claims)
                current_hash = claims_hash(index)
                for reason, count in index.excluded_counts().items():
                    outcome.claims_excluded[reason] = outcome.claims_excluded.get(reason, 0) + count
                for row in repo_excluded:
                    reason = str(row.get("reason") or "verification_unverified")
                    outcome.claims_excluded[reason] = outcome.claims_excluded.get(reason, 0) + 1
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
            latest = scores.latest_for_entity(entity_id)
            # Full skip identity (CR-31): predicate-registry version and
            # profile hash live in result_json, not in flat columns. A row
            # without result_json (pre-0034) has UNKNOWN identity here and
            # never matches, so it rescores exactly once.
            latest_result = getattr(latest, "result", None) or {}
            current_predicate_version = (
                config.predicates.version if config.predicates is not None else None
            )
            if (
                not force
                and latest is not None
                and latest.claims_hash == current_hash
                and latest.scorer_version == config.scorer_version
                and latest.weights_version == config.weights_version
                and latest_result.get("predicate_registry_version") == current_predicate_version
                and latest_result.get("profile_hash") == _score_profile_hash(profile)
            ):
                # Up to date: skipped before the scorer runs, and it does not
                # consume the budget, so the queue keeps walking to the tail.
                handled.add(entity_id)
                outcome.programmes += 1
                outcome.skipped += 1
                continue
            try:
                view = programme.model_dump(mode="json")
                view["claims"] = entity_claims
                summary = evaluate_all(view, profile)
                result = score_programme(
                    entity_id,
                    view,
                    profile,
                    entity_claims,
                    config=config,
                    cost_rules=registry.cost_rules,
                    filter_decisions=list(summary.decisions.values()),
                    repo_excluded_claims=repo_excluded,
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
            point = result.composite.point
            rendered = "UNKNOWN" if point is None else f"{point:.2f}"
            if dry_run:
                outcome.lines.append(
                    f"[dry-run] programme={programme.id} composite={rendered} "
                    f"tier={result.evidence_tier} claims={len(entity_claims)}"
                )
                handled.add(entity_id)
                if budget is not None:
                    budget -= 1
                continue
            persist_fn(database, result)
            handled.add(entity_id)
            outcome.written += 1
            outcome.scored_entities.append(entity_id)
            outcome.lines.append(
                f"[scored] programme={programme.id} entity={entity_id} "
                f"composite={rendered} tier={result.evidence_tier}"
            )
            if budget is not None:
                budget -= 1
        if len(page) < page_size:
            break

    return outcome
