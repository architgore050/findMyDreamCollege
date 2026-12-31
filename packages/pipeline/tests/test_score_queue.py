"""The score queue must make progress under a bounded limit.

Regression for the drained e2e runs where every score cycle reported the same
``selected 50, programmes 10, written 0``: the loop always took the first
``limit`` rows in id order, so out-of-scope/needs-review rows and already-scored
rows consumed the whole budget and the tail of the table was never reached.
These tests pin the queue contract:

* ``limit`` bounds full evaluations, not rows read: an unchanged row is skipped
  before the scorer and does not consume the budget;
* the queue is walked with keyset pages, so the second cycle reaches rows past
  the first ``limit``;
* scope/review-excluded rows never occupy the budget;
* a changed ``claims_hash`` is rescored while an unchanged one is not rewritten.
"""

from __future__ import annotations

from types import SimpleNamespace

from fmd.orchestrate.score import score_programmes


class _Programme:
    def __init__(
        self, row_id: int, entity_id: int, *, in_scope: bool = True, needs_review: bool = False
    ) -> None:
        self.id = row_id
        self.institution_id = entity_id
        self.in_scope = in_scope
        self.needs_review = needs_review
        self.review_reasons = ["credential_level_defaulted"] if needs_review else []

    def model_dump(self, mode="json"):
        return {
            "id": self.id,
            "institution_id": self.institution_id,
            "name": "B.Sc. MLT",
            "credential_level": "degree",
            "in_scope": self.in_scope,
            "needs_review": self.needs_review,
            "review_reasons": self.review_reasons,
            "claims": [],
        }


class _Claims:
    def __init__(self) -> None:
        self.by_entity: dict[int, list[dict]] = {}
        self.seen: list[int] = []

    def list_for_entity(self, entity_id: int):
        self.seen.append(entity_id)
        return list(self.by_entity.get(entity_id, []))

    def list_publishable_for_entity(self, entity_id: int):
        from fmd.score.evidence import claim_view, publishable_exclusion_reason

        self.seen.append(entity_id)
        return [
            row
            for row in self.by_entity.get(entity_id, [])
            if publishable_exclusion_reason(claim_view(row)) is None
        ]

    def list_excluded_for_entity(self, entity_id: int):
        from fmd.score.evidence import claim_view, publishable_exclusion_reason

        summaries = []
        for row in self.by_entity.get(entity_id, []):
            view = claim_view(row)
            reason = publishable_exclusion_reason(view)
            if reason is not None:
                summaries.append(
                    {
                        "claim_id": view.claim_id,
                        "predicate": view.predicate,
                        "verification_status": view.verification_status,
                        "reason": reason,
                    }
                )
        return summaries


class _Scores:
    """In-memory scores keyed like the table: append-only, latest wins."""

    db = object()

    def __init__(self) -> None:
        self.rows: list[SimpleNamespace] = []
        self._next = 1

    def latest_for_entity(self, entity_id: int):
        matches = [row for row in self.rows if row.entity_id == entity_id]
        return matches[-1] if matches else None

    def persist(self, _database, result) -> None:
        self.rows.append(
            SimpleNamespace(
                id=self._next,
                entity_id=result.entity_id,
                claims_hash=result.claims_hash,
                scorer_version=result.scorer_version,
                weights_version=result.weights_version,
                result=result.as_dict(),
            )
        )
        self._next += 1


class _Programmes:
    """A faithful stand-in for ``ProgrammesRepo.list`` on a small table."""

    def __init__(self, rows, scores: _Scores) -> None:
        self.rows = sorted(rows, key=lambda row: row.id)
        self.scores = scores

    def list(self, filters):
        rows = list(self.rows)
        if filters.in_scope is not None:
            rows = [row for row in rows if row.in_scope is filters.in_scope]
        if filters.needs_review is not None:
            rows = [row for row in rows if row.needs_review is filters.needs_review]
        if filters.after_id is not None:
            rows = [row for row in rows if row.id > filters.after_id]
        if filters.unscored_first:
            rows.sort(
                key=lambda row: (
                    self.scores.latest_for_entity(row.institution_id) is not None,
                    row.id,
                )
            )
        return rows[filters.offset : filters.offset + filters.limit]


class _UnfilteredProgrammes:
    """Ignores the filter, like a repo or race that still offers gated rows."""

    def __init__(self, rows) -> None:
        self.rows = rows

    def list(self, _filters):
        return list(self.rows)


def _table(size: int = 85):
    scores = _Scores()
    claims = _Claims()
    rows = [_Programme(row_id, row_id) for row_id in range(1, size + 1)]
    return _Programmes(rows, scores), claims, scores


def _run(registry, programmes, claims, scores, **kwargs):
    return score_programmes(
        registry=registry,
        programmes=programmes,
        claims=claims,
        scores=scores,
        persist=scores.persist,
        **kwargs,
    )


def test_bounded_limit_reaches_the_tail_on_the_next_cycle(registry) -> None:
    programmes, claims, scores = _table(85)

    first = _run(registry, programmes, claims, scores, limit=50)
    assert first.written == 50
    assert {row.entity_id for row in scores.rows} == set(range(1, 51))

    claims.seen.clear()
    second = _run(registry, programmes, claims, scores, limit=50)
    # Rows 51-85 are new work: the unscored tail is offered before the
    # unchanged head, and skipped head rows do not consume the budget.
    assert second.written == 35
    assert {row.entity_id for row in scores.rows} == set(range(1, 86))
    # The row at id 84 was unreachable under the old fixed first-50 window.
    assert 84 in {row.entity_id for row in scores.rows}
    # Every entity was evaluated at most once per cycle: re-read pages never
    # repeat the claims load.
    assert len(claims.seen) == len(set(claims.seen))


def test_tail_entity_is_offered_first_after_an_unchanged_head(registry) -> None:
    """With 59 rows already scored, a limit of 1 is spent on row 60, not the head."""

    programmes, claims, scores = _table(60)
    first = _run(registry, programmes, claims, scores, limit=59)
    assert first.written == 59
    assert {row.entity_id for row in scores.rows} == set(range(1, 60))

    tail = _run(registry, programmes, claims, scores, limit=1)
    assert tail.written == 1
    assert 60 in {row.entity_id for row in scores.rows}
    # The unscored row was offered before the 59 unchanged ones: one page,
    # one programme evaluated, no rewrite of the head.
    assert tail.selected == 1
    assert tail.skipped == 0
    assert len(scores.rows) == 60


def test_gated_rows_never_consume_the_budget(registry) -> None:
    scores = _Scores()
    claims = _Claims()
    rows = [
        _Programme(1, 1, in_scope=False),
        _Programme(2, 2, needs_review=True),
        _Programme(3, 3),
    ]

    outcome = _run(registry, _UnfilteredProgrammes(rows), claims, scores, limit=1)

    # Two gated rows are ahead of the scoreable one and the budget is one:
    # the scoreable row must still be scored.
    assert outcome.out_of_scope == 1
    assert outcome.needs_review == 1
    assert outcome.written == 1
    assert [row.entity_id for row in scores.rows] == [3]


def test_unchanged_rows_are_skipped_without_a_rewrite(registry) -> None:
    programmes, claims, scores = _table(10)
    first = _run(registry, programmes, claims, scores, limit=10)
    assert first.written == 10

    second = _run(registry, programmes, claims, scores, limit=10)
    assert second.written == 0
    assert second.skipped == 10
    assert len(scores.rows) == 10


def test_stale_claims_hash_is_rescored(registry) -> None:
    programmes, claims, scores = _table(10)
    _run(registry, programmes, claims, scores, limit=10)
    assert len(scores.rows) == 10

    # New evidence for entity 5: its claims hash no longer matches the score.
    claims.by_entity[5] = [
        {
            "id": 501,
            "entity_id": 5,
            "predicate": "curriculum.duration_months",
            "value": 24,
            "unit": "months",
            "method": "extracted",
            "verification_status": "supported",
            "confidence": 0.9,
        }
    ]
    second = _run(registry, programmes, claims, scores, limit=10)

    assert second.written == 1
    assert [row.entity_id for row in scores.rows[10:]] == [5]
    assert len([row for row in scores.rows if row.entity_id == 5]) == 2
    # The other nine were unchanged and not rewritten.
    assert second.skipped == 9
