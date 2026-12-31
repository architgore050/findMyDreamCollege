"""The score loop never ranks a programme whose materialisation is unresolved.

A ``needs_review`` programme (defaulted credential, ambiguous attribute,
possible duplicate name) is kept in the database and the review queue, but it
must not be scored: a score is a published number and invariant 3 says every
published number resolves to evidence. The gate is in the loop, and the row is
counted so it cannot silently vanish from a ranked set.
"""

from __future__ import annotations

from fmd.orchestrate.score import score_programmes


class _Programme:
    def __init__(self, row_id: int, entity_id: int, *, needs_review: bool = False) -> None:
        self.id = row_id
        self.institution_id = entity_id
        self.in_scope = True
        self.needs_review = needs_review
        self.review_reasons = ["credential_level_defaulted"] if needs_review else []

    def model_dump(self, mode="json"):
        return {
            "id": self.id,
            "institution_id": self.institution_id,
            "name": "B.Sc. MLT",
            "credential_level": "degree",
            "claims": [],
        }


class _Programmes:
    def __init__(self, rows) -> None:
        self.rows = rows

    def list(self, _filter):
        return list(self.rows)


class _Claims:
    def __init__(self) -> None:
        self.seen: list[int] = []

    def list_for_entity(self, entity_id: int):
        self.seen.append(entity_id)
        return []

    def list_publishable_for_entity(self, entity_id: int):
        self.seen.append(entity_id)
        return []

    def list_excluded_for_entity(self, entity_id: int):
        self.seen.append(entity_id)
        return []


class _Scores:
    db = object()

    def latest_for_entity(self, entity_id: int):
        return None


def test_needs_review_programme_is_held_out_of_the_score_loop(registry) -> None:
    review = _Programme(7, 41, needs_review=True)
    clean = _Programme(8, 42)
    claims = _Claims()
    saved = []

    outcome = score_programmes(
        registry=registry,
        programmes=_Programmes([review, clean]),
        claims=claims,
        scores=_Scores(),
        persist=lambda _database, result: saved.append(result),
    )

    assert outcome.needs_review == 1
    assert outcome.programmes == 1
    # Both rows were selected; one was held for review, one scored.
    assert outcome.selected == 2
    assert outcome.failed == 0
    # The review row never reached the claims lookup or the score writer;
    # the clean row's entity is looked up twice (publishable + excluded).
    assert claims.seen == [42, 42]
    assert [result.entity_id for result in saved] == [42]
    assert any(line.startswith("[needs-review] programme=7") for line in outcome.lines)
    assert outcome.as_dict()["needs_review"] == 1
    assert outcome.as_dict()["selected"] == 2


def test_empty_programme_table_is_a_drained_run(registry) -> None:
    """Nothing selected is a measured 0 (drained), never UNKNOWN."""
    outcome = score_programmes(
        registry=registry,
        programmes=_Programmes([]),
        claims=_Claims(),
        scores=_Scores(),
        persist=lambda _database, result: None,
    )
    assert outcome.selected == 0
    assert outcome.programmes == 0
    assert outcome.failed == 0
