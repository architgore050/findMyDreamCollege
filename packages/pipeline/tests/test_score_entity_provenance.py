"""Score rows are keyed by the institution entity, never the programme row.

``scores.entity_id`` and ``insight_sets.entity_id`` reference ``entities(id)``.
Programme ids come from a different sequence: passing one as the score entity
can FK-fail, or - on an id collision - attach a score to an unrelated entity.
The idempotency lookups already key on ``programme.institution_id``; the score
entity must be the same value.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from fmd.config import load_registry
from fmd.db import (
    ClaimsRepo,
    EntitiesRepo,
    EntityCreate,
    ProgrammeCreate,
    ProgrammesRepo,
    ScoresRepo,
)
from fmd.db.repositories import ProgrammeFilter
from fmd.orchestrate.score import score_programmes

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def test_score_programmes_uses_institution_entity(registry) -> None:
    """Offline pin: result, claims and latest-score lookups all use the entity id."""

    class _Programme:
        id = 7
        institution_id = 41
        in_scope = True

        def model_dump(self, mode="json"):
            return {
                "id": self.id,
                "institution_id": self.institution_id,
                "name": "B.Sc. MLT",
                "credential_level": "degree",
                "claims": [],
            }

    class _Programmes:
        def list(self, _filter):
            return [_Programme()]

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

        def __init__(self) -> None:
            self.seen: list[int] = []

        def latest_for_entity(self, entity_id: int):
            self.seen.append(entity_id)
            return None

    claims = _Claims()
    scores = _Scores()
    saved = []
    outcome = score_programmes(
        registry=registry,
        programmes=_Programmes(),
        claims=claims,
        scores=scores,
        persist=lambda _database, result: saved.append(result),
    )

    assert outcome.failures == []
    assert outcome.written == 1
    assert [result.entity_id for result in saved] == [41]
    # Publishable + excluded loads, both keyed by the institution entity.
    assert claims.seen == [41, 41]
    assert scores.seen == [41]


def test_score_persists_against_institution_entity_and_is_idempotent(pg_database) -> None:
    """DB proof: the real schema accepts the entity id, and re-scoring skips."""

    suffix = uuid.uuid4().hex[:10]
    institution = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Score Entity {suffix}",
            country="IN",
        )
    )
    repo = ProgrammesRepo(pg_database)
    created = [
        repo.create(
            ProgrammeCreate(
                institution_id=institution.id,
                name=f"B.Sc. MLT {index}",
                credential_level="degree",
                normalised_name=f"bsc mlt {suffix} {index}",
            )
        )
        for index in range(2)
    ]
    # Programme ids and entity ids are independent sequences; pick a programme
    # whose id differs so a programme-id/entity-id mix-up cannot pass by luck.
    programme = next(row for row in created if row.id != institution.id)

    class _ScopedProgrammes:
        def list(self, _filter):
            rows = repo.list(ProgrammeFilter(institution_id=institution.id, limit=10))
            return [row for row in rows if row.id == programme.id]

    registry = load_registry(CONFIG_DIR, env={})
    scores = ScoresRepo(pg_database)
    kwargs = {
        "registry": registry,
        "programmes": _ScopedProgrammes(),
        "claims": ClaimsRepo(pg_database),
        "scores": scores,
    }

    first = score_programmes(**kwargs)
    assert first.failures == []
    assert first.written == 1

    rows = scores.list_for_entity(institution.id)
    assert len(rows) == 1
    assert rows[0].entity_id == institution.id
    score_id = rows[0].id

    second = score_programmes(**kwargs)
    assert second.written == 0
    assert second.skipped == 1
    assert len(scores.list_for_entity(institution.id)) == 1

    with pg_database.connection() as conn:
        insight = conn.execute(
            "SELECT entity_id FROM insight_sets WHERE scores_id = %s", (score_id,)
        ).fetchone()
    assert insight is not None
    assert insight["entity_id"] == institution.id
