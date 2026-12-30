"""Persist a :class:`fmd.score.ScoreResult` plus its insight set.

``scores`` are append-only; a rerun with identical identity
(``entity_id, claims_hash, scorer_version, weights_version`` plus the
``predicate_registry_version`` / ``profile_hash`` carried in
``result_json``) is skipped by the caller (see ``fmd.cli score``) and, when
it is not skipped (``--force``, concurrent reruns), deduplicated by the
unique indexes from migration 0036. The score row and its insight set are
written in one transaction (:meth:`ScoresRepo.create_with_insight_set`): a
failure anywhere rolls both back, so a score never exists without the
insight set that explains it.
"""

from __future__ import annotations

from typing import Any

from fmd.db.connection import Database
from fmd.db.repositories import ScoreCreate, ScoreRecord, ScoresRepo
from fmd.score import ScoreResult


def persist_score(
    database: Database,
    result: ScoreResult,
    *,
    profile_hash: str | None = None,
) -> ScoreRecord:
    """Insert the score and its insight set atomically and idempotently.

    The full ``ScoreResult.as_dict()`` payload is persisted in
    ``scores.result_json`` (migration 0034) via ``to_score_create()``, so
    no result field is dropped. An explicit ``profile_hash`` argument
    overrides the hash ``score_programme`` computed from the profile; the
    profile itself is never written to any table.
    """

    payload_create = result.to_score_create()
    if profile_hash is not None:
        payload_create["result"] = {**payload_create["result"], "profile_hash": profile_hash}
    selection = result.insights
    if selection is None:
        return ScoresRepo(database).create_with_insight_set(ScoreCreate(**payload_create))
    payload: dict[str, Any] = selection.as_dict()
    insight_ids = [item["id"] for item in [*payload["mandatory"], *payload["selected"]]]
    return ScoresRepo(database).create_with_insight_set(
        ScoreCreate(**payload_create),
        insight_ids=insight_ids,
        coverage=payload,
    )
