"""The scorer consumes verified-only claims (contract: score §1/§4).

Pins the three behaviours the contract promised but the code did not keep:

* only ``verification_status == 'supported'`` claims feed sub-scores and
  hard filters; rejected/unverified claims are excluded, counted with a
  short-code reason, and can only move an entity toward UNKNOWN;
* ``claims_hash`` includes verification state, so a verifier flip
  invalidates a cached score through the existing idempotency path;
* the full ``ScoreResult.as_dict()`` payload is persisted
  (``scores.result_json``), so no result field is silently dropped.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

from fmd.db.repositories import EntitiesRepo, EntityCreate, ScoreCreate, ScoresRepo
from fmd.filters import FilterContext, evaluate
from fmd.orchestrate.score import score_programmes
from fmd.score import score_programme
from fmd.score.evidence import ClaimIndex, claims_hash
from fmd.score.persist import persist_score


def _seats_claim(status: str) -> dict:
    return {
        "id": 501,
        "entity_id": 5,
        "predicate": "seats.intake",
        "value": 100,
        "unit": "count",
        "verification_status": status,
        "claim_id": 501,
        "source_id": 1,
        "confidence": 1.0,
        "method": "extracted",
    }


def test_rejected_and_unverified_claims_never_feed_a_sub_score(registry) -> None:
    for status, reason in (
        ("rejected", "verification_rejected"),
        ("unverified", "verification_unverified"),
    ):
        result = score_programme(5, {"name": "x"}, {}, [_seats_claim(status)])
        sub_score = result.sub_scores["admission_realism"]
        # UNKNOWN is a value: no point, full interval, a stated reason.
        assert sub_score.point is None, status
        assert (sub_score.lo, sub_score.hi) == (0.0, 100.0)
        assert sub_score.unknown_reason
        assert result.composite.point is None
        assert result.excluded_claims == (
            {
                "claim_id": 501,
                "predicate": "seats.intake",
                "verification_status": status,
                "reason": reason,
            },
        )
        assert result.as_dict()["excluded_claims"][0]["reason"] == reason


def test_supported_claims_feed_scoring_unchanged() -> None:
    index = ClaimIndex.build([_seats_claim("supported")])
    assert len(index) == 1
    assert index.excluded_claims == ()
    assert index.excluded_counts() == {}
    assert index.number("seats.intake") == 100.0

    result = score_programme(5, {"name": "x"}, {}, [_seats_claim("supported")])
    assert result.sub_scores["admission_realism"].point is not None
    assert result.excluded_claims == ()


def test_claims_hash_includes_verification_state() -> None:
    supported = claims_hash([_seats_claim("supported")])
    assert claims_hash([_seats_claim("supported")]) == supported
    assert claims_hash([_seats_claim("rejected")]) != supported
    assert claims_hash([_seats_claim("unverified")]) != supported
    assert claims_hash([_seats_claim("rejected")]) != claims_hash([_seats_claim("unverified")])


def test_filters_do_not_consume_rejected_claims(registry) -> None:
    context = FilterContext.from_registry(registry)
    profile = {"budget": {"currency": "INR", "total_ceiling": 100}}

    def _tcoa_claim(status: str) -> dict:
        return {
            "id": 601,
            "predicate": "tcoa_lo",
            "value": 500000,
            "unit": "INR",
            "verification_status": status,
            "claim_id": 601,
            "source_id": 1,
        }

    supported = evaluate(
        "budget_ceiling", {"claims": [_tcoa_claim("supported")]}, profile, context=context
    )
    assert supported.result == "fail"
    rejected = evaluate(
        "budget_ceiling", {"claims": [_tcoa_claim("rejected")]}, profile, context=context
    )
    assert rejected.result == "unknown"


def test_full_payload_survives_to_score_create() -> None:
    result = score_programme(
        5,
        {"name": "x"},
        {"marks": {"class12_aggregate_pct": 78}},
        [_seats_claim("supported"), {**_seats_claim("rejected"), "id": 502, "claim_id": 502}],
    )
    row = ScoreCreate(**result.to_score_create())
    # The persisted payload is the full live result, field for field.
    assert row.result == result.as_dict()
    assert row.result["composite"]["bound"]
    assert "components_used" in row.result["composite"]
    assert "components_unknown" in row.result["composite"]
    assert "partial" in row.result["composite"]
    assert "gaming_flags" in row.result
    assert row.result["assumptions"]
    assert "unknown_predicates" in row.result
    assert "alias_predicates" in row.result
    assert row.result["predicate_registry_version"]
    assert row.result["profile_hash"] == result.profile_hash
    assert len(row.result["profile_hash"]) == 64
    assert row.result["excluded_claims"] == [
        {
            "claim_id": 502,
            "predicate": "seats.intake",
            "verification_status": "rejected",
            "reason": "verification_rejected",
        }
    ]
    # The API-served flat shape is unchanged.
    assert set(row.sub_scores) == {
        "outcomes",
        "clinical_training",
        "academic_quality",
        "affordability_roi",
        "financing_feasibility",
        "student_life_safety",
        "admission_realism",
    }


class _Programme:
    id = 1
    institution_id = 5
    in_scope = True
    needs_review = False
    review_reasons: list[str] = []

    def model_dump(self, mode="json"):
        return {
            "id": self.id,
            "institution_id": self.institution_id,
            "name": "B.Sc. MLT",
            "credential_level": "degree",
            "in_scope": True,
            "needs_review": False,
            "review_reasons": [],
            "claims": [],
        }


class _Claims:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def list_for_entity(self, _entity_id: int):
        return list(self.rows)

    def list_publishable_for_entity(self, _entity_id: int):
        from fmd.score.evidence import claim_view, publishable_exclusion_reason

        return [row for row in self.rows if publishable_exclusion_reason(claim_view(row)) is None]

    def list_excluded_for_entity(self, _entity_id: int):
        from fmd.score.evidence import claim_view, publishable_exclusion_reason

        summaries = []
        for row in self.rows:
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
    def list(self, _filters):
        return [_Programme()]


def test_verification_flip_rescores_through_the_queue(registry) -> None:
    claims = _Claims()
    scores = _Scores()

    def _run(**kwargs):
        return score_programmes(
            registry=registry,
            programmes=_Programmes(),
            claims=claims,
            scores=scores,
            persist=scores.persist,
            **kwargs,
        )

    claims.rows = [_seats_claim("supported")]
    first = _run()
    assert first.written == 1
    assert first.claims_excluded == {}
    assert first.as_dict()["claims_excluded"] == {}

    # Unchanged evidence: idempotent skip, no rewrite.
    second = _run()
    assert second.written == 0
    assert second.skipped == 1

    # supported -> rejected: the publishable set becomes empty, so the
    # claims_hash changes and the entity is rescored. The repository-side
    # exclusion summaries flow into both the run's claims_excluded counts
    # and the persisted result's excluded_claims audit trail (patch-review
    # M1: counting must survive the publishable-only load).
    claims.rows = [_seats_claim("rejected")]
    third = _run()
    assert third.written == 1
    assert third.claims_excluded == {"verification_rejected": 1}
    assert scores.rows[-1].result["excluded_claims"] == [
        {
            "claim_id": 501,
            "predicate": "seats.intake",
            "verification_status": "rejected",
            "reason": "verification_rejected",
        }
    ]
    assert scores.rows[-1].claims_hash != scores.rows[0].claims_hash

    # rejected -> supported: rescored again, nothing excluded.
    claims.rows = [_seats_claim("supported")]
    fourth = _run()
    assert fourth.written == 1
    assert fourth.claims_excluded == {}
    assert len(scores.rows) == 3


def test_persist_score_round_trips_the_full_result_payload(pg_database) -> None:
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Verified Only {uuid.uuid4().hex[:10]}",
            country="IN",
        )
    )
    result = score_programme(
        entity.id,
        {"name": "x"},
        {"marks": {"class12_aggregate_pct": 78}},
        [_seats_claim("supported"), {**_seats_claim("rejected"), "id": 502, "claim_id": 502}],
    )
    record = persist_score(pg_database, result)
    assert record.result == result.as_dict()

    latest = ScoresRepo(pg_database).latest_for_entity(entity.id)
    assert latest is not None
    assert latest.id == record.id
    assert latest.result == result.as_dict()
    assert latest.result["composite"]["bound"] == result.composite.as_dict()["bound"]
    assert latest.result["profile_hash"] == result.profile_hash
    assert latest.result["excluded_claims"][0]["reason"] == "verification_rejected"
    # The fields the API serves flat from the row are intact.
    assert latest.composite == result.composite.point
    assert set(latest.sub_scores) == set(result.sub_scores)

    with pg_database.connection() as conn:
        row = conn.execute(
            "SELECT result_json, sub_scores_json FROM scores WHERE id = %s", (record.id,)
        ).fetchone()
    assert row["result_json"] == result.as_dict()
    assert set(row["sub_scores_json"]) == set(result.sub_scores)
