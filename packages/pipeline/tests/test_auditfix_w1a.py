"""Wave-1A audit fixes (counter-A): publishable boundary, live claims,
score-skip identity, score+insight atomicity/idempotency, migration 0036.

Each test encodes the audit requirement, not the patch shape: modelled /
superseded / retired claims must not move a score, a predicate-registry or
profile change must invalidate a cached score, and a score plus its insight
set must be one durable unit with one row per identity.
"""

from __future__ import annotations

import hashlib
import uuid
from types import SimpleNamespace

import psycopg
import pytest

from fmd.db import (
    ClaimCreate,
    ClaimsRepo,
    Database,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    SnapshotCreate,
    SnapshotsRepo,
    run_migrations,
)
from fmd.db.repositories import ClaimVerification
from fmd.orchestrate.score import score_programmes
from fmd.score import score_programme
from fmd.score.evidence import ClaimIndex
from fmd.score.persist import persist_score


def _seats(value: int, **extra):
    claim = {
        "id": 501,
        "entity_id": 5,
        "predicate": "seats.intake",
        "value": value,
        "unit": "count",
        "verification_status": "supported",
        "claim_id": 501,
        "source_id": 1,
        "confidence": 0.9,
    }
    claim.update(extra)
    return claim


# --------------------------------------------------------------------- CR-32
# Live-claim filtering at the ClaimIndex boundary (raw path, no DB).


def test_superseded_claim_never_decides_a_score() -> None:
    claims = [
        _seats(100, superseded_by=502),
        {**_seats(40), "id": 502, "claim_id": 502, "observed_at": "2026-01-02T00:00:00+00:00"},
    ]
    index = ClaimIndex.build(claims)
    assert index.number("seats.intake") == 40.0
    assert index.excluded_counts() == {"superseded_claim": 1}

    result = score_programme(5, {"name": "x"}, {}, claims)
    # The live claim (40 seats) is the evidence; the superseded one (100)
    # feeds nothing.
    assert result.sub_scores["admission_realism"].point is not None
    assert {item["reason"] for item in result.excluded_claims} == {"superseded_claim"}


def test_retired_claim_never_decides() -> None:
    claims = [_seats(100, retired_at="2026-01-03T00:00:00+00:00")]
    index = ClaimIndex.build(claims)
    assert len(index) == 0
    assert index.number("seats.intake") is None
    assert index.excluded_counts() == {"retired_claim": 1}


def test_supersedes_qualifier_retires_the_named_claim() -> None:
    claims = [
        _seats(100),
        {
            **_seats(40),
            "id": 502,
            "claim_id": 502,
            "qualifier": {"supersedes": 501},
            "observed_at": "2026-01-02T00:00:00+00:00",
        },
    ]
    index = ClaimIndex.build(claims)
    assert index.number("seats.intake") == 40.0
    assert index.excluded_counts() == {"superseded_claim": 1}


# --------------------------------------------------------------------- ARCH-02


def test_supported_modelled_claim_is_not_a_score_input() -> None:
    modelled = _seats(100, method="modelled")
    index = ClaimIndex.build([modelled])
    assert len(index) == 0
    assert index.excluded_counts() == {"modelled_claim": 1}

    result = score_programme(5, {"name": "x"}, {}, [modelled])
    sub = result.sub_scores["admission_realism"]
    # UNKNOWN is a value: no point invented from a modelled number.
    assert sub.point is None
    assert (sub.lo, sub.hi) == (0.0, 100.0)
    assert result.excluded_claims[0]["reason"] == "modelled_claim"

    # A modelled claim beside a supported one changes nothing either.
    pair = score_programme(
        5, {"name": "x"}, {}, [{**_seats(40), "id": 502, "claim_id": 502}, modelled]
    )
    assert pair.sub_scores["admission_realism"].point is not None


def test_latest_uses_numeric_not_lexicographic_claim_id_order() -> None:
    # W1-B fixback residual: at equal observed_at, claim 10 must beat
    # claim 9 — lexicographic ordering ("9" > "10") picked the older claim.
    stamp = "2026-01-01T00:00:00+00:00"
    nine = {**_seats(111), "id": 9, "claim_id": 9, "observed_at": stamp}
    ten = {**_seats(222), "id": 10, "claim_id": "10", "observed_at": stamp}
    for ordered in ([nine, ten], [ten, nine]):
        index = ClaimIndex.build(ordered)
        latest = index.latest("seats.intake")
        assert latest is not None
        assert latest.value == 222
        assert str(latest.claim_id) == "10"
        assert index.first("seats.intake").value == 111


def test_score_programme_records_supersedes_retirement_reason() -> None:
    # Patch-review M2: the audit-trail reason must be the index's stored
    # reason (superseded_claim via the supersedes qualifier), never None
    # from recomputing the predicate without the retired-id set.
    claims = [
        _seats(100),
        {
            **_seats(40),
            "id": 502,
            "claim_id": 502,
            "qualifier": {"supersedes": 501},
            "observed_at": "2026-01-02T00:00:00+00:00",
        },
    ]
    result = score_programme(5, {"name": "x"}, {}, claims)
    assert result.excluded_claims == (
        {
            "claim_id": 501,
            "predicate": "seats.intake",
            "verification_status": "supported",
            "reason": "superseded_claim",
        },
    )
    assert result.sub_scores["admission_realism"].point is not None


def test_score_run_counts_repository_exclusions(registry) -> None:
    # Patch-review M1: exclusion counting survives the publishable-only
    # load — repository-side summaries flow into the run outcome counts
    # and the persisted result's excluded_claims.
    claims = _Claims()
    claims.rows = [
        _seats(40),
        {**_seats(99, verification_status="rejected"), "id": 502, "claim_id": 502},
        {**_seats(77, method="modelled"), "id": 503, "claim_id": 503},
    ]
    scores = _Scores()
    outcome = _run_score(registry, claims, scores)
    assert outcome.written == 1
    assert outcome.claims_excluded == {"verification_rejected": 1, "modelled_claim": 1}
    reasons = {item["reason"] for item in scores.rows[-1].result["excluded_claims"]}
    assert reasons == {"verification_rejected", "modelled_claim"}


# --------------------------------------------------------------------- CR-31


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
    """Publishable-only fake: mirrors the repository SQL boundary."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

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


def _run_score(registry, claims: _Claims, scores: _Scores, profile=None):
    return score_programmes(
        registry=registry,
        programmes=_Programmes(),
        claims=claims,
        scores=scores,
        persist=scores.persist,
        profile=profile or {},
    )


def test_skip_identity_includes_predicate_version_and_profile_hash(registry) -> None:
    claims = _Claims()
    claims.rows = [_seats(40)]
    scores = _Scores()

    first = _run_score(registry, claims, scores)
    assert first.written == 1

    # Unchanged everything: idempotent skip.
    second = _run_score(registry, claims, scores)
    assert second.written == 0
    assert second.skipped == 1

    # Predicate-registry bump only (same claims_hash/versions): rescore.
    scores.rows[-1].result = {
        **scores.rows[-1].result,
        "predicate_registry_version": "1999-01-01.0",
    }
    third = _run_score(registry, claims, scores)
    assert third.written == 1, "predicate_registry_version change must invalidate the skip"

    # Profile change only: rescore under the new profile.
    other_profile = {"marks": {"class12_aggregate_pct": 55}}
    fourth = _run_score(registry, claims, scores, profile=other_profile)
    assert fourth.written == 1, "profile_hash change must invalidate the skip"

    # Same (new) profile again: skip.
    fifth = _run_score(registry, claims, scores, profile=other_profile)
    assert fifth.written == 0
    assert fifth.skipped == 1


def test_legacy_score_without_result_json_rescores_once(registry) -> None:
    claims = _Claims()
    claims.rows = [_seats(40)]
    scores = _Scores()
    first = _run_score(registry, claims, scores)
    assert first.written == 1
    # Pre-0034 row shape: result_json NULL. Its identity is UNKNOWN, so the
    # skip must not trust it.
    scores.rows[-1].result = None
    second = _run_score(registry, claims, scores)
    assert second.written == 1


# --------------------------------------------------------------------- DB path


def _evidence_chain(database, suffix: str) -> tuple[int, int]:
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/{suffix}.pdf",
            domain="example.ac.in",
            kind="curriculum",
            role="evidence",
        )
    )
    text = f"B.Sc. MLT is a four-year programme. {suffix}"
    digest = hashlib.sha256(text.encode()).hexdigest()
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(document_id=document.id, sha256=digest, bytes_path=f"o/{digest}")
    )
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text)
    )
    return extraction.id, len(text)


def _db_claim(
    database, entity_id, extraction_id, text_len, value, *, method="extracted", status="supported"
):
    claim = ClaimsRepo(database).create(
        ClaimCreate(
            extraction_id=extraction_id,
            entity_id=entity_id,
            predicate="seats.intake",
            value=value,
            unit="count",
            quote="B.Sc. MLT",
            char_start=0,
            char_end=min(9, text_len),
            confidence=0.9,
            method=method,
        )
    )
    if status != "unverified":
        ClaimsRepo(database).record_verification(
            claim.id, ClaimVerification(status=status, verified_by="test")
        )
    return claim


@pytest.fixture()
def _entity_and_chain(pg_database):
    suffix = uuid.uuid4().hex[:10]
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name=f"W1A {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence_chain(pg_database, suffix)
    return entity.id, extraction_id, text_len


def test_publishable_accessor_returns_only_live_supported_extracted(
    pg_database, _entity_and_chain
) -> None:
    entity_id, extraction_id, text_len = _entity_and_chain
    live = _db_claim(pg_database, entity_id, extraction_id, text_len, 40)
    superseded = _db_claim(pg_database, entity_id, extraction_id, text_len, 100)
    ClaimsRepo(pg_database).supersede(superseded.id, live.id)
    _db_claim(pg_database, entity_id, extraction_id, text_len, 77, method="modelled")
    _db_claim(pg_database, entity_id, extraction_id, text_len, 88, status="rejected")
    retired = _db_claim(pg_database, entity_id, extraction_id, text_len, 99)
    with pg_database.connection() as conn:
        conn.execute("UPDATE claims SET retired_at = now() WHERE id = %s", (retired.id,))

    rows = ClaimsRepo(pg_database).list_publishable_for_entity(entity_id)
    assert [row.id for row in rows] == [live.id]

    # M1: the excluded-side accessor returns the SQL-side reason per claim,
    # in the same priority order as the index predicate.
    excluded = ClaimsRepo(pg_database).list_excluded_for_entity(entity_id)
    by_id = {row["claim_id"]: row["reason"] for row in excluded}
    assert by_id[superseded.id] == "superseded_claim"
    assert by_id[retired.id] == "retired_claim"
    assert set(by_id.values()) == {
        "superseded_claim",
        "retired_claim",
        "modelled_claim",
        "verification_rejected",
    }
    assert live.id not in by_id


def _scored_result(entity_id: int):
    return score_programme(
        entity_id,
        {"id": 1, "name": "B.Sc. MLT", "credential_level": "degree", "claims": []},
        {},
        [_seats(40)],
    )


def test_double_persist_same_identity_yields_one_row(pg_database, _entity_and_chain) -> None:
    entity_id, _extraction_id, _text_len = _entity_and_chain
    result = _scored_result(entity_id)
    first = persist_score(pg_database, result)
    second = persist_score(pg_database, result)
    assert second.id == first.id
    with pg_database.connection() as conn:
        scores = conn.execute(
            "SELECT count(*) AS n FROM scores WHERE entity_id = %s", (entity_id,)
        ).fetchone()["n"]
        insights = conn.execute(
            "SELECT count(*) AS n FROM insight_sets WHERE scores_id = %s", (first.id,)
        ).fetchone()["n"]
    assert scores == 1
    assert insights == 1


def test_conflict_persist_supplies_missing_insight_set(pg_database, _entity_and_chain) -> None:
    # Patch-review m2: when the identity already exists (written earlier
    # without an insight set), a persist that carries insights must leave
    # exactly one insight set on the existing row, not silently skip it.
    from dataclasses import replace

    entity_id, _extraction_id, _text_len = _entity_and_chain
    result = _scored_result(entity_id)
    first = persist_score(pg_database, replace(result, insights=None))
    with pg_database.connection() as conn:
        before = conn.execute(
            "SELECT count(*) AS n FROM insight_sets WHERE scores_id = %s", (first.id,)
        ).fetchone()["n"]
    assert before == 0

    second = persist_score(pg_database, result)
    assert second.id == first.id
    with pg_database.connection() as conn:
        after = conn.execute(
            "SELECT count(*) AS n FROM insight_sets WHERE scores_id = %s", (first.id,)
        ).fetchone()["n"]
        scores = conn.execute(
            "SELECT count(*) AS n FROM scores WHERE entity_id = %s", (entity_id,)
        ).fetchone()["n"]
    assert after == 1
    assert scores == 1


def test_failing_insight_insert_rolls_back_the_score(pg_database, _entity_and_chain) -> None:
    entity_id, _extraction_id, _text_len = _entity_and_chain
    result = _scored_result(entity_id)
    with pg_database.connection() as conn:
        conn.execute(
            """
            CREATE OR REPLACE FUNCTION w1a_fail_insights() RETURNS trigger AS $$
            BEGIN RAISE EXCEPTION 'w1a forced insight failure'; END;
            $$ LANGUAGE plpgsql
            """
        )
        conn.execute(
            "CREATE TRIGGER w1a_fail_insights BEFORE INSERT ON insight_sets "
            "FOR EACH ROW EXECUTE FUNCTION w1a_fail_insights()"
        )
    try:
        with pytest.raises(psycopg.Error):
            persist_score(pg_database, result)
    finally:
        with pg_database.connection() as conn:
            conn.execute("DROP TRIGGER IF EXISTS w1a_fail_insights ON insight_sets")
            conn.execute("DROP FUNCTION IF EXISTS w1a_fail_insights()")
    with pg_database.connection() as conn:
        n = conn.execute(
            "SELECT count(*) AS n FROM scores WHERE entity_id = %s", (entity_id,)
        ).fetchone()["n"]
    assert n == 0, "a failed insight insert must roll back the score row (one transaction)"


def test_migration_0036_dedupes_scores_and_insights(pg_url, tmp_path) -> None:
    """Migration on a DB that already holds duplicate identity groups.

    Builds a schema at migration 0035 (everything before 0036), inserts
    duplicate scores/insight sets shaped like the scratch-DB evidence, then
    applies the real migration set: latest row per identity survives, the
    unique indexes exist, and a further duplicate insert is refused.
    """
    from fmd.paths import resolve_migrations_dir

    schema = "w1a_" + uuid.uuid4().hex[:12]
    real_dir = resolve_migrations_dir()
    partial_dir = tmp_path / "migrations"
    partial_dir.mkdir()
    for path in sorted(real_dir.glob("*.sql")):
        if not path.name.startswith("0036"):
            (partial_dir / path.name).write_bytes(path.read_bytes())

    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=2)
    try:
        run_migrations(database, partial_dir)
        entity = EntitiesRepo(database).create(
            EntityCreate(kind="institution", canonical_name=f"W1A mig {schema}", country="IN")
        )
        insert_score = """
            INSERT INTO scores (entity_id, scorer_version, weights_version, claims_hash,
                                sub_scores_json, composite, composite_lo, composite_hi,
                                evidence_tier, result_json)
            VALUES (%s, '0.4.0', '2026-01', 'hashdup', '{}', NULL, 0, 100, 'insufficient', %s)
            RETURNING id
        """
        with database.connection() as conn:
            ids = []
            for _ in range(3):  # identical identity, result_json NULL (pre-0034 shape)
                ids.append(conn.execute(insert_score, (entity.id, None)).fetchone()["id"])
            # Same legacy identity but a named profile in result_json is a
            # DIFFERENT identity and must survive dedupe.
            other = conn.execute(
                insert_score,
                (entity.id, '{"profile_hash": "abc", "predicate_registry_version": "v1"}'),
            ).fetchone()["id"]
            for _ in range(2):  # duplicate insight sets for the kept score
                conn.execute(
                    "INSERT INTO insight_sets "
                    "(entity_id, scores_id, insight_ids_json, coverage_json) "
                    "VALUES (%s, %s, '[]', '{}')",
                    (entity.id, ids[-1]),
                )

        applied = run_migrations(database, real_dir)
        assert any(version.startswith("0036") for version in applied)

        with database.connection() as conn:
            rows = conn.execute(
                "SELECT id FROM scores WHERE entity_id = %s ORDER BY id", (entity.id,)
            ).fetchall()
            insights = conn.execute(
                "SELECT count(*) AS n FROM insight_sets WHERE scores_id = %s", (ids[-1],)
            ).fetchone()["n"]
            indexes = {
                row["indexname"]
                for row in conn.execute(
                    "SELECT indexname FROM pg_indexes WHERE schemaname = %s "
                    "AND indexname IN ('scores_identity_uidx', 'insight_sets_scores_uidx')",
                    (schema,),
                ).fetchall()
            }
        assert [row["id"] for row in rows] == [ids[-1], other]
        assert insights == 1
        assert indexes == {"scores_identity_uidx", "insight_sets_scores_uidx"}

        with pytest.raises(psycopg.errors.UniqueViolation), database.connection() as conn:
            conn.execute(insert_score, (entity.id, None))
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
