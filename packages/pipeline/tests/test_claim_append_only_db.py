"""ARCH-14 / CR-12: database-enforced append-only claims + verdict/attribution history."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest

from fmd.db import Database, run_migrations
from fmd.db.repositories import (
    ClaimCreate,
    ClaimsRepo,
    ClaimVerification,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    SnapshotCreate,
    SnapshotsRepo,
)


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema: the stale-verification sweep is global by design."""
    schema = "test_append_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=3)
    run_migrations(database)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _seed(isolated_database: Any, tag: str | None = None) -> dict[str, Any]:
    suffix = tag or uuid.uuid4().hex[:8]
    entities = EntitiesRepo(isolated_database)
    source = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Append Source {suffix}", country="IN")
    )
    target = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Append Target {suffix}", country="IN")
    )
    document = DocumentsRepo(isolated_database).upsert(
        DocumentUpsert(
            url=f"https://append-{suffix}.ac.in/evidence.pdf",
            domain=f"append-{suffix}.ac.in",
            role="evidence",
            extraction_family="accreditation",
            entity_id=source.id,
            plan_state="linked",
        )
    )
    snapshot = SnapshotsRepo(isolated_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=uuid.uuid4().hex * 2,
            bytes_path=f"objects/append-{suffix}",
        )
    )
    extraction = ExtractionsRepo(isolated_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            tool_version="1.0.0",
            text="Sanctioned intake is 120 students.",
        )
    )
    claim = ClaimsRepo(isolated_database).create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=source.id,
            predicate="placement.eligible_count",
            value=120,
            unit="count",
            quote="120",
            char_start=22,
            char_end=25,
            method="extracted",
        )
    )
    return {
        "entities": entities,
        "source": source,
        "target": target,
        "document": document,
        "claim": claim,
    }


def test_claim_content_and_delete_are_forbidden_by_trigger(isolated_database: Any) -> None:
    ids = _seed(isolated_database)
    claim_id = ids["claim"].id
    forbidden = [
        "UPDATE claims SET value_json = '999'::jsonb WHERE id = %s",
        "UPDATE claims SET quote = '999' WHERE id = %s",
        "UPDATE claims SET char_start = 0 WHERE id = %s",
        "UPDATE claims SET predicate = 'fee.tuition' WHERE id = %s",
        "UPDATE claims SET entity_id = %s WHERE id = %s",
        "DELETE FROM claims WHERE id = %s",
    ]
    for sql in forbidden:
        params: tuple[Any, ...] = (
            (ids["target"].id, claim_id) if "entity_id" in sql else (claim_id,)
        )
        with (
            isolated_database.connection() as conn,
            pytest.raises(psycopg.errors.CheckViolation, match="append-only"),
        ):
            conn.execute(sql, params)

    assert ClaimsRepo(isolated_database).get(claim_id) == ids["claim"]


def test_every_verdict_change_is_recorded_in_history(isolated_database: Any) -> None:
    ids = _seed(isolated_database)
    claims = ClaimsRepo(isolated_database)
    claim_id = ids["claim"].id

    for status in ("rejected", "supported", "rejected"):
        claims.record_verification(
            claim_id,
            ClaimVerification(status=status, verified_by="verifier-v8", verified_at=None, notes={}),
        )
    history = claims.verification_history(claim_id)
    assert [row["new_status"] for row in history] == ["rejected", "supported", "rejected"]
    assert [row["old_status"] for row in history] == ["unverified", "rejected", "supported"]
    assert all(row["claim_id"] == claim_id for row in history)

    # The stale-verification sweep is another verdict write path: it must also
    # leave a history row (and it does not touch claim content).
    swept = claims.reset_stale_verifications("v9")
    assert swept >= 1
    last = claims.verification_history(claim_id)[-1]
    assert last["old_status"] == "rejected" and last["new_status"] == "unverified"
    content = claims.get(claim_id)
    assert content.value == ids["claim"].value and content.quote == ids["claim"].quote


def test_merge_and_unmerge_preserve_attribution_events(isolated_database: Any) -> None:
    ids = _seed(isolated_database)
    entities = ids["entities"]
    claim_id = ids["claim"].id

    entities.merge(ids["source"].id, ids["target"].id, score=0.9, thresholds_version="er-v1")
    with isolated_database.connection() as conn:
        merge_events = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM entity_attribution_events WHERE claim_id = %s ORDER BY id",
                (claim_id,),
            ).fetchall()
        ]
    assert len(merge_events) == 1
    assert (
        merge_events[0]["old_entity_id"],
        merge_events[0]["new_entity_id"],
        merge_events[0]["operation"],
    ) == (ids["source"].id, ids["target"].id, "merge")
    assert ClaimsRepo(isolated_database).get(claim_id).entity_id == ids["target"].id

    result = entities.unmerge(ids["source"].id)
    assert result.conflict is False
    with isolated_database.connection() as conn:
        events = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM entity_attribution_events WHERE claim_id = %s ORDER BY id",
                (claim_id,),
            ).fetchall()
        ]
    assert [row["operation"] for row in events] == ["merge", "unmerge"]
    assert (events[1]["old_entity_id"], events[1]["new_entity_id"]) == (
        ids["target"].id,
        ids["source"].id,
    )
    assert ClaimsRepo(isolated_database).get(claim_id).entity_id == ids["source"].id
