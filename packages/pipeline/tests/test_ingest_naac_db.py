"""NAAC directory ingest against Postgres: claims, spans, joins, idempotency.

No network, no model calls. The schema lives in a throwaway Postgres schema so
the test never mutates another run's data; skipped without DATABASE_URL.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import psycopg
import pytest

from fmd.db import (
    Database,
    DocumentsRepo,
    DocumentUpsert,
    SnapshotCreate,
    SnapshotsRepo,
    run_migrations,
)
from fmd.db.repositories import (
    AliasesRepo,
    ClaimsRepo,
    EntitiesRepo,
    EntityCreate,
    ExtractionsRepo,
    InstitutionDomainsRepo,
)
from fmd.er.normalise import blocking_key, normalise_name
from fmd.orchestrate.ingest import InventoryStage
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.seed import seed_database
from fmd.store import SnapshotStore

REPO_ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = Path(__file__).parent / "fixtures" / "ingest" / "naac_directory" / "directory.csv"
DIRECTORY_URL = "https://naac.gov.in/images/docs/AccreditationStatus.xls"


@pytest.fixture
def schema_database(pg_url: str):
    schema = "test_naac_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=3)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def db(schema_database):
    run_migrations(schema_database)
    return schema_database


def _entity(entities: EntitiesRepo, name: str, *, aishe_code: str | None = None):
    normalised = normalise_name(name)
    keys = blocking_key(name, None)
    return entities.create(
        EntityCreate(
            kind="institution",
            canonical_name=name,
            country="IN",
            status="active",
            normalised_name=normalised.text,
            blocking_key=keys[0] if keys else None,
            aishe_code=aishe_code,
        )
    )


def _stage(db, registry, store, documents, snapshots, extractions, claims) -> InventoryStage:
    return InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=EntitiesRepo(db),
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[registry.sources.by_id("naac_results")],
        registry=registry,
        extractions=extractions,
        claims=claims,
    )


def _summary(name: str) -> RunSummary:
    return RunSummary(run_id=name, stage="ingest", started_at=utcnow())


def test_directory_rows_become_sourced_claims_with_exact_entity_joins(
    db, registry, tmp_path
) -> None:
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    extractions = ExtractionsRepo(db)
    claims = ClaimsRepo(db)
    entities = EntitiesRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")

    alpha = _entity(entities, "Alpha Medical Sciences", aishe_code="U-0001")
    beta = _entity(entities, "Beta Health University", aishe_code="U-0002")
    gamma = _entity(entities, "Gamma Paramedical College")
    # Delta has no entity: its row must stay unaligned, never guessed.

    payload = DIRECTORY.read_bytes()
    digest = store.put(payload)
    document = documents.upsert(
        DocumentUpsert(
            url=DIRECTORY_URL,
            domain="naac.gov.in",
            source_id="naac_results",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )

    stage = _stage(db, registry, store, documents, snapshots, extractions, claims)
    first = _summary("naac-directory-1")
    stage.run(summary=first)

    assert first.counts["naac_rows"] == 4
    assert first.counts["naac_rows_aligned"] == 3
    assert first.counts["naac_rows_unaligned"] == 1
    assert first.counts["naac_claims"] == 9  # 3 rows x (grade, validity, status)
    assert first.counts["naac_rows_dropped"] == 1

    # Every claim resolves inside the extraction text and points at its own row.
    for entity, expected_grade in ((alpha, "A"), (beta, "B+"), (gamma, "B")):
        grade_rows = claims.list_for_entity(entity.id, predicate="accreditation.naac_grade")
        assert len(grade_rows) == 1
        grade_claim = grade_rows[0]
        assert grade_claim.value == expected_grade
        assert grade_claim.method == "extracted"
        assert grade_claim.verification_status == "supported"
        assert grade_claim.qualifier["body"] == "NAAC"
        assert grade_claim.qualifier["document_kind"] == "naac_directory"
        assert grade_claim.qualifier["family"] == "accreditation"
        assert grade_claim.qualifier["source_url"] == DIRECTORY_URL
        extraction = extractions.get(grade_claim.extraction_id)
        assert extraction is not None
        assert extraction.text[grade_claim.char_start : grade_claim.char_end] == grade_claim.quote
        assert grade_claim.quote == f"Grade: {expected_grade}"
        assert extraction.structure["document_kind"] == "naac_directory"
        assert extraction.structure["family"] == "accreditation"
        # The row's own university name precedes the span in the same line.
        line_start = extraction.text.rfind("\n", 0, grade_claim.char_start) + 1
        assert entity.canonical_name in extraction.text[line_start : grade_claim.char_start]

    # AISHE is the primary join; the name join is only used when no code exists.
    assert claims.list_for_entity(alpha.id, predicate="accreditation.valid_until")
    gamma_join = claims.list_for_entity(gamma.id, predicate="accreditation.naac_grade")[0]
    assert gamma_join.qualifier["join"]["status"] == "matched_name"

    # The unaligned row is recorded, and no claim was attributed to anyone.
    extraction = extractions.list_for_snapshot(snapshots.latest_for_document(document.id).id)[0]
    assert extraction.structure["unaligned"] == [
        {
            "university": "Delta Institute of Medical Technology",
            "state": "Maharashtra",
            "sheet": "csv",
            "row": 6,
            "aishe_code": "U-0009",
            "status": "unmatched_aishe",
            "key": "U-0009",
            "entity_id": None,
            "candidates": [],
        }
    ]

    # Idempotent re-ingest: same entity/predicate/value is kept, no new
    # extraction, no duplicate claims.
    snapshot_id = snapshots.latest_for_document(document.id).id
    extraction_count = len(extractions.list_for_snapshot(snapshot_id))
    second = _summary("naac-directory-2")
    stage.run(summary=second)
    assert second.counts.get("naac_claims", 0) == 0
    assert second.counts["naac_claims_existing"] == 9
    assert len(extractions.list_for_snapshot(snapshot_id)) == extraction_count
    assert len(claims.list_for_entity(gamma.id, predicate="accreditation.naac_grade")) == 1


def test_changed_directory_value_supersedes_the_old_claim(db, registry, tmp_path) -> None:
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    extractions = ExtractionsRepo(db)
    claims = ClaimsRepo(db)
    entities = EntitiesRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")

    gamma = _entity(entities, "Gamma Paramedical College")
    document = documents.upsert(
        DocumentUpsert(
            url=DIRECTORY_URL,
            domain="naac.gov.in",
            source_id="naac_results",
            role="inventory",
        )
    )
    first_payload = (
        b"University,Grade,Accreditation valid up to\nGamma Paramedical College,B,2026-12-31\n"
    )
    digest = store.put(first_payload)
    snapshots.create(
        SnapshotCreate(
            document_id=document.id, sha256=digest, bytes_path=str(store.path_for(digest))
        )
    )
    stage = _stage(db, registry, store, documents, snapshots, extractions, claims)
    stage.run(summary=_summary("naac-change-1"))
    old_claim = claims.list_for_entity(gamma.id, predicate="accreditation.naac_grade")[0]
    assert old_claim.value == "B"

    # A newer directory release upgrades the grade: append, link, never mutate.
    second_payload = (
        b"University,Grade,Accreditation valid up to\nGamma Paramedical College,A+,2026-12-31\n"
    )
    digest = store.put(second_payload)
    snapshots.create(
        SnapshotCreate(
            document_id=document.id, sha256=digest, bytes_path=str(store.path_for(digest))
        )
    )
    second = _summary("naac-change-2")
    stage.run(summary=second)

    assert second.counts["naac_claims"] == 1  # the grade changed
    assert second.counts["naac_claims_superseded"] == 1
    active = claims.list_for_entity(gamma.id, predicate="accreditation.naac_grade")
    assert [claim.value for claim in active] == ["A+"]
    everything = claims.list_for_entity(
        gamma.id, predicate="accreditation.naac_grade", include_superseded=True
    )
    old = next(claim for claim in everything if claim.id == old_claim.id)
    assert old.superseded_by == active[0].id
    assert old.value == "B"  # the old row is never rewritten
