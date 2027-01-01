"""ARCH-17 / CR-15: one extractability predicate in SnapshotsRepo.list_extractable."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest

from fmd.db import Database, run_migrations
from fmd.db.repositories import (
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    SnapshotCreate,
    SnapshotsRepo,
)


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema; keeps shared-schema document counts stable."""
    schema = "test_predicate_" + uuid.uuid4().hex[:10]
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


def test_list_extractable_matches_every_plan_state(isolated_database: Any) -> None:
    """Only `linked` (plus crawl-era NULL with family+entity) is extractable.

    Abstained MLT/relevance rows are answered, not dropped: they carry their
    reason on the document and never re-enter the extract queue, even with
    ``tool_version=None`` (which previously disabled the reason-prefix patch).
    """
    suffix = uuid.uuid4().hex[:8]
    entity = EntitiesRepo(isolated_database).create(
        EntityCreate(kind="institution", canonical_name=f"Predicate {suffix}", country="IN")
    )
    documents = DocumentsRepo(isolated_database)
    snapshots = SnapshotsRepo(isolated_database)
    states: dict[str, tuple[str | None, str | None]] = {
        "linked": ("linked", None),
        "crawl_era_null": (None, None),
        "planned": ("planned", None),
        "needs_review": ("needs_review", "ambiguous_family"),
        "abstained_mlt": ("abstained", "not_mlt_relevant"),
        "abstained_no_programme": ("abstained", "no_mlt_programme|plan_v5"),
        "not_applicable": ("not_applicable", None),
    }
    created: dict[str, int] = {}
    for index, (name, (state, reason)) in enumerate(states.items()):
        doc = documents.upsert(
            DocumentUpsert(
                url=f"https://predicate-{suffix}.ac.in/{name}.pdf",
                domain=f"predicate-{suffix}.ac.in",
                role="evidence",
                extraction_family="accreditation",
                entity_id=entity.id,
                plan_state=state,
                plan_reason=reason,
            )
        )
        snapshots.create(
            SnapshotCreate(
                document_id=doc.id,
                sha256=format(index + 1, "x") * 64,
                bytes_path=f"objects/predicate-{index}",
            )
        )
        created[name] = doc.id

    expected = {created["linked"], created["crawl_era_null"]}
    for tool_version in ("1.0.0", None):
        selected = {
            row.document_id
            for row in snapshots.list_extractable(tool_version, limit=500)
            if row.document_id in set(created.values())
        }
        assert selected == expected

    # Abstained rows keep their answer on the document (not deleted/dropped).
    with isolated_database.connection() as conn:
        reasons = {
            row["plan_reason"]
            for row in conn.execute(
                "SELECT plan_reason FROM documents WHERE id = ANY(%s)",
                ([created["abstained_mlt"], created["abstained_no_programme"]],),
            ).fetchall()
        }
    assert reasons == {"not_mlt_relevant", "no_mlt_programme|plan_v5"}
