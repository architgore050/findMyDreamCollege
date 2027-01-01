"""CR-66: SQL-grouped claim reads and bounded name matching at 10x scale."""

from __future__ import annotations

import uuid
from difflib import SequenceMatcher
from typing import Any

import psycopg
import pytest

from fmd.db import Database, run_migrations
from fmd.db.repositories import (
    EntitiesRepo,
    EntityCreate,
    ProgrammesRepo,
)
from fmd.ingest.materialise import (
    ProgrammePlanEntry,
    _canonical_entry_with_ratio,
    _NameCandidateIndex,
    materialise_programmes,
)


@pytest.fixture
def scale_database(pg_url: str):
    """Migrated empty schema for synthetic scale fixtures."""
    schema = "test_matscale_" + uuid.uuid4().hex[:10]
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


def _entry(institution_id: int, name: str, **overrides: Any) -> ProgrammePlanEntry:
    values: dict[str, Any] = {
        "institution_id": institution_id,
        "name": name,
        "normalised_name": name.lower().replace(" ", ""),
        "action": "unchanged",
        "changed_fields": (),
        "field_sources": {},
        "seats": None,
        "needs_review": False,
        "review_reasons": (),
    }
    values.update(overrides)
    return ProgrammePlanEntry(**values)


def _seed_claims(scale_database: Any, *, institutions: int, programmes: int, claims_per: int):
    with scale_database.connection() as conn:
        doc_id = conn.execute(
            "INSERT INTO documents (url, domain, role, extraction_family, plan_state) "
            "VALUES (%s, %s, 'evidence', 'curriculum', 'linked') RETURNING id",
            ("https://scale.ac.in/evidence.pdf", "scale.ac.in"),
        ).fetchone()["id"]
        snap_id = conn.execute(
            "INSERT INTO snapshots (document_id, sha256, bytes_path) VALUES (%s, %s, %s) "
            "RETURNING id",
            (doc_id, "b" * 64, "objects/scale"),
        ).fetchone()["id"]
        extraction_id = conn.execute(
            "INSERT INTO extractions (snapshot_id, tool, text) VALUES (%s, %s, %s) RETURNING id",
            (snap_id, "scale-tool", "tuition fee INR 50000 per year"),
        ).fetchone()["id"]
        entity_ids = [
            conn.execute(
                "INSERT INTO entities (kind, canonical_name, country) VALUES (%s, %s, 'IN') "
                "RETURNING id",
                ("institution", f"Scale Institute {i}"),
            ).fetchone()["id"]
            for i in range(institutions)
        ]
        rows: list[tuple[Any, ...]] = []
        claim_id = 0
        for entity_id in entity_ids:
            for p in range(programmes):
                for c in range(claims_per):
                    claim_id += 1
                    if c == 0:
                        predicate = "programme.name"
                        value = {"v": f"BSc MLT Programme {p:04d}"}
                        quote = str(value["v"])
                        qualifier = {}
                    else:
                        predicate = "fee.tuition"
                        value = {"v": 50000 + p}
                        quote = str(value["v"])
                        qualifier = {"period": "per_year"}
                    rows.append(
                        (
                            extraction_id,
                            entity_id,
                            predicate,
                            psycopg.types.json.Jsonb(value),
                            "INR" if predicate != "programme.name" else None,
                            psycopg.types.json.Jsonb(qualifier),
                            quote,
                            0,
                            len(quote),
                            "extracted",
                            "supported",
                        )
                    )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO claims (extraction_id, entity_id, predicate, value_json, unit, "
                "qualifier_json, quote, char_start, char_end, method, verification_status) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )
    return entity_ids


def test_grouped_read_matches_baseline_on_small_fixture(scale_database: Any) -> None:
    """Streaming grouped read produces identical materialisation to the list path."""
    entities = EntitiesRepo(scale_database)
    for i in range(2):
        entities.create(
            EntityCreate(kind="institution", canonical_name=f"Tiny Institute {i}", country="IN")
        )
    _seed_claims(scale_database, institutions=2, programmes=3, claims_per=4)
    repo = ProgrammesRepo(scale_database)

    class _BaselineRepo:
        """Legacy fake exposing only materialisation_claims (no streaming)."""

        def __init__(self, inner: ProgrammesRepo) -> None:
            self.inner = inner

        def materialisation_claims(self, *, inventory_evidence_predicates=()):
            return self.inner.materialisation_claims(
                inventory_evidence_predicates=inventory_evidence_predicates
            )

        def get_by_key(self, institution_id: int, normalised_name: str):
            return self.inner.get_by_key(institution_id, normalised_name)

        def upsert(self, programme):
            return self.inner.upsert(programme)

        def list_all(self):
            return self.inner.list_all()

    streamed = materialise_programmes(repo, entities=entities, dry_run=True)
    baseline = materialise_programmes(_BaselineRepo(repo), entities=entities, dry_run=True)
    signature = lambda r: (  # noqa: E731
        r.claims,
        r.created,
        r.updated,
        r.unchanged,
        r.written,
        [(d.institution_id, d.normalised_name, d.name) for d in r.drafts],
        [(e.institution_id, e.normalised_name, e.action) for e in r.entries],
    )
    assert signature(streamed) == signature(baseline)
    assert streamed.claims == 24


def test_canonical_name_matching_is_exact_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact upper-bound pruning returns the identical best match with fewer calls."""
    entries = [
        _entry(1, f"BSc Medical Laboratory Technology Specialisation {i:04d}") for i in range(1000)
    ]
    stale = [f"BSe Medical Laboratorv Technologv Specialisation {i:04d}" for i in range(40)]
    index = _NameCandidateIndex(entries)
    calls = 0
    real = SequenceMatcher

    class _CountingMatcher(real):  # type: ignore[misc,valid-type]
        def ratio(self) -> float:
            nonlocal calls
            calls += 1
            return super().ratio()

    monkeypatch.setattr("fmd.ingest.materialise.SequenceMatcher", _CountingMatcher)
    pruned = [_canonical_entry_with_ratio(name, entries, candidate_index=index) for name in stale]
    pruned_calls = calls

    calls = 0
    baseline = [
        min(
            entries,
            key=lambda item: (
                -_CountingMatcher(None, name, item.normalised_name).ratio(),
                item.normalised_name,
            ),
        )
        for name in stale
    ]
    baseline_calls = calls
    assert [entry.normalised_name for entry, _ in pruned] == [
        entry.normalised_name for entry in baseline
    ]
    assert [round(ratio, 12) for _, ratio in pruned] == [
        round(real(None, name, entry.normalised_name).ratio(), 12)
        for name, entry in zip(stale, baseline, strict=True)
    ]
    assert pruned_calls < baseline_calls / 10


def test_ten_x_synthetic_fixture_uses_bounded_grouped_reads(scale_database: Any) -> None:
    """10x fixture (1000 programmes / 10k claims) keeps reads and groups bounded."""
    entities = _seed_claims(scale_database, institutions=10, programmes=100, claims_per=10)
    repo = ProgrammesRepo(scale_database)
    groups = list(repo.iter_materialisation_claims(batch_size=250))
    assert [entity_id for entity_id, _ in groups] == sorted(entities)
    assert sum(len(claims) for _, claims in groups) == 10_000
    assert all(len(claims) == 1000 for _, claims in groups)  # one institution per group
    assert all(
        (row["entity_id"], row["id"]) > (prev["entity_id"], prev["id"])
        for _, claims in groups
        for prev, row in zip(claims, claims[1:], strict=False)
    )
