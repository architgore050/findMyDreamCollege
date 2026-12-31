"""CR-67 Postgres gap-fill parity: bounded keyset scan + retryable requests."""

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
    ExtractionCreate,
    ExtractionsRepo,
    GapfillRepo,
    GapfillRequestCreate,
    GapfillRequestsRepo,
    SnapshotCreate,
    SnapshotsRepo,
)
from fmd.gapfill.build import DbGapContext
from fmd.gapfill.config import GapfillBudgets, GapfillConfig


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema; gapfill cursor is a singleton per schema."""
    schema = "test_gapfill_" + uuid.uuid4().hex[:10]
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


def _seed_one(isolated_database: Any, *, tag: str) -> dict[str, int]:
    entity = EntitiesRepo(isolated_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Gap Parity {tag}",
            country="IN",
        )
    )
    document = DocumentsRepo(isolated_database).upsert(
        DocumentUpsert(
            url=f"https://gap-parity-{tag}.ac.in/naac.pdf",
            domain="gap-parity.ac.in",
            kind="naac_grade_sheet",
            entity_id=entity.id,
            plan_state="linked",
            extraction_family="accreditation",
        )
    )
    snapshot = SnapshotsRepo(isolated_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=uuid.uuid4().hex * 2,
            bytes_path="objects/gapfill-parity",
        )
    )
    extraction = ExtractionsRepo(isolated_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            tool_version="1.0.0",
            model="fixture-model",
            prompt_version="accreditation@v1",
            text="printed text with a heading",
            structure={
                "family": "accreditation",
                "outcomes": [
                    {
                        "field": "naac_grade",
                        "predicate": "accreditation.naac_grade",
                        "outcome": "abstained",
                        "abstain": {"reason_code": "not_in_source"},
                        "window": 0,
                    },
                    {
                        "field": "fee",
                        "predicate": "fee.tuition",
                        "outcome": "abstained",
                        "abstain": {"reason_code": "not_requested"},
                        "window": 0,
                    },
                ],
            },
        )
    )
    return {
        "entity": entity.id,
        "document": document.id,
        "snapshot": snapshot.id,
        "extraction": extraction.id,
    }


def _request(ids: dict[str, int], **overrides: Any) -> GapfillRequestCreate:
    values: dict[str, Any] = {
        "gap_id": uuid.uuid4().hex[:16],
        "snapshot_id": ids["snapshot"],
        "extraction_id": ids["extraction"],
        "document_id": ids["document"],
        "entity_id": ids["entity"],
        "family": "accreditation",
        "field": "naac_grade",
        "predicate": "accreditation.naac_grade",
        "question": "Which NAAC grade is printed?",
    }
    values.update(overrides)
    return GapfillRequestCreate(**values)


def test_scan_is_entropy_bounded_and_reaches_oldest_snapshot(isolated_database: Any) -> None:
    """The cursor scans <= bound snapshots per cycle and wraps, reaching old gaps.

    Pre-fix, ``DISTINCT ON`` scanned all extractions and then applied LIMIT 2,
    so with 5 snapshots the oldest snapshot was never returned.
    """
    tag = uuid.uuid4().hex[:6]
    seeded = [_seed_one(isolated_database, tag=f"{tag}-{i}") for i in range(5)]
    oldest = seeded[0]["snapshot"]
    repo = GapfillRepo(isolated_database)
    # The cursor is a singleton shared by all tests in this schema; start it
    # just before our contiguous window so the bounded cycles cover our rows.
    with isolated_database.connection() as conn:
        conn.execute(
            "UPDATE gapfill_scan_cursor SET last_snapshot_id = %s WHERE id = 1",
            (oldest - 1,),
        )
    seen: set[int] = set()
    for _cycle in range(3):
        rows = repo.list_latest_extractions(2)
        assert len(rows) <= 2
        seen.update(row["snapshot_id"] for row in rows)
        with isolated_database.connection() as conn:
            cursor = conn.execute(
                "SELECT last_snapshot_id FROM gapfill_scan_cursor WHERE id = 1"
            ).fetchone()["last_snapshot_id"]
        assert cursor >= 0
    assert oldest in seen
    assert all(seed["snapshot"] in seen for seed in seeded)

    context = DbGapContext(repo)
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=2))
    with isolated_database.connection() as conn:
        conn.execute(
            "UPDATE gapfill_scan_cursor SET last_snapshot_id = %s WHERE id = 1",
            (oldest - 1,),
        )
    gaps: set[tuple[int, str]] = set()
    for _ in range(3):
        for gap in context.list_gaps(100, config):
            if gap.snapshot_id in {seed["snapshot"] for seed in seeded}:
                gaps.add((gap.snapshot_id, gap.field))
    assert (oldest, "naac_grade") in gaps


def test_transient_failed_request_is_retryable_atomic_upsert(isolated_database: Any) -> None:
    ids = _seed_one(isolated_database, tag=uuid.uuid4().hex[:6])
    requests = GapfillRequestsRepo(isolated_database)
    first = requests.create(_request(ids), max_attempts=2)
    assert first.queued_now is True and first.attempts == 1

    failed = requests.fail(first.id, "RuntimeError: transient extraction error")
    assert failed.status == "failed" and failed.failure_reason is not None
    assert (ids["snapshot"], "naac_grade") not in requests.failed_pairs(max_attempts=2)

    second = requests.create(_request(ids), max_attempts=2)
    assert second.id == first.id
    assert second.queued_now is True
    assert second.status == "pending" and second.attempts == 2
    assert second.failure_reason is None

    requests.fail(second.id, "RuntimeError: transient again")
    assert (ids["snapshot"], "naac_grade") in requests.failed_pairs(max_attempts=2)
    exhausted = requests.create(_request(ids), max_attempts=2)
    assert exhausted.queued_now is False and exhausted.status == "failed"


def test_terminal_failure_reason_blocks_retry_below_attempt_bound(isolated_database: Any) -> None:
    ids = _seed_one(isolated_database, tag=uuid.uuid4().hex[:6])
    requests = GapfillRequestsRepo(isolated_database)
    created = requests.create(_request(ids), max_attempts=3)
    requests.fail(created.id, "extract_retry_exhausted:chunk_error")
    assert (ids["snapshot"], "naac_grade") in requests.failed_pairs(max_attempts=3)
    again = requests.create(_request(ids), max_attempts=3)
    assert again.queued_now is False and again.status == "failed"
