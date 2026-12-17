"""Gap-fill repositories against Postgres: latest extractions, request queue."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from fmd.db.connection import DatabaseError
from fmd.db.repositories import (
    CrawlFrontierRepo,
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
from fmd.frontier.queue import Frontier
from fmd.gapfill.build import DbGapContext, FrontierSink, RequestSink
from fmd.gapfill.config import GapfillBudgets, GapfillConfig
from fmd.gapfill.types import ReextractionRequest


def _seed(pg_database: Any) -> dict[str, int]:
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Gapfill Institute {uuid.uuid4().hex[:6]}",
            country="IN",
        )
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(
            url=f"https://gapfill-{uuid.uuid4().hex[:6]}.ac.in/naac.pdf",
            domain="gapfill.ac.in",
            kind="naac_grade_sheet",
            entity_id=entity.id,
            plan_state="linked",
            extraction_family="accreditation",
        )
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=uuid.uuid4().hex * 2,
            bytes_path="objects/gapfill",
        )
    )
    return {"entity": entity.id, "document": document.id, "snapshot": snapshot.id}


def _extraction(pg_database: Any, snapshot_id: int, *, grade: str | None) -> int:
    outcomes = [
        {
            "field": "naac_grade",
            "predicate": "accreditation.naac_grade",
            "outcome": "resolved" if grade else "abstained",
            "quote": grade,
            "abstain": None if grade else {"reason_code": "not_in_source"},
            "window": 0,
            "char_start": 5,
            "char_end": 7,
        },
        {
            "field": "fee",
            "predicate": "fee.tuition",
            "outcome": "abstained",
            "abstain": {"reason_code": "not_requested"},
            "window": 0,
        },
    ]
    return (
        ExtractionsRepo(pg_database)
        .create(
            ExtractionCreate(
                snapshot_id=snapshot_id,
                tool="fmd.extract",
                tool_version="1.0.0",
                model="fixture-model",
                prompt_version="accreditation@v1",
                text="printed text with a heading",
                structure={
                    "family": "accreditation",
                    "outcomes": outcomes,
                    "sections": {
                        "nodes": [
                            {"title": "Certificate", "char_start": 0, "page_no": 2},
                            {"title": "Annexure", "char_start": 100, "page_no": 4},
                        ]
                    },
                },
            )
        )
        .id
    )


def _request(**overrides: Any) -> GapfillRequestCreate:
    values: dict[str, Any] = {
        "gap_id": uuid.uuid4().hex[:16],
        "snapshot_id": 1,
        "extraction_id": 1,
        "document_id": 1,
        "entity_id": None,
        "family": "accreditation",
        "field": "naac_grade",
        "predicate": "accreditation.naac_grade",
        "question": "Which NAAC grade is printed?",
        "hint": "section 'Certificate', page 2",
    }
    values.update(overrides)
    return GapfillRequestCreate(**values)


def test_latest_extraction_per_snapshot_and_context(pg_database: Any) -> None:
    ids = _seed(pg_database)
    first = _extraction(pg_database, ids["snapshot"], grade=None)
    second = _extraction(pg_database, ids["snapshot"], grade="A+")
    repo = GapfillRepo(pg_database)

    rows = [
        row for row in repo.list_latest_extractions(5000) if row["snapshot_id"] == ids["snapshot"]
    ]

    assert [row["extraction_id"] for row in rows] == [second]
    assert second != first
    row = rows[0]
    assert row["entity_name"].startswith("Gapfill Institute")
    assert row["url"].startswith("https://gapfill-")
    assert row["kind"] == "naac_grade_sheet"

    context = repo.extraction_context(second)
    assert context is not None
    assert context["text"] == "printed text with a heading"

    assert repo.held_urls_for_entity(ids["entity"]) == [row["url"]]
    assert repo.held_urls_for_entity(None) == []


def test_request_queue_is_idempotent_and_settles(pg_database: Any) -> None:
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    repo = GapfillRequestsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }

    first = repo.create(_request(**base))
    duplicate = repo.create(_request(**base, gap_id=uuid.uuid4().hex[:16]))
    second = repo.create(_request(**base, field="fee", predicate="fee.tuition"))

    assert duplicate.id == first.id
    assert duplicate.queued_now is False  # already pending: nothing new queued
    assert first.queued_now is True and first.attempts == 1
    assert second.id != first.id
    assert repo.has_pending() is True
    assert [row.id for row in repo.list_pending(10)] == [first.id, second.id]
    # No limit drains the whole queue (--limit must not cap the extract drain).
    assert [row.id for row in repo.list_pending()] == [first.id, second.id]

    consumed = repo.consume(first.id, extraction_id, produced_value=True, max_attempts=2)
    assert consumed.status == "consumed"
    assert consumed.consumed_by_extraction_id == extraction_id
    assert [row.id for row in repo.list_pending(10)] == [second.id]
    assert repo.has_pending() is True  # the second request is still pending

    failed = repo.fail(second.id, "missing_parse_cache")
    assert failed.status == "failed"
    assert failed.failure_reason == "missing_parse_cache"
    assert repo.list_pending(10) == []
    assert repo.has_pending() is False

    with pytest.raises(DatabaseError):
        repo.consume(first.id, extraction_id, produced_value=True, max_attempts=2)


def test_request_is_requeued_only_within_the_attempt_bound(pg_database: Any) -> None:
    """A settled request is re-queued while attempts remain, then settled.

    One row per (snapshot, field) stays: the second request reuses the row,
    bumps ``attempts`` and returns to pending; after the bound it is returned
    with ``queued_now=False`` and settled terminally as failed/field_exhausted
    (never reported as pending work and never left consumed forever).
    """
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    repo = GapfillRequestsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }

    first = repo.create(_request(**base), max_attempts=2)
    assert first.queued_now is True and first.attempts == 1
    repo.consume(first.id, extraction_id, produced_value=False, max_attempts=2)

    second = repo.create(
        _request(**base, gap_id=uuid.uuid4().hex[:16], question="Which grade, again?"),
        max_attempts=2,
    )
    assert second.id == first.id
    assert second.queued_now is True
    assert second.status == "pending"
    assert second.attempts == 2
    assert second.question == "Which grade, again?"
    assert second.consumed_by_extraction_id is None
    assert [row.id for row in repo.list_pending(10)] == [first.id]

    repo.consume(second.id, extraction_id, produced_value=False, max_attempts=2)
    exhausted = repo.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    assert exhausted.id == first.id
    assert exhausted.queued_now is False
    # The attempt bound is spent: the row is settled terminally, never left
    # consumed forever with no outcome.
    assert exhausted.status == "failed"
    assert exhausted.failure_reason == "field_exhausted"
    assert exhausted.attempts == 2
    assert repo.list_pending(10) == []

    # Terminal means terminal: another request cannot revive the row.
    again = repo.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    assert again.queued_now is False
    assert again.status == "failed"
    assert again.failure_reason == "field_exhausted"

    # A settled row can never be settled twice.
    with pytest.raises(DatabaseError):
        repo.fail(first.id, "no_extraction")


def test_pending_request_is_pending_work_for_the_drain(pg_database: Any) -> None:
    """The --until-drained probe watches the re-extraction queue.

    A request targets an already-extracted snapshot, so it never appears in
    the extractable queue; without this probe a chain with nothing new would
    stop and leave the request pending forever.
    """
    from fmd.orchestrate.pipeline import probe_pending_work

    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    repo = GapfillRequestsRepo(pg_database)
    assert probe_pending_work(pg_database).gapfill_requests is False

    request = repo.create(
        _request(
            snapshot_id=ids["snapshot"],
            extraction_id=extraction_id,
            document_id=ids["document"],
            entity_id=ids["entity"],
        )
    )
    assert probe_pending_work(pg_database).gapfill_requests is True

    repo.consume(request.id, extraction_id, produced_value=True, max_attempts=2)
    assert probe_pending_work(pg_database).gapfill_requests is False


def test_db_context_builds_gaps_with_section_hint(pg_database: Any) -> None:
    ids = _seed(pg_database)
    _extraction(pg_database, ids["snapshot"], grade=None)
    context = DbGapContext(GapfillRepo(pg_database))
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=5000))

    gaps = context.list_gaps(100, config)
    mine = [gap for gap in gaps if gap.snapshot_id == ids["snapshot"]]

    assert [gap.field for gap in mine] == ["naac_grade", "fee"]
    text, hint = context.context_for(mine[0])
    assert text == "printed text with a heading"
    assert hint == "section 'Certificate', page 2"
    assert ids["entity"] is not None
    held = context.held_urls(mine[0])
    assert any(url.endswith("/naac.pdf") for url in held), (mine[0].as_dict(), held)


def test_db_context_skips_failed_request_pairs_but_keeps_pending(pg_database: Any) -> None:
    """An exhausted request is terminal; a pending one is still a gap.

    The drained-run defect: failed requests kept being re-planned every cycle
    and spent the whole gap budget. A failed pair must not be collected, while
    a pending request (work already queued for the drain) is not terminal.
    """
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    requests = GapfillRequestsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }
    exhausted = requests.create(_request(**base))
    requests.fail(exhausted.id, "field_exhausted")
    pending = requests.create(_request(**base, field="fee", predicate="fee.tuition"))

    context = DbGapContext(GapfillRepo(pg_database), requests=requests)
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=5000))
    mine = [gap for gap in context.list_gaps(100, config) if gap.snapshot_id == ids["snapshot"]]

    assert pending.status == "pending"
    assert [gap.field for gap in mine] == ["fee"]


def test_consume_without_a_value_at_the_bound_settles_failed(pg_database: Any) -> None:
    """A focused re-extraction that produced no value is terminal at the bound.

    The drained-run defect: request 288 was consumed by extract, then gap-fill
    re-planned the same gap two seconds later because the row stayed
    ``consumed``. At the attempt bound with no value there is nothing left to
    queue, so consume settles it failed/field_exhausted immediately.
    """
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    repo = GapfillRequestsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }

    def pairs() -> set[tuple[int, str]]:
        # The DB schema is session-scoped: only this test's snapshot counts.
        return {pair for pair in repo.failed_pairs(max_attempts=2) if pair[0] == ids["snapshot"]}

    first = repo.create(_request(**base), max_attempts=2)
    below = repo.consume(first.id, extraction_id, produced_value=False, max_attempts=2)
    # One attempt left: consumed, so create can queue the retry.
    assert below.status == "consumed"
    assert pairs() == set()

    second = repo.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    assert second.queued_now is True and second.attempts == 2
    settled = repo.consume(second.id, extraction_id, produced_value=False, max_attempts=2)

    assert settled.status == "failed"
    assert settled.failure_reason == "field_exhausted"
    assert settled.attempts == 2
    # Terminal for gap-fill collection: the pair is never re-planned.
    assert pairs() == {(ids["snapshot"], "naac_grade")}
    again = repo.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    assert again.queued_now is False


def test_consume_with_a_value_stays_consumed(pg_database: Any) -> None:
    """A produced value is not a failure, even at the attempt bound."""
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    repo = GapfillRequestsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }

    first = repo.create(_request(**base), max_attempts=2)
    repo.consume(first.id, extraction_id, produced_value=False, max_attempts=2)
    second = repo.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    settled = repo.consume(second.id, extraction_id, produced_value=True, max_attempts=2)

    assert settled.status == "consumed"
    assert settled.failure_reason is None


def test_db_context_skips_a_consumed_pair_at_the_attempt_bound(pg_database: Any) -> None:
    """Defence in depth for the consume/gap-fill race.

    Gap-fill can read the request table between the extraction's consume and
    its settle; a consumed row whose attempts are spent must be excluded from
    collection just like a failed one.
    """
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    requests = GapfillRequestsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }
    first = requests.create(_request(**base), max_attempts=2)
    requests.consume(first.id, extraction_id, produced_value=False, max_attempts=2)
    second = requests.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    # A value-producing consume at the bound is still consumed (never failed)...
    consumed = requests.consume(second.id, extraction_id, produced_value=True, max_attempts=2)
    assert consumed.status == "consumed"
    # ...and the bound alone keeps it out of gap collection (the race clause).
    pairs = {pair for pair in requests.failed_pairs(max_attempts=2) if pair[0] == ids["snapshot"]}
    assert pairs == {(ids["snapshot"], "naac_grade")}

    context = DbGapContext(GapfillRepo(pg_database), requests=requests)
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=5000))
    mine = [gap for gap in context.list_gaps(100, config) if gap.snapshot_id == ids["snapshot"]]

    # The at-bound pair is not re-planned; the unrelated fee gap stays.
    assert [gap.field for gap in mine] == ["fee"]


def test_production_sinks_persist_a_request_and_a_frontier_url(pg_database: Any) -> None:
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    requests = RequestSink(GapfillRequestsRepo(pg_database))
    frontier = FrontierSink(Frontier.from_database(pg_database))

    request_id = requests.create(
        ReextractionRequest(
            gap_id="sink-gap",
            snapshot_id=ids["snapshot"],
            extraction_id=extraction_id,
            document_id=ids["document"],
            entity_id=ids["entity"],
            family="accreditation",
            field="naac_grade",
            predicate="accreditation.naac_grade",
            question="Which grade is printed?",
            hint="page 2",
        ),
        max_attempts=2,
    )
    assert request_id.queued_now is True
    assert request_id.attempts == 1
    stored = GapfillRequestsRepo(pg_database).get(request_id.id)
    assert stored is not None and stored.status == "pending"

    url = "https://gapfill.ac.in/grade-sheet.pdf"
    frontier_ref = frontier.enqueue(url, priority=10)
    row = CrawlFrontierRepo(pg_database).get(url)
    assert row is not None
    assert frontier_ref == url
    assert row.state == "queued"
    assert row.priority == 10
