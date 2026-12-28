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
    GapfillCooldownsRepo,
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


def _settle_foreign_pending(repo: GapfillRequestsRepo) -> None:
    """Fail pending rows queued by earlier tests in the shared schema.

    Programme materialisation now queues bounded seats requests whenever a
    DB test runs before this module, so global queue assertions must first
    isolate themselves (the census test below already compares deltas for
    the same reason). Rows settled here belong to tests that already ran.
    """

    for row in repo.list_pending():
        repo.fail(row.id, "test_isolation_cleanup")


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
    _settle_foreign_pending(repo)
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
    _settle_foreign_pending(repo)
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


def test_census_reports_every_state_and_failure_reason(pg_database: Any) -> None:
    """The run summary must show why requests are terminal, not just a total."""
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    repo = GapfillRequestsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }

    # The fixture schema is shared by the whole module: compare the delta.
    before = repo.census()
    first = repo.create(_request(**base, field="naac_grade"), max_attempts=2)
    assert repo.census().get("pending", 0) == before.get("pending", 0) + 1
    repo.consume(first.id, extraction_id, produced_value=True, max_attempts=2)
    after_consume = repo.census()
    assert after_consume.get("consumed", 0) == before.get("consumed", 0) + 1
    assert after_consume.get("pending", 0) == before.get("pending", 0)
    second = repo.create(_request(**base, field="fee"), max_attempts=2)
    repo.fail(second.id, "missing_parse_cache")
    final = repo.census()
    assert final.get("failed:missing_parse_cache", 0) == (
        before.get("failed:missing_parse_cache", 0) + 1
    )
    assert final.get("pending", 0) == before.get("pending", 0)

    # A field that produced no value through both bounded attempts is terminal
    # with its reason: the census answers *why*, not just *how many*.
    third = repo.create(_request(**base, field="duration"), max_attempts=2)
    repo.consume(third.id, extraction_id, produced_value=False, max_attempts=2)
    retried = repo.create(_request(**base, field="duration"), max_attempts=2)
    assert retried.queued_now is True and retried.attempts == 2
    repo.consume(retried.id, extraction_id, produced_value=False, max_attempts=2)
    exhausted = repo.census()
    assert exhausted.get("failed:field_exhausted", 0) == (
        before.get("failed:field_exhausted", 0) + 1
    )
    assert exhausted.get("pending", 0) == before.get("pending", 0)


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
    _settle_foreign_pending(repo)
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


def test_pending_request_in_extract_backoff_is_not_drain_work(pg_database: Any) -> None:
    """A request the drain must refuse does not keep ``--until-drained`` alive.

    The drained-run defect: pending requests sat with ``attempts=1`` while
    their snapshot's retry row said ``next_retry_at`` after the run ended; the
    probe still reported work and cycles spun until the loop cap. The probe
    applies the same gate as the extractable queue: backing off or exhausted
    is not work now, due is.
    """
    from fmd.orchestrate.pipeline import probe_pending_work

    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    requests = GapfillRequestsRepo(pg_database)
    _settle_foreign_pending(requests)
    request = requests.create(
        _request(
            snapshot_id=ids["snapshot"],
            extraction_id=extraction_id,
            document_id=ids["document"],
            entity_id=ids["entity"],
        )
    )
    assert request.queued_now is True
    snapshots = SnapshotsRepo(pg_database)

    snapshots.record_retry(
        ids["snapshot"],
        stage="extract",
        reason="chunk_window_failed",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=604800,
    )
    # The backoff has not elapsed: the drain could only defer it.
    assert requests.has_pending() is False
    assert probe_pending_work(pg_database).gapfill_requests is False

    # Due again (operator-sized zero backoff): the request is drainable work.
    snapshots.record_retry(
        ids["snapshot"],
        stage="extract",
        reason="chunk_window_failed",
        max_attempts=5,
        backoff_s=0,
        max_backoff_s=0,
    )
    assert requests.has_pending() is True
    assert probe_pending_work(pg_database).gapfill_requests is True

    # Attempts exhausted: never drainable again, even though the stamp is past.
    for _ in range(3):
        snapshots.record_retry(
            ids["snapshot"],
            stage="extract",
            reason="chunk_window_failed",
            max_attempts=5,
            backoff_s=0,
            max_backoff_s=0,
        )
    row = snapshots.get_retry(ids["snapshot"], stage="extract")
    assert row is not None and row.attempts == 5
    assert requests.has_pending() is False
    assert probe_pending_work(pg_database).gapfill_requests is False


def test_pending_request_in_acquire_backoff_is_not_drain_work(pg_database: Any) -> None:
    """A missing parse is acquire's retry: its backoff gates the request too.

    Both queues select through ``list_extractable``, which gates on the
    document's acquire row and the snapshot's extract row. A request whose
    target waits on acquire must not keep ``--until-drained`` alive while that
    row backs off, and must count as work again once it is due.
    """
    from fmd.orchestrate.pipeline import probe_pending_work

    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    requests = GapfillRequestsRepo(pg_database)
    _settle_foreign_pending(requests)
    requests.create(
        _request(
            snapshot_id=ids["snapshot"],
            extraction_id=extraction_id,
            document_id=ids["document"],
            entity_id=ids["entity"],
        )
    )
    documents = DocumentsRepo(pg_database)
    documents.record_retry(
        ids["document"],
        stage="acquire",
        reason="missing_parse_cache",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=604800,
    )
    assert requests.has_pending() is False
    assert probe_pending_work(pg_database).gapfill_requests is False

    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE retry_state SET next_retry_at = now() - interval '1 minute' "
            "WHERE subject_kind = 'document' AND subject_id = %s AND stage = 'acquire'",
            (ids["document"],),
        )
    assert requests.has_pending() is True
    assert probe_pending_work(pg_database).gapfill_requests is True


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


def test_db_context_skips_pending_and_failed_request_pairs(pg_database: Any) -> None:
    """A queued or terminal request pair is never re-planned.

    The drained-run defect: pending requests created an hour earlier were
    re-planned on every cycle (a whole agent loop each, 69% of the run's LLM
    calls) even though ``create`` could only return the same row. A failed pair
    is terminal; a pending one already has work queued for the drain. Another
    snapshot's normal gap stays unaffected.
    """
    ids = _seed(pg_database)
    other = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    _extraction(pg_database, other["snapshot"], grade=None)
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
    gaps = context.list_gaps(100, config)

    assert pending.status == "pending"
    # The DB schema is session-scoped: only this test's pairs count.
    my_pairs = {pair for pair in requests.pending_pairs() if pair[0] == ids["snapshot"]}
    assert my_pairs == {(ids["snapshot"], "fee")}
    assert [gap.field for gap in gaps if gap.snapshot_id == ids["snapshot"]] == []
    assert [gap.field for gap in gaps if gap.snapshot_id == other["snapshot"]] == [
        "naac_grade",
        "fee",
    ]


def test_stalled_gap_gets_a_bounded_cooldown(pg_database: Any) -> None:
    """A stalled pair is parked while backing off and once attempts are spent.

    A due row below the bound is collected normally (a transient stall must not
    burn the gap), the backoff doubles per stall, and at the bound the pair
    stays parked instead of being re-planned forever.
    """
    ids = _seed(pg_database)
    _extraction(pg_database, ids["snapshot"], grade=None)
    cooldowns = GapfillCooldownsRepo(pg_database)
    context = DbGapContext(GapfillRepo(pg_database), cooldowns=cooldowns)
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=5000))

    def fields() -> list[str]:
        return [
            gap.field
            for gap in context.list_gaps(100, config)
            if gap.snapshot_id == ids["snapshot"]
        ]

    def stall(backoff_s: int, max_attempts: int = 4) -> Any:
        return cooldowns.record_stall(
            ids["snapshot"],
            "naac_grade",
            reason="planner_stalled",
            max_attempts=max_attempts,
            backoff_s=backoff_s,
            max_backoff_s=86400,
        )

    def parked() -> bool:
        return (ids["snapshot"], "naac_grade") in cooldowns.cooled_pairs()

    assert fields() == ["naac_grade", "fee"]
    first = stall(0)
    assert first.attempts == 1
    # Due and below the bound: collected again, never silently burned.
    assert not parked()
    assert fields() == ["naac_grade", "fee"]

    second = stall(3600)
    assert second.attempts == 2
    # Backing off: the pair is parked, the unrelated fee gap is untouched.
    assert parked()
    assert fields() == ["fee"]

    third = stall(3600)
    assert third.attempts == 3
    # Backoff doubles per stall (3600 * 2**2 on the third), never resets.
    assert third.next_retry_at > second.next_retry_at
    assert parked()

    fourth = stall(0)
    assert fourth.attempts == 4
    # The bound is spent: a due stamp no longer revives the pair.
    assert fourth.next_retry_at < third.next_retry_at
    assert parked()
    assert fields() == ["fee"]
    assert cooldowns.get(ids["snapshot"], "naac_grade") == fourth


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


def test_no_output_retry_waits_out_its_cooldown_then_settles_terminal(
    pg_database: Any,
) -> None:
    """A no-output attempt parks the pair instead of re-planning it every cycle.

    drained13ad: extract consumed the focused re-read with no value (the row
    stays ``consumed``, one attempt left) and gap-fill re-planned the same gap on
    the next cycle just to requeue the retry - a whole agent loop with 0
    searches. The cooldown ledger keeps the pair out until its backoff elapses;
    after that the retry runs and, still without a value, is terminal.
    """
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    requests = GapfillRequestsRepo(pg_database)
    cooldowns = GapfillCooldownsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }
    context = DbGapContext(GapfillRepo(pg_database), requests=requests, cooldowns=cooldowns)
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=5000))

    def fields() -> list[str]:
        # The DB schema is session-scoped: only this test's snapshot counts.
        return [
            gap.field
            for gap in context.list_gaps(100, config)
            if gap.snapshot_id == ids["snapshot"]
        ]

    assert fields() == ["naac_grade", "fee"]
    first = requests.create(_request(**base), max_attempts=2)
    settled = requests.consume(first.id, extraction_id, produced_value=False, max_attempts=2)
    assert settled.status == "consumed"

    # The extractor parks the pair after the no-output attempt (same ledger
    # and bounds as a stalled planner).
    cooldowns.record_stall(
        ids["snapshot"],
        "naac_grade",
        reason="reextract_no_output",
        max_attempts=3,
        backoff_s=3600,
        max_backoff_s=86400,
    )
    # Parked: the normal fee gap is still collected, the no-output one is not.
    assert fields() == ["fee"]

    # The backoff elapses: the gap is collected again and its retry queued.
    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE gapfill_gap_cooldowns SET next_retry_at = now() - interval '1 minute' "
            "WHERE snapshot_id = %s AND field = %s",
            (ids["snapshot"], "naac_grade"),
        )
    assert fields() == ["naac_grade", "fee"]
    retry = requests.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    assert retry.id == first.id
    assert retry.queued_now is True
    assert retry.attempts == 2

    # The retry produces no value either: terminal, never collected again.
    exhausted = requests.consume(retry.id, extraction_id, produced_value=False, max_attempts=2)
    assert exhausted.status == "failed"
    assert exhausted.failure_reason == "field_exhausted"
    assert fields() == ["fee"]
    again = requests.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    assert again.queued_now is False and again.status == "failed"


def test_due_cooldown_pair_is_recollected_once_and_counted(pg_database: Any) -> None:
    """An elapsed cooldown requeues deterministically, once, and census says so.

    After a no-output consume parks the pair, expiry makes it due: collection
    returns it first, flagged, exactly once. Requeueing it (pending) wins over
    the still-due cooldown row, so a second collection does not re-plan it;
    the retry settling at the bound is terminal.
    """
    ids = _seed(pg_database)
    extraction_id = _extraction(pg_database, ids["snapshot"], grade=None)
    requests = GapfillRequestsRepo(pg_database)
    cooldowns = GapfillCooldownsRepo(pg_database)
    base = {
        "snapshot_id": ids["snapshot"],
        "extraction_id": extraction_id,
        "document_id": ids["document"],
        "entity_id": ids["entity"],
    }
    context = DbGapContext(GapfillRepo(pg_database), requests=requests, cooldowns=cooldowns)
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=5000))
    pair = (ids["snapshot"], "naac_grade")

    def mine() -> list[Any]:
        return [gap for gap in context.list_gaps(100, config) if gap.snapshot_id == ids["snapshot"]]

    first = requests.create(_request(**base), max_attempts=2)
    assert (
        requests.consume(first.id, extraction_id, produced_value=False, max_attempts=2).status
        == "consumed"
    )
    census_before = cooldowns.census()
    cooldowns.record_stall(
        ids["snapshot"],
        "naac_grade",
        reason="reextract_no_output",
        max_attempts=3,
        backoff_s=3600,
        max_backoff_s=86400,
    )
    # Cooling: excluded, census counts it as cooling, never due.
    assert [gap.field for gap in mine()] == ["fee"]
    assert pair not in cooldowns.due_pairs()
    assert cooldowns.census().get("cooling", 0) == census_before.get("cooling", 0) + 1

    # The backoff elapses: due, collected first and flagged exactly once.
    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE gapfill_gap_cooldowns SET next_retry_at = now() - interval '1 minute' "
            "WHERE snapshot_id = %s AND field = %s",
            (ids["snapshot"], "naac_grade"),
        )
    assert pair in cooldowns.due_pairs()
    assert cooldowns.census().get("due", 0) == census_before.get("due", 0) + 1
    gaps = mine()
    assert [(gap.field, gap.cooldown_due) for gap in gaps] == [
        ("naac_grade", True),
        ("fee", False),
    ]

    # The requeue lands pending: pending wins over the due row, not recollected.
    retry = requests.create(_request(**base, gap_id=uuid.uuid4().hex[:16]), max_attempts=2)
    assert retry.id == first.id and retry.queued_now is True and retry.attempts == 2
    assert [gap.field for gap in mine()] == ["fee"]

    # The retry settles terminally at the bound: never collected again.
    settled = requests.consume(retry.id, extraction_id, produced_value=False, max_attempts=2)
    assert settled.status == "failed" and settled.failure_reason == "field_exhausted"
    assert [gap.field for gap in mine()] == ["fee"]


def test_exhausted_cooldown_is_never_recollected_even_when_due(pg_database: Any) -> None:
    """Attempts spent is terminal: a passed stamp does not revive the pair."""
    ids = _seed(pg_database)
    _extraction(pg_database, ids["snapshot"], grade=None)
    cooldowns = GapfillCooldownsRepo(pg_database)
    context = DbGapContext(GapfillRepo(pg_database), cooldowns=cooldowns)
    config = GapfillConfig(version="1", budgets=GapfillBudgets(max_extractions_scanned=5000))
    pair = (ids["snapshot"], "naac_grade")

    def fields() -> list[str]:
        return [
            gap.field
            for gap in context.list_gaps(100, config)
            if gap.snapshot_id == ids["snapshot"]
        ]

    census_before = cooldowns.census()
    cooldowns.record_stall(
        ids["snapshot"],
        "naac_grade",
        reason="planner_stalled",
        max_attempts=2,
        backoff_s=3600,
        max_backoff_s=86400,
    )
    spent = cooldowns.record_stall(
        ids["snapshot"],
        "naac_grade",
        reason="planner_stalled",
        max_attempts=2,
        backoff_s=0,
        max_backoff_s=86400,
    )
    assert spent.attempts == 2 and spent.attempts >= spent.max_attempts
    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE gapfill_gap_cooldowns SET next_retry_at = now() - interval '1 minute' "
            "WHERE snapshot_id = %s AND field = %s",
            (ids["snapshot"], "naac_grade"),
        )
    # Due stamp, spent bound: excluded everywhere, census says exhausted.
    assert pair not in cooldowns.due_pairs()
    assert pair in cooldowns.cooled_pairs()
    assert cooldowns.census().get("exhausted", 0) == census_before.get("exhausted", 0) + 1
    assert fields() == ["fee"]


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
