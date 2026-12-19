"""Bounded retry ledger (migration 0015) against Postgres.

Covers the four retry properties the pipeline relies on: exponential backoff,
a hard attempt bound, queue resume for failed chunk windows / acquisition
failures, and human decisions clearing (and never being overwritten by) the
ledger. Also proves the legacy ``acquisition_deferred_large_scan`` un-park.

Skipped cleanly when ``DATABASE_URL`` is unset or unreachable (``pg_url``).
No network, no model calls.
"""

from __future__ import annotations

import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest

from fmd.db import (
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

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS = REPO_ROOT / "db" / "migrations"


@pytest.fixture
def schema_database(pg_url: str):
    """An empty schema; the caller decides which migrations to apply."""
    schema = "test_retry_" + uuid.uuid4().hex[:10]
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


def _entity(database) -> int:
    return (
        EntitiesRepo(database)
        .create(
            EntityCreate(
                kind="institution",
                canonical_name=f"Retry Institute {uuid.uuid4().hex[:6]}",
                country="IN",
            )
        )
        .id
    )


def _document(database, *, suffix: str | None = None, **fields) -> int:
    return (
        DocumentsRepo(database)
        .upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/{suffix or uuid.uuid4().hex}.pdf",
                domain="example.ac.in",
                **fields,
            )
        )
        .id
    )


def _snapshot(database, document_id: int, marker: str = "a") -> int:
    return (
        SnapshotsRepo(database)
        .create(
            SnapshotCreate(
                document_id=document_id,
                sha256=marker * 64,
                bytes_path=f"objects/{marker}",
            )
        )
        .id
    )


def _extraction(
    database,
    snapshot_id: int,
    *,
    failed: bool = False,
    budget: bool = False,
    tool_version: str = "1.0.0",
) -> int:
    chunking = {
        "mode": "chunked",
        "window_count": 2,
        "failed_windows": [1] if failed else [],
        "budget_exhausted": budget,
        "truncated": budget,
        "pages_covered": 1 if budget else 2,
        "pages_total": 2,
    }
    return (
        ExtractionsRepo(database)
        .create(
            ExtractionCreate(
                snapshot_id=snapshot_id,
                tool="docling",
                tool_version=tool_version,
                model="fixture-model",
                prompt_version="accreditation@v2",
                text="canonical text",
                structure={"chunking": chunking},
            )
        )
        .id
    )


def _selected(database, tool_version: str = "1.0.0") -> list[int]:
    return [row.id for row in SnapshotsRepo(database).list_extractable(tool_version, 50)]


def _force_retry_due(database, *, kind: str, subject_id: int, stage: str) -> None:
    with database.connection() as conn:
        conn.execute(
            "UPDATE retry_state SET next_retry_at = now() - interval '1 minute' "
            "WHERE subject_kind = %s AND subject_id = %s AND stage = %s",
            (kind, subject_id, stage),
        )


# ------------------------------------------------------------------ migration 0015


def test_0015_unparks_only_unreviewed_legacy_deferred_rows(schema_database, tmp_path) -> None:
    """The 4 legacy rows go back to the queue; human decisions never move."""
    legacy = tmp_path / "migrations_0014"
    legacy.mkdir()
    for path in sorted(MIGRATIONS.glob("*.sql")):
        # Everything after 0015 is pre-applied so 0015's data effect is what
        # this test exercises; a later migration must not be replayed here.
        # 0025 alters the retry_state table 0015 creates and 0029 repairs rows
        # in it, so both run after (below).
        if path.name.startswith(("0015", "0025", "0029")):
            continue
        shutil.copy(path, legacy / path.name)
    run_migrations(schema_database, legacy)

    documents = DocumentsRepo(schema_database)
    entity = _entity(schema_database)
    parked = _document(
        schema_database,
        suffix="legacy-parked",
        extraction_family="accreditation",
        entity_id=entity,
        plan_state="needs_review",
        plan_reason="acquisition_deferred_large_scan",
    )
    human = _document(
        schema_database,
        suffix="legacy-human",
        extraction_family="accreditation",
        entity_id=entity,
        plan_state="needs_review",
        plan_reason="acquisition_deferred_large_scan",
    )
    unrelated = _document(
        schema_database,
        suffix="legacy-other",
        extraction_family="accreditation",
        entity_id=entity,
        plan_state="needs_review",
        plan_reason="acquisition_failed:docling_cuda_oom",
    )
    with schema_database.connection() as conn:
        conn.execute(
            "INSERT INTO review_audit (kind, subject_id, action) "
            "VALUES ('document', %s, 'link_entity')",
            (human,),
        )

    only_0015 = tmp_path / "migrations_0015"
    only_0015.mkdir()
    shutil.copy(MIGRATIONS / "0015_retry_state.sql", only_0015)
    assert run_migrations(schema_database, only_0015) == ["0015_retry_state"]
    # The migrations staged out because they build on 0015 apply cleanly.
    assert run_migrations(schema_database) == [
        "0025_retry_terminal",
        "0029_retry_missing_parse_acquire",
    ]

    parked_row = documents.get(parked)
    assert parked_row is not None
    assert parked_row.plan_state == "linked"
    assert parked_row.plan_reason == "requeued:acquisition_deferred_large_scan"
    assert documents.get(human).plan_state == "needs_review"
    assert documents.get(human).plan_reason == "acquisition_deferred_large_scan"
    assert documents.get(unrelated).plan_state == "needs_review"


# ------------------------------------------------------------------ backoff + bound


def test_retry_backoff_doubles_and_caps(db) -> None:
    documents = DocumentsRepo(db)
    document = _document(db, extraction_family="accreditation", entity_id=_entity(db))

    delays = []
    for _ in range(5):
        record = documents.record_retry(
            document,
            stage="acquire",
            reason="acquisition_failed:docling_cuda_oom",
            max_attempts=10,
            backoff_s=60,
            max_backoff_s=600,
        )
        delays.append((record.next_retry_at - datetime.now(UTC)).total_seconds())

    # 60, 120, 240, 480, then the 600 s cap.
    expected = [60, 120, 240, 480, 600]
    final = documents.get_retry(document, stage="acquire")
    assert final is not None and final.attempts == 5
    for got, want in zip(delays, expected, strict=True):
        assert abs(got - want) < 15, (delays, expected)


def test_retry_attempts_are_bounded_but_counted(db) -> None:
    documents = DocumentsRepo(db)
    document = _document(db, extraction_family="accreditation", entity_id=_entity(db))

    for _ in range(3):
        documents.record_retry(
            document,
            stage="acquire",
            reason="boom",
            max_attempts=2,
            backoff_s=0,
            max_backoff_s=0,
        )

    record = documents.get_retry(document, stage="acquire")
    assert record is not None
    assert record.attempts == 3  # never silently clamped
    assert record.attempts >= record.max_attempts  # the queue treats it as exhausted


# ------------------------------------------------------------------ extract queue


def test_extract_queue_resumes_failed_windows_with_a_bounded_retry(db) -> None:
    snapshots = SnapshotsRepo(db)
    entity = _entity(db)
    document = _document(
        db, extraction_family="accreditation", entity_id=entity, plan_state="linked"
    )
    snapshot = _snapshot(db, document)
    _extraction(db, snapshot, failed=True)

    # A partial extraction is not done: the snapshot is selected again.
    assert _selected(db) == [snapshot]

    snapshots.record_retry(
        snapshot,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=2,
        backoff_s=0,
        max_backoff_s=0,
    )
    assert _selected(db) == [snapshot]  # due now

    with db.connection() as conn:
        conn.execute(
            "UPDATE retry_state SET next_retry_at = now() + interval '1 hour' "
            "WHERE subject_kind = 'snapshot'"
        )
    assert _selected(db) == []  # backing off

    _force_retry_due(db, kind="snapshot", subject_id=snapshot, stage="extract")
    with db.connection() as conn:
        conn.execute("UPDATE retry_state SET attempts = 2 WHERE subject_kind = 'snapshot'")
    assert _selected(db) == []  # bounded: exhausted budget is not retried

    # A newer complete extraction wins over the older failed one.
    snapshots.clear_retry(snapshot, stage="extract")
    _extraction(db, snapshot, failed=False)
    assert _selected(db) == []


def test_extract_queue_resumes_budget_exhausted_windows(db) -> None:
    document = _document(
        db,
        extraction_family="accreditation",
        entity_id=_entity(db),
        plan_state="linked",
    )
    snapshot = _snapshot(db, document)
    _extraction(db, snapshot, budget=True)

    assert _selected(db) == [snapshot]


def test_extract_queue_honours_acquisition_backoff_and_bound(db) -> None:
    documents = DocumentsRepo(db)
    document = _document(
        db,
        extraction_family="accreditation",
        entity_id=_entity(db),
        plan_state="linked",
    )
    snapshot = _snapshot(db, document)

    documents.record_retry(
        document,
        stage="acquire",
        reason="acquisition_failed:docling_cuda_oom",
        max_attempts=2,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    assert _selected(db) == []  # backing off

    _force_retry_due(db, kind="document", subject_id=document, stage="acquire")
    assert _selected(db) == [snapshot]  # due: retried

    with db.connection() as conn:
        conn.execute(
            "UPDATE retry_state SET attempts = 2, next_retry_at = now() - interval '1 hour' "
            "WHERE subject_kind = 'document'"
        )
    assert _selected(db) == []  # exhausted

    documents.clear_retry(document, stage="acquire")
    assert _selected(db) == [snapshot]  # success settles the ledger


def test_t3_refusal_parks_document_and_drain_probe_stops(db, tmp_path) -> None:
    """A converted-but-refused T3 parse is parked, never settled as a success.

    drained9: the same document was converted by acquire and re-converted by
    extract every cycle because the refusal cleared the retry ledger and wrote
    no park. Now the document leaves the queue with its specific reason, the
    pre-existing retry row is kept (not cleared as a success), and the
    ``--until-drained`` probe stops reporting it extractable.
    """
    from dataclasses import replace

    from test_w10_support import PDF_BYTES, CountingT0, report_doc

    from fmd.acquire.parse_cache import ParseCache
    from fmd.acquire.tiers import AcquirePolicy
    from fmd.config import load_registry
    from fmd.db.repositories import DocumentParsesRepo
    from fmd.orchestrate.acquire import AcquisitionStage
    from fmd.orchestrate.ledger import RunSummary, utcnow
    from fmd.orchestrate.pipeline import probe_pending_work
    from fmd.store import SnapshotStore

    registry = load_registry(REPO_ROOT / "config", env={})
    store = SnapshotStore(tmp_path / "snapshots")
    digest = store.put(PDF_BYTES)
    documents = DocumentsRepo(db)
    entity = _entity(db)
    document_id = _document(
        db, extraction_family="placement_report", entity_id=entity, plan_state="linked"
    )
    SnapshotsRepo(db).create(
        SnapshotCreate(
            document_id=document_id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="application/pdf",
        )
    )
    documents.record_retry(
        document_id,
        stage="acquire",
        reason="acquisition_failed:docling_cuda_oom",
        max_attempts=3,
        backoff_s=0,
        max_backoff_s=0,
    )
    _force_retry_due(db, kind="document", subject_id=document_id, stage="acquire")

    calls = {"n": 0}

    def t3(_data: bytes):
        calls["n"] += 1
        return replace(
            report_doc(),
            tier="T3",
            needs_review=True,
            review_reason="artifacts_unavailable_offline",
            review_detail="T2 artifacts missing under /models/t2",
        )

    stage = AcquisitionStage(
        snapshots=SnapshotsRepo(db),
        documents=documents,
        store=store,
        parse_cache=ParseCache(DocumentParsesRepo(db), store),
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=CountingT0(),
        t1=t3,
    )
    assert probe_pending_work(db).extractable is True

    stage.run(summary=RunSummary(run_id="t3", stage="acquire", started_at=utcnow()), limit=5)

    row = documents.get(document_id)
    assert row is not None
    assert row.plan_state == "needs_review"
    assert row.plan_reason == "t3_needs_review:artifacts_unavailable_offline"
    # Not cleared as a success: the pre-existing failure row is still there.
    retry = documents.get_retry(document_id, stage="acquire")
    assert retry is not None and retry.attempts == 1
    # The drain probe reads the same queue: a parked document is not work.
    assert probe_pending_work(db).extractable is False
    # And it is never converted again.
    stage.run(summary=RunSummary(run_id="t3b", stage="acquire", started_at=utcnow()), limit=5)
    assert calls["n"] == 1


# ------------------------------------------------------------------ human override


def test_human_review_clears_the_retry_ledger(db) -> None:
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    entity = _entity(db)
    document = _document(
        db,
        extraction_family="accreditation",
        entity_id=entity,
        plan_state="needs_review",
    )
    snapshot = _snapshot(db, document)
    documents.record_retry(
        document,
        stage="acquire",
        reason="acquisition_failed:docling_cuda_oom",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    snapshots.record_retry(
        snapshot,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    assert documents.has_human_review(document) is False
    # The API writes the append-only audit row before applying the decision;
    # the repo call is what clears the machine ledger in the same transaction.
    with db.connection() as conn:
        conn.execute(
            "INSERT INTO review_audit (kind, subject_id, action) "
            "VALUES ('document', %s, 'link_entity')",
            (document,),
        )

    updated = documents.review_link_entity(document, entity)

    assert updated is not None and updated.plan_state == "linked"
    # A person always gets a fresh budget; their decision is not gated by the
    # backoff or an exhausted machine budget.
    assert documents.get_retry(document, stage="acquire") is None
    assert snapshots.get_retry(snapshot, stage="extract") is None
    assert documents.has_human_review(document) is True


# ------------------------------------------------------------------ plan retries


def test_plan_retry_abstained_is_scheduled_bounded_and_human_safe(db) -> None:
    documents = DocumentsRepo(db)
    suffix = uuid.uuid4().hex[:6]
    abstained = _document(
        db,
        suffix=f"abstained-{suffix}",
        plan_state="abstained",
        plan_reason="family_undetected|plan_v1",
    )
    human = _document(
        db,
        suffix=f"human-{suffix}",
        plan_state="abstained",
        plan_reason="family_undetected|plan_v1",
    )
    prose = _document(
        db,
        suffix=f"prose-{suffix}",
        plan_state="abstained",
        plan_reason="resolved by human review (link_entity)",
    )
    _document(db, suffix=f"linked-{suffix}", plan_state="linked", plan_reason="plan_v1")
    with db.connection() as conn:
        conn.execute(
            "INSERT INTO review_audit (kind, subject_id, action) "
            "VALUES ('document', %s, 'mark_not_applicable')",
            (human,),
        )

    def queue() -> set[int]:
        return {row.id for row in documents.list_plan_candidates(limit=50, retry_abstained=True)}

    # No retry row yet: the first retry is due now. Human rows never return.
    assert queue() == {abstained}
    assert prose not in queue()

    documents.record_retry(
        abstained,
        stage="plan",
        reason="family_undetected",
        max_attempts=2,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    assert queue() == set()  # backing off

    _force_retry_due(db, kind="document", subject_id=abstained, stage="plan")
    assert queue() == {abstained}

    with db.connection() as conn:
        conn.execute(
            "UPDATE retry_state SET attempts = 2, next_retry_at = now() - interval '1 hour' "
            "WHERE subject_kind = 'document' AND subject_id = %s",
            (abstained,),
        )
    assert queue() == set()  # bounded


def test_terminal_verdict_is_kept_and_excluded_from_retry(db) -> None:
    """A settled content verdict is a decision, not "never retried"."""
    documents = DocumentsRepo(db)
    suffix = uuid.uuid4().hex[:6]
    settled = _document(
        db,
        suffix=f"settled-{suffix}",
        plan_state="abstained",
        plan_reason="not_mlt_relevant|plan_v1",
    )
    stale = _document(
        db,
        suffix=f"stale-{suffix}",
        plan_state="abstained",
        plan_reason="not_mlt_relevant|plan_v0",
    )

    def queue() -> set[int]:
        return {row.id for row in documents.list_plan_candidates(limit=50, retry_abstained=True)}

    def forced() -> set[int]:
        return {
            row.id
            for row in documents.list_plan_candidates(limit=50, force=True, planner_version="1")
        }

    first = documents.settle_retry(settled, stage="plan", reason="not_mlt_relevant")
    second = documents.settle_retry(settled, stage="plan")
    # Idempotent: the same row, no attempt inflation, the reason is kept.
    assert first.terminal is True and second.terminal is True
    assert (second.attempts, second.max_attempts) == (0, 1)
    assert second.last_reason == "not_mlt_relevant"

    # The retry queue never re-arms a settled verdict; the hold is countable.
    assert queue() == {stale}
    assert documents.count_plan_retry_terminal() == 1

    documents.settle_retry(stale, stage="plan", reason="not_mlt_relevant")
    assert queue() == set()
    assert documents.count_plan_retry_terminal() == 2
    # --force still reaches a stale settled row: it is the only way back.
    assert stale in forced() and settled not in forced()

    # A new failure is a host condition again: the row re-arms with an attempt.
    rearmed = documents.record_retry(
        settled,
        stage="plan",
        reason="missing_text",
        max_attempts=2,
        backoff_s=0,
        max_backoff_s=0,
    )
    assert rearmed.terminal is False and rearmed.attempts == 1
    assert settled in queue()  # backoff 0: due now

    # A human decision (or a success) deletes the row for good.
    documents.clear_retry(settled, stage="plan")
    assert documents.get_retry(settled, stage="plan") is None
    assert documents.count_plan_retry_terminal() == 1


# ------------------------------------------------------------------ bound settlement


def test_exhausted_plan_row_is_not_drain_work(db) -> None:
    """A spent plan row is an answer: the drain probe must not count it.

    ``list_extractable`` is the probe's extractable query. Before the plan gate
    a document with family+entity and a spent plan retry stayed "extractable"
    forever, keeping the ``--until-drained`` loop alive for a budget that was
    already gone.
    """
    from fmd.orchestrate.pipeline import probe_pending_work

    documents = DocumentsRepo(db)
    document = _document(
        db,
        extraction_family="accreditation",
        entity_id=_entity(db),
        plan_state="planned",
    )
    snapshot = _snapshot(db, document)
    assert _selected(db) == [snapshot]
    assert probe_pending_work(db).extractable is True

    documents.record_retry(
        document,
        stage="plan",
        reason="defer_for_text",
        max_attempts=1,
        backoff_s=0,
        max_backoff_s=0,
    )
    # Spent but not yet settled: the probe already reports no work.
    assert documents.get_retry(document, stage="plan").terminal is False
    assert _selected(db) == []
    assert probe_pending_work(db).extractable is False


def test_legacy_exhausted_row_settles_once(db) -> None:
    """A spent-but-open legacy row is settled on the first pass, never again."""
    from fmd.orchestrate.retry import (
        fingerprint_of,
        reason_code,
        settle_exhausted,
        settlement_fingerprint,
    )

    documents = DocumentsRepo(db)
    document = _document(db, plan_state="needs_review", plan_reason="defer_for_text")
    documents.record_retry(
        document,
        stage="plan",
        reason="defer_for_text",
        max_attempts=1,
        backoff_s=0,
        max_backoff_s=0,
    )

    first = settle_exhausted(documents, stages=("plan",), limit=10, planner_version="6")
    second = settle_exhausted(documents, stages=("plan",), limit=10, planner_version="6")

    assert (first, second) == (1, 0)
    row = documents.get_retry(document, stage="plan")
    assert row is not None and row.terminal is True
    # Settling is not an attempt: the spent count is history, not inflated.
    assert row.attempts == 1
    assert reason_code(row.last_reason) == "defer_for_text"
    assert fingerprint_of(row.last_reason) == settlement_fingerprint("6", entity_hint=None)


def test_exhausted_acquire_row_settles_terminal(db) -> None:
    """The acquire leg of extract settles its row at the bound, then parks."""
    from fmd.orchestrate.extract import defer_missing_parse
    from fmd.orchestrate.ledger import RunSummary, utcnow
    from fmd.orchestrate.retry import RetryPolicy

    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    document = _document(db, extraction_family="accreditation", entity_id=_entity(db))
    snapshot = snapshots.get(_snapshot(db, document))

    row = defer_missing_parse(
        RunSummary(run_id="bound", stage="extract", started_at=utcnow()),
        snapshot,
        documents.get(document),
        snapshots=snapshots,
        documents=documents,
        retry_policy=RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0),
    )

    assert row is not None and row.attempts == 1
    stored = documents.get_retry(document, stage="acquire")
    assert stored is not None and stored.terminal is True
    assert stored.last_reason == "missing_parse_cache"
    assert documents.get(document).plan_state == "needs_review"


# ------------------------------------------------------------------ routing


def test_missing_parse_retry_is_acquire_owned(db) -> None:
    """A missing parse gates on acquire, not on extract.

    The pre-routing row (stage ``extract``, reason ``missing_parse_cache``)
    blocked BOTH queues - acquire included - for hours. Routed to the
    document's acquire row, acquire is re-admitted when due, and a chunk-window
    extract row still bounds extraction.
    """
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    document = _document(
        db, extraction_family="accreditation", entity_id=_entity(db), plan_state="linked"
    )
    snapshot = _snapshot(db, document)

    # The legacy row: an extract retry for a condition only acquire can fix.
    snapshots.record_retry(
        snapshot,
        stage="extract",
        reason="missing_parse_cache",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    assert _selected(db) == []

    # Routed: no extract row, one acquire row (backing off).
    snapshots.clear_retry(snapshot, stage="extract")
    documents.record_retry(
        document,
        stage="acquire",
        reason="missing_parse_cache",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    assert _selected(db) == []
    _force_retry_due(db, kind="document", subject_id=document, stage="acquire")
    assert _selected(db) == [snapshot]  # acquire can convert the document again

    # A chunk-window row is extract's own condition and still bounds repeats.
    snapshots.record_retry(
        snapshot,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    assert _selected(db) == []


def test_0029_clears_only_missing_parse_extract_rows(schema_database, tmp_path) -> None:
    """The data repair moves the misrouted rows out; chunk retries survive."""
    staged = tmp_path / "migrations_0028"
    staged.mkdir()
    for path in sorted(MIGRATIONS.glob("*.sql")):
        if path.name.startswith("0029"):
            continue
        shutil.copy(path, staged / path.name)
    run_migrations(schema_database, staged)

    document = _document(
        schema_database,
        extraction_family="accreditation",
        entity_id=_entity(schema_database),
        plan_state="linked",
    )
    missing = _snapshot(schema_database, document, "a")
    chunked = _snapshot(schema_database, document, "b")
    snapshots = SnapshotsRepo(schema_database)
    for snapshot, reason in ((missing, "missing_parse_cache"), (chunked, "chunk_failed:1")):
        snapshots.record_retry(
            snapshot,
            stage="extract",
            reason=reason,
            max_attempts=5,
            backoff_s=3600,
            max_backoff_s=3600,
        )

    assert run_migrations(schema_database) == ["0029_retry_missing_parse_acquire"]

    assert snapshots.get_retry(missing, stage="extract") is None
    kept = snapshots.get_retry(chunked, stage="extract")
    assert kept is not None and kept.last_reason == "chunk_failed:1"


def test_0031_reopens_requests_failed_by_missing_parse(schema_database, tmp_path) -> None:
    """A request failed for a missing parse is acquire's work, not an answer.

    The routing fix keeps new requests pending; rows written before it stayed
    terminally failed forever. The repair re-opens exactly those, with one
    honest attempt, and leaves a genuinely exhausted request alone.
    """
    staged = tmp_path / "migrations_0030"
    staged.mkdir()
    for path in sorted(MIGRATIONS.glob("*.sql")):
        if path.name.startswith("0031"):
            continue
        shutil.copy(path, staged / path.name)
    run_migrations(schema_database, staged)

    document = _document(schema_database)
    snapshot = _snapshot(schema_database, document)
    extraction = _extraction(schema_database, snapshot)

    def insert(gap_id: str, field: str, status: str, reason: str | None, attempts: int) -> None:
        with schema_database.connection() as conn:
            conn.execute(
                """
                INSERT INTO gapfill_requests
                    (gap_id, snapshot_id, extraction_id, document_id, family, field,
                     question, status, failure_reason, attempts)
                VALUES (%s, %s, %s, %s, 'accreditation', %s, 'Where?', %s, %s, %s)
                """,
                (gap_id, snapshot, extraction, document, field, status, reason, attempts),
            )

    insert("stale-parse", "naac_grade", "failed", "missing_parse_cache", 2)
    insert("really-exhausted", "fee", "failed", "field_exhausted", 2)
    insert("waiting", "duration", "pending", None, 1)

    assert run_migrations(schema_database) == ["0031_gapfill_missing_parse_repair"]

    with schema_database.connection() as conn:
        rows = {
            row["gap_id"]: dict(row)
            for row in conn.execute(
                "SELECT gap_id, status, failure_reason, attempts FROM gapfill_requests"
            ).fetchall()
        }
    assert rows["stale-parse"] == {
        "gap_id": "stale-parse",
        "status": "pending",
        "failure_reason": None,
        "attempts": 1,
    }
    assert rows["really-exhausted"]["status"] == "failed"
    assert rows["really-exhausted"]["failure_reason"] == "field_exhausted"
    assert rows["waiting"]["status"] == "pending"
