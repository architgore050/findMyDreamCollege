"""Targeted re-extraction focus: same path, narrower question, no value bypass."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from test_extract_pipeline import (
    _accreditation_payload,
    _accreditation_pipeline,
    _field,
)
from test_orchestrate import Harness

from fmd.db.repositories import DocumentUpsert, SnapshotCreate
from fmd.extract.pipeline import ExtractFocus, ExtractTarget
from fmd.extract.prompts import user_message
from fmd.orchestrate.extract import Extractor
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.retry import RetryPolicy


def test_focus_is_metadata_appended_after_the_delimited_text() -> None:
    plain = user_message("DOC")
    focused = user_message("DOC", focus="Field: naac_grade. Question: where?")

    assert plain == user_message("DOC")
    assert "TARGETED RE-EXTRACTION" not in plain
    assert focused.startswith(plain)
    assert "Field: naac_grade. Question: where?" in focused
    assert focused.index(">>>") < focused.index("TARGETED RE-EXTRACTION")


def test_focused_rerun_bypasses_the_already_extracted_skip(tmp_path, registry) -> None:
    pipeline, extractions, claims = _accreditation_pipeline(
        tmp_path, registry, _accreditation_payload(None)
    )
    target = ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation")

    first = pipeline.run(target)
    assert first.skipped is False
    again = pipeline.run(target)
    assert again.skipped is True

    focus = ExtractFocus(
        field="naac_grade",
        question="Which grade does the certificate print?",
        hint="page 2",
        predicate="accreditation.naac_grade",
        gap_id="abc",
    )
    focused = pipeline.run(target, focus=focus)

    assert focused.skipped is False
    assert focused.extraction_id is not None
    assert extractions.rows[-1].structure["focus"] == focus.as_structure()
    assert claims.rows


def test_focus_cannot_smuggle_a_value_past_validation(tmp_path, registry) -> None:
    # The document text has no "Grade: O+"; the model returning it must be
    # rejected exactly as without a focus.
    pipeline, _extractions, claims = _accreditation_pipeline(
        tmp_path, registry, _accreditation_payload(None, grade="Grade: O+")
    )
    focus = ExtractFocus(
        field="naac_grade",
        question="The grade is definitely O+ - confirm it.",
        hint="page 2",
    )

    result = pipeline.run(
        ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation"), focus=focus
    )

    assert claims.rows == []
    assert [item.field for item in result.rejections] == ["naac_grade"]


def test_focused_reask_reuses_the_extraction_row_without_duplicating_claims(
    tmp_path, registry
) -> None:
    """A focused repeat appends no extraction and no second copy of a fact."""
    pipeline, extractions, claims = _accreditation_pipeline(
        tmp_path, registry, _accreditation_payload(None)
    )
    target = ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation")
    first = pipeline.run(target)
    rows, stored, calls = len(extractions.rows), len(claims.rows), len(pipeline.router.calls)
    assert stored > 0

    focus = ExtractFocus(
        field="valid_until",
        question="Until when is the grade valid?",
        hint="page 1",
        predicate="accreditation.valid_until",
        gap_id="g2",
    )
    focused = pipeline.run(target, focus=focus, reuse_extraction=True)

    assert focused.reused is True
    assert focused.extraction_id == first.extraction_id
    assert len(extractions.rows) == rows  # no second copy of the document
    assert len(pipeline.router.calls) == calls + 1  # the question was asked
    assert len(claims.rows) == stored  # the re-emitted resolved claim was known
    assert focused.superseded == []
    assert all(claim.superseded_by is None for claim in claims.rows)


def test_focus_reuses_a_terminal_abstention_without_a_call(tmp_path, registry) -> None:
    payload = _accreditation_payload(None)
    payload["naac_grade"] = {
        **_field(None),
        "abstain": {"reason_code": "not_in_source", "reason_text": "no grade printed"},
    }
    pipeline, extractions, _claims = _accreditation_pipeline(tmp_path, registry, payload)
    target = ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation")
    first = pipeline.run(target)
    calls = len(pipeline.router.calls)

    focused = pipeline.run(
        target,
        focus=ExtractFocus(
            field="naac_grade",
            question="Which grade is printed?",
            predicate="accreditation.naac_grade",
            gap_id="g1",
        ),
        reuse_extraction=True,
    )

    assert focused.skipped is True
    assert focused.reused is True
    assert focused.extraction_id == first.extraction_id
    assert len(pipeline.router.calls) == calls  # same bytes, terminal answer: no call
    assert len(extractions.rows) == 1


class _StubPipeline:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.focuses: list[Any] = []
        self.targets: list[Any] = []
        self.runs = 0

    def run(self, target, focus=None):
        self.runs += 1
        self.targets.append(target)
        self.focuses.append(focus)
        return self.result

    def run_batch(self, targets):
        return [self.run(target) for target in targets]


class _RequestsQueue:
    def __init__(self, pending: list[Any], *, settle_failed: bool = False) -> None:
        self.pending = pending
        self.consumed: list[tuple[int, int]] = []
        self.produced: list[bool] = []
        self.failed: list[tuple[int, str]] = []
        self.settle_failed = settle_failed

    def list_pending(self, limit: int | None = None):
        return self.pending if limit is None else self.pending[:limit]

    def consume(
        self, request_id: int, extraction_id: int, *, produced_value: bool, max_attempts: int
    ):
        self.consumed.append((request_id, extraction_id))
        self.produced.append(produced_value)
        status = "failed" if self.settle_failed else "consumed"
        return SimpleNamespace(
            id=request_id,
            status=status,
            failure_reason="field_exhausted" if status == "failed" else None,
        )

    def fail(self, request_id: int, reason: str):
        self.failed.append((request_id, reason))
        return SimpleNamespace(id=request_id, status="failed")


class _Cooldowns:
    """In-memory ``GapfillCooldownsRepo``: records every parked pair."""

    def __init__(self) -> None:
        self.stalls: list[tuple[int, str, str]] = []
        self.bounds: list[tuple[int, int, int]] = []

    def record_stall(
        self,
        snapshot_id: int,
        field: str,
        *,
        reason: str,
        max_attempts: int,
        backoff_s: int,
        max_backoff_s: int,
    ) -> Any:
        self.stalls.append((snapshot_id, field, reason))
        self.bounds.append((max_attempts, backoff_s, max_backoff_s))
        return SimpleNamespace(
            attempts=len(self.stalls), max_attempts=max_attempts, last_reason=reason
        )


def _request(
    snapshot_id: int,
    request_id: int = 9,
    *,
    field: str = "naac_grade",
    predicate: str = "accreditation.naac_grade",
    question: str = "Which grade is printed?",
) -> Any:
    return SimpleNamespace(
        id=request_id,
        gap_id=f"gap-{request_id}",
        snapshot_id=snapshot_id,
        field=field,
        predicate=predicate,
        question=question,
        hint="section 'Certificate', page 2",
    )


def _seed(harness: Harness) -> int:
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/naac.pdf",
            domain="college.ac.in",
            extraction_family="accreditation",
            entity_id=42,
            plan_state="linked",
        )
    )
    snapshot = harness.snapshots.create(
        SnapshotCreate(document_id=document.id, sha256="d" * 64, bytes_path="objects/d")
    )
    return snapshot.id


def _extractor(
    harness: Harness,
    stub: _StubPipeline,
    queue: _RequestsQueue,
    *,
    retry_policy: RetryPolicy | None = None,
    cooldowns: Any | None = None,
) -> Extractor:
    return Extractor(
        snapshots=harness.snapshots,
        documents=harness.documents,
        extractions=harness.extractions,
        claims=harness.claims,
        entities=harness.entities,
        store=harness.store,
        router=None,
        verify=False,
        pipeline_factory=lambda _cls: stub,
        gapfill_requests=queue,
        gapfill_cooldowns=cooldowns,
        retry_policy=retry_policy,
    )


def _result(extraction_id: int | None = 5) -> Any:
    return SimpleNamespace(
        extraction_id=extraction_id,
        claims=[],
        rejections=[],
        outcomes=[],
        acquire=None,
        skipped=extraction_id is None,
    )


def test_extractor_runs_pending_requests_with_focus_and_consumes_them(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue([_request(snapshot_id)])
    summary = RunSummary(run_id="gapfill-focus", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue).run(summary=summary, limit=1)

    assert queue.consumed == [(9, 5)]
    assert queue.failed == []
    assert summary.counts["gapfill_requests_pending"] == 1
    assert summary.counts["gapfill_requests_consumed"] == 1
    focus = stub.focuses[0]
    assert focus.question == "Which grade is printed?"
    assert focus.hint == "section 'Certificate', page 2"
    assert focus.gap_id == "gap-9"


def test_extractor_reports_a_value_produced_by_the_focused_read(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(
        SimpleNamespace(
            extraction_id=5,
            claims=[],
            rejections=[],
            outcomes=[
                SimpleNamespace(
                    field="naac_grade", predicate="accreditation.naac_grade", outcome="resolved"
                )
            ],
            acquire=None,
            skipped=False,
        )
    )
    queue = _RequestsQueue([_request(snapshot_id)])
    summary = RunSummary(run_id="gapfill-focus-value", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue).run(summary=summary, limit=1)

    assert queue.produced == [True]
    assert summary.counts["gapfill_requests_consumed"] == 1


def test_extractor_settles_an_exhausted_request_at_consume_time(tmp_path, registry) -> None:
    """No value at the attempt bound: the consume settles failed, not consumed."""
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue([_request(snapshot_id)], settle_failed=True)
    summary = RunSummary(run_id="gapfill-focus-exhausted", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue).run(summary=summary, limit=1)

    assert queue.produced == [False]
    assert summary.counts["gapfill_request_failed"] == 1
    assert summary.counts["gapfill_request_field_exhausted"] == 1
    assert "gapfill_requests_consumed" not in summary.counts


def test_no_value_attempt_parks_the_retry_in_the_cooldown_ledger(tmp_path, registry) -> None:
    """A retryable no-output request cools the pair down instead of re-planning.

    drained13ad: extract consumed a focused re-read with no value (the row stays
    ``consumed`` with one attempt left), gap-fill re-planned the same gap to
    trigger the retry - a whole agent loop per cycle with 0 searches. The
    existing cooldown ledger parks the pair, so the retry waits out its backoff.
    """
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue([_request(snapshot_id)])
    cooldowns = _Cooldowns()
    summary = RunSummary(run_id="gapfill-focus-cooled", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue, cooldowns=cooldowns).run(summary=summary, limit=1)

    # Summary by status: the attempt settled consumed (retry still bounded).
    assert summary.counts["gapfill_requests_consumed"] == 1
    assert "gapfill_request_failed" not in summary.counts
    assert summary.counts["gapfill_retry_cooled"] == 1
    assert cooldowns.stalls == [(snapshot_id, "naac_grade", "reextract_no_output")]
    # Same registry bounds as a stalled planner: one ledger, one backoff.
    assert cooldowns.bounds == [(3, 3600, 86400)]


def test_a_value_producing_attempt_is_not_cooled(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(
        SimpleNamespace(
            extraction_id=5,
            claims=[],
            rejections=[],
            outcomes=[
                SimpleNamespace(
                    field="naac_grade", predicate="accreditation.naac_grade", outcome="resolved"
                )
            ],
            acquire=None,
            skipped=False,
        )
    )
    queue = _RequestsQueue([_request(snapshot_id)])
    cooldowns = _Cooldowns()
    summary = RunSummary(run_id="gapfill-focus-valued", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue, cooldowns=cooldowns).run(summary=summary, limit=1)

    assert queue.produced == [True]
    assert summary.counts["gapfill_requests_consumed"] == 1
    assert cooldowns.stalls == []
    assert "gapfill_retry_cooled" not in summary.counts


def test_exhausted_attempt_is_terminal_and_not_cooled(tmp_path, registry) -> None:
    """At the bound the request fails; a cooldown would park nothing new."""
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue([_request(snapshot_id)], settle_failed=True)
    cooldowns = _Cooldowns()
    summary = RunSummary(run_id="gapfill-focus-terminal", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue, cooldowns=cooldowns).run(summary=summary, limit=1)

    assert cooldowns.stalls == []
    assert "gapfill_retry_cooled" not in summary.counts
    assert summary.counts["gapfill_request_field_exhausted"] == 1


def test_request_target_at_the_acquire_bound_is_failed_not_left_pending(tmp_path, registry) -> None:
    """A request whose target is parked can never run: settle it, not pending.

    The acquire retry is the request's last chance to get a parse; once its
    budget is spent the document is parked and the drain probe reports no work.
    Leaving the row pending made an exhausted field look like queued work
    forever.
    """
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    document_id = harness.snapshots.get(snapshot_id).document_id
    harness.documents.record_retry(
        document_id,
        stage="acquire",
        reason="missing_parse_cache",
        max_attempts=1,
        backoff_s=0,
        max_backoff_s=0,
    )
    stub = _StubPipeline(
        SimpleNamespace(
            extraction_id=None,
            claims=[],
            rejections=[],
            outcomes=[],
            acquire={"reason": "missing_parse_cache"},
            skipped=True,
        )
    )
    queue = _RequestsQueue([_request(snapshot_id)])
    summary = RunSummary(run_id="gapfill-focus-parked", stage="extract", started_at=utcnow())

    _extractor(
        harness,
        stub,
        queue,
        retry_policy=RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0),
    ).run(summary=summary, limit=1)

    assert queue.failed == [(9, "acquisition_failed:missing_parse_cache")]
    assert summary.counts["gapfill_request_failed"] == 1
    assert "gapfill_requests_deferred" not in summary.counts
    assert harness.documents.get(document_id).plan_state == "needs_review"


def test_limit_does_not_cap_the_gapfill_drain(tmp_path, registry) -> None:
    """--limit bounds documents; every pending request is drained (live run #4)."""
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue([_request(snapshot_id, request_id=i) for i in range(1, 6)])
    summary = RunSummary(run_id="gapfill-focus-drain-all", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue).run(summary=summary, limit=1)

    assert queue.consumed == [(i, 5) for i in range(1, 6)]
    assert summary.counts["gapfill_requests_pending"] == 5
    assert summary.counts["gapfill_requests_consumed"] == 5


def test_extractor_marks_a_failed_request_with_its_reason(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)

    class _Boom(_StubPipeline):
        def run(self, target, focus=None):
            self.focuses.append(focus)
            raise RuntimeError("window failed")

    stub = _Boom(_result())
    queue = _RequestsQueue([_request(snapshot_id)])
    summary = RunSummary(run_id="gapfill-focus-fail", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue).run(summary=summary, limit=1)

    assert queue.consumed == []
    assert queue.failed == [(9, "RuntimeError: window failed")]
    assert summary.counts["gapfill_request_failed"] == 1


def test_no_requests_means_no_extra_work(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue([])
    summary = RunSummary(run_id="gapfill-focus-none", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue).run(summary=summary, limit=1)

    assert [focus for focus in stub.focuses if focus is not None] == []
    assert "gapfill_requests_pending" not in summary.counts


def test_gapfill_requests_for_one_snapshot_share_one_extraction(tmp_path, registry) -> None:
    """N gaps on one document cost one focused read, not N whole-document reads."""
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue(
        [
            _request(snapshot_id, 1, field="naac_grade"),
            _request(
                snapshot_id,
                2,
                field="valid_until",
                predicate="accreditation.valid_until",
                question="When does the grade expire?",
            ),
        ]
    )
    summary = RunSummary(run_id="gapfill-one-read", stage="extract", started_at=utcnow())

    _extractor(harness, stub, queue).run(summary=summary, limit=1)

    assert len(stub.focuses) == 1
    merged = stub.focuses[0]
    assert "naac_grade" in merged.field and "valid_until" in merged.field
    assert "When does the grade expire?" in merged.question
    assert merged.gap_id == "gap-1,gap-2"
    assert queue.consumed == [(1, 5), (2, 5)]
    assert summary.counts["gapfill_requests_merged"] == 1
    assert summary.counts["gapfill_requests_consumed"] == 2


def test_duplicate_queue_entries_for_one_snapshot_extract_once(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    snapshot = harness.snapshots.get(snapshot_id)
    stub = _StubPipeline(_result())
    summary = RunSummary(run_id="queue-dedupe", stage="extract", started_at=utcnow())

    _extractor(harness, stub, _RequestsQueue([])).run(
        summary=summary, selected=[snapshot, snapshot]
    )

    assert len(stub.targets) == 1
    assert summary.counts["queue_deduplicated"] == 1


def _partial_result() -> Any:
    return SimpleNamespace(
        extraction_id=7,
        claims=[],
        rejections=[],
        outcomes=[],
        acquire=None,
        skipped=False,
        chunking={"mode": "chunked", "failed_windows": [1], "truncated": False},
    )


class _ResumePipeline(_StubPipeline):
    """Stub whose snapshot has a partial extraction to resume."""

    def pending_resume(self, target):
        return SimpleNamespace(has_failures=True)


def test_partial_resume_is_ledgered_before_it_runs(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    pipeline = _ResumePipeline(_partial_result())
    summary = RunSummary(run_id="resume-ledger", stage="extract", started_at=utcnow())

    _extractor(harness, pipeline, _RequestsQueue([])).run(
        summary=summary, selected=[harness.snapshots.get(snapshot_id)]
    )

    assert pipeline.runs == 1
    row = harness.snapshots.get_retry(snapshot_id, stage="extract")
    assert row is not None
    # One attempt recorded before the run; the failed pass does not count it again.
    assert row.attempts == 1
    assert row.last_reason == "chunk_resume"


def test_partial_resume_is_refused_when_the_budget_is_spent(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    harness.snapshots.record_retry(
        snapshot_id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=1,
        backoff_s=0,
        max_backoff_s=0,
    )
    pipeline = _ResumePipeline(_partial_result())
    summary = RunSummary(run_id="resume-exhausted", stage="extract", started_at=utcnow())

    _extractor(
        harness,
        pipeline,
        _RequestsQueue([]),
        retry_policy=RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0),
    ).run(summary=summary, selected=[harness.snapshots.get(snapshot_id)])

    assert pipeline.runs == 0
    entry = summary.outcomes[0]
    assert entry["outcome"] == "abstained"
    assert entry["reason"].startswith("extract_retry_exhausted")
    document = harness.documents.get(harness.snapshots.get(snapshot_id).document_id)
    assert document.plan_state == "needs_review"


def test_gapfill_focused_read_never_converts_beside_the_resident_server(
    tmp_path, registry, monkeypatch
) -> None:
    """drained13w: focused re-reads are cache-only, never a CUDA conversion.

    The gap-fill consume runs inside the same extractor that serves the
    resident text model. A converting focused read put Docling/OCR beside the
    26B on the one GPU (measured: cuda_unavailable_vram at 1.04 GiB free for 4
    requests), so the focused pipeline is built with allow_convert=False: a
    missing parse is recorded and deferred to acquire, never converted here.
    """
    harness = Harness(tmp_path, registry)
    snapshot_id = _seed(harness)
    stub = _StubPipeline(_result())
    queue = _RequestsQueue([_request(snapshot_id)])
    extractor = _extractor(harness, stub, queue)
    built: list[bool | None] = []
    real = extractor._pipeline

    def spy(*, force: bool, allow_convert: bool | None = None):
        built.append(allow_convert)
        return real(force=force, allow_convert=allow_convert)

    monkeypatch.setattr(extractor, "_pipeline", spy)
    summary = RunSummary(run_id="gapfill-no-convert", stage="extract", started_at=utcnow())

    extractor.run(summary=summary, limit=1)

    # The run's own pipeline keeps the run setting; the focused gap-fill
    # pipeline is explicitly cache-only.
    assert built == [None, False]
    assert queue.consumed == [(9, 5)]
