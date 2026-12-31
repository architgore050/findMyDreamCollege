"""W10 acquisition stage (``fmd acquire``): zero LLM calls, cache writes,
page budgets, dry-run plans and failure isolation.

Offline: the router is a raiser (any call fails the test), conversions run
through injected fake T0/T1 callables, the repo is in memory.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from test_w10_support import (
    CountingT0,
    CountingT1,
    RaisingRouter,
    SnapshotHarness,
    report_doc,
    t0_clean_doc,
)

from fmd.acquire.errors import AcquisitionFailed
from fmd.acquire.tiers import AcquirePolicy
from fmd.config import load_registry
from fmd.db.repositories import ExtractionCreate
from fmd.orchestrate.acquire import AcquisitionStage
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.retry import RetryPolicy

REPO_CONFIG = __import__("pathlib").Path(__file__).resolve().parents[3] / "config"


def _registry():
    return load_registry(REPO_CONFIG, env={})


def _policy(registry):
    return AcquirePolicy.load(acquire=registry.acquire)


def _summary(stage: str = "acquire") -> RunSummary:
    return RunSummary(run_id="test", stage=stage, started_at=utcnow())


def _stage(harness: SnapshotHarness, registry, **kwargs) -> AcquisitionStage:
    defaults: dict[str, Any] = {
        "snapshots": harness.snapshots,
        "documents": harness.documents,
        "store": harness.store,
        "parse_cache": harness.parse_cache,
        "policy": _policy(registry),
        "t0": CountingT0(),
        "t1": CountingT1(),
    }
    defaults.update(kwargs)
    return AcquisitionStage(**defaults)


def _harness(tmp_path, registry, router) -> SnapshotHarness:
    return SnapshotHarness(tmp_path / "harness", registry, router=router)


def _pdf(marker: str) -> bytes:
    """Distinct PDF bytes per document: the cache is content-addressed, so
    identical bytes share one parse (by design) and would collide in tests."""
    return b"%PDF-1.4\n% " + marker.encode("ascii") + b"\n"


def test_acquire_makes_zero_llm_calls(tmp_path) -> None:
    """``fmd acquire`` never touches the router: a raiser proves it."""
    registry = _registry()
    router = RaisingRouter(registry.models)
    harness = _harness(tmp_path, registry, router)
    harness.add_pdf_document("https://college.ac.in/report.pdf")
    stage = _stage(harness, registry)

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert router.calls == [], "acquire must make zero LLM calls"
    assert summary.counts["converted"] == 1
    assert summary.counts["parsed"] == 1
    assert summary.counts["pages"] == 3
    assert summary.metadata["zero_llm_calls"] is True
    assert summary.failed is False


def test_summary_reports_explicit_zeros_cache_misses_and_conversion_rates(
    tmp_path, monkeypatch
) -> None:
    """Complete accounting on a standalone acquire summary.

    * refused/needs_review/failed/deferred/abstained are present at 0;
    * cache_misses counts the planned miss (not only corrupt reconverts),
      and a verified-hit rerun reports cache_misses==0, cache_hits==1;
    * selected reconciles exactly against the recorded outcomes;
    * conversion_s / per-tier pages/s derive from the measured per-doc
      seconds (fake clock: the conversion advances it by exactly 2.0 s
      for 3 pages ⇒ T1 rate exactly 1.5 pages/s).
    """
    import time as time_module

    class FakeClock:
        def __init__(self) -> None:
            self.now = 1000.0

        def perf_counter(self) -> float:
            return self.now

        def advance(self, seconds: float) -> None:
            self.now += seconds

    clock = FakeClock()
    monkeypatch.setattr(time_module, "perf_counter", clock.perf_counter)

    def slow_t1(_data: bytes):
        clock.advance(2.0)
        return report_doc()

    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/report.pdf")
    stage = _stage(harness, registry, t1=slow_t1)

    first = _summary()
    stage.run(summary=first, limit=5)

    for key in ("refused", "needs_review", "failed", "deferred", "abstained"):
        assert first.counts[key] == 0, key
    assert first.counts["selected"] == 1
    assert first.counts["parsed"] == 1
    assert first.counts["cache_misses"] == 1
    assert first.counts.get("cache_hits", 0) == 0
    assert first.counts["pages_converted"] == 3
    assert first.metadata["conversion_s"] == 2.0
    assert first.metadata["conversion_seconds"] == 2.0
    assert first.metadata["tier_pages_per_s"] == {"T1": 1.5}
    accounted = sum(
        first.counts[key]
        for key in ("parsed", "refused", "needs_review", "failed", "deferred", "abstained")
    )
    assert accounted == first.counts["selected"]

    second = _summary()
    stage.run(summary=second, limit=5)
    assert second.counts["cache_hits"] == 1
    assert second.counts["cache_misses"] == 0
    assert second.counts["pages_converted"] == 0
    assert second.metadata["conversion_s"] == 0.0
    assert second.metadata["tier_pages_per_s"] == {}
    accounted = sum(
        second.counts[key]
        for key in ("parsed", "refused", "needs_review", "failed", "deferred", "abstained")
    )
    assert accounted == second.counts["selected"]


def test_t0_pdf_parse_is_cached_and_replayed(tmp_path) -> None:
    """A T0 PDF is cached like T1/T2: the second run reads no bytes again."""
    from fmd.acquire.parse_cache import ParseCache

    class CleanT0:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, data: bytes):
            self.calls += 1
            return t0_clean_doc()

    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/text-layer.pdf")
    t0 = CleanT0()
    stage = _stage(
        harness,
        registry,
        t0=t0,
        t0_parse_cache=ParseCache(harness.parse_repo, harness.store, tier="T0"),
    )

    first = _summary()
    stage.run(summary=first, limit=5)
    assert t0.calls == 1
    assert first.counts["cache_stores"] == 1
    assert harness.parse_repo.count() == 1

    second = _summary()
    stage.run(summary=second, limit=5)
    assert t0.calls == 1, "the cached T0 parse is replayed, never re-read"
    assert second.counts["cache_hits"] == 1
    assert second.counts.get("converted", 0) == 0


def test_acquire_writes_cache_extract_consumes_it(tmp_path) -> None:
    """acquire converts once; extract --from-cache then needs no conversion."""
    registry = _registry()
    t1 = CountingT1()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/report.pdf")
    stage = _stage(harness, registry, t1=t1)

    acquire_summary = _summary()
    stage.run(summary=acquire_summary, limit=5)
    assert t1.calls == 1
    assert harness.parse_repo.count() == 1

    # The extractor in cache-only mode reuses the parse: still one conversion.
    from fmd.orchestrate.extract import Extractor

    extractor = Extractor(
        snapshots=harness.snapshots,
        documents=harness.documents,
        extractions=harness.extractions,
        claims=harness.claims,
        entities=harness.entities,
        store=harness.store,
        router=StubPayloadRouter(registry),
        tool_version="1.0.0",
        parse_cache=harness.parse_cache,
        t0=CountingT0(),
        t1=t1,
        allow_convert=False,
    )
    summary = _summary("extract")
    extractor.run(summary=summary, limit=5)
    assert t1.calls == 1  # unchanged — zero Docling on the extract side
    assert summary.counts["cache_hits"] == 1
    assert summary.counts["extracted"] == 1
    assert summary.counts["llm_calls"] >= 1
    assert "missing_parse_cache" not in summary.counts


class StubPayloadRouter:
    """Minimal router for the extract side of the stage tests."""

    def __init__(self, registry) -> None:
        from test_w10_support import stub_payload

        self.models = registry.models
        self.payload = stub_payload()
        self.calls = 0

    def call(self, purpose, schema, system, user, input_ref):
        self.calls += 1
        return schema.model_validate(self.payload)


def _orchestrator(harness: SnapshotHarness, registry, router):
    """A production Orchestrator over the harness's memory repositories."""
    from test_orchestrate_support import (
        MemoryProgrammes,
        MemoryScores,
        make_frontier,
    )

    from fmd.orchestrate import Orchestrator

    return Orchestrator(
        registry=registry,
        database=None,
        store=harness.store,
        frontier=make_frontier(),
        documents=harness.documents,
        snapshots=harness.snapshots,
        extractions=harness.extractions,
        claims=harness.claims,
        programmes=MemoryProgrammes(),
        scores=MemoryScores(),
        entities=harness.entities,
        router=router,
        parse_cache=harness.parse_cache,
        t0=CountingT0(),
        t1=CountingT1(),
    )


def test_no_acquire_with_missing_parse_defers_and_continues(tmp_path) -> None:
    """``--no-acquire``: a missing parse is a deferral to acquire, not a failure.

    Each queue document without a cached parse gets a bounded extract retry row
    (the ledger acquire's retry gate reads) and is counted ``deferred``, never
    ``abstained``; the stage stays ok even when nothing at all was extractable.
    """
    registry = _registry()
    t1 = CountingT1()
    harness = _harness(tmp_path, registry, StubPayloadRouter(registry))
    # Two documents, neither acquired: both deferred with missing_parse_cache.
    harness.add_pdf_document("https://college.ac.in/a.pdf", content=_pdf("a"))
    harness.add_pdf_document("https://college.ac.in/b.pdf", content=_pdf("b"))
    orchestrator = _orchestrator(harness, registry, StubPayloadRouter(registry))

    summary = orchestrator.extract(no_acquire=True, limit=5)

    assert t1.calls == 0  # no conversion happened at all
    assert summary.counts["missing_parse_cache"] == 2
    assert summary.counts["deferred"] == 2
    assert summary.counts.get("abstained", 0) == 0
    assert summary.counts.get("extracted", 0) == 0
    assert summary.failed is False  # deferred to acquire, not a failed stage
    assert summary.metadata["mode"] == "no_acquire"
    outcomes = [row for row in summary.outcomes if row.get("outcome") == "deferred"]
    assert len(outcomes) == 2 and all(o["reason"] == "missing_parse_cache" for o in outcomes)
    assert all(o["retry_stage"] == "acquire" and o.get("due_at") for o in outcomes)
    for row in harness.documents.rows.values():
        retry = harness.documents.get_retry(row.id, stage="acquire")
        assert retry is not None and retry.last_reason == "missing_parse_cache"
    for row in harness.snapshots.rows:
        assert harness.snapshots.get_retry(row.id, stage="extract") is None

    # Acquire one document by the stage; the other still has no parse.
    stage = _stage(harness, registry, t1=t1)
    stage.run(summary=_summary(), selected=[harness.snapshots.rows[0]])
    summary2 = orchestrator.extract(no_acquire=True, limit=5)
    assert summary2.counts["missing_parse_cache"] == 1
    assert summary2.counts["deferred"] == 1
    assert summary2.counts["extracted"] == 1
    assert summary2.failed is False  # something was extractable


def test_acquire_queue_is_never_narrower_than_the_extract_queue(tmp_path) -> None:
    """Acquire selects exactly what extract selects: one resume key.

    The key is (tool_version, prompt_version, model). Acquire used to pass only
    tool_version, so a document extracted under an older prompt/model stayed in
    extract's queue but left acquire's - acquire never made its parse and
    extract could only abstain. The stage now forwards the extractor's key.
    """
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    _document, snapshot = harness.add_pdf_document("https://college.ac.in/resume.pdf")
    harness.extractions.create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="test",
            tool_version="1.0.0",
            model="old-model",
            prompt_version="placement_report@v1",
            text="",
        )
    )
    refs = ["placement_report@v9"]
    # Extract's queue: a different prompt/model is not done.
    extract_ready = harness.snapshots.list_extractable(
        "1.0.0", 10, prompt_versions=refs, model="new-model"
    )
    assert [row.id for row in extract_ready] == [snapshot.id]
    # The tool-version-only selection acquire used disagreed (it skipped it).
    assert harness.snapshots.list_extractable("1.0.0", 10) == []

    stage = _stage(harness, registry, tool_version="1.0.0", prompt_versions=refs, model="new-model")

    assert [item.snapshot_id for item in stage.plan()] == [snapshot.id]


def test_page_budget_crosses_at_document_boundaries(tmp_path) -> None:
    """``--pages`` stops taking new documents once the converted total reaches
    the budget; the document that crossed it was already finished."""
    registry = _registry()
    t1 = CountingT1()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/a.pdf", content=_pdf("a"))
    harness.add_pdf_document("https://college.ac.in/b.pdf", content=_pdf("b"))
    stage = _stage(harness, registry, t1=t1)

    # Each fake report is 3 pages: a budget of 3 takes exactly one document.
    summary = _summary()
    stage.run(summary=summary, limit=5, pages_budget=3)
    assert summary.counts["converted"] == 1
    assert summary.counts["deferred"] == 1
    assert t1.calls == 1

    # The next run (no budget) converts the deferred document from scratch.
    summary2 = _summary()
    stage.run(summary=summary2, limit=5)
    assert summary2.counts["cache_hits"] == 1
    assert summary2.counts["converted"] == 1
    assert t1.calls == 2
    assert harness.parse_repo.count() == 2


def test_acquire_dry_run_prints_plan_and_writes_nothing(tmp_path) -> None:
    registry = _registry()
    t0 = CountingT0()
    t1 = CountingT1()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/a.pdf", content=_pdf("a"))
    harness.add_pdf_document("https://college.ac.in/b.pdf", content=_pdf("b"))
    stage = _stage(harness, registry, t0=t0, t1=t1)

    summary = _summary()
    stage.run(summary=summary, limit=5, dry_run=True)

    assert t0.calls == 0 and t1.calls == 0  # no conversion in a dry run
    assert harness.parse_repo.count() == 0  # nothing written
    assert summary.counts["to_convert"] == 2
    assert summary.counts.get("cache_hits", 0) == 0
    outcomes = [row["outcome"] for row in summary.outcomes]
    assert outcomes == ["would_convert", "would_convert"]
    assert all(row["pages"] is None for row in summary.outcomes)


def test_conversion_failure_records_reason_and_run_continues(tmp_path) -> None:
    """A mid-conversion failure caches nothing for that document; the run
    continues with the rest, and a retry starts that document from scratch."""
    registry = _registry()
    t0 = CountingT0()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/broken.pdf", content=_pdf("broken"))
    harness.add_pdf_document("https://college.ac.in/fine.pdf", content=_pdf("fine"))
    t1 = CountingT1()
    t1.error = RuntimeError("docling exploded mid-document")
    t1.fail_on_call = 1  # first conversion fails, later ones succeed
    stage = _stage(harness, registry, t0=t0, t1=t1)

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert t1.calls == 2  # the second document still converted
    # CR-13: a generic conversion failure is ledgered + counted failed (it
    # parks at the retry bound), never a bare abstention with no retry row.
    assert summary.counts["failed"] == 1
    assert summary.counts["abstained"] == 0
    assert summary.counts["converted"] == 1
    assert summary.failed is False  # the run continued and produced a parse
    outcomes = {row["url"]: row["outcome"] for row in summary.outcomes}
    assert outcomes["https://college.ac.in/broken.pdf"] == "failed"
    assert outcomes["https://college.ac.in/fine.pdf"] == "converted"
    assert harness.parse_repo.count() == 1  # nothing cached for the failure

    # Next run: the failed document is retried from scratch (no partial parse
    # is ever read) and now succeeds.
    summary2 = _summary()
    stage.run(summary=summary2, limit=5)
    assert summary2.counts["converted"] == 1
    assert summary2.counts["cache_hits"] == 1
    assert harness.parse_repo.count() == 2


def test_acquisition_failed_parks_document_and_fails_summary(tmp_path) -> None:
    """``AcquisitionFailed`` (device/budget abort) marks the document
    needs_review with the stable reason and fails the run summary."""
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/oom.pdf")

    def oom(data: bytes):
        raise AcquisitionFailed(
            "acquisition_failed:docling_cuda_oom", "CUDA OOM under the 26B's KV"
        )

    # One attempt: the exhausted path parks with the stable reason.
    stage = _stage(
        harness,
        registry,
        t0=CountingT0(),
        t1=oom,
        retry_policy=RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0),
    )
    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert summary.failed is True
    assert summary.counts["failed"] == 1
    assert summary.failures[0]["reason"] == "acquisition_failed:docling_cuda_oom"
    document = harness.documents.get_by_url("https://college.ac.in/oom.pdf")
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "acquisition_failed:docling_cuda_oom"
    assert harness.parse_repo.count() == 0  # nothing cached
    assert summary.outcomes[0]["outcome"] == "acquisition_failed"


def test_budget_refusal_is_recorded_and_does_not_fail_the_stage(tmp_path) -> None:
    """A document over its conversion budget is refused, not a stage failure.

    The refusal keeps the document's failure/retry record (parked at the last
    attempt with the stable reason), is counted by reason in the summary, and
    the run continues with the next document - only infrastructure failures
    fail the stage (drained8c: 2 refusals killed 3 green cycles).
    """
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/annual-report.pdf", content=_pdf("annual"))
    harness.add_pdf_document("https://college.ac.in/syllabus.pdf", content=_pdf("syllabus"))

    calls = {"n": 0}

    def t0(data: bytes):
        calls["n"] += 1
        if calls["n"] == 1:
            raise AcquisitionFailed(
                "acquisition_failed:acquisition_budget_exceeded",
                "document has 1052 pages; at 0.75s/page that is 789s > max_seconds 600s",
            )
        return t0_clean_doc()

    stage = _stage(
        harness,
        registry,
        t0=t0,
        t1=CountingT1(),
        retry_policy=RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0),
    )
    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert summary.failed is False
    assert summary.failures == []
    assert summary.counts["refused"] == 1
    assert summary.counts["refused:acquisition_budget_exceeded"] == 1
    assert summary.counts.get("failed", 0) == 0
    assert summary.counts["parsed"] == 1  # the second document still converted
    refused = [row for row in summary.outcomes if row["outcome"] == "refused"]
    assert len(refused) == 1
    assert refused[0]["reason"] == "acquisition_failed:acquisition_budget_exceeded"
    document = harness.documents.get_by_url("https://college.ac.in/annual-report.pdf")
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "acquisition_failed:acquisition_budget_exceeded"
    assert summary.counts["converted"] == 1  # only the second document
    assert all(not row.get("stored") for row in refused)  # nothing cached for it


def test_acquisition_failure_is_retried_before_parking(tmp_path) -> None:
    """A first ``AcquisitionFailed`` schedules a retry, it does not park.

    With two attempts allowed the document keeps its plan after the first
    failure (the queue honours the backoff), and only the second one parks it.
    """
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/oom.pdf")

    def oom(data: bytes):
        raise AcquisitionFailed(
            "acquisition_failed:docling_cuda_oom", "CUDA OOM under the 26B's KV"
        )

    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)
    stage = _stage(harness, registry, t0=CountingT0(), t1=oom, retry_policy=policy)
    document = harness.documents.get_by_url("https://college.ac.in/oom.pdf")

    stage.run(summary=_summary(), limit=5)
    document = harness.documents.get(document.id)
    assert document.plan_state == "linked"  # not parked yet
    assert document.plan_reason is None
    retry = harness.documents.get_retry(document.id, stage="acquire")
    assert retry is not None and retry.attempts == 1 and retry.max_attempts == 2

    stage.run(summary=_summary(), limit=5)  # backoff 0 ⇒ due immediately
    document = harness.documents.get(document.id)
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "acquisition_failed:docling_cuda_oom"
    retry = harness.documents.get_retry(document.id, stage="acquire")
    assert retry is not None and retry.attempts == 2


def _t3_doc() -> Any:
    """A T1-shaped parse the cache refuses for the human queue (T3)."""
    return replace(
        report_doc(),
        tier="T3",
        needs_review=True,
        review_reason="artifacts_unavailable_offline",
        review_detail="T2 artifacts missing under /models/t2; prefetch them first",
    )


def test_t3_refusal_parks_once_and_is_not_reselected(tmp_path) -> None:
    """A refused T3 parse is parked with its review reason, never retried.

    The cache refuses an incomplete parse, so acquire must not treat it as a
    success: the document leaves every queue with the specific reason (not a
    bare ``needs_review``) and its pages still count as converted work.
    """
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/scan.pdf")
    t1 = CountingT1(_t3_doc)
    stage = _stage(harness, registry, t1=t1)

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert t1.calls == 1
    assert harness.parse_repo.count() == 0  # nothing cached for a refusal
    document = harness.documents.get_by_url("https://college.ac.in/scan.pdf")
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "t3_needs_review:artifacts_unavailable_offline"
    outcome = summary.outcomes[-1]
    assert outcome["outcome"] == "needs_review"
    assert outcome["reasons"] == ["artifacts_unavailable_offline"]
    assert outcome["detail"] and "prefetch" in outcome["detail"]
    assert outcome["parked"] is True
    assert outcome["review"]["reasons"] == ["artifacts_unavailable_offline"]
    assert summary.counts["needs_review"] == 1
    assert summary.counts["needs_review_reason:artifacts_unavailable_offline"] == 1
    assert summary.counts.get("parsed", 0) == 0  # no usable parse was produced
    assert summary.counts["pages"] == 3  # the conversion cost is still counted

    # Parked once: the next run selects nothing and converts nothing.
    second = _summary()
    stage.run(summary=second, limit=5)
    assert t1.calls == 1
    assert second.counts["selected"] == 0
    assert harness.documents.get_by_url("https://college.ac.in/scan.pdf").plan_state == (
        "needs_review"
    )


def test_orchestrator_acquire_does_not_fail_when_every_document_is_parked(tmp_path) -> None:
    """A T3-only selection is a recorded document verdict, not a stage failure.

    The exit rule must not abort the chain because a scan needs a human: the
    pages were converted and the document is parked with its reason.
    """
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/scan.pdf")
    orchestrator = _orchestrator(harness, registry, StubPayloadRouter(registry))
    orchestrator.t1 = CountingT1(_t3_doc)

    summary = orchestrator.acquire(limit=5)

    assert summary.failed is False
    assert summary.counts["needs_review"] == 1
    assert summary.counts.get("parsed", 0) == 0
    document = harness.documents.get_by_url("https://college.ac.in/scan.pdf")
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "t3_needs_review:artifacts_unavailable_offline"


def test_t3_refusal_does_not_clear_the_retry_ledger(tmp_path) -> None:
    """A refusal is not a success: an existing acquire retry row survives it."""
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/scan.pdf")
    document = harness.documents.get_by_url("https://college.ac.in/scan.pdf")
    harness.documents.record_retry(
        document.id,
        stage="acquire",
        reason="acquisition_failed:docling_cuda_oom",
        max_attempts=3,
        backoff_s=0,
        max_backoff_s=0,
    )
    stage = _stage(harness, registry, t1=CountingT1(_t3_doc))

    stage.run(summary=_summary(), limit=5)

    retry = harness.documents.get_retry(document.id, stage="acquire")
    assert retry is not None and retry.attempts == 1


def test_successful_conversion_clears_the_retry_ledger(tmp_path) -> None:
    """A complete, stored parse settles the acquire retry row."""
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/report.pdf")
    document = harness.documents.get_by_url("https://college.ac.in/report.pdf")
    harness.documents.record_retry(
        document.id,
        stage="acquire",
        reason="acquisition_failed:docling_cuda_oom",
        max_attempts=3,
        backoff_s=0,
        max_backoff_s=0,
    )
    stage = _stage(harness, registry, t1=CountingT1())

    stage.run(summary=_summary(), limit=5)

    assert harness.documents.get_retry(document.id, stage="acquire") is None
    assert harness.parse_repo.count() == 1


def test_plan_reports_cache_status_without_touching_anything(tmp_path) -> None:
    registry = _registry()
    t1 = CountingT1()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/a.pdf")
    stage = _stage(harness, registry, t1=t1)

    items = stage.plan(limit=5)
    assert [item.cache_hit for item in items] == [False]
    assert items[0].pages is None  # pages unknown before conversion

    stage.run(summary=_summary(), limit=5)
    items = stage.plan(limit=5)
    assert [item.cache_hit for item in items] == [True]
    assert items[0].pages == 3  # known from the cached parse row


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_override_pins_fmd_docling_device(tmp_path, device, monkeypatch) -> None:
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/a.pdf")
    monkeypatch.delenv("FMD_DOCLING_DEVICE", raising=False)
    stage = _stage(harness, registry, device=device)

    import os

    from fmd.orchestrate.acquire import DEVICE_ENV

    stage.run(summary=_summary(), limit=5)
    assert os.environ.get(DEVICE_ENV) is None  # restored after the run
    assert summary_device(stage) == device


def summary_device(stage: AcquisitionStage) -> str:
    summary = _summary()
    stage.run(summary=summary, limit=5)
    assert summary.metadata["device"] == stage.device
    return stage.device


def test_empty_queue_reports_no_device_and_converts_nothing(tmp_path) -> None:
    """No work means no device: the request is reported separately, never as use."""
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    stage = _stage(harness, registry, device="cuda")

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert summary.counts["selected"] == 0
    assert summary.metadata["device"] == "none"
    assert summary.metadata["device_requested"] == "cuda"
    assert summary.metadata["execution_path"] == "no_conversion"
    assert summary.metadata["converter_devices"] == {}


def test_parse_cache_is_never_a_run_failure(tmp_path) -> None:
    """A broken parse repo degrades acquisition to live conversion; the parse
    is still produced, the reason is recorded, nothing crashes."""
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/a.pdf")
    harness.parse_repo.fail_put = True
    t1 = CountingT1()
    stage = _stage(harness, registry, t1=t1)

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert t1.calls == 1
    assert summary.counts["converted"] == 1
    assert summary.counts["parsed"] == 1
    assert summary.counts["cache_store_skipped"] == 1
    assert summary.failed is False
    # Not-caching is a quality-signal failure: the exact reason is preserved on
    # the outcome and counted, never discarded as a benign skip.
    outcome = summary.outcomes[-1]
    assert outcome["outcome"] == "converted" and outcome["stored"] is False
    record = outcome["not_cached"]
    assert record["reason"] == "store_refusal"
    assert record["tier"] == "T1"
    assert record["store_refusal"]
    assert summary.counts["not_cached:store_refusal"] == 1


def test_not_cached_reason_tier_uncached_without_a_t0_cache(tmp_path) -> None:
    """A T0 parse with no T0 cache configured is ``tier_uncached``, with the tier
    attached and never ``not_pdf``; the converter device is the CPU T0 used."""
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document(
        "https://college.ac.in/c.txt",
        content=b"plain text fee table",
        content_type="text/plain",
    )
    stage = _stage(harness, registry, t1=CountingT1(), device="cuda")

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert summary.counts["cache_store_skipped"] == 1
    outcome = summary.outcomes[-1]
    record = outcome["not_cached"]
    assert record["reason"] == "tier_uncached"
    assert record["tier"] == "T0"
    assert record["tier_uncached"] is True
    assert summary.counts["not_cached:tier_uncached"] == 1
    # The window requested CUDA, but a T0 parse is pure-Python CPU work.
    assert outcome["device"] == "cpu"
    assert summary.metadata["converter_devices"] == {"cpu": 1}


def test_quarantined_pages_are_recorded_and_the_parse_is_not_cached(tmp_path) -> None:
    """Quarantined parse: needs_review at conversion, counted, never cached.

    Conscious reversal of the former pinning test (W1-D option i): the guard
    flags a page-truncated parse ``needs_review``, so the stage parks it and
    the cache refuses it — a truncated document never replays flag-clean.
    The quarantine record still counts on every (re)conversion.
    """
    from fmd.acquire.guards import GuardTrip

    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/report.pdf")
    trip = GuardTrip(
        guard="page_truncated",
        measured=3,
        threshold=80,
        granularity="page",
        reason="page carries almost no kept text",
        page_no=2,
    )

    def quarantined_doc():
        return replace(
            report_doc(),
            anomalous_pages=(2,),
            anomaly_reasons=(trip.reason,),
            guard_trips=(trip,),
            needs_review=True,
        )

    t1 = CountingT1(doc_factory=quarantined_doc)
    stage = _stage(harness, registry, t1=t1)

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert summary.counts.get("cache_stores", 0) == 0
    assert summary.counts["cache_store_skipped"] == 1
    assert summary.counts["documents_with_quarantined_pages"] == 1
    assert summary.counts["pages_quarantined"] == 1
    assert summary.counts["quarantined_guard:page_truncated"] == 1
    assert summary.counts["needs_review"] == 1
    outcome = summary.outcomes[-1]
    assert outcome["outcome"] == "needs_review"
    assert outcome["stored"] is False
    assert outcome["quarantine"] == {
        "pages": [2],
        "count": 1,
        "total_pages": 3,
        "share": 0.3333,
        "by_guard": {"page_truncated": 1},
    }
    assert harness.parse_repo.count() == 0

    # Nothing was cached and the document is parked for review: a later run
    # neither reconverts nor replays it as a clean complete document.
    replay = _summary()
    stage.run(summary=replay, limit=5)
    assert t1.calls == 1
    assert replay.counts.get("cache_hits", 0) == 0
    assert harness.parse_repo.count() == 0


def test_image_only_pages_are_counted_and_carried_on_the_outcome(tmp_path) -> None:
    """Producer-side page loss surfaces in counts + outcome, live and replayed."""
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/report.pdf")

    def lossy_doc():
        return replace(report_doc(), image_only_pages=(2,))

    stage = _stage(harness, registry, t1=CountingT1(doc_factory=lossy_doc))

    summary = _summary()
    stage.run(summary=summary, limit=5)

    assert summary.counts["documents_with_image_only_pages"] == 1
    assert summary.counts["image_only_pages"] == 1
    assert summary.outcomes[-1]["image_only_pages"] == [2]

    # The stamp round-trips through the parse cache: a replay counts it too.
    replay = _summary()
    stage.run(summary=replay, limit=5)
    assert replay.counts["cache_hits"] == 1
    assert replay.counts["documents_with_image_only_pages"] == 1
    assert replay.outcomes[-1]["image_only_pages"] == [2]


def test_prefetch_failure_is_recorded(caplog) -> None:
    """A broken prefetch falls back to a live read, and says why."""
    import logging

    def broken(_sha: str) -> bytes:
        raise RuntimeError("store exploded")

    with caplog.at_level(logging.WARNING):
        assert AcquisitionStage._prefetched(broken, "abcdef1234567890") is None
    assert "prefetch read failed for snapshot abcdef123456" in caplog.text
    assert "store exploded" in caplog.text


def test_generic_store_failure_enters_retry_ledger_and_parks_at_bound(tmp_path) -> None:
    """Poison document (CR-13/ARCH-19): a generic conversion-path failure —
    here the snapshot store read explodes with a plain OSError — must enter
    the bounded acquire retry ledger and park at the bound, counted
    ``failed``. The old path recorded a bare abstention: no retry row, so
    the poison document was re-selected forever.
    """
    registry = _registry()
    harness = _harness(tmp_path, registry, RaisingRouter())
    harness.add_pdf_document("https://college.ac.in/poison.pdf")
    document = harness.documents.get_by_url("https://college.ac.in/poison.pdf")
    assert document is not None

    def exploding_get(sha256: str) -> bytes:
        raise OSError("disk on fire")

    harness.store.get = exploding_get  # type: ignore[method-assign]
    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)
    stage = _stage(harness, registry, retry_policy=policy)

    first = _summary()
    stage.run(summary=first, limit=5)
    assert first.counts.get("failed") == 1
    assert first.counts.get("abstained", 0) == 0
    assert first.outcomes[0]["outcome"] == "failed"
    retry = harness.documents.get_retry(document.id, stage="acquire")
    assert retry is not None and retry.attempts == 1

    second = _summary()
    stage.run(summary=second, limit=5)
    parked = harness.documents.get_by_url("https://college.ac.in/poison.pdf")
    assert parked is not None and parked.plan_state == "needs_review"
