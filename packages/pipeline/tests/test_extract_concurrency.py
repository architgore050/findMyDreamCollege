"""Concurrent extraction in the Extractor: bounded pool, ordering, isolation.

Offline: the "pipeline" is a fake whose ``run_batch`` records overlap; no
model, no network, no Docling, no database.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from fmd.orchestrate.extract import Extractor
from fmd.orchestrate.ledger import RunSummary, utcnow


class _PoolProbe:
    """Fake ExtractPipeline recording concurrency and returning one result."""

    def __init__(
        self,
        *,
        delay: float | dict[int, float] = 0.0,
        fail_for: set[int] | None = None,
        barrier: threading.Barrier | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.delay = delay
        self.fail_for = fail_for or set()
        self.barrier = barrier
        self.in_flight = 0
        self.max_in_flight = 0
        self.calls: list[int] = []

    def run_batch(self, targets):
        target = targets[0]
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.calls.append(target.snapshot_id)
        try:
            if self.barrier is not None:
                self.barrier.wait()
            delay = self.delay
            if isinstance(delay, dict):
                delay = delay.get(target.snapshot_id, 0.0)
            if delay:
                time.sleep(delay)
            if target.snapshot_id in self.fail_for:
                raise RuntimeError("simulated extraction failure")
            return [
                SimpleNamespace(
                    skipped=False,
                    extraction_id=target.snapshot_id,
                    claims=[],
                    rejections=[],
                    acquire=None,
                    chunking=None,
                )
            ]
        finally:
            with self.lock:
                self.in_flight -= 1


class _Documents:
    def __init__(self, snapshot_ids: list[int], *, family: str = "placement_report") -> None:
        self.rows = {
            snapshot_id: SimpleNamespace(
                id=snapshot_id,
                url=f"https://college.ac.in/{snapshot_id}.pdf",
                extraction_family=family,
                entity_id=42,
                plan_state="linked",
            )
            for snapshot_id in snapshot_ids
        }

    def get(self, document_id: int):
        return self.rows.get(document_id)


def _snapshots(count: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(id=index, document_id=index) for index in range(1, count + 1)]


def _run(pipeline: _PoolProbe, *, count: int, concurrency: int) -> RunSummary:
    extractor = Extractor(
        snapshots=None,
        documents=_Documents(list(range(1, count + 1))),
        extractions=None,
        claims=None,
        entities=None,
        store=None,
        router=None,
        pipeline_factory=lambda _cls: pipeline,
        verify=False,
        concurrency=concurrency,
    )
    summary = RunSummary(run_id="t", stage="extract", started_at=utcnow())
    extractor.run(summary=summary, selected=_snapshots(count), count_unplanned=False)
    return summary


def test_documents_run_concurrently_in_the_bounded_pool() -> None:
    """A barrier of two only opens when two documents are in flight at once."""
    barrier = threading.Barrier(2, timeout=5)
    pipeline = _PoolProbe(barrier=barrier)

    summary = _run(pipeline, count=2, concurrency=2)

    assert pipeline.max_in_flight == 2
    assert summary.counts["extracted"] == 2


def test_pool_never_exceeds_the_configured_concurrency() -> None:
    pipeline = _PoolProbe(delay=0.02)

    summary = _run(pipeline, count=6, concurrency=2)

    assert pipeline.max_in_flight == 2
    assert summary.counts["extracted"] == 6


def test_serial_default_runs_one_document_at_a_time() -> None:
    pipeline = _PoolProbe(delay=0.005)

    _run(pipeline, count=3, concurrency=1)

    assert pipeline.max_in_flight == 1


def test_outcomes_stay_in_queue_order_whatever_finishes_first() -> None:
    """Document 1 is the slowest; its outcome must still be recorded first."""
    pipeline = _PoolProbe(delay={1: 0.06, 2: 0.001, 3: 0.03})

    summary = _run(pipeline, count=3, concurrency=3)

    extracted = [row for row in summary.outcomes if row["outcome"] == "extracted"]
    assert [row["extraction_id"] for row in extracted] == [1, 2, 3]


def test_one_failing_document_is_isolated_from_the_rest() -> None:
    pipeline = _PoolProbe(fail_for={2})

    summary = _run(pipeline, count=3, concurrency=3)

    outcomes = [(row["snapshot_id"], row["outcome"]) for row in summary.outcomes]
    assert outcomes == [(1, "extracted"), (2, "abstained"), (3, "extracted")]
    assert summary.counts["extracted"] == 2
    assert summary.counts["abstained"] == 1
    assert summary.failed is False


def test_every_document_failing_does_not_raise() -> None:
    """Pool errors are per-document: the run records abstentions and returns."""
    pipeline = _PoolProbe(fail_for={1, 2})

    summary = _run(pipeline, count=2, concurrency=2)

    assert summary.counts["abstained"] == 2
    assert summary.counts.get("extracted", 0) == 0
