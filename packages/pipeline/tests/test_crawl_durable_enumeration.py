"""Durable, resumable crawl enumeration (migration 0023), offline.

The old planner collected every ref from an adapter before enqueuing any of
them: a killed 90-minute institution sweep persisted nothing. These tests pin
the streaming contract instead - refs reach the frontier as they are pulled,
the per-seed cursor resumes where the last cycle stopped, a kill keeps what was
already discovered, the fair-share allocation is unchanged, and re-enqueue is
idempotent.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest
from test_orchestrate import Harness, _ref
from test_orchestrate_support import FakeFetcher, FakeSource, frontier_rows, response


class StreamingAdapter:
    """A fake adapter with a per-seed index cursor, like the institution walk.

    It declares ``resume`` + ``checkpoint`` so the crawler treats it as
    durable: refs are yielded one at a time and the index is checkpointed after
    each yield. ``kill_at`` raises ``KeyboardInterrupt`` (a real kill is not an
    ``Exception``) after that many pulls; ``fail_at`` raises a normal error.
    """

    def __init__(
        self,
        refs: list[Any],
        *,
        kill_at: int | None = None,
        fail_at: int | None = None,
    ) -> None:
        self.refs = list(refs)
        self.kill_at = kill_at
        self.fail_at = fail_at
        self.pulled = 0
        self.resumed: list[dict[str, Any]] = []

    def fetch(self, *, domains: Any = None, resume: Any = None, checkpoint: Any = None):
        seed = (list(domains or ()) or ["stream://"])[0]
        state = dict((resume or {}).get(seed) or {})
        self.resumed.append(state)
        index = int(state.get("index", 0))
        while index < len(self.refs):
            if self.kill_at is not None and self.pulled >= self.kill_at:
                raise KeyboardInterrupt
            if self.fail_at is not None and self.pulled >= self.fail_at:
                raise RuntimeError("adapter exploded")
            ref = self.refs[index]
            index += 1
            self.pulled += 1
            yield ref
            if checkpoint is not None:
                checkpoint(seed, {"index": index, "done": index == len(self.refs)})


def _harness(tmp_path, registry, *, sources, adapters, urls, frontend_limit=100):
    return Harness(
        tmp_path,
        registry,
        sources=sources,
        adapters=adapters,
        fetcher=FakeFetcher(
            {
                url: response(url, body="body", headers={"content-type": "text/plain"})
                for url in urls
            }
        ),
        frontend_limit=frontend_limit,
    )


def test_refs_are_enqueued_before_the_adapter_is_exhausted(tmp_path, registry) -> None:
    urls = [f"https://college.ac.in/files/{index}.txt" for index in range(5)]
    seed = "https://college.ac.in/"
    source = FakeSource(id="fixture", seeds=[seed])
    adapter = StreamingAdapter([_ref(url) for url in urls])
    harness = _harness(
        tmp_path, registry, sources=[source], adapters={source.id: adapter}, urls=urls
    )

    summary = harness.orchestrator.crawl(limit=2)

    # Two budgeted refs were written even though the adapter still had more.
    assert adapter.pulled < len(urls)
    assert summary.counts["enqueued"] == 2
    assert len(frontier_rows(harness.frontier)) == 2
    cursor = harness.orchestrator.enumeration.get(source.id, seed)
    assert cursor is not None
    assert cursor.state == "in_progress"

    harness.orchestrator.crawl(limit=2)

    # The second call resumed from the cursor instead of starting over.
    assert adapter.resumed[-1]["index"] >= 1
    rows = frontier_rows(harness.frontier)
    assert len(rows) == len({row.url for row in rows})  # no duplicate rows
    assert len(rows) > 2


def test_mid_enumeration_kill_keeps_discovered_refs(tmp_path, registry) -> None:
    urls = [f"https://college.ac.in/files/{index}.txt" for index in range(5)]
    source = FakeSource(id="fixture")
    adapter = StreamingAdapter([_ref(url) for url in urls], kill_at=3)
    harness = _harness(
        tmp_path, registry, sources=[source], adapters={source.id: adapter}, urls=urls
    )

    with pytest.raises(KeyboardInterrupt):
        harness.orchestrator.crawl(limit=None)

    # The kill is not an Exception: three refs were already committed to the
    # frontier, so nothing discovered before the kill is lost.
    assert {row.url for row in frontier_rows(harness.frontier)} == set(urls[:3])


def test_streaming_keeps_max_min_fair_allocation(tmp_path, registry) -> None:
    bulk = FakeSource(id="bulk_regulator", adapter="ncahp", kind="regulator")
    small = FakeSource(id="small_registry", adapter="ugc", kind="inventory")
    bulk_urls = [f"https://bulk.example.ac.in/{index}.pdf" for index in range(20)]
    small_urls = [f"https://small.example.ac.in/{index}.json" for index in range(3)]
    adapters = {
        bulk.id: StreamingAdapter([_ref(url, source_id=bulk.id) for url in bulk_urls]),
        small.id: StreamingAdapter([_ref(url, source_id=small.id) for url in small_urls]),
    }

    harness = _harness(
        tmp_path,
        registry,
        sources=[bulk, small],
        adapters=adapters,
        urls=[*bulk_urls, *small_urls],
    )

    harness.orchestrator.crawl(limit=10)

    planned = Counter(row.source_id for row in frontier_rows(harness.frontier))
    # Same result the pre-streaming allocate_source_budget([20, 3], 10) gives:
    # the small source keeps all three, the bulk source gets the remainder.
    assert planned[small.id] == 3
    assert planned[bulk.id] == 7


def test_reenqueue_from_a_finished_cursor_is_idempotent(tmp_path, registry) -> None:
    urls = [f"https://college.ac.in/files/{index}.txt" for index in range(4)]
    source = FakeSource(id="fixture")
    adapter = StreamingAdapter([_ref(url) for url in urls])
    harness = _harness(
        tmp_path, registry, sources=[source], adapters={source.id: adapter}, urls=urls
    )

    harness.orchestrator.crawl(limit=10)
    assert len(frontier_rows(harness.frontier)) == len(urls)

    summary = harness.orchestrator.crawl(limit=10)

    # A done cursor restarts the walk (recrawl semantics), but the frontier
    # upsert by URL means the re-discovery adds no rows and buys no budget.
    assert len(frontier_rows(harness.frontier)) == len(urls)
    assert summary.counts["already_done"] == len(urls)
    assert summary.counts.get("planned", 0) == 0


@pytest.mark.parametrize(
    ("offers", "limit", "min_share"),
    [
        ([10, 10], 10, 1),
        ([100, 1], 50, 1),
        ([1, 9], 10, 1),
        ([100, 100, 100], 5, 1),
        ([7, 3], None, 1),
        ([5, 5], 5, 3),
        ([0, 4], 4, 1),
    ],
)
def test_online_allocation_matches_the_max_min_fair_reference(offers, limit, min_share) -> None:
    """Streaming cannot know the offers up front; its result must not differ.

    ``allocate_source_budget`` stays the reference implementation of the
    allocation (and its direct tests stay green); this pins that consuming the
    streams online - floor first, then water-filling rounds, exhausted sources
    releasing their share - lands on exactly the same per-source counts.
    """
    from datetime import UTC, datetime

    from test_orchestrate_support import FakeSource, make_frontier

    from fmd.orchestrate.crawl import Crawler, allocate_source_budget
    from fmd.orchestrate.ledger import RunSummary

    sources = [FakeSource(id=f"source_{index}") for index in range(len(offers))]
    adapters = {
        source.id: StreamingAdapter(
            [
                _ref(f"https://host{index}.example.ac.in/{item}.pdf", source_id=source.id)
                for item in range(count)
            ]
        )
        for index, (source, count) in enumerate(zip(sources, offers, strict=True))
    }
    crawler = Crawler(
        frontier=make_frontier(),
        fetcher=None,
        store=None,
        documents=None,
        snapshots=None,
        adapter_factory=lambda source: adapters[source.id],
        sources=sources,
    )
    summary = RunSummary(run_id="run", stage="crawl", started_at=datetime.now(UTC))

    crawler.plan(sources, summary=summary, limit=limit, min_share=min_share)

    counts = Counter(row.source_id for row in frontier_rows(crawler.frontier))
    assert [counts.get(source.id, 0) for source in sources] == allocate_source_budget(
        offers, limit, min_share=min_share
    )
