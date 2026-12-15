"""Durable, resumable crawl enumeration (migration 0023), offline.

The old planner collected every ref from an adapter before enqueuing any of
them: a killed 90-minute institution sweep persisted nothing. These tests pin
the streaming contract instead - refs reach the frontier as they are pulled,
the per-seed cursor resumes where the last cycle stopped, a kill keeps what was
already discovered, discovery is never truncated to the attempt budget, claim
attempts rotate across sources, and re-enqueue is idempotent.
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


def test_every_offered_ref_is_enqueued_beyond_the_attempt_limit(tmp_path, registry) -> None:
    urls = [f"https://college.ac.in/files/{index}.txt" for index in range(5)]
    seed = "https://college.ac.in/"
    source = FakeSource(id="fixture", seeds=[seed])
    adapter = StreamingAdapter([_ref(url) for url in urls])
    harness = _harness(
        tmp_path, registry, sources=[source], adapters={source.id: adapter}, urls=urls
    )

    summary = harness.orchestrator.crawl(limit=2)

    # The adapter was consumed to exhaustion: --limit bounds attempts, not
    # discovery. Two refs were attempted, all five are durable.
    assert adapter.pulled == len(urls)
    assert summary.counts["enqueued"] == len(urls)
    assert summary.counts["attempted"] == 2
    assert {row.url for row in frontier_rows(harness.frontier)} == set(urls)
    cursor = harness.orchestrator.enumeration.get(source.id, seed)
    assert cursor is not None
    assert cursor.state == "done"

    second = harness.orchestrator.crawl(limit=2)

    # The next cycle attempts the refs the first one deferred; re-enqueue is
    # idempotent, so the frontier still has one row per URL.
    assert second.counts["attempted"] == 2
    rows = frontier_rows(harness.frontier)
    assert len(rows) == len({row.url for row in rows}) == len(urls)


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


def test_full_discovery_then_attempts_rotate_across_sources(tmp_path, registry) -> None:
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

    summary = harness.orchestrator.crawl(limit=10)

    rows = Counter(row.source_id for row in frontier_rows(harness.frontier))
    # Every ref from both streams is persisted...
    assert rows[small.id] == 3
    assert rows[bulk.id] == 20
    # ...and only the attempt budget is shared: the small source is exhausted
    # first, then the bulk source fills the remainder.
    attempts = summary.metadata["drain"]["attempted_by_source"]
    assert attempts[small.id] == 3
    assert attempts[bulk.id] == 7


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
