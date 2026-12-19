"""Cross-domain crawl concurrency: politeness stays per domain, counts stay exact.

No network, no Postgres, no model: fake fetchers only. Each test names one
contract of the concurrent drain:

* distinct domains really overlap (a barrier would deadlock if they did not);
* one domain stays strictly serial and still pays the token-bucket delay;
* robots is enforced *before* any tier even when many domains run at once;
* a row is claimed durably before its fetch and never fetched twice;
* a crash's leftover claim is resumed, not lost;
* counters and application order do not depend on which host answers first.
"""

from __future__ import annotations

import hashlib
import threading
import time
from datetime import UTC, datetime
from typing import Any

from test_orchestrate_support import (
    FakeClock,
    MemoryDocuments,
    MemoryExtractions,
    MemorySnapshots,
    ProbeFetcher,
    make_frontier,
    response,
)

from fmd.fetch.ladder import FetchLadder
from fmd.fetch.politeness import PolitenessManager
from fmd.fetch.robots import RobotsCache
from fmd.fetch.types import FetchRequest, FetchResult
from fmd.frontier.queue import Frontier
from fmd.frontier.state import InMemoryDomainStateStore
from fmd.net.policy import fetch_policy_from_mapping, get_fetch_policy
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary
from fmd.store import SnapshotStore


class MemoryStore:
    """Minimal content-addressed store (put/path_for) for the crawl paths."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        self.blobs.setdefault(digest, data)
        return digest

    def path_for(self, digest: str) -> str:
        return f"memory://{digest}"


def _summary() -> RunSummary:
    return RunSummary(run_id="probe", stage="crawl", started_at=datetime.now(UTC))


def _crawler(
    frontier: Frontier,
    fetcher: Any,
    *,
    concurrency: int | None = None,
    documents: MemoryDocuments | None = None,
    store: Any = None,
) -> Crawler:
    documents = documents or MemoryDocuments()
    return Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=store if store is not None else MemoryStore(),
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _source: None,
        crawl_concurrency=concurrency,
    )


class DelayedFetcher(ProbeFetcher):
    """Probe fetcher whose per-URL delay reorders completions on purpose."""

    def __init__(self, delays: dict[str, float]) -> None:
        super().__init__()
        self.delays = delays

    def fetch(self, request: FetchRequest) -> FetchResult:
        time.sleep(self.delays.get(request.url, 0.0))
        return super().fetch(request)


def _enqueue(frontier: Frontier, urls: list[str]) -> None:
    for url in urls:
        frontier.enqueue(url)


# ------------------------------------------------------------------ concurrency


def test_distinct_domains_fetch_concurrently(tmp_path) -> None:
    frontier = make_frontier()
    urls = ["https://alpha.ac.in/a.txt", "https://beta.ac.in/b.txt"]
    _enqueue(frontier, urls)
    fetcher = ProbeFetcher(gate=threading.Barrier(2, timeout=5))
    crawler = _crawler(
        frontier, fetcher, concurrency=2, store=SnapshotStore(tmp_path / "snapshots")
    )
    summary = _summary()

    crawler.drain(summary=summary)

    # The barrier only passes when both domains are inside fetch together.
    assert fetcher.max_total == 2
    assert fetcher.max_running == {"alpha.ac.in": 1, "beta.ac.in": 1}
    assert summary.counts["stored"] == 2
    assert summary.metadata["drain"]["concurrency"]["peak_running"] == 2


def test_same_domain_is_serial_and_rate_limited() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    urls = [f"https://alpha.ac.in/{index}.txt" for index in range(3)]
    _enqueue(frontier, urls)
    politeness = PolitenessManager(clock=clock, random_fn=lambda: 0.0)
    sleeps: list[float] = []
    probe = ProbeFetcher()

    class PoliteFetcher:
        def fetch(self, request: FetchRequest) -> FetchResult:
            delay = politeness.note_request(request.url)
            sleeps.append(delay)
            time.sleep(0)  # the limiter's wait, without a real second
            return probe.fetch(request)

    crawler = _crawler(frontier, PoliteFetcher(), concurrency=3)
    summary = _summary()

    crawler.drain(summary=summary)

    # One fetch per domain at a time even with three workers...
    assert probe.max_running["alpha.ac.in"] == 1
    assert probe.max_total == 1
    assert summary.metadata["drain"]["concurrency"]["peak_running"] == 1
    # ...and the token bucket still delays the 2nd and 3rd request.
    assert sleeps == [0.0, 1.0, 1.0]


def test_robots_is_enforced_before_any_tier_under_concurrency(monkeypatch) -> None:
    clock = FakeClock()
    # drain() lists due rows with the wall clock; align it with the frontier's
    # fake clock so a robots-blocked row is deferred, not retried five times.
    monkeypatch.setattr("fmd.orchestrate.crawl.utc", clock.now)
    frontier = make_frontier(clock=clock)
    allowed = "https://beta.ac.in/public/page"
    disallowed = "https://alpha.ac.in/private/page"
    _enqueue(frontier, [allowed, disallowed])
    tiered: list[str] = []

    class TierSpy:
        name = "spy"

        def fetch(self, request: FetchRequest) -> FetchResult:
            tiered.append(request.url)
            return response(request.url, body=b"body")

    ladder = FetchLadder(
        fetchers=[TierSpy()],
        robots=RobotsCache(fetch=lambda _url: (200, "User-agent: *\nDisallow: /private")),
        politeness=PolitenessManager(clock=clock, random_fn=lambda: 0.0),
        clock=clock,
        sleeper=lambda _seconds: None,
    )
    crawler = _crawler(frontier, ladder, concurrency=2)
    summary = _summary()

    crawler.drain(summary=summary)

    # The disallowed URL never reached a tier; the allowed one did.
    assert tiered == [allowed]
    assert summary.counts["blocked_by_robots"] == 1


# ----------------------------------------------------------------- durable claim


def test_row_is_claimed_before_its_fetch_starts() -> None:
    frontier = make_frontier()
    url = "https://alpha.ac.in/one.txt"
    _enqueue(frontier, [url])
    observed: dict[str, Any] = {}

    class ClaimSpy:
        def fetch(self, request: FetchRequest) -> FetchResult:
            row = frontier.repo.get(request.url)
            observed["state"] = None if row is None else row.state
            return response(request.url, body=b"body")

    crawler = _crawler(frontier, ClaimSpy(), concurrency=1)
    crawler.drain(summary=_summary())

    assert observed["state"] == "in_progress"
    row = frontier.repo.get(url)
    assert row is not None and row.state == "done"


class DuplicatingRepo:
    """A frontier that lists every due row twice (a double-delivery bug)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def list_due(self, *args: Any, **kwargs: Any) -> list[Any]:
        rows = self._inner.list_due(*args, **kwargs)
        return [row for row in rows for _ in range(2)]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_a_claimed_row_is_never_fetched_twice() -> None:
    from fmd.frontier.queue import InMemoryCrawlStats, InMemoryFrontierRepo

    frontier = Frontier(
        DuplicatingRepo(InMemoryFrontierRepo()),
        stats=InMemoryCrawlStats(),
        domain_state=InMemoryDomainStateStore(),
        clock=FakeClock(),
    )
    url = "https://alpha.ac.in/one.txt"
    _enqueue(frontier, [url])
    fetcher = ProbeFetcher()
    crawler = _crawler(frontier, fetcher, concurrency=2)

    crawler.drain(summary=_summary())

    assert fetcher.calls == [url]


def test_in_progress_row_from_a_crash_is_resumed_not_lost() -> None:
    frontier = make_frontier()
    url = "https://alpha.ac.in/resume.txt"
    _enqueue(frontier, [url])
    # What a drain killed between claim and outcome leaves behind:
    frontier.repo.set_state(url, "in_progress")
    fetcher = ProbeFetcher()
    crawler = _crawler(frontier, fetcher, concurrency=2)
    summary = _summary()

    crawler.drain(summary=summary)

    assert summary.counts["recovered_in_progress"] == 1
    assert fetcher.calls == [url]
    row = frontier.repo.get(url)
    assert row is not None and row.state == "done"


# ------------------------------------------------------------------- exactness


def _drain_urls(
    tmp_path, delays: dict[str, float], urls: list[str]
) -> tuple[list[str], RunSummary]:
    frontier = make_frontier()
    _enqueue(frontier, urls)
    documents = MemoryDocuments()
    crawler = _crawler(
        frontier,
        DelayedFetcher(delays),
        concurrency=3,
        documents=documents,
        store=SnapshotStore(tmp_path / "snapshots"),
    )
    summary = _summary()
    crawler.drain(summary=summary)
    return list(documents.rows), summary


def test_counts_and_application_order_are_exact_under_concurrency(tmp_path) -> None:
    urls = [
        f"https://{domain}.ac.in/{index}.txt"
        for domain in ("alpha", "beta", "gamma")
        for index in range(2)
    ]
    # Opposite delays per run: completion order differs, results must not.
    fast_first, _ = _drain_urls(tmp_path, dict.fromkeys(urls, 0.0), urls)
    slow_first, summary = _drain_urls(
        tmp_path, {url: 0.03 if index % 2 else 0.0 for index, url in enumerate(urls)}, urls
    )

    assert fast_first == slow_first
    assert summary.counts["attempted"] == len(urls)
    assert summary.counts["fetched"] == len(urls)
    assert summary.counts["stored"] == len(urls)
    concurrency = summary.metadata["drain"]["concurrency"]
    assert concurrency["max_in_flight"] == 3
    assert concurrency["distinct_domains"] == 3
    assert set(summary.metadata["drain"]["attempted_by_source"]) == {""}


def test_crawl_concurrency_comes_from_the_registry() -> None:
    # The effective width is min(cap, distinct due domains); the cap is data.
    assert fetch_policy_from_mapping({"crawl": {"max_in_flight": 3}}).crawl_max_in_flight == 3
    assert fetch_policy_from_mapping({}).crawl_max_in_flight == 8
    assert get_fetch_policy().crawl_max_in_flight >= 1
