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
from fmd.orchestrate.crawl import CRAWL_PAGE_MIN, Crawler
from fmd.orchestrate.ledger import MAX_RETAINED_OUTCOMES, RunSummary
from fmd.store import SnapshotStore


class MemoryStore:
    """Minimal content-addressed store (put/path_for) for the crawl paths."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        self.blobs.setdefault(digest, data)
        return digest

    def get(self, digest: str) -> bytes:
        return self.blobs[digest]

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
        # These contracts pin round-robin cross-domain width; the production
        # default is depth-first single-domain exhaustion (2027-01-02 ruling).
        domain_exhaustion=False,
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
    # What a drain killed between claim and outcome leaves behind. Lease
    # semantics (ARCH-18): recovery requeues only claims untouched past the
    # registry lease, so the crash residue is backdated beyond it — a fresh
    # claim belongs to a live drain and must not be stolen.
    frontier.repo.set_state(url, "in_progress")
    from datetime import timedelta

    stale = frontier.repo.get(url).model_copy(  # type: ignore[union-attr]
        update={"updated_at": frontier.clock.now() - timedelta(hours=1)}
    )
    frontier.repo._items[url] = stale  # InMemoryFrontierRepo test double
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


# ----------------------------------------------------------- bounded backlog


class ListingSpy:
    """Frontier repo wrapper recording every due-page request.

    The drain must stream the frontier: each request is bounded, and the next
    page is only read after the previous one was claimed. The spy proves both
    from the outside - the limits it was asked with and the rows returned.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[dict[str, Any]] = []

    def list_due(self, *args: Any, **kwargs: Any) -> list[Any]:
        rows = self._inner.list_due(*args, **kwargs)
        self.calls.append(
            {
                "limit": args[1] if len(args) > 1 else kwargs.get("limit"),
                "rows": len(rows),
                "excluded_domains": len(kwargs.get("exclude_domains") or ()),
            }
        )
        return rows

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _spied(frontier: Frontier) -> ListingSpy:
    spy = ListingSpy(frontier.repo)
    frontier.repo = spy
    return spy


def test_the_frontier_is_streamed_in_bounded_pages() -> None:
    """A big due backlog is never materialised: pages are bounded and claimed.

    Every page goes out with a fixed small limit (never the backlog size), and
    each URL is fetched exactly once: the durable claim is the cursor between
    pages.
    """
    frontier = make_frontier()
    urls = [f"https://d{index % 24}.ac.in/{index}.txt" for index in range(240)]
    _enqueue(frontier, urls)
    spy = _spied(frontier)
    fetcher = ProbeFetcher()
    crawler = _crawler(frontier, fetcher, concurrency=2)
    summary = _summary()

    crawler.drain(summary=summary)

    assert summary.counts["attempted"] == 240
    # Every fetched ref reached an outcome (some bodies are near-duplicates).
    assert summary.counts.get("stored", 0) + summary.counts.get("deduped", 0) == 240
    assert len(fetcher.calls) == 240
    assert len(set(fetcher.calls)) == 240  # no URL fetched twice
    assert len(spy.calls) > 1  # more than one page was read
    assert max(call["limit"] for call in spy.calls) <= CRAWL_PAGE_MIN
    assert max(call["rows"] for call in spy.calls) <= CRAWL_PAGE_MIN


def test_one_domain_backlog_does_not_grow_the_listing() -> None:
    """A domain with a hundred due rows stays a bounded page, not a pending pile.

    The busy domain is excluded in the query instead of being re-listed and
    buffered: one page per refill, and no URL is fetched twice.
    """
    frontier = make_frontier()
    urls = [f"https://alpha.ac.in/{index}.txt" for index in range(100)]
    _enqueue(frontier, urls)
    spy = _spied(frontier)
    fetcher = ProbeFetcher()
    crawler = _crawler(frontier, fetcher, concurrency=2)
    summary = _summary()

    crawler.drain(summary=summary)

    assert summary.counts["attempted"] == 100
    assert len(set(fetcher.calls)) == 100
    pages = 100 // CRAWL_PAGE_MIN + 1
    # One page per refill (plus the final empty probe), never one per fetch.
    assert len(spy.calls) <= 2 * pages + 1


def test_the_submit_window_is_a_multiple_of_the_fetch_width() -> None:
    """Submissions run ahead of ordered application by the registry multiple.

    Bodies are disk-backed, so the retained buffer is metadata only: the
    window is ``submit_window_multiple * max_in_flight`` (decision record
    in config/acquire.yaml), recorded in the drain concurrency metadata.
    """
    frontier = make_frontier()
    urls = [f"https://d{index}.ac.in/{index}.txt" for index in range(6)]
    _enqueue(frontier, urls)
    crawler = _crawler(frontier, ProbeFetcher(), concurrency=3)
    summary = _summary()

    crawler.drain(summary=summary)

    concurrency = summary.metadata["drain"]["concurrency"]
    assert concurrency["max_in_flight"] == 3
    assert concurrency["submit_window_multiple"] == 4
    assert concurrency["submit_window"] == 12
    assert concurrency["peak_submitted"] <= 12
    assert concurrency["peak_running"] <= 3
    # The multiple is registry data, like the width itself.
    assert (
        fetch_policy_from_mapping(
            {"crawl": {"submit_window_multiple": 3}}
        ).crawl_submit_window_multiple
        == 3
    )
    assert fetch_policy_from_mapping({}).crawl_submit_window_multiple == 4


def test_worker_diskbacks_body_future_carries_no_bytes(tmp_path) -> None:
    """The completed-fetch payload handed to application holds no body."""
    frontier = make_frontier()
    url = "https://alpha.ac.in/big.txt"
    _enqueue(frontier, [url])
    store = SnapshotStore(tmp_path / "snapshots")
    body = b"x" * 4096

    class BigFetcher:
        def fetch(self, request: FetchRequest) -> FetchResult:
            return response(request.url, body=body)

    crawler = _crawler(frontier, BigFetcher(), concurrency=1, store=store)
    completed = crawler._fetch_probed(FetchRequest(url=url))

    assert completed.result.body == b""
    assert completed.bytes_len == len(body)
    assert completed.sha256 == hashlib.sha256(body).hexdigest()
    assert store.get(completed.sha256) == body


def test_later_fetches_keep_completing_during_a_head_of_line_drip(tmp_path) -> None:
    """A blocked head cannot starve the pool: later fetches submit + complete.

    The head fetch blocks on an event; with workers=2 and the default
    submit multiple (window 8), the second worker churns the queued
    fetches behind it. Progress lines (emitted at fetch completion) for
    later URLs must appear while the head is still blocked, and the final
    applied order must be exactly submission order.
    """
    frontier = make_frontier()
    urls = [f"https://d{index}.ac.in/{index}.txt" for index in range(10)]
    head = urls[0]
    _enqueue(frontier, urls)
    release = threading.Event()
    head_done = threading.Event()

    class DripHead:
        def fetch(self, request: FetchRequest) -> FetchResult:
            if request.url == head:
                release.wait(timeout=10)
                head_done.set()
            time.sleep(0.01)
            return response(
                request.url, body=f"body {request.url}", headers={"content-type": "text/plain"}
            )

    progress: list[str] = []
    documents = MemoryDocuments()
    crawler = Crawler(
        frontier=frontier,
        fetcher=DripHead(),
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _source: None,
        crawl_concurrency=2,
        domain_exhaustion=False,  # cross-domain head-of-line contract
        progress_sink=progress.append,
    )
    summary = _summary()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            crawler.drain(summary=summary)
        except BaseException as exc:  # pragma: no cover - failure surface
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        later_completed = []
        while time.monotonic() < deadline:
            later_completed = [
                line for line in progress if '"fetch_completed"' in line and head not in line
            ]
            if len(later_completed) >= 6:
                break
            time.sleep(0.02)
        # The drip is real: at least six later fetches completed (and
        # emitted completion progress) while the head was still blocked.
        assert len(later_completed) >= 6
        assert not head_done.is_set()
    finally:
        release.set()
        thread.join(timeout=10)

    assert errors == []
    assert not thread.is_alive()
    assert summary.counts["attempted"] == len(urls)
    assert summary.counts["fetched"] == len(urls)
    # Deterministic application: document rows appear in submission order,
    # exactly as a serial drain would have applied them.
    assert list(documents.rows) == urls


def test_outcome_detail_is_bounded_while_counts_stay_exact(monkeypatch) -> None:
    """Thousands of per-ref outcomes become a bounded sample + exact totals.

    The counters are the record; the detail list is review material and must
    not retain one dict per ref for the whole cycle. The truncation marker says
    exactly what was dropped and of which kind.
    """

    class ServerErrorFetcher:
        def fetch(self, request: FetchRequest) -> FetchResult:
            return response(request.url, status=500)

    clock = FakeClock()
    monkeypatch.setattr("fmd.orchestrate.crawl.utc", clock.now)
    total = MAX_RETAINED_OUTCOMES + 200
    frontier = make_frontier(clock=clock)
    _enqueue(frontier, [f"https://d{index % 12}.ac.in/{index}.txt" for index in range(total)])
    crawler = _crawler(frontier, ServerErrorFetcher(), concurrency=4)
    summary = _summary()

    crawler.drain(summary=summary)

    assert summary.counts["attempted"] == total
    assert summary.counts["failed"] == total
    assert len(summary.outcomes) == MAX_RETAINED_OUTCOMES
    marker = summary.as_dict()["metadata"]["detail_bounded"]["outcomes"]
    assert marker["total"] == total
    assert marker["dropped"] == total - MAX_RETAINED_OUTCOMES
    assert marker["by_kind"]["failed:http_500"] == total
