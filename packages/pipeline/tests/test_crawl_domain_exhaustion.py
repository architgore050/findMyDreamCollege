"""Depth-first domain exhaustion (owner ruling 2027-01-02).

Exhaust ONE registrable domain completely before opening the next distinct
domain, capped at ``web_politeness.crawl.max_domains_per_run`` distinct domains
per run. 1 rps/domain is politeness (invariant 9), NOT a throughput bar: the
medium-run scale is the number of exhausted domains, so a single college's
relevant pages are all captured for downstream completeness testing.

Every contract here fails on the round-robin code at ``eab86ac``: that code
admitted 8-10 domains at once (125 rows/domain) and exhausted none of them.
The tests run against both Postgres and in-memory frontier repos so census,
domain selection and drain outcomes have parity.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from test_orchestrate import Harness
from test_orchestrate_support import (
    FakeFetcher,
    FakeSource,
    MemoryDocuments,
    MemoryExtractions,
    MemorySnapshots,
    ProbeFetcher,
    frontier_rows,
    response,
)

from fmd.db import Database, run_migrations
from fmd.db.repositories import CrawlFrontierRepo, FrontierRecord, FrontierUpsert
from fmd.discover.base import DocumentRef
from fmd.fetch.politeness import registrable_domain
from fmd.fetch.types import FetchRequest, FetchResult
from fmd.frontier.queue import (
    Frontier,
    InMemoryCrawlStats,
    InMemoryDomainStateStore,
    InMemoryFrontierRepo,
    PostgresCrawlStats,
)
from fmd.frontier.state import PostgresDomainStateStore
from fmd.net.policy import fetch_policy_from_mapping, get_fetch_policy
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary
from fmd.store import SnapshotStore


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema; never writes to a shared verification database."""
    schema = "test_exhaust_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=3)
    run_migrations(database)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


class Clock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 1, 1, 8, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now


def _frontier(store: str, database: Any = None) -> Frontier:
    clock = Clock()
    if store == "memory":
        return Frontier(
            InMemoryFrontierRepo(),
            stats=InMemoryCrawlStats(),
            domain_state=InMemoryDomainStateStore(),
            clock=clock,
        )
    assert database is not None
    return Frontier(
        CrawlFrontierRepo(database),
        stats=PostgresCrawlStats(database),
        domain_state=PostgresDomainStateStore(database),
        clock=clock,
    )


def _urls(domain: str, count: int) -> list[str]:
    return [f"https://{domain}/files/{index}.txt" for index in range(count)]


def _enqueue_many(frontier: Frontier, urls: list[str], *, priority: int = 0) -> None:
    for url in urls:
        frontier.enqueue(url, priority=priority)


def _rows(frontier: Frontier) -> list[FrontierRecord]:
    items = getattr(frontier.repo, "_items", None)
    if items is not None:
        return list(items.values())
    # Far-future `at` includes queued rows parked on a cooldown stamp.
    return frontier.repo.list_due(
        datetime.now(UTC) + timedelta(days=365), 100_000, exclude_domains=()
    )


def _queued_by_domain(frontier: Frontier) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in _rows(frontier):
        if row.state == "queued":
            counts[row.domain] = counts.get(row.domain, 0) + 1
    return counts


def _crawler(
    tmp_path: Any,
    frontier: Frontier,
    fetcher: Any,
    *,
    cap: int,
    sources: tuple[FakeSource, ...] = (),
    exhaustion: bool = True,
    admission_bound: int | None = None,
    concurrency: int = 8,
) -> Crawler:
    documents = MemoryDocuments()
    return Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _source: None,
        sources=sources,
        crawl_concurrency=concurrency,
        domain_exhaustion=exhaustion,
        max_domains_per_run=cap,
        admission_max_queued=admission_bound,
    )


def _summary() -> RunSummary:
    return RunSummary(run_id="exhaust-probe", stage="crawl", started_at=datetime.now(UTC))


class RecordingFetcher(ProbeFetcher):
    """Probe fetcher with ordered call log and optional per-URL overrides."""

    def __init__(self, overrides: dict[str, FetchResult] | None = None) -> None:
        super().__init__()
        self.overrides = overrides or {}

    def fetch(self, request: FetchRequest) -> FetchResult:
        override = self.overrides.get(request.url)
        if override is not None:
            domain = registrable_domain(request.url)
            with self._lock:
                self.calls.append(request.url)
                self.running[domain] = self.running.get(domain, 0) + 1
                self.max_running[domain] = max(
                    self.max_running.get(domain, 0), self.running[domain]
                )
                self._total += 1
                self.max_total = max(self.max_total, self._total)
            try:
                return override
            finally:
                with self._lock:
                    self.running[domain] -= 1
                    self._total -= 1
        return super().fetch(request)


def _ok_fetcher(
    urls: list[str], overrides: dict[str, FetchResult] | None = None
) -> RecordingFetcher:
    return RecordingFetcher(
        {
            **{
                url: response(
                    url,
                    body=hashlib.sha256(url.encode()).hexdigest() * 3,
                    headers={"content-type": "text/plain"},
                )
                for url in urls
            },
            **(overrides or {}),
        }
    )


def _seed_three_domains(frontier: Frontier, per_domain: int = 50) -> dict[str, list[str]]:
    domains = ("alpha.ac.in", "beta.ac.in", "gamma.ac.in")
    seeded = {domain: _urls(domain, per_domain) for domain in domains}
    for urls in seeded.values():
        _enqueue_many(frontier, urls)
    return seeded


# --------------------------------------------------------------------- core ruling


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_cap_one_exhausts_all_50_of_domain_a_before_b_or_c(
    tmp_path, isolated_database, store: str
) -> None:
    """With three domains × 50 due refs and cap=1, A is exhausted and B/C untouched."""
    frontier = _frontier(store, isolated_database)
    seeded = _seed_three_domains(frontier, 50)
    alpha = seeded["alpha.ac.in"]
    fetcher = _ok_fetcher([url for urls in seeded.values() for url in urls])
    crawler = _crawler(tmp_path, frontier, fetcher, cap=1)
    summary = _summary()

    crawler.drain(summary=summary)

    # All 50 of the first domain were attempted before a single B/C request.
    assert sorted(fetcher.calls) == sorted(alpha)
    assert summary.counts["attempted"] == 50
    assert summary.counts["stored"] == 50
    assert summary.counts["domain_exhaustion"] == 1
    assert _queued_by_domain(frontier) == {"beta.ac.in": 50, "gamma.ac.in": 50}
    exhausted = summary.metadata["domain_exhaustion"]
    assert exhausted["enabled"] is True
    assert exhausted["active_domain"] is None
    assert exhausted["domains_exhausted"] == 1
    assert exhausted["domains_remaining"] == 2
    assert exhausted["domain_cap"] == 1
    assert exhausted["active_domain_deferred_by_cap"] == 0
    assert exhausted["exhausted_domains"] == ["alpha.ac.in"]
    assert exhausted["domains_remaining_by_domain"] == {"beta.ac.in": 50, "gamma.ac.in": 50}
    assert exhausted["per_domain"]["alpha.ac.in"] == {
        "due": 50,
        "attempted": 50,
        "stored": 50,
        "failed": 0,
        "cooldown": 0,
        "deferred_by_cap": 0,
        "status": "exhausted",
    }
    assert summary.metadata["drain"]["concurrency"]["peak_running"] == 1


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_cap_two_exhausts_a_and_b_and_leaves_c_untouched(
    tmp_path, isolated_database, store: str
) -> None:
    frontier = _frontier(store, isolated_database)
    seeded = _seed_three_domains(frontier, 50)
    fetcher = _ok_fetcher([url for urls in seeded.values() for url in urls])
    crawler = _crawler(tmp_path, frontier, fetcher, cap=2)
    summary = _summary()

    crawler.drain(summary=summary)

    assert sorted(fetcher.calls) == sorted([*seeded["alpha.ac.in"], *seeded["beta.ac.in"]])
    assert summary.counts["attempted"] == 100
    assert summary.counts["domain_exhaustion"] == 2
    assert _queued_by_domain(frontier) == {"gamma.ac.in": 50}
    exhausted = summary.metadata["domain_exhaustion"]
    assert exhausted["domains_exhausted"] == 2
    assert exhausted["domains_remaining"] == 1
    assert exhausted["domain_cap"] == 2
    assert exhausted["exhausted_domains"] == ["alpha.ac.in", "beta.ac.in"]
    assert exhausted["domains_remaining_by_domain"] == {"gamma.ac.in": 50}
    assert exhausted["active_domain"] is None


def test_domain_order_is_deterministic_by_evidence_and_source_priority(tmp_path) -> None:
    """Evidence priority first, then source order, then richness, then domain name."""
    frontier = _frontier("memory")
    sources = (
        FakeSource(id="src_primary"),
        FakeSource(id="src_secondary"),
    )
    high = _urls("high.ac.in", 5)
    rich = _urls("rich.ac.in", 40)
    low = _urls("low.ac.in", 10)
    secondary = _urls("secondary.ac.in", 40)
    # Priority comes from the registry URL-priority tokens (admission/fee/mlt)
    # plus the adapter/document priority stamped at enqueue.
    for url in high:
        frontier.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain="high.ac.in",
                source_id="src_primary",
                priority=20,
                state="queued",
                next_allowed_at=frontier.clock.now(),
            )
        )
    for domain, urls in (("rich.ac.in", rich), ("low.ac.in", low)):
        for url in urls:
            frontier.repo.enqueue(
                FrontierUpsert(
                    url=url,
                    domain=domain,
                    source_id="src_primary",
                    state="queued",
                    next_allowed_at=frontier.clock.now(),
                )
            )
    for url in secondary:
        frontier.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain="secondary.ac.in",
                source_id="src_secondary",
                state="queued",
                next_allowed_at=frontier.clock.now(),
            )
        )
    crawler = _crawler(tmp_path, frontier, RecordingFetcher(), cap=0, sources=sources)
    assert [c.domain for c in crawler.select_due_domains()] == [
        "high.ac.in",
        "rich.ac.in",
        "low.ac.in",
        "secondary.ac.in",
    ]
    # Source priority wins over richness when evidence priority ties.
    sources_swapped = (FakeSource(id="src_secondary"), FakeSource(id="src_primary"))
    crawler_swapped = _crawler(
        tmp_path, frontier, RecordingFetcher(), cap=0, sources=sources_swapped
    )
    assert [c.domain for c in crawler_swapped.select_due_domains()] == [
        "high.ac.in",
        "secondary.ac.in",
        "rich.ac.in",
        "low.ac.in",
    ]


def test_census_and_selection_parity_memory_vs_pg(tmp_path, isolated_database) -> None:
    """The same rows select the same domains in the same order on PG/memory."""
    mem = _frontier("memory")
    pg = _frontier("pg", isolated_database)
    sources = (FakeSource(id="src_a"), FakeSource(id="src_b"))
    specs = [
        ("https://alpha.ac.in/a1.txt", "alpha.ac.in", "src_a", 20),
        ("https://alpha.ac.in/a2.txt", "alpha.ac.in", "src_a", 0),
        ("https://beta.ac.in/b1.txt", "beta.ac.in", "src_b", 20),
        ("https://beta.ac.in/b2.txt", "beta.ac.in", "src_b", 0),
        ("https://beta.ac.in/b3.txt", "beta.ac.in", "src_b", 0),
        ("https://gamma.ac.in/g1.txt", "gamma.ac.in", "src_a", 0),
    ]
    for frontier in (mem, pg):
        for url, domain, source_id, priority in specs:
            frontier.repo.enqueue(
                FrontierUpsert(
                    url=url,
                    domain=domain,
                    source_id=source_id,
                    priority=priority,
                    state="queued",
                    next_allowed_at=frontier.clock.now(),
                )
            )
    mem_crawler = _crawler(tmp_path, mem, RecordingFetcher(), cap=0, sources=sources)
    pg_crawler = _crawler(tmp_path, pg, RecordingFetcher(), cap=0, sources=sources)
    assert mem.repo.due_domain_census(mem.clock.now()) == pg.repo.due_domain_census(pg.clock.now())
    assert [
        (c.domain, c.due, c.max_priority, c.sum_priority, c.source_ids)
        for c in mem_crawler.select_due_domains()
    ] == [
        (c.domain, c.due, c.max_priority, c.sum_priority, c.source_ids)
        for c in pg_crawler.select_due_domains()
    ]


# --------------------------------------------------- >125 active domain + admission


def test_active_domain_exhausts_more_than_125_refs_despite_per_domain_cap(
    tmp_path, registry
) -> None:
    """Discovery of 200 refs on one active domain is not throttled at 125.

    At W_eff=1 (depth-first) the per-domain reservation ceil(1000/1)=1000 is
    inert; only the total 1000 depth bound applies, with high-priority
    admission_over_cap semantics preserved.
    """
    alpha = _urls("alpha.ac.in", 200)
    beta = _urls("beta.ac.in", 20)
    urls = [*alpha, *beta]
    source = FakeSource(id="fixture")

    class ListAdapter:
        def fetch(self):
            return [DocumentRef(url=url, source_id="fixture") for url in urls]

    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: ListAdapter()},
        fetcher=FakeFetcher(
            {
                url: response(
                    url,
                    body=hashlib.sha256(url.encode()).hexdigest() * 3,
                    headers={"content-type": "text/plain"},
                )
                for url in urls
            }
        ),
    )
    harness.orchestrator.crawl_max_domains_per_run = 2
    summary = harness.orchestrator.crawl(limit=300)

    assert summary.metadata["admission_per_domain_cap"] == 0
    assert summary.counts.get("deferred_by_cap", 0) == 0
    assert summary.counts["attempted"] == 220
    assert summary.counts["stored"] == 220
    assert summary.counts["domain_exhaustion"] == 2
    assert [row.url for row in frontier_rows(harness.frontier) if row.domain == "alpha.ac.in"] != []
    exhausted = summary.metadata["domain_exhaustion"]
    assert exhausted["domains_exhausted"] == 2
    assert exhausted["domains_remaining"] == 0
    assert exhausted["per_domain"]["alpha.ac.in"]["due"] == 200
    assert exhausted["per_domain"]["alpha.ac.in"]["attempted"] == 200
    assert exhausted["per_domain"]["alpha.ac.in"]["status"] == "exhausted"


def test_active_domain_beyond_125_prequeued_refs_all_attempted(tmp_path) -> None:
    frontier = _frontier("memory")
    alpha = _urls("alpha.ac.in", 260)
    _enqueue_many(frontier, alpha)
    fetcher = _ok_fetcher(alpha)
    crawler = _crawler(tmp_path, frontier, fetcher, cap=1)
    summary = _summary()

    crawler.drain(summary=summary)

    assert sorted(fetcher.calls) == sorted(alpha)
    assert summary.counts["attempted"] == 260
    assert summary.metadata["domain_exhaustion"]["per_domain"]["alpha.ac.in"]["attempted"] == 260
    assert len(_queued_by_domain(frontier)) == 0


def test_depth_bound_and_high_priority_over_cap_preserved(tmp_path, registry) -> None:
    """The total depth bound still applies; high-priority refs cross it."""
    frontier = _frontier("memory")
    neutral = _urls("alpha.ac.in", 1002)
    _enqueue_many(frontier, neutral)
    high = "https://alpha.ac.in/admission.txt"
    source = FakeSource(id="fixture")

    class ListAdapter:
        def fetch(self):
            return [DocumentRef(url=url, source_id="fixture") for url in [*neutral, high]]

    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: ListAdapter()},
        fetcher=FakeFetcher(
            {
                url: response(url, body=f"body {url}", headers={"content-type": "text/plain"})
                for url in [*neutral, high]
            }
        ),
    )
    harness.orchestrator.crawl_admission_max_queued = 100
    harness.orchestrator.crawl_max_domains_per_run = 0  # no domains admitted; plan only
    summary = harness.orchestrator.crawl(limit=0)

    assert harness.orchestrator.crawl_admission_max_queued == 100
    assert summary.metadata["admission"]["bound"] == 100
    assert summary.counts["deferred_by_cap"] == 902
    assert summary.counts["admission_over_cap"] == 1
    assert sum(_queued_by_domain(harness.frontier).values()) == 101
    assert summary.metadata["admission_deferred_reasons"] == {"queue_depth_bound": 902}


# -------------------------------------------------------------- politeness / limit


def test_no_same_domain_overlap_and_total_domain_cap_honoured(tmp_path) -> None:
    """Politeness stays per-domain (1 in-flight/domain, 1 rps) under exhaustion."""
    frontier = _frontier("memory")
    seeded = _seed_three_domains(frontier, 50)
    fetcher = _ok_fetcher([url for urls in seeded.values() for url in urls])
    crawler = _crawler(tmp_path, frontier, fetcher, cap=3, concurrency=8)
    summary = _summary()

    crawler.drain(summary=summary)

    assert summary.counts["attempted"] == 150
    assert all(running == 1 for running in fetcher.max_running.values())
    assert fetcher.max_total == 1
    assert summary.metadata["drain"]["concurrency"]["peak_running"] == 1
    assert fetch_policy_from_mapping({}).default_rps == 1.0
    assert get_fetch_policy().default_rps == 1.0
    # The queued frontier never grew and nothing was dropped.
    assert sum(_queued_by_domain(frontier).values()) == 0
    assert summary.metadata["domain_exhaustion"]["domains_exhausted"] == 3


def test_limit_stops_mid_domain_with_honest_deferred_accounting(tmp_path) -> None:
    frontier = _frontier("memory")
    seeded = _seed_three_domains(frontier, 50)
    fetcher = _ok_fetcher([url for urls in seeded.values() for url in urls])
    crawler = _crawler(tmp_path, frontier, fetcher, cap=3)
    summary = _summary()

    crawler.drain(summary=summary, limit=30)

    assert summary.counts["attempted"] == 30
    assert fetcher.calls == sorted(seeded["alpha.ac.in"])[:30]
    exhausted = summary.metadata["domain_exhaustion"]
    assert exhausted["active_domain"] == "alpha.ac.in"
    assert exhausted["domains_exhausted"] == 0
    assert exhausted["domains_remaining"] == 3
    assert exhausted["active_domain_deferred_by_cap"] == 20
    assert exhausted["per_domain"]["alpha.ac.in"]["status"] == "active"
    assert _queued_by_domain(frontier) == {
        "alpha.ac.in": 20,
        "beta.ac.in": 50,
        "gamma.ac.in": 50,
    }


def test_dead_domain_failure_budget_parks_only_that_domain(tmp_path) -> None:
    """Under exhaustion, 5 connect failures park one domain, not the whole source."""
    frontier = _frontier("memory")
    dead = _urls("dead.ac.in", 6)
    healthy = _urls("healthy.ac.in", 4)
    _enqueue_many(frontier, dead, priority=20)
    _enqueue_many(frontier, healthy)
    overrides = {
        url: FetchResult(
            url=url,
            final_url=url,
            status=0,
            fetcher_tier="httpx",
            error="connect_timeout: connect timed out",
        )
        for url in dead
    }
    fetcher = _ok_fetcher([*dead, *healthy], overrides=overrides)
    crawler = _crawler(tmp_path, frontier, fetcher, cap=2)
    summary = _summary()

    crawler.drain(summary=summary)

    budget = crawler.max_source_failures
    assert summary.counts["fetch_failed.connect_timeout"] == budget
    assert sorted(fetcher.calls) == sorted(sorted(dead)[:budget] + healthy)
    exhausted = summary.metadata["domain_exhaustion"]
    assert exhausted["exhausted_domains"] == ["dead.ac.in", "healthy.ac.in"]
    assert exhausted["per_domain"]["dead.ac.in"]["status"] == "stopped"
    # Transport failures bump `failed` (not `abstained`/`rejected`), so the
    # per-domain completion must count those five connect timeouts honestly.
    assert exhausted["per_domain"]["dead.ac.in"]["failed"] == budget
    assert exhausted["per_domain"]["healthy.ac.in"]["status"] == "exhausted"
    assert exhausted["per_domain"]["healthy.ac.in"]["failed"] == 0


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_slow_transfer_cooldown_parks_domain_and_moves_to_next(
    tmp_path, isolated_database, store: str
) -> None:
    """Three transfer aborts park the slow domain's queue; the next domain drains."""
    frontier = _frontier(store, isolated_database)
    slow = _urls("slow.ac.in", 10)
    fast = _urls("fast.ac.in", 6)
    # Give the slow domain the highest evidence priority so it is active first.
    _enqueue_many(frontier, slow, priority=20)
    _enqueue_many(frontier, fast)
    overrides = {
        url: FetchResult(
            url=url,
            final_url=url,
            status=0,
            fetcher_tier="httpx",
            error="transfer_timeout: bytes=70000 elapsed_s=7.127 projected_s=3110.613",
        )
        for url in slow
    }
    fetcher = _ok_fetcher([*slow, *fast], overrides=overrides)
    crawler = _crawler(tmp_path, frontier, fetcher, cap=2)
    summary = _summary()

    crawler.drain(summary=summary)

    threshold = get_fetch_policy().slow_transfer_domain_aborts
    assert summary.counts["fetch_failed.transfer_timeout"] == threshold
    assert summary.counts["domain_slow_transfer_cooldown"] > 0
    assert len(summary.metadata["slow_transfer_cooldown"]) == 1
    assert summary.metadata["slow_transfer_cooldown"][0]["domain"] == "slow.ac.in"
    assert fetcher.calls[-len(fast) :] == fast
    exhausted = summary.metadata["domain_exhaustion"]
    assert exhausted["domains_exhausted"] == 2
    assert exhausted["exhausted_domains"] == ["slow.ac.in", "fast.ac.in"]
    assert exhausted["per_domain"]["slow.ac.in"]["status"] == "cooldown"
    assert exhausted["per_domain"]["slow.ac.in"]["cooldown"] > 0
    assert exhausted["per_domain"]["fast.ac.in"] == {
        "due": 6,
        "attempted": 6,
        "stored": 6,
        "failed": 0,
        "cooldown": 0,
        "deferred_by_cap": 0,
        "status": "exhausted",
    }
    # All slow rows stay queued with a future stamp (7 cooldown-parked plus
    # the 3 retry-backed attempts), never dropped.
    assert summary.metadata["slow_transfer_cooldown"][0]["parked_refs"] == 10 - threshold
    parked = [row for row in _rows(frontier) if row.domain == "slow.ac.in"]
    assert len(parked) == 10
    assert all(
        row.state == "queued" and row.next_allowed_at > frontier.clock.now() for row in parked
    )
