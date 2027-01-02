"""Postgres/in-memory frontier parity (ARCH-18, W2-B fixback).

The production frontier is ``Frontier.from_database``. W2-C added completion
stamps, timestamped quarantine revival, source cadence and a derived claim
lease to the in-memory repo; these tests assert the Postgres repo behaves
identically on the same state machine, including time-travel and multi-domain
fairness. Each test fails on the pre-0038 repository.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from fmd.db import Database, run_migrations
from fmd.db.repositories import CrawlFrontierRepo, DomainCensus, FrontierUpsert
from fmd.frontier.queue import (
    Frontier,
    InMemoryCrawlStats,
    InMemoryFrontierRepo,
    PostgresCrawlStats,
)
from fmd.frontier.state import InMemoryDomainStateStore, PostgresDomainStateStore
from fmd.net.policy import get_fetch_policy


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema so frontier state cannot leak across tests."""
    schema = "test_frontier_" + uuid.uuid4().hex[:10]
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


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 1, 1, 8, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


def _pg_frontier(database: Any, clock: FakeClock) -> Frontier:
    return Frontier(
        CrawlFrontierRepo(database),
        stats=PostgresCrawlStats(database),
        domain_state=PostgresDomainStateStore(database),
        clock=clock,
    )


def _mem_frontier(clock: FakeClock) -> Frontier:
    return Frontier(
        InMemoryFrontierRepo(),
        stats=InMemoryCrawlStats(),
        domain_state=InMemoryDomainStateStore(),
        clock=clock,
    )


def _upsert(
    frontier: Frontier,
    url: str,
    *,
    source_id: str,
    at: datetime,
) -> None:
    frontier.repo.enqueue(
        FrontierUpsert(
            url=url,
            domain="college.ac.in",
            source_id=source_id,
            state="queued",
            next_allowed_at=at,
        )
    )


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_cadence_measured_from_completion_not_enqueue(isolated_database: Any, store: str) -> None:
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    clock = FakeClock(start)
    frontier = _mem_frontier(clock) if store == "memory" else _pg_frontier(isolated_database, clock)
    url = "https://college.ac.in/late-complete"
    _upsert(frontier, url, source_id="periodic-src", at=start)

    clock.advance(10 * 86400)  # sat queued for 10 days
    completed_at = clock.now()
    frontier.complete(url)

    just_before = completed_at + timedelta(days=30) - timedelta(seconds=1)
    assert frontier.revive_due(at=just_before, source_cadence_days={"periodic-src": 30}) == 0
    assert frontier.repo.get(url).state == "done"  # type: ignore[union-attr]

    at_cadence = completed_at + timedelta(days=30)
    assert frontier.revive_due(at=at_cadence, source_cadence_days={"periodic-src": 30}) == 1
    revived = frontier.repo.get(url)
    assert revived is not None and revived.state == "queued" and revived.attempts == 0


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_rediscovery_does_not_reset_cadence_clock(isolated_database: Any, store: str) -> None:
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    clock = FakeClock(start)
    frontier = _mem_frontier(clock) if store == "memory" else _pg_frontier(isolated_database, clock)
    url = "https://college.ac.in/rediscovered"
    _upsert(frontier, url, source_id="periodic-src", at=start)
    frontier.complete(url)
    completed_at = clock.now()

    clock.advance(20 * 86400)
    frontier.enqueue(url)  # rediscovery while done
    assert frontier.repo.get(url).state == "done"  # type: ignore[union-attr]

    assert (
        frontier.revive_due(
            at=completed_at + timedelta(days=30) - timedelta(seconds=1),
            source_cadence_days={"periodic-src": 30},
        )
        == 0
    )
    assert (
        frontier.revive_due(
            at=completed_at + timedelta(days=30), source_cadence_days={"periodic-src": 30}
        )
        == 1
    )


def test_pg_completion_stamp_column_and_generic_source_cadence(isolated_database: Any) -> None:
    """Generic cadence selection lives in SQL; cadence 3650 does not revive."""
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    clock = FakeClock(start)
    frontier = _pg_frontier(isolated_database, clock)
    fast = "https://college.ac.in/stamp-fast"
    slow = "https://college.ac.in/stamp-slow"
    _upsert(frontier, fast, source_id="stamp-cadence-30", at=start)
    _upsert(frontier, slow, source_id="stamp-cadence-3650", at=start)
    frontier.complete(fast)
    frontier.complete(slow)

    with isolated_database.connection() as conn:
        stamps = {
            row["url"]: row["completed_at"]
            for row in conn.execute(
                "SELECT url, completed_at FROM crawl_frontier WHERE url = ANY(%s)",
                ([fast, slow],),
            ).fetchall()
        }
    assert stamps[fast] == start == stamps[slow]

    cadences = {"stamp-cadence-30": 30.0, "stamp-cadence-3650": 3650.0}
    at_day31 = start + timedelta(days=31)
    assert frontier.repo.revive_cadence_due(at_day31, cadences) == 1
    assert frontier.repo.get(fast).state == "queued"  # type: ignore[union-attr]
    assert frontier.repo.get(slow).state == "done"  # type: ignore[union-attr]
    with isolated_database.connection() as conn:
        assert (
            conn.execute(
                "SELECT completed_at FROM crawl_frontier WHERE url = %s", (fast,)
            ).fetchone()["completed_at"]
            is None
        )


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_timestamped_quarantine_revival(isolated_database: Any, store: str) -> None:
    clock = FakeClock()
    frontier = _mem_frontier(clock) if store == "memory" else _pg_frontier(isolated_database, clock)
    url = "https://college.ac.in/blocked"
    frontier.enqueue(url)
    frontier.claim()
    row = frontier.fail(url, blocked=True)
    assert row is not None and row.state == "quarantined" and row.next_allowed_at > clock.now()

    assert frontier.revive_due(at=clock.now()) == 0
    assert frontier.counts().get("quarantined") == 1
    clock.advance(3600 * 7)  # past blocked_recheck_s
    assert frontier.revive_due(at=clock.now()) == 1
    assert frontier.repo.get(url).state == "queued"  # type: ignore[union-attr]


def test_pg_requeue_in_progress_uses_derived_lease(isolated_database: Any) -> None:
    clock = FakeClock()
    frontier = _pg_frontier(isolated_database, clock)
    url = f"https://college.ac.in/lease-{uuid.uuid4().hex[:8]}"
    claimed = frontier.repo.enqueue(
        FrontierUpsert(url=url, domain="college.ac.in", state="in_progress")
    )
    assert claimed.updated_at is not None

    lease = get_fetch_policy().frontier_lease_s
    assert lease == 2056.0
    fresh_at = claimed.updated_at
    # The caller passes no lease: the repository must derive it from config.
    # Other tests may leave stale claims in the shared schema, so assert on
    # our own row rather than the global rowcount.
    frontier.repo.requeue_in_progress(at=fresh_at)
    assert frontier.repo.get(url).state == "in_progress"  # type: ignore[union-attr]

    frontier.repo.requeue_in_progress(at=fresh_at + timedelta(seconds=lease - 1))
    assert frontier.repo.get(url).state == "in_progress"  # type: ignore[union-attr]
    frontier.repo.requeue_in_progress(at=fresh_at + timedelta(seconds=lease))
    assert frontier.repo.get(url).state == "queued"  # type: ignore[union-attr]


def test_pg_cadence_revival_does_not_starve_other_domains(isolated_database: Any) -> None:
    """A capped revival wakes oldest stamp first across domains, without starvation."""
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    clock = FakeClock(start)
    frontier = _pg_frontier(isolated_database, clock)
    source = "fairness-cadence-30"
    urls = [
        ("https://a.ac.in/fairness-one", 0),
        ("https://b.ac.in/fairness-two", 1),
        ("https://c.ac.in/fairness-three", 2),
    ]
    for url, offset in urls:
        frontier.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain=url.split("/")[2],
                source_id=source,
                state="queued",
                next_allowed_at=start + timedelta(minutes=offset),
            )
        )
        clock.advance(60)
        frontier.complete(url)

    at = start + timedelta(days=31)
    assert frontier.revive_due(at=at, limit=2, source_cadence_days={source: 30}) == 2
    assert frontier.repo.get(urls[0][0]).state == "queued"  # type: ignore[union-attr]
    assert frontier.repo.get(urls[1][0]).state == "queued"  # type: ignore[union-attr]
    assert frontier.repo.get(urls[2][0]).state == "done"  # type: ignore[union-attr]
    due = frontier.repo.list_due(at, limit=10, source_ids=[source])
    assert {row.domain for row in due} == {"a.ac.in", "b.ac.in"}

    assert frontier.revive_due(at=at, limit=2, source_cadence_days={source: 30}) == 1
    assert frontier.repo.get(urls[2][0]).state == "queued"  # type: ignore[union-attr]


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_domain_yield_is_page_weighted_on_the_fetched_row(
    isolated_database: Any, store: str
) -> None:
    """PG and in-memory agree on page-weighted yield with out-of-order fetches.

    Completing older rows after newer ones existed used to stamp yield on the
    domain's latest row instead of the fetched URL, and ``yield_for_domain``
    summed per-row fractions and counted expired 404 rows as fetched pages.
    """
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    clock = FakeClock(start)
    frontier = _mem_frontier(clock) if store == "memory" else _pg_frontier(isolated_database, clock)
    domain = "college.ac.in"
    urls = [f"https://{domain}/page-{index}.pdf" for index in range(4)]
    for url in urls:
        _upsert(frontier, url, source_id="src", at=start)
        assert frontier.claim() is not None

    # Out-of-order completion: the last fetched row is not the last completed.
    # Only two of the four budgeted pages yield usable evidence.
    for url, valuable in zip(reversed(urls), (0.0, 1.0, 0.0, 1.0), strict=True):
        frontier.complete(url, valuable_pages=valuable, pages=1, tier="httpx")

    # A 304 revalidation (pages=0) and a terminal 404 are done frontier rows,
    # but neither is a budgeted page.
    cached = f"https://{domain}/cached.pdf"
    _upsert(frontier, cached, source_id="src", at=start)
    assert frontier.claim() is not None
    frontier.complete(cached, valuable_pages=0, pages=0, tier="httpx")

    dead = f"https://{domain}/missing.pdf"
    _upsert(frontier, dead, source_id="src", at=start)
    assert frontier.claim() is not None
    frontier.expire(dead, tier="httpx")

    assert frontier.stats.domain_yield(domain) == (4, 2.0)
    assert frontier.yield_score(domain) == 0.5
    assert frontier.should_stop(domain) is False

    frontier.stop_after_pages = 4
    frontier.stop_yield = 0.6
    assert frontier.should_stop(domain) is True


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_domain_census_and_parked_cooldown_parity(isolated_database: Any, store: str) -> None:
    """Admission census and slow-transfer parking behave identically on PG/memory.

    ``count_queued_by_domain`` is the one canonical admission input shared by
    both repos; ``park_domain_queued`` stamps only earlier-due queued rows so a
    slow domain's queued refs become due again after its cooldown (never dropped)
    and a later backoff stamp is never shortened.
    """
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    clock = FakeClock(start)
    frontier = _mem_frontier(clock) if store == "memory" else _pg_frontier(isolated_database, clock)
    bulk = [f"https://bulk.example.in/f-{index}.pdf" for index in range(4)]
    fast = [f"https://fast.ac.in/f-{index}.txt" for index in range(2)]
    for url in bulk + fast:
        frontier.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain="example.in" if url in bulk else "fast.ac.in",
                source_id="src",
                state="queued",
                next_allowed_at=start,
            )
        )
    assert frontier.count_queued_by_domain() == {"example.in": 4, "fast.ac.in": 2}
    frontier.repo.set_state(bulk[0], "done")

    until = start + timedelta(seconds=1800)
    # One row already carries a later backoff: parking must never shorten it.
    frontier.repo.set_next_allowed_at(bulk[3], until + timedelta(seconds=600))
    assert frontier.park_domain_queued("example.in", until) == 2
    assert frontier.count_queued_by_domain() == {"example.in": 3, "fast.ac.in": 2}
    assert frontier.repo.get(bulk[1]).next_allowed_at == until  # type: ignore[union-attr]
    assert frontier.repo.get(bulk[2]).next_allowed_at == until  # type: ignore[union-attr]
    assert frontier.repo.get(bulk[3]).next_allowed_at == until + timedelta(  # type: ignore[union-attr]
        seconds=600
    )
    assert {row.url for row in frontier.repo.list_due(start, 10)} == set(fast)
    assert {row.url for row in frontier.repo.list_due(until + timedelta(seconds=601), 10)} == {
        bulk[1],
        bulk[2],
        bulk[3],
        *fast,
    }


@pytest.mark.parametrize("store", ["memory", "pg"])
def test_due_domain_census_and_single_domain_listing_parity(
    isolated_database: Any, store: str
) -> None:
    """Domain-census signals and single-domain listing match on PG/memory.

    These are the two frontier inputs to depth-first domain selection: the
    census orders due domains by evidence richness/source priority, and
    ``list_due(..., domain=...)`` drains one active domain without touching the
    others. Exclusions and future-due rows are filtered identically.
    """
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    clock = FakeClock(start)
    frontier = _mem_frontier(clock) if store == "memory" else _pg_frontier(isolated_database, clock)
    rows = [
        ("https://alpha.ac.in/a1.txt", "alpha.ac.in", "src_a", 20, start),
        ("https://alpha.ac.in/a2.txt", "alpha.ac.in", "src_a", 0, start),
        ("https://alpha.ac.in/a3.txt", "alpha.ac.in", "src_b", 0, start),
        ("https://beta.ac.in/b1.txt", "beta.ac.in", "src_b", 20, start),
        ("https://beta.ac.in/b2.txt", "beta.ac.in", "src_b", 20, start + timedelta(seconds=60)),
        ("https://gamma.ac.in/g1.txt", "gamma.ac.in", "src_a", 0, start),
    ]
    for url, domain, source_id, priority, due_at in rows:
        frontier.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain=domain,
                source_id=source_id,
                priority=priority,
                state="queued",
                next_allowed_at=due_at,
            )
        )
    census = frontier.repo.due_domain_census(start)
    assert census == [
        DomainCensus(
            domain="alpha.ac.in",
            due=3,
            max_priority=20,
            sum_priority=20,
            source_ids=("src_a", "src_b"),
        ),
        DomainCensus(
            domain="beta.ac.in",
            due=1,
            max_priority=20,
            sum_priority=20,
            source_ids=("src_b",),
        ),
        DomainCensus(
            domain="gamma.ac.in",
            due=1,
            max_priority=0,
            sum_priority=0,
            source_ids=("src_a",),
        ),
    ]
    assert frontier.repo.due_domain_census(start, exclude_domains={"alpha.ac.in"}) == census[1:]
    assert frontier.repo.due_domain_census(start, exclude_source_ids={"src_b"}) == [
        census[0].__class__(
            domain="alpha.ac.in",
            due=2,
            max_priority=20,
            sum_priority=20,
            source_ids=("src_a",),
        ),
        census[2],
    ]
    assert [row.url for row in frontier.repo.list_due(start, 10, domain="alpha.ac.in")] == [
        "https://alpha.ac.in/a1.txt",
        "https://alpha.ac.in/a3.txt",
        "https://alpha.ac.in/a2.txt",
    ]
    assert [
        row.url
        for row in frontier.repo.list_due(start + timedelta(seconds=60), 10, domain="beta.ac.in")
    ] == [
        "https://beta.ac.in/b1.txt",
        "https://beta.ac.in/b2.txt",
    ]
    assert (
        frontier.repo.list_due(start, 10, domain="alpha.ac.in", exclude_domains={"alpha.ac.in"})
        == []
    )
