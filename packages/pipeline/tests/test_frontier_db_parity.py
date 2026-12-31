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
from fmd.db.repositories import CrawlFrontierRepo, FrontierUpsert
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
