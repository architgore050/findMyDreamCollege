"""Robots-refusal persistence/TTL parking + attempted-based throughput.

No network, no Postgres: fake fetchers and the in-memory frontier only.
A policy ``Disallow`` must persist its refusal on the document row (the
terminal-404 mechanism) with the *decision* timestamp, and park until the
robots TTL - not the frontier's 60 s backoff. Transient unreachable
robots.txt keeps the short backoff. Crawl throughput in stage.end is
attempted/duration, never planned/duration.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from test_orchestrate_support import (
    FakeAdapter,
    FakeClock,
    FakeFetcher,
    FakeSource,
    MemoryDocuments,
    MemoryExtractions,
    MemorySnapshots,
    make_frontier,
)

from fmd.fetch.robots import ROBOTS_TTL, RobotsCache
from fmd.fetch.types import FetchResult, RobotsDecision
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary
from fmd.orchestrate.pipeline import _stage_throughputs
from fmd.orchestrate.pipeline_insights import analyse_run


def _summary() -> RunSummary:
    return RunSummary(run_id="probe", stage="crawl", started_at=datetime.now(UTC))


def _crawler(frontier, clock, fetcher) -> Crawler:
    documents = MemoryDocuments()
    crawler = Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=None,
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _s: FakeAdapter([]),
        sources=[FakeSource(id="fixture")],
    )
    crawler._documents_for_test = documents  # type: ignore[attr-defined]
    return crawler


def _refused(url: str, *, reason: str, checked_at: datetime) -> FetchResult:
    decision = RobotsDecision(url=url, allowed=False, reason=reason, checked_at=checked_at)
    return FetchResult(url=url, final_url=url, status=0, error="robots_disallowed", robots=decision)


def test_policy_refusal_persists_document_and_parks_until_robots_ttl(monkeypatch) -> None:
    clock = FakeClock()
    monkeypatch.setattr("fmd.orchestrate.crawl.utc", clock.now)
    frontier = make_frontier(clock=clock)
    url = "https://college.ac.in/private/report.pdf"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None
    # Decision made one hour before apply (ordered application waited).
    checked_at = clock.now() - timedelta(hours=1)
    fetcher = FakeFetcher(
        {url: _refused(url, reason="disallowed_by_robots", checked_at=checked_at)}
    )
    crawler = _crawler(frontier, clock, fetcher)
    documents = crawler._documents_for_test  # type: ignore[attr-defined]

    summary = _summary()
    crawler._process(record, summary=summary, source_id="fixture")

    assert summary.counts["blocked_by_robots"] == 1
    row = documents.get_by_url(url)
    assert row is not None, "a robots refusal must persist a document row like terminal-404"
    assert row.robots_decision == "disallowed_by_robots"
    # Decision time, not apply time.
    assert row.robots_checked_at == checked_at
    assert row.http_status == 0

    after = frontier.repo.get(url)
    assert after is not None and after.state == "queued"
    # Parked until checked_at + ROBOTS_TTL (23 h from apply), not 60 s backoff.
    assert after.next_allowed_at == checked_at + ROBOTS_TTL
    assert after.next_allowed_at - clock.now() == ROBOTS_TTL - timedelta(hours=1)


def test_unreachable_robots_persists_refusal_but_keeps_transient_backoff(monkeypatch) -> None:
    clock = FakeClock()
    monkeypatch.setattr("fmd.orchestrate.crawl.utc", clock.now)
    frontier = make_frontier(clock=clock)
    url = "https://college.ac.in/page"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None
    checked_at = clock.now()
    fetcher = FakeFetcher(
        {url: _refused(url, reason="unreachable_disallow", checked_at=checked_at)}
    )
    crawler = _crawler(frontier, clock, fetcher)
    documents = crawler._documents_for_test  # type: ignore[attr-defined]

    summary = _summary()
    crawler._process(record, summary=summary, source_id="fixture")

    assert summary.counts["unreachable_disallow"] == 1
    row = documents.get_by_url(url)
    assert row is not None
    assert row.robots_decision == "unreachable_disallow"
    assert row.robots_checked_at == checked_at
    after = frontier.repo.get(url)
    assert after is not None and after.state == "queued"
    # Transient handling unchanged: first-failure frontier backoff (60 s).
    assert after.next_allowed_at == clock.now() + timedelta(seconds=60)


def test_robots_decision_checked_at_is_fetch_time_not_cache_read_time() -> None:
    clock = FakeClock()
    cache = RobotsCache(fetch=lambda _u: (200, "User-agent: *\nDisallow: /private\n"), clock=clock)
    first = cache.decision("https://college.ac.in/private/page")
    assert first.checked_at == clock.now()
    clock.advance(3600)
    second = cache.decision("https://college.ac.in/private/other")
    assert second.allowed is False
    assert second.checked_at == first.checked_at


def test_stage_throughput_is_attempted_based_for_crawl() -> None:
    # phase-crawl-1 shape: 30 attempted in 100 s while 1000 were planned.
    throughput, attempted = _stage_throughputs(
        "crawl", 1000, {"planned": 1000, "attempted": 30}, 100.0
    )
    assert throughput == 0.3
    assert attempted == 0.3
    # No attempted counter: crawl rate is UNKNOWN, never planned relabelled.
    throughput, attempted = _stage_throughputs("crawl", 1000, {"planned": 1000}, 100.0)
    assert throughput is None and attempted is None
    # Other stages keep items-out/duration and report attempted when present.
    throughput, attempted = _stage_throughputs("acquire", 50, {"parsed": 50}, 100.0)
    assert throughput == 0.5 and attempted is None


def test_insights_prefers_attempted_throughput_over_legacy_planned(tmp_path: Path) -> None:
    events = [
        {
            "event": "run.start",
            "run_id": "r1",
            "chain": ["crawl"],
            "started_at": "2026-12-29T00:00:00+00:00",
            "ts": "2026-12-29T00:00:00+00:00",
        },
        {
            "event": "stage.start",
            "run_id": "r1",
            "index": 1,
            "stage": "crawl",
            "started_at": "2026-12-29T00:00:00+00:00",
            "ts": "2026-12-29T00:00:00+00:00",
        },
        {
            "event": "stage.end",
            "run_id": "r1",
            "index": 1,
            "stage": "crawl",
            "duration_s": 100.0,
            "counts": {"planned": 1000, "attempted": 30},
            "items_out": 1000,
            "throughput_per_s": 10.0,
            "attempted_throughput_per_s": 0.3,
            "returncode": 0,
            "ts": "2026-12-29T00:01:40+00:00",
        },
        {
            "event": "run.end",
            "run_id": "r1",
            "status": "ok",
            "exit_code": 0,
            "duration_s": 100.0,
            "ts": "2026-12-29T00:01:40+00:00",
        },
    ]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps({**e, "seq": i}) + "\n" for i, e in enumerate(events, 1)),
        encoding="utf-8",
    )
    report = analyse_run(run_dir)
    stage = report["stages"][0]
    assert stage["attempted_throughput_per_s"] == 0.3
    assert stage["throughput_per_s"] == 0.3
