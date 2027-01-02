"""Total-transfer deadline + fetch-completion telemetry (crawl phase-1 fix 1).

No network: the drip is an httpx MockTransport whose content generator
trickles bytes with real short sleeps under a scaled-down registry policy.
Asserts the deadline aborts the drip, routes through the existing timeout
path (``parked_timeout``), leaves fast fetches alone, scales/clamps with
content-length, and that every ladder completion (success too) is logged.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from test_orchestrate_support import (
    FakeAdapter,
    FakeClock,
    FakeFetcher,
    FakeSource,
    MemoryDocuments,
    MemoryExtractions,
    MemorySnapshots,
    frontier_rows,
    make_frontier,
    response,
)

from fmd.fetch.failure_log import read_completions
from fmd.fetch.ladder import FetchLadder, HttpxFetcher
from fmd.fetch.politeness import PolitenessManager
from fmd.fetch.robots import RobotsCache
from fmd.fetch.types import FetchRequest
from fmd.net.policy import (
    FetchPolicy,
    TransferDeadlineExceeded,
    fetch_policy_from_mapping,
)
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary

URL = "https://rgu.ac.in/cells/Annual-Report.pdf"


@pytest.fixture
def failures_dir(tmp_path, monkeypatch) -> str:
    directory = tmp_path / "scrape-failures"
    monkeypatch.setenv("FMD_SCRAPE_FAILURES_DIR", str(directory))
    return str(directory)


def _summary() -> RunSummary:
    return RunSummary(run_id="probe", stage="crawl", started_at=datetime.now(UTC))


def _small_policy() -> FetchPolicy:
    # Scaled-down transfer budget: base .05s, 1000 B/s floor, clamp .2s.
    return fetch_policy_from_mapping(
        {
            "transfer": {"base_s": 0.05, "min_bytes_per_s": 1000, "max_s": 0.2},
            "retry": {"max_attempts": 3, "base_delay_s": 0.01, "max_delay_s": 0.02},
        }
    )


# --------------------------------------------------------------------------- policy


def test_deadline_scales_with_content_length_and_clamps() -> None:
    policy = fetch_policy_from_mapping(
        {"transfer": {"base_s": 48, "min_bytes_per_s": 17000, "max_s": 1756}}
    )
    assert policy.transfer_deadline_s(0) == 48.0
    assert policy.transfer_deadline_s(17000) == 49.0
    assert policy.transfer_deadline_s(170_000) == 58.0
    # Unknown length gets the clamp, and a huge declared size clamps to it.
    assert policy.transfer_deadline_s(None) == 1756.0
    assert policy.transfer_deadline_s(894_471_274) == 1756.0
    # Registry defaults mirror config/acquire.yaml derivations.
    assert fetch_policy_from_mapping({}).transfer_deadline_s(17000) == 49.0
    # Slow-transfer convergence threshold is registry-driven and fail-fast.
    assert fetch_policy_from_mapping({}).slow_transfer_domain_aborts == 3
    assert (
        fetch_policy_from_mapping({"slow_transfer_domain_aborts": 5}).slow_transfer_domain_aborts
        == 5
    )
    with pytest.raises(ValueError, match="slow_transfer_domain_aborts"):
        fetch_policy_from_mapping({"slow_transfer_domain_aborts": 0})


def test_frontier_lease_exceeds_max_transfer_by_margin() -> None:
    # W2-C fixback: the claim lease must outlive the longest legitimate
    # transfer (transfer.max_s) plus margin, or a live claim on a slow drip
    # gets requeued under its owner. Derived in config/acquire.yaml as
    # 1756 + 300 = 2056; the loader fallback derives the same way.
    policy = fetch_policy_from_mapping({})
    assert policy.transfer_max_s == 1756.0
    assert policy.frontier_lease_s == policy.transfer_max_s + 300.0
    assert policy.frontier_lease_s > policy.transfer_max_s
    custom = fetch_policy_from_mapping({"transfer": {"max_s": 100}})
    assert custom.frontier_lease_s == 400.0
    # An explicit lease that cannot outlive one max-length transfer fails
    # fast instead of silently requeueing live claims.
    with pytest.raises(ValueError, match="frontier_lease_s"):
        fetch_policy_from_mapping({"frontier_lease_s": 900})


# --------------------------------------------------------------------------- httpx tier


def test_drip_transport_aborts_at_deadline(monkeypatch) -> None:
    yielded = {"n": 0}

    def trickle():
        for _ in range(200):
            yielded["n"] += 1
            time.sleep(0.05)
            yield b"x" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": "20000", "content-type": "application/pdf"},
            content=trickle(),
        )

    monkeypatch.setattr("fmd.fetch.ladder.get_fetch_policy", lambda: _small_policy())
    tier = HttpxFetcher(transport=httpx.MockTransport(handler), sleeper=lambda _s: None)

    with pytest.raises(TransferDeadlineExceeded) as excinfo:
        tier.fetch(FetchRequest(url=URL))

    exc = excinfo.value
    # Declared 20000 B at 1000 B/s: scaled budget 0.05 + 20s, clamped to 0.2s.
    assert exc.deadline_s == 0.2
    assert exc.elapsed_s >= 0.2
    assert 0 < exc.bytes_received < 20000
    assert yielded["n"] < 200, "the drip must be cut, not drained"
    message = str(exc)
    assert "bytes=" in message and "elapsed_s=" in message and "rate_bps=" in message
    # Transfer-phase fields ride the reason so the projection recomputes
    # from stored fields: elapsed + remaining/transfer_rate.
    assert "transfer_elapsed_s=" in message and "transfer_rate_bps=" in message
    assert exc.transfer_elapsed_s is not None and exc.transfer_elapsed_s > 0
    assert exc.transfer_elapsed_s <= exc.elapsed_s
    assert exc.transfer_rate_bps is not None
    assert exc.transfer_rate_bps == pytest.approx(
        exc.bytes_received / exc.transfer_elapsed_s, rel=1e-9
    )
    if exc.projected_s is not None and exc.content_length:
        recomputed = exc.elapsed_s + (exc.content_length - exc.bytes_received) / (
            exc.transfer_rate_bps
        )
        assert recomputed == pytest.approx(exc.projected_s, abs=0.01)
    assert exc.fault.kind == "transfer_timeout"
    tier.close()


def _projection_policy(*, max_s: float = 5.0) -> FetchPolicy:
    # Scaled-down projection floors (production: 5 s / 64 KiB): the sample
    # gate is met after ~2 drip chunks, so the abort point is the projection
    # crossing, not the sample.
    return fetch_policy_from_mapping(
        {
            "transfer": {
                "base_s": 0.05,
                "min_bytes_per_s": 1000,
                "max_s": max_s,
                "projection_min_elapsed_s": 0.2,
                "projection_min_bytes": 200,
            },
            "retry": {"max_attempts": 3, "base_delay_s": 0.01, "max_delay_s": 0.02},
        }
    )


def test_projection_helper_preserves_finishers_and_gates_samples() -> None:
    policy = fetch_policy_from_mapping(
        {"transfer": {"base_s": 48, "min_bytes_per_s": 17000, "max_s": 1756}}
    )
    # Registry defaults when the projection keys are absent.
    assert policy.transfer_projection_min_elapsed_s == 5.0
    assert policy.transfer_projection_min_bytes == 65536
    # Finisher (the phase-crawl-2 cuk shape): projected 1275 s inside a
    # 1303 s deadline at exactly the slowest legitimate rate -> no abort.
    content_length = 5_100_000 + 16_235_000
    assert policy.transfer_deadline_s(content_length) == 1303.0
    assert (
        policy.transfer_projection_exceeded_s(
            bytes_received=5_100_000,
            transfer_elapsed_s=300.0,
            total_elapsed_s=320.0,
            content_length=content_length,
        )
        is None
    )
    # Same bytes at half the rate projects past the deadline -> abort value.
    projected = policy.transfer_projection_exceeded_s(
        bytes_received=5_100_000,
        transfer_elapsed_s=600.0,
        total_elapsed_s=620.0,
        content_length=content_length,
    )
    assert projected is not None and projected > 1303.0
    # Below either sample floor -> no projection, however hopeless it looks.
    assert (
        policy.transfer_projection_exceeded_s(
            bytes_received=5_100_000,
            transfer_elapsed_s=4.0,
            total_elapsed_s=620.0,
            content_length=content_length,
        )
        is None
    )
    assert (
        policy.transfer_projection_exceeded_s(
            bytes_received=1000,
            transfer_elapsed_s=600.0,
            total_elapsed_s=620.0,
            content_length=content_length,
        )
        is None
    )
    # Unknown length: no remaining-bytes estimate, never a projection abort.
    assert (
        policy.transfer_projection_exceeded_s(
            bytes_received=5_100_000,
            transfer_elapsed_s=600.0,
            total_elapsed_s=620.0,
            content_length=None,
        )
        is None
    )


def test_hopeless_drip_aborts_at_projection_not_deadline(monkeypatch) -> None:
    yielded = {"n": 0}

    def trickle():
        for _ in range(20):
            yielded["n"] += 1
            time.sleep(0.2)
            yield b"x" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": "2000", "content-type": "application/pdf"},
            content=trickle(),
        )

    monkeypatch.setattr("fmd.fetch.ladder.get_fetch_policy", lambda: _projection_policy())
    tier = HttpxFetcher(transport=httpx.MockTransport(handler), sleeper=lambda _s: None)

    with pytest.raises(TransferDeadlineExceeded) as excinfo:
        tier.fetch(FetchRequest(url=URL))

    exc = excinfo.value
    # Declared 2000 B at 1000 B/s: deadline 0.05 + 2 = 2.05 s. The drip runs
    # at 500 B/s, so the projection (~4 s total) crosses the deadline as soon
    # as the sample floors are met - long before the deadline itself.
    assert exc.deadline_s == 2.05
    assert exc.projected_s is not None and exc.projected_s > exc.deadline_s
    assert exc.elapsed_s < exc.deadline_s * 0.6
    assert yielded["n"] < 20
    assert "projected_s=" in str(exc)
    assert exc.fault.kind == "transfer_timeout"
    tier.close()


def test_finisher_drip_completes_under_projection(monkeypatch) -> None:
    def trickle():
        for _ in range(20):
            time.sleep(0.025)
            yield b"x" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": "2000", "content-type": "application/pdf"},
            content=trickle(),
        )

    monkeypatch.setattr("fmd.fetch.ladder.get_fetch_policy", lambda: _projection_policy())
    tier = HttpxFetcher(transport=httpx.MockTransport(handler), sleeper=lambda _s: None)

    result = tier.fetch(FetchRequest(url=URL))
    # 4000 B/s against a 1000 B/s floor: the projection (~0.5 s) stays inside
    # the 2.05 s deadline at every sample, so nothing aborts.
    assert result.status == 200
    assert len(result.body) == 2000
    tier.close()


def test_unknown_length_drip_has_no_projection_abort(monkeypatch) -> None:
    def trickle():
        for _ in range(200):
            time.sleep(0.05)
            yield b"x" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=trickle(),
        )

    monkeypatch.setattr("fmd.fetch.ladder.get_fetch_policy", lambda: _projection_policy(max_s=0.6))
    tier = HttpxFetcher(transport=httpx.MockTransport(handler), sleeper=lambda _s: None)

    with pytest.raises(TransferDeadlineExceeded) as excinfo:
        tier.fetch(FetchRequest(url=URL))

    exc = excinfo.value
    # No declared length -> no projection at any rate; the hard max_s
    # deadline alone bounds the transfer.
    assert exc.deadline_s == 0.6
    assert exc.projected_s is None
    assert "projected_s=None" in str(exc)
    assert exc.elapsed_s >= 0.55
    tier.close()


def test_fast_fetch_unaffected_by_deadline(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": "5", "content-type": "text/plain"},
            content=b"hello",
        )

    monkeypatch.setattr("fmd.fetch.ladder.get_fetch_policy", lambda: _small_policy())
    tier = HttpxFetcher(transport=httpx.MockTransport(handler))

    result = tier.fetch(FetchRequest(url=URL))
    assert result.status == 200
    assert result.body == b"hello"
    tier.close()


# --------------------------------------------------------------------------- ladder + crawl


def _ladder_with_drip(monkeypatch) -> FetchLadder:
    def trickle():
        for _ in range(200):
            time.sleep(0.05)
            yield b"x" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": "20000", "content-type": "application/pdf"},
            content=trickle(),
        )

    monkeypatch.setattr("fmd.fetch.ladder.get_fetch_policy", lambda: _small_policy())
    clock = FakeClock()
    tier = HttpxFetcher(transport=httpx.MockTransport(handler), sleeper=lambda _s: None)
    return FetchLadder(
        fetchers=[tier],
        robots=RobotsCache(fetch=lambda _u: (404, ""), clock=clock),
        politeness=PolitenessManager(clock=clock, jitter=0.0),
        clock=clock,
        sleeper=lambda _s: None,
    )


def test_drip_abort_records_parked_timeout(monkeypatch, failures_dir: str) -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    frontier.enqueue(URL)
    # One attempt left before the frontier parks the row for recheck.
    frontier.repo.set_state(URL, "queued", attempts=frontier.max_attempts - 1)
    record = frontier.repo.get(URL)
    assert record is not None

    documents = MemoryDocuments()
    crawler = Crawler(
        frontier=frontier,
        fetcher=_ladder_with_drip(monkeypatch),
        store=None,
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _s: FakeAdapter([]),
        sources=[FakeSource(id="fixture")],
    )
    summary = _summary()
    crawler._process(record, summary=summary, source_id="fixture")

    # Existing timeout path: exhausted attempts park instead of deferring.
    assert summary.counts["parked_timeout"] == 1
    assert summary.counts.get("timeout_deferred", 0) == 0
    reason = summary.outcomes[-1]["reason"]
    assert reason.startswith("transfer_timeout:")
    assert "bytes=" in reason and "elapsed_s=" in reason and "rate_bps=" in reason
    after = frontier.repo.get(URL)
    assert after is not None and after.state == "failed"

    completions = read_completions()
    assert [c.kind for c in completions] == ["transfer_timeout"]
    assert completions[0].bytes == 0  # the ladder result carries no partial body


def test_success_and_failure_completions_are_logged(failures_dir: str) -> None:
    from fmd.fetch.types import FetchResult

    class Tier:
        name = "httpx"

        def fetch(self, request: FetchRequest) -> FetchResult:
            if "missing" in request.url:
                return FetchResult(
                    url=request.url,
                    final_url=request.url,
                    status=404,
                    fetcher_tier=self.name,
                    body=b"gone",
                )
            return FetchResult(
                url=request.url,
                final_url=request.url,
                status=200,
                fetcher_tier=self.name,
                body=b"hello world",
                headers={"content-type": "text/plain"},
            )

    ladder = FetchLadder(
        fetchers=[Tier()],
        robots=RobotsCache(fetch=lambda _u: (404, ""), clock=FakeClock()),
        politeness=PolitenessManager(clock=FakeClock(), jitter=0.0),
        sleeper=lambda _s: None,
        stage="crawl",
    )
    ok = ladder.fetch("https://college.ac.in/report.pdf")
    assert ok.status == 200
    missing = ladder.fetch("https://college.ac.in/missing.pdf")
    assert missing.status == 404

    completions = read_completions()
    assert [(c.kind, c.status, c.bytes) for c in completions] == [
        ("ok", 200, len(b"hello world")),
        ("http_404", 404, len(b"gone")),
    ]
    assert all(c.domain == "college.ac.in" for c in completions)
    assert all(c.elapsed_ms is not None for c in completions)
    assert Path(failures_dir).exists()


def test_progress_emitted_at_fetch_completion(monkeypatch) -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = "https://college.ac.in/fast.txt"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None

    lines: list[str] = []
    documents = MemoryDocuments()
    crawler = Crawler(
        frontier=frontier,
        fetcher=FakeFetcher({url: response(url, body=b"body")}),
        store=None,
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _s: FakeAdapter([]),
        sources=[FakeSource(id="fixture")],
        progress_sink=lines.append,
    )
    # store=None would fail _handle_ok's put; use _fetch level via _process
    # with a 500 instead: completion progress must still fire, before apply.
    crawler.fetcher = FakeFetcher({url: response(url, status=500, body=b"err")})
    crawler._process(record, summary=_summary(), source_id="fixture")

    payloads = [json.loads(line) for line in lines if line.startswith("{")]
    completed = [p for p in payloads if p.get("event") == "fetch_completed"]
    assert len(completed) == 1
    assert completed[0]["counts"] == {"fetch_completed": 1}
    assert completed[0]["status"] == 500
    assert completed[0]["bytes"] == 3
    # ISO completion ts on the line: standalone run.log yields exact E[T] and
    # makespan without joining an external completions log.
    ts = completed[0].get("ts")
    assert isinstance(ts, str)
    parsed = datetime.fromisoformat(ts)
    assert parsed.tzinfo is not None
    assert abs((datetime.now(UTC) - parsed).total_seconds()) < 60


def test_repeated_slow_transfer_aborts_park_only_the_slow_domain(
    tmp_path, registry, monkeypatch
) -> None:
    """P0-1: source-side slow drip converges visibly; other domains still drain.

    Injects the medium-crawl shape: 10 `transfer_timeout` rate-projection aborts
    on one host (14 such aborts were measured across 600 attempts, all on
    www.pravara.com, owning 85.6%/85.9% of task-seconds) plus 6 healthy refs on
    another domain. Fails on the old code (no parking, all 10 slow URLs
    re-offered every cycle) and passes once the third consecutive abort stamps
    that domain's remaining queued refs with `domain_slow_transfer_cooldown`.
    """
    from test_orchestrate import Harness
    from test_orchestrate_support import FakeAdapter, FakeSource

    from fmd.discover.base import DocumentRef
    from fmd.fetch.types import FetchResult
    from fmd.net.policy import get_fetch_policy

    slow_urls = [f"https://www.pravara-slow.in/pdf/pims-ar-{index}.pdf" for index in range(10)]
    fast_urls = [f"https://fast.ac.in/files/{index}.txt" for index in range(6)]
    urls = [*slow_urls, *fast_urls]
    responses = {}
    for url in slow_urls:
        responses[url] = FetchResult(
            url=url,
            final_url=url,
            status=0,
            fetcher_tier="httpx",
            error="transfer_timeout: bytes=70000 elapsed_s=7.127 projected_s=3110.613",
        )
    for url in fast_urls:
        responses[url] = response(url, body=b"fast page", headers={"content-type": "text/plain"})

    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([DocumentRef(url=u, source_id="fixture") for u in urls])},
        fetcher=FakeFetcher(responses),
    )
    # One clock for enqueue, timeout backoff and cooldown stamps (the harness
    # uses FakeClock, production uses UTC).
    monkeypatch.setattr("fmd.orchestrate.crawl.utc", harness.clock.now)
    summary = harness.orchestrator.crawl(limit=20)

    threshold = get_fetch_policy().slow_transfer_domain_aborts
    cooldown_s = get_fetch_policy().timeout_requeue_s
    parks = summary.metadata["slow_transfer_cooldown"]
    assert len(parks) == 1
    assert parks[0]["domain"] == "pravara-slow.in"
    assert parks[0]["reason"] == "domain_slow_transfer_cooldown"
    assert parks[0]["aborts"] == threshold
    assert parks[0]["cooldown_s"] == cooldown_s
    assert parks[0]["parked_refs"] > 0
    assert summary.counts["domain_slow_transfer_cooldown"] == parks[0]["parked_refs"]
    assert any(
        outcome.get("outcome") == "domain_slow_transfer_cooldown" for outcome in summary.outcomes
    )
    # Only `threshold` slow attempts were spent before parking; the other
    # domain drained completely and none of its refs were parked.
    assert summary.counts["fetch_failed.transfer_timeout"] == threshold
    rows = {row.url: row for row in frontier_rows(harness.frontier)}
    assert all(rows[url].state == "done" for url in fast_urls)
    assert all(row.domain != "fast.ac.in" or row.state == "done" for row in rows.values())
    # Every remaining slow row carries the future cooldown stamp (revivable,
    # never dropped); advancing past it makes them due again.
    now = harness.clock.now()
    parked_slow = [row for row in rows.values() if row.domain == "pravara-slow.in"]
    assert parked_slow
    assert all(row.state == "queued" and row.next_allowed_at > now for row in parked_slow)
    harness.clock.advance(cooldown_s + 1)
    due_after = harness.frontier.repo.list_due(harness.clock.now(), len(urls))
    assert {row.url for row in due_after if row.domain == "pravara-slow.in"} == {
        row.url for row in parked_slow
    }
