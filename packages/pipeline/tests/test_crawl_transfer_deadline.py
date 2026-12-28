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
    assert exc.fault.kind == "transfer_timeout"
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
