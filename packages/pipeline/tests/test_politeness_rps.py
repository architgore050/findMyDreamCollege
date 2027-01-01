"""CR-49 requirement tests: registry ``web_politeness.default_rps`` -> observed spacing.

These tests load the real ``config/*.yaml`` registry through ``load_registry``
with ``FMD_DEFAULT_RPS`` varied, then run the real :class:`FetchLadder` against a
fake clock and a recording tier. Nothing touches the network, the GPU or the DB.

The assertions are on *observed request spacing*, not on internal manager state:
if ``default_rps`` were ignored and a hardcoded 1 rps remained (pre-``d9d3347``
/ ``0f991fb``), the ``rps=4`` bounds fail immediately.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

import fmd.config
from fmd.config import load_registry
from fmd.fetch.ladder import FetchLadder
from fmd.fetch.politeness import PolitenessManager
from fmd.fetch.robots import RobotsCache
from fmd.fetch.types import FetchRequest, FetchResult
from fmd.frontier.state import InMemoryDomainStateStore
from fmd.net.policy import get_fetch_policy

TOLERANCE_S = 1e-6
#: FetchLadder's politeness manager adds up to 0.1 s of jitter to each delay.
JITTER_S = 0.1


class FakeClock:
    def __init__(self) -> None:
        self._now = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        self._mono = 0.0

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
        self._mono += seconds


class RecordingTier:
    """Fake fetcher that stamps every request with the fake clock's instant."""

    name = "httpx"

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls: list[tuple[datetime, str]] = []

    def fetch(self, request: FetchRequest) -> FetchResult:
        self.calls.append((self.clock.now(), request.url))
        return FetchResult(
            url=request.url,
            final_url=request.url,
            status=200,
            headers={"content-type": "text/plain"},
            body=b"ok",
            fetcher_tier=self.name,
        )


@contextmanager
def registry_default_rps(monkeypatch: pytest.MonkeyPatch, rps: float) -> Iterator[None]:
    """Point the policy singleton at a real registry with ``FMD_DEFAULT_RPS=rps``."""
    registry = load_registry(env={"FMD_DEFAULT_RPS": str(rps)})
    monkeypatch.setattr(fmd.config, "get_registry", lambda: registry)
    get_fetch_policy.cache_clear()
    try:
        yield
    finally:
        get_fetch_policy.cache_clear()


def sleeper_for(clock: FakeClock) -> tuple[list[float], Any]:
    slept: list[float] = []

    def sleeper(seconds: float) -> None:
        slept.append(seconds)
        clock.advance(seconds)

    return slept, sleeper


def gaps(calls: list[tuple[datetime, str]]) -> list[float]:
    return [
        (later - earlier).total_seconds()
        for (earlier, _), (later, _) in zip(calls, calls[1:], strict=False)
    ]


def run_ladder(monkeypatch: pytest.MonkeyPatch, rps: float, urls: list[str]):
    clock = FakeClock()
    slept, sleeper = sleeper_for(clock)
    with registry_default_rps(monkeypatch, rps):
        assert get_fetch_policy().default_rps == rps
        tier = RecordingTier(clock)
        ladder = FetchLadder(fetchers=[tier], clock=clock, sleeper=sleeper)
        for url in urls:
            assert ladder.fetch(url).status == 200
    return clock, tier, slept


@pytest.mark.parametrize(
    ("rps", "min_gap_s", "max_gap_s"),
    [
        (1.0, 1.0 - TOLERANCE_S, 1.0 + JITTER_S + TOLERANCE_S),
        (4.0, 0.25 - TOLERANCE_S, 0.25 + JITTER_S + TOLERANCE_S),
    ],
)
def test_registry_default_rps_drives_observed_request_spacing(
    monkeypatch: pytest.MonkeyPatch, rps: float, min_gap_s: float, max_gap_s: float
) -> None:
    """CR-49: two registry ``default_rps`` values measurably change ladder spacing.

    The first request is ``/robots.txt`` (fetched through the same ladder and
    politeness budget), followed by three page fetches from one registrable
    domain. Every inter-request gap must reflect ``1 / default_rps``.
    """
    urls = [
        "https://college.ac.in/one",
        "https://college.ac.in/two",
        "https://college.ac.in/three",
    ]
    _clock, tier, slept = run_ladder(monkeypatch, rps, urls)

    assert [url for _, url in tier.calls] == [
        "https://college.ac.in/robots.txt",
        *urls,
    ]
    observed = gaps(tier.calls)
    assert len(observed) == 3
    assert len(slept) == 3
    for gap in observed:
        assert min_gap_s <= gap <= max_gap_s, (
            f"default_rps={rps}: observed gap {gap:.3f}s outside [{min_gap_s:.3f}, {max_gap_s:.3f}]"
        )


def test_default_rps_change_is_measurably_different(monkeypatch: pytest.MonkeyPatch) -> None:
    """A direct A/B of the registry value: rps=4 must be ~4x faster than rps=1."""
    urls = [
        "https://college.ac.in/one",
        "https://college.ac.in/two",
        "https://college.ac.in/three",
    ]
    _, slow_tier, _ = run_ladder(monkeypatch, 1.0, urls)
    _, fast_tier, _ = run_ladder(monkeypatch, 4.0, urls)

    slow_gaps = gaps(slow_tier.calls)
    fast_gaps = gaps(fast_tier.calls)
    assert min(slow_gaps) >= 1.0 - TOLERANCE_S
    assert max(fast_gaps) <= 0.25 + JITTER_S + TOLERANCE_S
    # Fail-on-old: a hardcoded 1.0 rps gives identical ~1.0 s gaps for both.
    assert max(fast_gaps) < min(slow_gaps) / 2.0


def test_robots_and_pages_share_one_default_rps_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """CR-49 + CR-54: robots fetches consume the same registrable-domain budget.

    Two origins under ``college.ac.in`` force two robots.txt fetches; all four
    requests (2 robots + 2 pages) must be spaced by ``1 / default_rps`` because
    politeness keys on the registrable domain and the ladder shares one manager
    with its robots cache.
    """
    rps = 4.0
    clock = FakeClock()
    slept, sleeper = sleeper_for(clock)
    with registry_default_rps(monkeypatch, rps):
        tier = RecordingTier(clock)
        ladder = FetchLadder(fetchers=[tier], clock=clock, sleeper=sleeper)
        assert ladder.fetch("https://a.college.ac.in/page1").status == 200
        assert ladder.fetch("https://b.college.ac.in/page2").status == 200

    assert [url for _, url in tier.calls] == [
        "https://a.college.ac.in/robots.txt",
        "https://a.college.ac.in/page1",
        "https://b.college.ac.in/robots.txt",
        "https://b.college.ac.in/page2",
    ]
    assert len(slept) == 3
    observed = gaps(tier.calls)
    assert all(0.25 - TOLERANCE_S <= gap <= 0.25 + JITTER_S + TOLERANCE_S for gap in observed)
    # Without robots consuming budget, the four-request span would be ~0.5 s
    # instead of ~0.75 s (and the gap into page1 would be 0).
    assert observed[0] >= 0.25 - TOLERANCE_S
    assert observed[2] >= 0.25 - TOLERANCE_S


def test_robots_cache_with_shared_manager_honours_registry_rps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A RobotsCache wired to a registry-rate manager paces consecutive origins."""
    rps = 4.0
    clock = FakeClock()
    slept, sleeper = sleeper_for(clock)
    with registry_default_rps(monkeypatch, rps):
        store = InMemoryDomainStateStore()
        politeness = PolitenessManager(
            store, clock=clock, default_rps=get_fetch_policy().default_rps, jitter=0.0
        )
        cache = RobotsCache(
            fetch=lambda url: (200, "User-agent: *\nAllow: /\n"),
            user_agent="test-crawler/0.1",
            clock=clock,
            politeness=politeness,
            sleeper=sleeper,
        )
        assert cache.decision("https://a.college.ac.in/x").allowed
        assert cache.decision("https://b.college.ac.in/x").allowed

    assert slept and slept[0] >= 0.25 - TOLERANCE_S
    assert slept[0] <= 0.25 + TOLERANCE_S


def test_shared_store_derives_bucket_from_persisted_last_request_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CR-49 shared-store half: a second manager on the same store keeps spacing.

    ``last_request_at`` is already stored on ``DomainState``; rebuilding a
    token bucket from it closes the in-process shared-store gap without changing
    politeness semantics. Cross-process DB persistence of ``last_request_at``
    remains a documented residual (``domain_politeness`` has no such column).
    """
    clock = FakeClock()
    store = InMemoryDomainStateStore()
    with registry_default_rps(monkeypatch, 4.0):
        rate = get_fetch_policy().default_rps
        first = PolitenessManager(store, clock=clock, default_rps=rate, jitter=0.0)
        assert first.note_request("https://college.ac.in/a", at=clock.now()) == 0.0
        clock.advance(0.1)

        # A fresh manager (e.g. a new ladder over the same shared store) sees
        # the earlier request through `last_request_at`, not a full token bucket.
        second = PolitenessManager(store, clock=clock, default_rps=rate, jitter=0.0)
        delay = second.delay_for("https://college.ac.in/b")
        assert 0.15 - TOLERANCE_S <= delay <= 0.15 + TOLERANCE_S
