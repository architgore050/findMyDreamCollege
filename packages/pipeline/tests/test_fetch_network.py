"""Network-policy conformance, offline.

Every scenario uses ``httpx.MockTransport`` and an injected sleeper, so no test
opens a socket and none can hang. Assertions are on *bounded* attempts and
elapsed time, not on wall-clock sleeps.
"""

from __future__ import annotations

import importlib.util
import socket
import sys
import types
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

from fmd.fetch.ladder import (
    FetchLadder,
    HttpxFetcher,
)
from fmd.fetch.politeness import PolitenessManager
from fmd.fetch.robots import RobotsCache
from fmd.fetch.types import FetchRequest
from fmd.net.policy import (
    BrowserPolicy,
    NetworkFault,
    NetworkGuard,
    NetworkUnavailable,
    ProbeAttempt,
    ProbeReport,
    RetryPolicy,
    Timeouts,
    backoff_delay,
    build_connectivity_probe,
    build_guard,
    classify_browser_error,
    classify_exception,
    fetch_policy_from_mapping,
    make_client,
    parse_retry_after,
    request_with_retries,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class RecordingSleeper:
    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)

    @property
    def total(self) -> float:
        return sum(self.delays)


class Clock:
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


def _dns_handler(request: httpx.Request) -> httpx.Response:
    exc = httpx.ConnectError("[Errno -2] Name or service not known", request=request)
    exc.__cause__ = socket.gaierror(-2, "Name or service not known")
    raise exc


def _connect_timeout_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectTimeout("connect timed out", request=request)


def _read_timeout_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("read timed out", request=request)


def _truncated_handler(request: httpx.Request) -> httpx.Response:
    class _ShortStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"short"
            raise httpx.RemoteProtocolError(
                "peer closed connection without sending complete message body"
            )

    return httpx.Response(200, headers={"content-length": "100"}, stream=_ShortStream())


class _FailingStream(httpx.SyncByteStream):
    def __init__(self, request: httpx.Request) -> None:
        self._request = request

    def __iter__(self):
        yield b"partial"
        raise httpx.ReadTimeout("read timed out", request=self._request)


def test_classification_taxonomy() -> None:
    request = httpx.Request("GET", "https://college.ac.in/x")
    dns = httpx.ConnectError("Name or service not known", request=request)
    dns.__cause__ = socket.gaierror(-2, "Name or service not known")
    assert classify_exception(dns).kind == "dns_failure"
    # DNS is a transport fault like any other: a link that disappears and comes
    # back is retried (bounded, spaced by the outage guard), never hammered.
    assert classify_exception(dns).retryable is True

    assert classify_exception(httpx.ConnectTimeout("x", request=request)).kind == (
        "connect_timeout"
    )
    assert classify_exception(httpx.ReadTimeout("x", request=request)).retryable is True
    assert (
        classify_exception(httpx.ConnectError("certificate verify failed", request=request)).kind
        == "tls_error"
    )
    assert (
        classify_exception(
            httpx.RemoteProtocolError(
                "peer closed connection without sending complete message body", request=request
            )
        ).kind
        == "truncated_body"
    )
    assert classify_exception(httpx.ReadError("reset", request=request)).kind == (
        "connection_reset"
    )


def test_dns_failure_is_retried_but_bounded() -> None:
    sleeper = RecordingSleeper()
    tier = HttpxFetcher(
        transport=httpx.MockTransport(_dns_handler),
        retry=RetryPolicy(max_attempts=3),
        sleeper=sleeper,
        # A high threshold keeps the outage guard out of this assertion: we are
        # testing the per-request retry budget, not the breaker.
        guard=NetworkGuard(threshold=99),
    )
    calls = {"n": 0}

    def counted(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return _dns_handler(request)

    tier._client = make_client(
        timeouts=Timeouts(connect=1.0), transport=httpx.MockTransport(counted)
    )
    tier._owns_client = True

    with pytest.raises(httpx.ConnectError):
        tier.fetch(FetchRequest(url="https://college.ac.in/page"))

    assert calls["n"] == 3, "DNS is retried, but only within the bounded budget"
    assert len(sleeper.delays) == 2
    assert sleeper.total < 5.0, "backoff must stay bounded"
    tier.close()


def test_connect_timeout_is_retried_but_bounded() -> None:
    sleeper = RecordingSleeper()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return _connect_timeout_handler(request)

    tier = HttpxFetcher(
        transport=httpx.MockTransport(handler),
        retry=RetryPolicy(max_attempts=3),
        sleeper=sleeper,
        guard=NetworkGuard(threshold=10),
    )
    with pytest.raises(httpx.ConnectTimeout):
        tier.fetch(FetchRequest(url="https://college.ac.in/page"))

    assert calls["n"] == 3
    assert len(sleeper.delays) == 2
    assert sleeper.total < 3.0, "backoff must stay bounded"
    tier.close()


def test_read_timeout_mid_body_is_one_bounded_failure() -> None:
    sleeper = RecordingSleeper()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_FailingStream(request))

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.ReadTimeout):
            request_with_retries(
                client,
                "GET",
                "https://college.ac.in/big.pdf",
                retry=RetryPolicy(max_attempts=2),
                sleep=sleeper,
            )
    finally:
        client.close()
    assert len(sleeper.delays) == 1


def test_429_numeric_retry_after_is_honoured() -> None:
    sleeper = RecordingSleeper()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "2.5"})
        return httpx.Response(200, content=b"ok")

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        response = request_with_retries(
            client,
            "GET",
            "https://searx.example/search",
            retry=RetryPolicy(max_attempts=2),
            sleep=sleeper,
        )
    finally:
        client.close()

    assert response.status_code == 200
    assert sleeper.delays == [2.5]


def test_429_http_date_retry_after_is_honoured() -> None:
    sleeper = RecordingSleeper()
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=10), usegmt=True)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": when})
        return httpx.Response(200, content=b"ok")

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        response = request_with_retries(
            client,
            "GET",
            "https://searx.example/search",
            retry=RetryPolicy(max_attempts=2),
            sleep=sleeper,
        )
    finally:
        client.close()

    assert response.status_code == 200
    assert len(sleeper.delays) == 1
    assert 8.0 <= sleeper.delays[0] <= 10.0


def test_retry_after_cap_and_parse() -> None:
    assert parse_retry_after("99999") == 99999.0
    sleeper = RecordingSleeper()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "99999"})

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        response = request_with_retries(
            client,
            "GET",
            "https://x.example/",
            retry=RetryPolicy(max_attempts=2, max_retry_after=30.0),
            sleep=sleeper,
        )
    finally:
        client.close()
    assert response.status_code == 429
    assert sleeper.delays == [30.0]


def test_5xx_then_success() -> None:
    sleeper = RecordingSleeper()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=b"ok")

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        response = request_with_retries(
            client,
            "GET",
            "https://x.example/",
            retry=RetryPolicy(max_attempts=2),
            sleep=sleeper,
        )
    finally:
        client.close()
    assert response.status_code == 200
    assert calls["n"] == 2


def test_truncated_body_is_retryable() -> None:
    sleeper = RecordingSleeper()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return _truncated_handler(request)

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.RemoteProtocolError):
            request_with_retries(
                client,
                "GET",
                "https://x.example/",
                retry=RetryPolicy(max_attempts=2),
                sleep=sleeper,
            )
    finally:
        client.close()
    assert calls["n"] == 2


def test_total_outage_trips_the_breaker() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return _connect_timeout_handler(request)

    guard = NetworkGuard(threshold=2)
    client = make_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.ConnectTimeout):
            request_with_retries(
                client,
                "GET",
                "https://a.example/",
                retry=RetryPolicy(max_attempts=1),
                guard=guard,
            )
        with pytest.raises(NetworkUnavailable) as excinfo:
            request_with_retries(
                client,
                "GET",
                "https://b.example/",
                retry=RetryPolicy(max_attempts=1),
                guard=guard,
            )
    finally:
        client.close()

    assert "network_unavailable" in str(excinfo.value)
    assert guard.state()["tripped"] is True
    assert calls["n"] == 2, "the third call must not touch the network"


def test_ladder_aborts_on_outage_instead_of_per_item_failures() -> None:
    clock = Clock()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return _connect_timeout_handler(request)

    tier = HttpxFetcher(
        transport=httpx.MockTransport(handler),
        retry=RetryPolicy(max_attempts=1),
        sleeper=RecordingSleeper(),
    )
    ladder = FetchLadder(
        fetchers=[tier],
        robots=RobotsCache(fetch=lambda url: (404, ""), clock=clock),
        politeness=PolitenessManager(clock=clock, jitter=0.0),
        clock=clock,
        sleeper=lambda seconds: clock.advance(seconds),
        guard=NetworkGuard(threshold=2),
    )

    first = ladder.fetch("https://a.example/page")
    assert first.status == 0
    assert first.error is not None and first.error.startswith("connect_timeout")

    # The second failure trips the breaker inside the tier; the third URL never
    # reaches the network at all.
    with pytest.raises(NetworkUnavailable):
        ladder.fetch("https://b.example/page")
    with pytest.raises(NetworkUnavailable):
        ladder.fetch("https://c.example/page")
    assert calls["n"] == 2


def test_single_host_timeouts_do_not_trip_the_breaker() -> None:
    """A single slow/unreachable host must never look like a global outage."""

    guard = NetworkGuard(threshold=3, min_hosts=2)
    fault = NetworkFault("connect_timeout", "connect_timeout", True, "connect timed out")
    for _ in range(6):
        guard.record_failure("du.ac.in", fault)

    assert guard.state()["tripped"] is False
    assert guard.state()["distinct_hosts"] == 1
    # The breaker is still armed, not silently disabled.
    guard.check()


def test_multi_host_timeouts_trip_the_breaker() -> None:
    """Failures across >= min_hosts distinct domains still fast-abort."""

    guard = NetworkGuard(threshold=3, min_hosts=2)
    fault = NetworkFault("connect_timeout", "connect_timeout", True, "connect timed out")
    guard.record_failure("a.example", fault)
    guard.record_failure("a.example", fault)
    assert guard.state()["tripped"] is False  # only one host so far
    guard.record_failure("b.example", fault)  # 3 events, 2 distinct hosts

    assert guard.state()["tripped"] is True
    with pytest.raises(NetworkUnavailable) as excinfo:
        guard.check()
    assert "network_unavailable" in str(excinfo.value)
    assert "2 distinct domains" in (guard.reason or "")


def test_success_resets_the_outage_streak() -> None:
    """Any successful fetch clears the streak before it can trip."""

    guard = NetworkGuard(threshold=3, min_hosts=2)
    fault = NetworkFault("connect_timeout", "connect_timeout", True, "connect timed out")
    guard.record_failure("a.example", fault)
    guard.record_failure("b.example", fault)
    guard.record_success()  # a 2xx on any host proves the link is up
    assert guard.state()["failures"] == 0

    guard.record_failure("a.example", fault)
    guard.record_failure("b.example", fault)
    assert guard.state()["tripped"] is False  # only 2 events since the reset


# ------------------------------------------------- outage state machine (budget)


def _dns_fault() -> NetworkFault:
    return NetworkFault("dns_failure", "dns_failure", True, "name or service not known")


def _outage_guard(clock: Clock, **overrides) -> NetworkGuard:
    options = {
        "threshold": 2,
        "min_hosts": 2,
        "outage_budget_s": 600.0,
        "probe_interval_s": 30.0,
        "max_probe_interval_s": 300.0,
        "clock": clock.monotonic,
        "sleeper": clock.advance,
        "rng": lambda: 1.0,
    }
    options.update(overrides)
    return NetworkGuard(**options)


def test_transient_outage_recovers_and_resets_the_budget() -> None:
    """The link disappears, then comes back: back off, probe, resume."""
    clock = Clock()
    guard = _outage_guard(clock)
    guard.record_failure("a.example", _dns_fault())
    guard.record_failure("b.example", _dns_fault())
    assert guard.state()["outage"] is True
    assert guard.state()["tripped"] is True

    # check() waits for the first probe instead of aborting: budget is 600 s.
    guard.check()
    assert 0 < clock.monotonic() <= 30.0

    # The probe got an answer -> outage closed, counters reset, work resumes.
    guard.record_success()
    assert guard.state()["tripped"] is False
    assert guard.state()["outage"] is False
    assert guard.state()["recoveries"] == 1
    guard.check()  # no wait, no raise


def test_transient_dns_outage_recovers_within_budget() -> None:
    """One request survives a link that disappears for two attempts."""
    clock = Clock()
    guard = _outage_guard(
        clock, threshold=2, min_hosts=1, probe_interval_s=10.0
    )
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            exc = httpx.ConnectError("Name or service not known", request=request)
            exc.__cause__ = socket.gaierror(-2, "Name or service not known")
            raise exc
        return httpx.Response(200, content=b"ok")

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        response = request_with_retries(
            client,
            "GET",
            "https://a.example/",
            retry=RetryPolicy(max_attempts=3),
            guard=guard,
            sleep=lambda seconds: clock.advance(seconds),
        )
    finally:
        client.close()

    assert response.status_code == 200
    assert calls["n"] == 3
    assert guard.state()["recoveries"] == 1
    assert guard.state()["tripped"] is False


def test_sustained_outage_aborts_after_the_budget() -> None:
    clock = Clock()
    guard = _outage_guard(
        clock, outage_budget_s=100.0, probe_interval_s=10.0, max_probe_interval_s=40.0
    )
    guard.record_failure("a.example", _dns_fault())
    guard.record_failure("b.example", _dns_fault())

    with pytest.raises(NetworkUnavailable) as excinfo:
        while True:
            guard.check()  # sleeps the probe backoff (advances the clock)
            guard.record_failure("a.example", _dns_fault())

    assert "budget" in str(excinfo.value)
    assert clock.monotonic() == pytest.approx(100.0, abs=0.001), "never past the budget"
    assert guard.state()["aborted"] is True
    # Once aborted, every further check raises without touching the network.
    with pytest.raises(NetworkUnavailable):
        guard.check()


def test_probe_backoff_grows_exponentially_and_caps() -> None:
    clock = Clock()
    guard = _outage_guard(
        clock, outage_budget_s=10_000.0, probe_interval_s=10.0, max_probe_interval_s=40.0
    )
    guard.record_failure("a.example", _dns_fault())
    guard.record_failure("b.example", _dns_fault())

    waits: list[float] = []
    for _ in range(5):
        before = clock.monotonic()
        guard.check()
        waits.append(clock.monotonic() - before)
        guard.record_failure("a.example", _dns_fault())

    assert waits == [10.0, 20.0, 40.0, 40.0, 40.0]


# ------------------------------------------- connectivity probe (is it us?)


def _probe_ok() -> ProbeReport:
    return ProbeReport(True, (ProbeAttempt("https://probe.example/", True, 0.01, "http_204"),))


def _probe_failed() -> ProbeReport:
    return ProbeReport(
        False, (ProbeAttempt("https://probe.example/", False, 5.0, "ConnectTimeout: timed out"),)
    )


def test_healthy_probe_keeps_per_host_failures_from_aborting() -> None:
    """Dead crawled hosts are per-host failures while a known-good endpoint answers.

    drained13v: du.ac.in and telangana.gov.in timed out while google.com
    answered from the same host - the network was up and the crawl aborted.
    """
    clock = Clock()
    calls = {"n": 0}

    def probe() -> ProbeReport:
        calls["n"] += 1
        return _probe_ok()

    # budget 0 would abort the moment the breaker trips without a probe.
    guard = _outage_guard(clock, outage_budget_s=0.0, probe=probe)
    fault = NetworkFault("connect_timeout", "connect_timeout", True, "connect timed out")
    guard.record_failure("du.ac.in", fault)
    guard.record_failure("telangana.gov.in", fault)

    assert guard.state()["tripped"] is False
    assert guard.state()["outage"] is False
    guard.check()  # must not raise: the probe proved the link is up
    assert calls["n"] == 1
    assert guard.state()["connectivity_probes"] == 1
    assert guard.probe_history()[-1]["attempts"][0] == {
        "url": "https://probe.example/",
        "ok": True,
        "latency_s": 0.01,
        "detail": "http_204",
    }


def test_probe_result_is_reused_within_the_probe_interval() -> None:
    """A second suspicion right after a probe must not probe again (no hammer)."""
    clock = Clock()
    calls = {"n": 0}

    def probe() -> ProbeReport:
        calls["n"] += 1
        return _probe_ok()

    guard = _outage_guard(clock, outage_budget_s=0.0, probe=probe)
    fault = NetworkFault("connect_timeout", "connect_timeout", True, "connect timed out")
    for _ in range(2):
        guard.record_failure("a.example", fault)
        guard.record_failure("b.example", fault)
    assert calls["n"] == 1


def test_fetch_success_invalidates_a_failed_probe() -> None:
    """A real answer outranks a cached negative probe: the next suspicion probes."""
    clock = Clock()
    reports = [_probe_failed(), _probe_ok()]
    guard = _outage_guard(clock, outage_budget_s=0.0, probe=lambda: reports.pop(0))
    guard.record_failure("a.example", _dns_fault())
    guard.record_failure("b.example", _dns_fault())  # probe fails -> outage
    assert guard.state()["outage"] is True

    guard.record_success()  # a fetch answered -> outage closed, negative probe dropped
    guard.record_failure("a.example", _dns_fault())
    guard.record_failure("b.example", _dns_fault())  # probes again (ok this time)

    assert guard.state()["tripped"] is False
    assert guard.state()["connectivity_probes"] == 2


def test_failing_probe_aborts_the_stage() -> None:
    """When the probe fails too, the outage is real and the stage stops honestly."""
    clock = Clock()
    calls = {"n": 0}

    def probe() -> ProbeReport:
        calls["n"] += 1
        return _probe_failed()

    guard = _outage_guard(clock, outage_budget_s=0.0, probe=probe)
    guard.record_failure("a.example", _dns_fault())
    guard.record_failure("b.example", _dns_fault())

    with pytest.raises(NetworkUnavailable) as excinfo:
        guard.check()
    assert "Connectivity probe failed too" in str(excinfo.value)
    # The trip-time probe is reused by the abort right after it: one request.
    assert calls["n"] == 1
    assert guard.state()["aborted"] is True


def test_no_probe_keeps_abort_on_trip() -> None:
    """No configured probe = historical behaviour, documented in acquire.yaml."""
    clock = Clock()
    guard = _outage_guard(clock, outage_budget_s=0.0)
    assert guard.probe is None
    guard.record_failure("a.example", _dns_fault())
    guard.record_failure("b.example", _dns_fault())
    with pytest.raises(NetworkUnavailable):
        guard.check()
    assert guard.probe_history() == []


def test_probe_timeout_is_bounded() -> None:
    seen: list[Timeouts] = []

    def factory(timeouts: Timeouts) -> httpx.Client:
        seen.append(timeouts)
        return make_client(transport=httpx.MockTransport(_read_timeout_handler), timeouts=timeouts)

    probe = build_connectivity_probe(
        ["https://probe.example/"], timeout_s=2.5, client_factory=factory
    )
    assert probe is not None
    report = probe()

    assert report.ok is False
    assert report.attempts[0].url == "https://probe.example/"
    assert report.attempts[0].ok is False
    assert seen and seen[0].total == pytest.approx(2.5)
    assert max(seen[0].connect, seen[0].read, seen[0].write, seen[0].pool) <= 2.5


def test_probe_never_exceeds_its_wall_clock_budget() -> None:
    now = {"t": 0.0}
    requested: list[float | None] = []

    def factory(timeouts: Timeouts) -> httpx.Client:
        requested.append(timeouts.total)
        now["t"] += 6.0  # one hanging attempt already costs more than the budget
        return make_client(transport=httpx.MockTransport(_read_timeout_handler), timeouts=timeouts)

    probe = build_connectivity_probe(
        ["https://a.example/", "https://b.example/"],
        timeout_s=5.0,
        client_factory=factory,
        clock=lambda: now["t"],
    )
    assert probe is not None
    report = probe()

    assert report.ok is False
    assert requested == [5.0]  # no time left: the second URL is never requested
    assert [attempt.url for attempt in report.attempts] == [
        "https://a.example/",
        "https://b.example/",
    ]
    assert report.attempts[1].detail == "probe deadline exhausted"


def test_probe_falls_through_to_the_next_url_and_any_answer_counts() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if "first" in str(request.url):
            raise httpx.ConnectError("no route to host", request=request)
        return httpx.Response(503)

    probe = build_connectivity_probe(
        ["https://first.example/", "https://second.example/"],
        timeout_s=3.0,
        client_factory=lambda timeouts: make_client(
            transport=httpx.MockTransport(handler), timeouts=timeouts
        ),
    )
    assert probe is not None
    report = probe()

    assert requests == ["https://first.example/", "https://second.example/"]
    # Any HTTP answer (even 503) proves the link is up; the endpoint's own
    # health is not what the probe is testing.
    assert report.ok is True
    assert [attempt.ok for attempt in report.attempts] == [False, True]


def test_http_404_is_not_a_network_outage() -> None:
    guard = NetworkGuard(threshold=1, min_hosts=1)
    client = make_client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    try:
        response = request_with_retries(client, "GET", "https://a.example/missing", guard=guard)
    finally:
        client.close()

    assert response.status_code == 404
    assert guard.state()["failures"] == 0
    assert guard.state()["outage"] is False
    # An explicit HTTP fault record is ignored by the outage counter too.
    guard.record_failure("a.example", NetworkFault("not_found", "not_found", False, "HTTP 404"))
    assert guard.state()["failures"] == 0
    assert guard.state()["tripped"] is False


def test_read_timeout_is_not_a_global_outage() -> None:
    """A slow server is a host/request problem, not a dead link."""
    guard = NetworkGuard(threshold=1, min_hosts=1)
    fault = NetworkFault("read_timeout", "read_timeout", True, "read timed out")
    for _ in range(5):
        guard.record_failure("a.example", fault)
    assert guard.state()["tripped"] is False
    guard.check()  # still armed, not tripped


def test_tls_certificate_error_is_not_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectError("certificate verify failed", request=request)

    client = make_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.ConnectError):
            request_with_retries(
                client,
                "GET",
                "https://a.example/",
                retry=RetryPolicy(max_attempts=3),
                sleep=lambda _seconds: None,
            )
    finally:
        client.close()

    assert calls["n"] == 1, "a bad certificate does not improve by asking again"


def test_backoff_is_bounded_and_jittered() -> None:
    retry = RetryPolicy(max_attempts=10, base_delay=0.5, max_delay=30.0)
    for attempt in range(1, 20):
        for rng in (lambda: 0.0, lambda: 1.0):
            assert 0.0 <= backoff_delay(attempt, retry=retry, rng=rng) <= 30.0
    assert backoff_delay(1, retry=retry, rng=lambda: 1.0) == 0.5
    assert backoff_delay(2, retry=retry, rng=lambda: 1.0) == 1.0
    assert backoff_delay(20, retry=retry, rng=lambda: 1.0) == 30.0


def test_outage_budget_is_registry_driven() -> None:
    policy = fetch_policy_from_mapping(
        {
            "outage": {
                "budget_s": 900,
                "probe_interval_s": 15,
                "probe_max_interval_s": 120,
            }
        }
    )
    guard = build_guard(policy)
    assert guard.outage_budget_s == 900.0
    assert guard.probe_interval_s == 15.0
    assert guard.max_probe_interval_s == 120.0
    # Absent block: the documented default budget, never an unbounded wait.
    default_guard = build_guard(fetch_policy_from_mapping({}))
    assert default_guard.outage_budget_s == 600.0
    assert default_guard.probe_interval_s == 30.0
    # 0 is meaningful: abort as soon as the outage is detected.
    assert fetch_policy_from_mapping({"outage": {"budget_s": 0}}).outage_budget_s == 0.0


def test_connectivity_probe_is_registry_driven() -> None:
    policy = fetch_policy_from_mapping(
        {
            "outage": {
                "probe_urls": ["https://probe.example/", " https://backup.example/ ", ""],
                "probe_timeout_s": 2.5,
            }
        }
    )
    assert policy.outage_probe_urls == ("https://probe.example/", "https://backup.example/")
    assert policy.outage_probe_timeout_s == 2.5
    # A scalar URL is accepted; absent means no probe (historical behaviour).
    assert fetch_policy_from_mapping(
        {"outage": {"probe_urls": "https://probe.example/"}}
    ).outage_probe_urls == ("https://probe.example/",)
    assert fetch_policy_from_mapping({}).outage_probe_urls == ()
    assert fetch_policy_from_mapping({}).outage_probe_timeout_s == 5.0


def test_build_guard_attaches_the_registry_probe() -> None:
    # No probe configured: the guard keeps abort-on-trip behaviour.
    assert build_guard(fetch_policy_from_mapping({})).probe is None
    guard = build_guard(
        fetch_policy_from_mapping(
            {"outage": {"probe_urls": ["https://probe.example/"], "probe_timeout_s": 1.5}}
        )
    )
    assert guard.probe is not None


def test_single_slow_host_does_not_abort_the_ladder() -> None:
    """One dead host gets per-host backoff; other hosts still fetch normally."""

    clock = Clock()

    def handler(request: httpx.Request) -> httpx.Response:
        if "naac.du.ac.in" in str(request.url):
            return _connect_timeout_handler(request)
        return httpx.Response(200, text="ok")

    tier = HttpxFetcher(
        transport=httpx.MockTransport(handler),
        retry=RetryPolicy(max_attempts=1),
        sleeper=RecordingSleeper(),
    )
    ladder = FetchLadder(
        fetchers=[tier],
        robots=RobotsCache(fetch=lambda url: (404, ""), clock=clock),
        politeness=PolitenessManager(clock=clock, jitter=0.0),
        clock=clock,
        sleeper=lambda seconds: clock.advance(seconds),
        guard=NetworkGuard(threshold=3, min_hosts=2),
    )

    # Repeated connect_timeouts to one host never abort the stage.
    for _ in range(4):
        result = ladder.fetch("https://naac.du.ac.in/page")
        assert result.status == 0
        assert result.error is not None and result.error.startswith("connect_timeout")

    # A different host is still fetched successfully afterwards.
    other = ladder.fetch("https://ncahp.example.org/page")
    assert other.ok
    assert other.status == 200

    # The dead host was backed off (per-host mechanism), not globally aborted.
    assert ladder.politeness._backoff_remaining("du.ac.in") > 0
    assert ladder.guard.state()["tripped"] is False


def test_build_guard_reads_registry_outage_block() -> None:
    """Thresholds come from config, not code (invariant 7)."""

    policy = fetch_policy_from_mapping(
        {"outage": {"threshold": 4, "min_hosts": 3, "window_s": 90}}
    )
    guard = build_guard(policy)
    assert guard.threshold == 4
    assert guard.min_hosts == 3
    assert guard.window_s == 90

    # Sensible defaults when the block is absent.
    default_guard = build_guard(fetch_policy_from_mapping({}))
    assert default_guard.threshold == 3
    assert default_guard.min_hosts == 2


def test_adaptive_backoff_is_per_host_and_capped() -> None:
    clock = Clock()
    politeness = PolitenessManager(clock=clock, jitter=0.0)
    url = "https://college.ac.in/page"

    politeness.note_timeout(url)
    first = politeness.delay_for("https://college.ac.in/other")
    politeness.note_timeout(url)
    second = politeness.delay_for("https://college.ac.in/other")

    assert first == 2.0
    assert second == 4.0
    # A different host is unaffected.
    assert politeness.delay_for("https://other.ac.in/x") == 0.0

    for _ in range(20):
        politeness.note_timeout(url)
    assert politeness.delay_for("https://college.ac.in/other") <= 300.0
    # An HTTP answer resets the host's timeout streak.
    politeness.record_response(url, 200)
    assert politeness.delay_for("https://college.ac.in/other") == 0.0


# ---------------------------------------------------------------- browser tier


def test_browser_error_taxonomy() -> None:
    assert classify_browser_error("net::ERR_NAME_NOT_RESOLVED").kind == "dns_failure"
    assert classify_browser_error("net::ERR_INTERNET_DISCONNECTED").kind == ("network_unreachable")
    assert classify_browser_error("net::ERR_CONNECTION_TIMED_OUT").kind == ("connect_timeout")
    assert classify_browser_error("Timeout 20000ms exceeded").retryable is True
    assert classify_browser_error("Target crashed").kind == "browser_crash"
    assert classify_browser_error("Frame was detached").retryable is True
    assert classify_browser_error("something else").retryable is False


def test_browser_policy_is_env_driven() -> None:
    policy = BrowserPolicy.from_env(
        {
            "FMD_BROWSER_NAV_TIMEOUT_MS": "9000",
            "FMD_BROWSER_BLOCK_ASSETS": "0",
            "FMD_BROWSER_MAX_CONCURRENCY_PER_DOMAIN": "1",
        }
    )
    assert policy.navigation_timeout_ms == 9000
    assert policy.block_assets is False
    assert policy.max_concurrency_per_domain == 1
    # A bad value falls back to the safe default instead of raising mid-run.
    assert (
        BrowserPolicy.from_env({"FMD_BROWSER_NAV_TIMEOUT_MS": "nope"}).navigation_timeout_ms
        == 20_000
    )


def test_mcp_browser_refuses_post_before_any_server_call() -> None:
    from fmd.fetch.mcp_browser import PlaywrightMCPFetcher

    def _no_session() -> None:
        raise AssertionError("no session may be created for a non-GET request")

    tier = PlaywrightMCPFetcher(session_factory=_no_session)
    with pytest.raises(Exception) as excinfo:
        tier.fetch(FetchRequest(url="https://x.example/", method="POST", body=b"x"))
    assert "cannot faithfully replay" in str(excinfo.value)


# ------------------------------------------------------------ download helpers


def _load_hf_download(monkeypatch) -> types.ModuleType:
    stub = types.ModuleType("huggingface_hub")
    stub.HfApi = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", stub)
    spec = importlib.util.spec_from_file_location(
        "hf_download_under_test", REPO_ROOT / "scripts" / "hf_download.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_range_ignored_resume_restarts_never_appends(monkeypatch) -> None:
    module = _load_hf_download(monkeypatch)
    action, _reason = module.plan_resume(1_000, 200, None, 2_000)
    assert action == "restart"


def test_range_resume_requires_matching_offset_and_total(monkeypatch) -> None:
    module = _load_hf_download(monkeypatch)
    assert module.plan_resume(500, 206, "bytes 500-999/1000", 1000)[0] == "append"
    assert module.plan_resume(500, 206, "bytes 0-999/1000", 1000)[0] == "error"
    assert module.plan_resume(500, 206, "bytes 500-999/2000", 1000)[0] == "error"
    assert module.plan_resume(500, 206, None, 1000)[0] == "error"
    assert module.plan_resume(0, 200, None, 1000)[0] == "append"


def test_download_retry_after_parses_seconds_and_dates(monkeypatch) -> None:
    module = _load_hf_download(monkeypatch)
    assert module.parse_retry_after("12") == 12.0
    assert module.parse_retry_after("99999") == module.MAX_RETRY_AFTER
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=5), usegmt=True)
    assert 3.0 <= module.parse_retry_after(when) <= 5.0
