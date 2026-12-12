"""Offline reproductions of the three scrape-yield failure modes.

No network, no Postgres, no model server: fake tiers/fetchers only. Each test
names one concrete failure from ``data/scrape-failures/failures-202611.jsonl``
or the 2026-11-30 stage-1 validation run and asserts the *improved* behaviour.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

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

from fmd.adapters.institution_site import InstitutionSiteAdapter
from fmd.adapters.links import is_rejected_url, registry_reject_patterns
from fmd.discover.base import DocumentRef
from fmd.fetch.robots import RobotsCache, _robots_url
from fmd.fetch.types import FetchRequest, FetchResult
from fmd.frontier.queue import Frontier
from fmd.frontier.state import InMemoryDomainStateStore
from fmd.net.policy import (
    DEFAULT_RETRY,
    TIMEOUT_FAULT_KINDS,
    Timeouts,
    ca_context,
    canonical_url,
    error_fault_kind,
    fetch_policy_from_mapping,
    get_fetch_policy,
    request_with_retries,
)
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary

UA = "findMyDreamCollege/0.1 (+https://example.org/contact; research crawler)"
STALE_PLACEHOLDER = "https://www.svvu.edu.in/naac-stations/xxxxxxxxx/"
STALE_AIIMS = "https://www.aiims.edu/en/courses.html"
GOOD_URL = "https://college.ac.in/naac/ssr-2024.pdf"


def _summary() -> RunSummary:
    return RunSummary(run_id="probe", stage="crawl", started_at=datetime.now(UTC))


def _crawler(
    frontier: Frontier,
    adapter: Any,
    fetcher: Any,
    *,
    reject_patterns: tuple[str, ...] | None = None,
) -> Crawler:
    documents = MemoryDocuments()
    return Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=None,
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda _source: adapter,
        sources=[FakeSource(id="fixture")],
        url_reject_patterns=reject_patterns,
    )


def _ref(url: str) -> DocumentRef:
    return DocumentRef(url=url, source_id="fixture", metadata={})


# --------------------------------------------------------------------------- 1a


def test_registry_rejects_placeholder_and_observed_stale_paths() -> None:
    patterns = registry_reject_patterns()
    assert patterns, "config/sources.yaml:url_reject_patterns must drive the gate"
    assert is_rejected_url(STALE_PLACEHOLDER, patterns)
    assert is_rejected_url("https://www.svvu.edu.in/naac-stations/xxxxxxxxxx", patterns)
    assert is_rejected_url(STALE_AIIMS, patterns)
    assert is_rejected_url(
        "https://www.aiims.edu/en/index.php/about-aiims/courses-offered.html", patterns
    )
    assert not is_rejected_url(GOOD_URL, patterns)
    assert not is_rejected_url(
        "https://www.nirfindia.org/Rankings/2025/MedicalRanking.html", patterns
    )


def test_planner_drops_stale_refs_before_enqueue() -> None:
    frontier = make_frontier()
    adapter = FakeAdapter([_ref(STALE_PLACEHOLDER), _ref(GOOD_URL)])
    crawler = _crawler(
        frontier, adapter, FakeFetcher({}), reject_patterns=registry_reject_patterns()
    )

    summary = _summary()
    crawler.plan([FakeSource(id="fixture")], summary=summary)

    assert summary.counts["stale_skipped"] == 1
    assert summary.counts["enqueued"] == 1
    assert frontier.repo.get(STALE_PLACEHOLDER) is None
    assert frontier.repo.get(GOOD_URL) is not None


def test_institution_adapter_does_not_enqueue_placeholder_href() -> None:
    source = FakeSource(
        id="institution_sites",
        params={
            "document_extensions": [".pdf"],
            "navigate_patterns": [r"(?i)naac"],
            "max_depth": 2,
            "max_pages_per_domain": 5,
        },
    )
    adapter = InstitutionSiteAdapter(source, ladder=FakeFetcher({}))
    html = (
        '<a href="/naac-stations/xxxxxxxxx/">NAAC criteria</a>'
        '<a href="/naac/ssr-2024.pdf">SSR report</a>'
    )
    refs = adapter.parse_listing(html, base_url="https://www.svvu.edu.in/")

    assert [ref.url for ref in refs] == ["https://www.svvu.edu.in/naac/ssr-2024.pdf"]


# --------------------------------------------------------------------------- 1b


def test_404_expires_row_with_future_stamp_and_no_yield_credit() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = "https://rgu.ac.in/cells/placement-cell"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None

    frontier.expire(url, recheck_at=clock.now() + timedelta(days=90))

    after = frontier.repo.get(url)
    assert after is not None
    assert after.state == "done"
    assert after.next_allowed_at == clock.now() + timedelta(days=90)
    assert frontier.pages_today("rgu.ac.in") == 0
    assert frontier.repo.list_due(clock.now()) == []


def test_rediscovery_cannot_pull_expired_404_back_into_the_queue() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = STALE_AIIMS
    frontier.enqueue(url)
    recheck = clock.now() + timedelta(days=90)
    frontier.expire(url, recheck_at=recheck)

    # Same upsert Crawler.plan() performs on the next run.
    from fmd.db.repositories import FrontierUpsert

    frontier.repo.enqueue(
        FrontierUpsert(
            url=url,
            domain="aiims.edu",
            priority=0,
            next_allowed_at=clock.now(),
            state="queued",
            http_method="GET",
        )
    )

    after = frontier.repo.get(url)
    assert after is not None
    assert after.state == "done"
    assert after.next_allowed_at == recheck, "the expiry stamp survives re-discovery"
    assert url not in {row.url for row in frontier.repo.list_due(clock.now())}


def test_crawler_404_process_marks_row_expired() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = "https://www.cmc.edu/academics/undergraduate-programs/"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None
    fetcher = FakeFetcher(
        {url: response(url, status=404, body="gone", headers={"content-type": "text/plain"})}
    )
    crawler = _crawler(frontier, FakeAdapter([]), fetcher)

    summary = _summary()
    crawler._process(record, summary=summary, source_id="fixture")

    assert summary.counts["rejected"] == 1
    after = frontier.repo.get(url)
    assert after is not None and after.state == "done"
    assert after.next_allowed_at > clock.now()


# --------------------------------------------------------------------------- 2


def test_robots_origin_is_canonical_https() -> None:
    url = "http://WWW.Saveetha.COM./approval-links"
    assert canonical_url(url) == "https://www.saveetha.com/approval-links"
    assert _robots_url(url) == "https://www.saveetha.com/robots.txt"
    # A canonical page URL keeps its explicit non-default port.
    assert _robots_url("https://college.ac.in:8443/a") == "https://college.ac.in:8443/robots.txt"


def test_robots_fetch_uses_short_registry_timeout() -> None:
    clock = FakeClock()
    seen: list[Timeouts | None] = []

    class Tier:
        name = "httpx"

        def fetch(self, request: FetchRequest) -> FetchResult:
            seen.append(request.timeouts)
            return FetchResult(
                url=request.url,
                final_url=request.url,
                status=200,
                body=b"User-agent: *\nAllow: /\n",
            )

    cache = RobotsCache(fetchers=[Tier()], user_agent=UA, clock=clock)
    decision = cache.decision(GOOD_URL)

    assert decision.allowed and decision.reason == "allowed"
    assert seen == [get_fetch_policy().robots_timeouts]
    assert seen[0] is not None and seen[0].read == 8.0, "robots.txt is not a 20 s page fetch"


def test_robots_tls_fault_on_first_tier_escalates_to_second_http_tier() -> None:
    clock = FakeClock()
    calls: list[str] = []

    class TlsFailure:
        name = "httpx"

        def fetch(self, request: FetchRequest) -> FetchResult:
            calls.append(self.name)
            raise httpx.ConnectError(
                "certificate verify failed", request=httpx.Request("GET", request.url)
            )

    class SecondTier:
        name = "curl_cffi"

        def fetch(self, request: FetchRequest) -> FetchResult:
            calls.append(self.name)
            return FetchResult(
                url=request.url,
                final_url=request.url,
                status=200,
                body=b"User-agent: *\nAllow: /\n",
            )

    cache = RobotsCache(fetchers=[TlsFailure(), SecondTier()], user_agent=UA, clock=clock)
    decision = cache.decision(GOOD_URL)

    assert calls == ["httpx", "curl_cffi"]
    assert decision.allowed and decision.reason == "allowed"


def test_robots_total_outage_still_abstains_conservatively() -> None:
    clock = FakeClock()

    class Broken:
        def __init__(self, name: str) -> None:
            self.name = name

        def fetch(self, request: FetchRequest) -> FetchResult:
            raise httpx.ReadTimeout("timed out", request=httpx.Request("GET", request.url))

    cache = RobotsCache(
        fetchers=[Broken("httpx"), Broken("curl_cffi")],
        user_agent=UA,
        clock=clock,
        store=InMemoryDomainStateStore(),
    )

    decision = cache.decision(GOOD_URL)

    assert not decision.allowed
    assert decision.reason == "unreachable_disallow", "invariant 9: never guess allow"
    assert cache.summary()["unreachable_disallow"] == 1


def test_tls_verification_is_never_disabled() -> None:
    assert ca_context("") is True
    assert get_fetch_policy().verify is not False
    assert isinstance(ca_context("/definitely/missing/ca.pem"), bool)
    policy = fetch_policy_from_mapping({"ca_bundle": "/definitely/missing/ca.pem"})
    assert policy.verify is True, "a bad CA path degrades to system roots, not verify=False"


# --------------------------------------------------------------------------- 3


def test_registry_timeout_and_backoff_values_are_parsed() -> None:
    policy = fetch_policy_from_mapping(
        {
            "tiers": {"httpx": {"read": 9}, "curl_cffi": {"read": 11}},
            "hosts": {"slow.ac.in": {"read": 30}},
            "retry": {"max_attempts": 2, "base_delay_s": 0.5, "max_delay_s": 8},
            "timeout_requeue_s": 123,
            "failed_recheck_days": 3,
            "max_frontier_backoff_s": 600,
        }
    )
    assert policy.timeouts.read == 9.0
    assert policy.curl_timeout == 11.0
    assert policy.for_host("https://www.slow.ac.in/a").read == 30.0
    assert policy.timeouts.read == 9.0
    assert policy.timeout_requeue_s == 123.0
    assert policy.failed_recheck_s == 3 * 86400.0
    assert policy.max_frontier_backoff_s == 600.0


def test_per_request_timeout_reaches_client_and_retries_are_bounded() -> None:
    seen: list[dict[str, Any]] = []
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions.get("timeout") or {}))
        calls["n"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.ReadTimeout):
        request_with_retries(
            client,
            "GET",
            GOOD_URL,
            retry=replace(DEFAULT_RETRY, max_attempts=2),
            retry_statuses=(),
            timeouts=Timeouts(connect=3, read=8, write=5, pool=3),
            sleep=lambda _seconds: None,
        )
    assert calls["n"] == 2, "two attempts, never an unbounded hammer"
    assert seen[0]["read"] == 8


def test_timeout_failure_is_deferred_outside_the_current_run() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = "https://www.vidyalakshmi.co.in/"
    frontier.enqueue(url)
    record = frontier.repo.get(url)
    assert record is not None
    timeout = FetchResult(
        url=url,
        final_url=url,
        status=0,
        error="read_timeout: simulated slow host",
    )
    fetcher = FakeFetcher({url: timeout})
    crawler = _crawler(frontier, FakeAdapter([]), fetcher)

    summary = _summary()
    crawler._process(record, summary=summary, source_id="fixture")

    assert error_fault_kind(timeout.error) in TIMEOUT_FAULT_KINDS
    assert summary.counts["timeout_deferred"] == 1
    after = frontier.repo.get(url)
    assert after is not None and after.state == "queued"
    assert after.next_allowed_at == clock.now() + timedelta(
        seconds=get_fetch_policy().timeout_requeue_s
    )
    # The whole point: a long run must not re-queue this ref 60 s later.
    assert frontier.repo.list_due(clock.now() + timedelta(seconds=59)) == []
    assert [row.url for row in frontier.repo.list_due(clock.now() + timedelta(seconds=1801))] == [
        url
    ]


def test_frontier_exponential_backoff_is_capped_from_registry() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = "https://flaky.ac.in/a"
    frontier.enqueue(url)
    for _ in range(4):  # below max_attempts: still a retry, capped by policy
        frontier.fail(url)

    record = frontier.repo.get(url)
    assert record is not None
    assert record.state == "queued"
    assert record.next_allowed_at <= clock.now() + timedelta(
        seconds=get_fetch_policy().max_frontier_backoff_s
    )

    # The attempt that exhausts the budget parks the row for the recheck
    # cooldown instead of retrying it forever.
    frontier.fail(url)
    parked = frontier.repo.get(url)
    assert parked is not None
    assert parked.state == "failed"
    assert parked.next_allowed_at == clock.now() + timedelta(
        seconds=get_fetch_policy().failed_recheck_s
    )
