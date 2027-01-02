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
from fmd.fetch.ladder import FetchLadder
from fmd.fetch.robots import RobotsCache, _robots_url
from fmd.fetch.types import FetchRequest, FetchResult, RobotsDecision
from fmd.frontier.queue import Frontier
from fmd.frontier.state import InMemoryDomainStateStore
from fmd.net.policy import (
    DEFAULT_RETRY,
    TIMEOUT_FAULT_KINDS,
    Timeouts,
    ca_context,
    canonical_url,
    error_fault_kind,
    failure_is_retryable,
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
    revive_max_per_run: int | None = None,
    saturation_threshold: float | None = None,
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
        revive_max_per_run=revive_max_per_run,
        saturation_threshold=saturation_threshold,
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
    assert after.expired_at == after.next_allowed_at
    assert frontier.stats.domain_yield("rgu.ac.in") == (0, 0)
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


def test_canonical_url_folds_backslash_paths_for_special_schemes() -> None:
    # Site-published backslash hrefs soft-404 at HTTP 200; WHATWG treats \\
    # as a path separator for special schemes, so the fold happens here.
    assert (
        canonical_url(r"https://college.ac.in/assets\IQAC\AQAR-2016-17.pdf")
        == "https://college.ac.in/assets/IQAC/AQAR-2016-17.pdf"
    )
    # Authority terminator and scheme separator fold too.
    assert (
        canonical_url(r"https://college.ac.in\assets\x.pdf") == "https://college.ac.in/assets/x.pdf"
    )
    assert canonical_url(r"https:\college.ac.in\assets") == "https://college.ac.in/assets"
    # Query and fragment backslashes are DATA (WHATWG): preserved verbatim.
    assert (
        canonical_url(r"https://college.ac.in/a\b?x=1\2#frag\z")
        == r"https://college.ac.in/a/b?x=1\2#frag\z"
    )
    # Non-special schemes keep their backslashes (path separator rule is
    # special-schemes only).
    assert canonical_url(r"custom://host.ac.in/a\b") == r"custom://host.ac.in/a\b"
    # Normal URLs are unchanged (scheme preserved at enqueue's preference).
    normal = "https://college.ac.in/assets/IQAC/AQAR-2016-17.pdf"
    assert canonical_url(normal, prefer_https=False) == normal
    assert (
        canonical_url("http://college.ac.in/a/b.pdf?x=1", prefer_https=False)
        == "http://college.ac.in/a/b.pdf?x=1"
    )


def test_frontier_enqueue_stores_backslash_url_in_slash_form() -> None:
    frontier = make_frontier()
    backslash_url = r"https://college.ac.in/assets\IQAC\AQAR-2016-17.pdf"
    slash_url = "https://college.ac.in/assets/IQAC/AQAR-2016-17.pdf"

    frontier.enqueue(backslash_url)
    assert frontier.repo.get(backslash_url) is None
    assert frontier.repo.get(slash_url) is not None

    frontier.enqueue_ref(_ref(r"https://college.ac.in\naac\ssr.pdf"))
    assert frontier.repo.get("https://college.ac.in/naac/ssr.pdf") is not None

    # A normal URL round-trips unchanged.
    frontier.enqueue(slash_url)
    assert frontier.repo.get(slash_url) is not None


def test_crawler_plan_canonicalizes_backslash_ref_and_records_it() -> None:
    frontier = make_frontier()
    backslash_url = r"https://college.ac.in/assets\IQAC\AQAR-2016-17.pdf"
    slash_url = "https://college.ac.in/assets/IQAC/AQAR-2016-17.pdf"
    adapter = FakeAdapter([_ref(backslash_url)])
    crawler = _crawler(frontier, adapter, FakeFetcher({}))

    summary = _summary()
    crawler.plan([FakeSource(id="fixture")], summary=summary)

    assert summary.counts["url_backslash_canonicalized"] == 1
    assert summary.sources[0]["url_backslash_canonicalized"] == 1
    assert frontier.repo.get(slash_url) is not None
    assert frontier.repo.get(backslash_url) is None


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


# --------------------------------------------------------------------------- 4
# --limit accounting, saturation, revive cap


def test_terminal_rows_are_counted_and_never_reset() -> None:
    """Terminal rows are visible no-op re-crawls; the upsert keeps them done."""
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    done = [f"https://college.ac.in/done-{index}.pdf" for index in range(3)]
    for url in done:
        frontier.enqueue(url)
        frontier.complete(url)
    fresh = ["https://college.ac.in/new-1.pdf", "https://college.ac.in/new-2.pdf"]
    adapter = FakeAdapter([_ref(url) for url in done + fresh])
    crawler = _crawler(frontier, adapter, FakeFetcher({}))
    summary = _summary()

    crawler.plan([FakeSource(id="fixture")], summary=summary)

    assert summary.counts["already_done"] == 3
    assert summary.counts["planned"] == 2
    assert summary.counts["enqueued"] == 5
    assert {url for url in done + fresh if frontier.repo.get(url).state == "queued"} == set(fresh)
    # 3 terminal of 5 seen is below the 0.9 threshold: not saturated.
    assert "saturated" not in summary.metadata


def test_terminal_refs_do_not_starve_a_later_source() -> None:
    """The evidence bug: an early source's done refs ate the whole budget."""
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    done_url = "https://first.ac.in/old.pdf"
    frontier.enqueue(done_url)
    frontier.complete(done_url)
    new_url = "https://second.ac.in/new.pdf"
    adapters = {
        "first": FakeAdapter([_ref(done_url)]),
        "second": FakeAdapter([_ref(new_url)]),
    }
    documents = MemoryDocuments()
    crawler = Crawler(
        frontier=frontier,
        fetcher=FakeFetcher({}),
        store=None,
        documents=documents,
        snapshots=MemorySnapshots(MemoryExtractions(), documents),
        adapter_factory=lambda source: adapters[source.id],
        sources=[FakeSource(id="first"), FakeSource(id="second")],
    )
    summary = _summary()

    crawler.plan([FakeSource(id="first"), FakeSource(id="second")], summary=summary)

    assert summary.counts["already_done"] == 1
    assert summary.counts["planned"] == 1
    assert frontier.repo.get(new_url).state == "queued"
    assert frontier.repo.get(done_url).state == "done"


def test_saturated_scale_run_is_recorded_as_a_warning_not_a_failure() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    done = [f"https://college.ac.in/done-{index}.pdf" for index in range(9)]
    for url in done:
        frontier.enqueue(url)
        frontier.complete(url)
    fresh = "https://college.ac.in/new.pdf"
    adapter = FakeAdapter([_ref(url) for url in done] + [_ref(fresh)])
    crawler = _crawler(frontier, adapter, FakeFetcher({}), saturation_threshold=0.9)
    summary = _summary()

    crawler.plan([FakeSource(id="fixture")], summary=summary)

    assert summary.counts["already_done"] == 9
    assert summary.counts["planned"] == 1
    assert summary.metadata["saturated"] is True
    # Plan-candidate saturation is explicit and NOT a claim that drain did no work.
    assert summary.metadata["saturation_scope"] == "plan_candidates"
    assert summary.metadata["saturation"] == {
        "ratio": 0.9,
        "threshold": 0.9,
        "already_done": 9,
        "already_failed": 0,
        "planned": 1,
    }


def test_revive_due_is_capped_so_retries_do_not_starve_new_work() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    urls = [f"https://college.ac.in/retry-{index}.pdf" for index in range(3)]
    for url in urls:
        frontier.enqueue(url)
        frontier.repo.set_state(url, "failed", attempts=frontier.max_attempts)
        frontier.repo.set_next_allowed_at(url, clock.now() - timedelta(seconds=1))

    assert frontier.revive_due(limit=2) == 2
    assert frontier.repo.count_by_state() == {"queued": 2, "failed": 1}
    assert frontier.revive_due(limit=2) == 1
    assert frontier.repo.count_by_state() == {"queued": 3}

    # The crawler reads the cap from the registry unless injected.
    frontier.repo.set_state(urls[0], "failed", attempts=frontier.max_attempts)
    frontier.repo.set_next_allowed_at(urls[0], clock.now() - timedelta(seconds=1))
    crawler = _crawler(frontier, FakeAdapter([]), FakeFetcher({}), revive_max_per_run=0)
    summary = _summary()
    assert crawler.revive(summary=summary) == 0
    assert summary.counts.get("revived", 0) == 0
    assert frontier.repo.get(urls[0]).state == "failed"


# --------------------------------------------------------------------------- 5
# robots observability


def test_robots_unreachable_is_distinguished_from_an_explicit_disallow() -> None:
    frontier = make_frontier()
    url = "https://college.ac.in/page"
    frontier.enqueue(url)
    decision = RobotsDecision(url=url, allowed=False, reason="unreachable_disallow")
    result = FetchResult(
        url=url, final_url=url, status=0, error="robots_disallowed", robots=decision
    )
    crawler = _crawler(frontier, FakeAdapter([]), FakeFetcher({url: result}))
    summary = _summary()
    crawler.plan([FakeSource(id="fixture")], summary=summary)

    crawler._process(frontier.repo.get(url), summary=summary, source_id="fixture")

    assert summary.counts["unreachable_disallow"] == 1
    assert summary.counts.get("blocked_by_robots", 0) == 0
    assert summary.outcomes[-1]["reason"] == "unreachable_disallow"
    assert summary.sources[0]["robots_unreachable"] == 1

    # An explicit Disallow is the site's policy answer, not a loss to retry.
    blocked_url = "https://college.ac.in/private"
    frontier.enqueue(blocked_url)
    blocked = RobotsDecision(url=blocked_url, allowed=False, reason="disallowed_by_robots")
    blocked_result = FetchResult(
        url=blocked_url,
        final_url=blocked_url,
        status=0,
        error="robots_disallowed",
        robots=blocked,
    )
    crawler = _crawler(frontier, FakeAdapter([]), FakeFetcher({blocked_url: blocked_result}))
    summary = _summary()
    crawler.plan([FakeSource(id="fixture")], summary=summary)
    crawler._process(frontier.repo.get(blocked_url), summary=summary, source_id="fixture")

    assert summary.counts["blocked_by_robots"] == 1
    assert summary.counts.get("unreachable_disallow", 0) == 0
    assert summary.outcomes[-1]["reason"] == "blocked_by_robots"
    assert summary.sources[0]["robots_blocked"] == 1


def test_fetch_ladder_persists_robots_decisions_when_a_domain_store_is_given() -> None:
    class Tier:
        name = "httpx"

        def fetch(self, request: FetchRequest) -> FetchResult:
            return FetchResult(
                url=request.url,
                final_url=request.url,
                status=200,
                body=b"User-agent: *\nDisallow: /private\n",
            )

    store = InMemoryDomainStateStore()
    ladder = FetchLadder(fetchers=[Tier()], domain_state=store)

    assert ladder.robots.store is store
    assert ladder.robots.decision("https://college.ac.in/public").allowed is True
    # Persisted per origin (CR-54), not per registrable domain.
    state = store.load("https://college.ac.in")
    assert state.robots_json is not None
    assert state.robots_json["case"] == "policy"

    # A second process sharing the store reuses the persisted policy instead of
    # re-fetching robots.txt.
    calls: list[str] = []

    class NoFetch:
        name = "httpx"

        def fetch(self, request: FetchRequest) -> FetchResult:
            calls.append(request.url)
            raise AssertionError("robots.txt must come from the persisted store")

    second = RobotsCache(fetchers=[NoFetch()], user_agent=UA, store=store)
    assert second.decision("https://college.ac.in/private/page").allowed is False
    assert calls == []


# --------------------------------------------------------------------------- 6
# timeout counter honesty


def test_timeout_at_max_attempts_is_parked_not_deferred() -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = "https://dhsgsu.ac.in/timeout"
    frontier.enqueue(url)
    frontier.repo.set_state(url, "queued", attempts=frontier.max_attempts - 1)
    timeout = FetchResult(
        url=url,
        final_url=url,
        status=0,
        error="connect_timeout: simulated dead host",
    )
    crawler = _crawler(frontier, FakeAdapter([]), FakeFetcher({url: timeout}))
    summary = _summary()

    crawler._process(frontier.repo.get(url), summary=summary, source_id="fixture")

    assert summary.counts["parked_timeout"] == 1
    assert summary.counts.get("timeout_deferred", 0) == 0
    after = frontier.repo.get(url)
    assert after is not None and after.state == "failed"
    assert after.next_allowed_at == clock.now() + timedelta(
        seconds=get_fetch_policy().failed_recheck_s
    )


def test_deferred_timeout_keeps_the_stage_ok() -> None:
    """A per-URL timeout that the frontier defers is a recorded outcome.

    The row keeps its retry state; the stage must not abort an autonomous run
    just because the link was flaky.
    """
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    url = "http://du.ac.in/uploads/new-web/09082021_PMRF-guidelines.pdf"
    frontier.enqueue(url)
    timeout = FetchResult(
        url=url,
        final_url=url,
        status=0,
        error="connect_timeout: timed out",
    )
    crawler = _crawler(frontier, FakeAdapter([]), FakeFetcher({url: timeout}))
    summary = _summary()

    crawler._process(frontier.repo.get(url), summary=summary, source_id="fixture")

    assert summary.failed is False
    assert summary.failures == []
    assert summary.counts["timeout_deferred"] == 1
    assert summary.counts["fetch_failed.connect_timeout"] == 1
    assert summary.outcomes[-1]["reason"] == "connect_timeout: timed out"
    assert summary.outcomes[-1]["retry_state"] == "queued"
    after = frontier.repo.get(url)
    assert after is not None and after.state == "queued"
    assert after.next_allowed_at == clock.now() + timedelta(
        seconds=get_fetch_policy().timeout_requeue_s
    )


def test_non_retryable_fetch_failure_still_fails_the_stage() -> None:
    """A TLS/certificate error will not improve by retrying: it is a failure."""
    frontier = make_frontier()
    url = "https://college.ac.in/broken-cert"
    frontier.enqueue(url)
    broken = FetchResult(
        url=url,
        final_url=url,
        status=0,
        error="tls_error: certificate verify failed",
    )
    crawler = _crawler(frontier, FakeAdapter([]), FakeFetcher({url: broken}))
    summary = _summary()

    crawler._process(frontier.repo.get(url), summary=summary, source_id="fixture")

    assert summary.failed is True
    assert [failure["reason"] for failure in summary.failures] == [
        "tls_error: certificate verify failed"
    ]
    assert summary.counts["fetch_failed.tls_error"] == 1
    assert summary.counts.get("timeout_deferred", 0) == 0


def test_every_attempt_failing_for_network_is_a_visible_warning(monkeypatch) -> None:
    """All attempts failing with outage kinds is surfaced, never hidden.

    It stays a warning (nothing was lost: every row is deferred for retry);
    the outage breaker owns the hard abort after its registry budget.
    """
    clock = FakeClock()
    # drain() asks for due rows with the wall clock; the frontier uses the fake
    # one. Align them so a deferred row is really deferred in this test.
    monkeypatch.setattr("fmd.orchestrate.crawl.utc", clock.now)
    frontier = make_frontier(clock=clock)
    urls = [
        "http://du.ac.in/uploads/new-web/09082021_PMRF-guidelines.pdf",
        "http://www.du.ac.in/du/uploads/sc_st_Grievance_1.pdf",
    ]
    for url in urls:
        frontier.enqueue(url)
    fetcher = FakeFetcher(
        {
            url: FetchResult(url=url, final_url=url, status=0, error="connect_timeout: timed out")
            for url in urls
        }
    )
    crawler = _crawler(frontier, FakeAdapter([]), fetcher)
    summary = _summary()

    crawler.drain(summary=summary)

    assert summary.failed is False
    assert summary.failures == []
    assert summary.counts["network_unavailable"] == 1
    expected = {
        "outcome": "warning",
        "reason": "network_unavailable",
        "attempted": 2,
        "reasons": {"connect_timeout": 2},
    }
    assert summary.metadata["network_unavailable"] == expected
    assert expected in summary.metadata["warnings"]
    assert summary.counts["timeout_deferred"] == 2
    for url in urls:
        row = frontier.repo.get(url)
        assert row is not None and row.state == "queued"


def test_one_answered_attempt_suppresses_the_network_warning(monkeypatch) -> None:
    """A 5xx answer proves the link is up; only the failed URL is deferred."""
    clock = FakeClock()
    monkeypatch.setattr("fmd.orchestrate.crawl.utc", clock.now)
    frontier = make_frontier(clock=clock)
    timed_out = "https://alpha.ac.in/timeout.pdf"
    server_error = "https://beta.ac.in/error"
    for url in (timed_out, server_error):
        frontier.enqueue(url)
    fetcher = FakeFetcher(
        {
            timed_out: FetchResult(
                url=timed_out, final_url=timed_out, status=0, error="connect_timeout: timed out"
            ),
            server_error: FetchResult(url=server_error, final_url=server_error, status=500),
        }
    )
    crawler = _crawler(frontier, FakeAdapter([]), fetcher)
    summary = _summary()

    crawler.drain(summary=summary)

    assert summary.failed is False
    assert "network_unavailable" not in summary.metadata
    assert summary.counts.get("network_unavailable", 0) == 0
    assert summary.counts["fetch_failed.http_500"] == 1
    assert summary.counts["timeout_deferred"] == 1


def test_failure_retryability_comes_from_the_network_policy() -> None:
    """Retryable is a policy table, never a guess; unknown faults are not retried."""
    assert failure_is_retryable(status=0, error="connect_timeout: timed out")
    assert failure_is_retryable(status=0, error="read_timeout: slow host")
    assert failure_is_retryable(status=0, error="connection_reset: peer closed")
    assert failure_is_retryable(status=0, error="dns_failure: name resolution")
    assert failure_is_retryable(status=503, error=None)
    assert failure_is_retryable(status=429, error=None)
    assert not failure_is_retryable(status=403, error=None)
    assert not failure_is_retryable(status=401, error=None)
    assert not failure_is_retryable(status=0, error="tls_error: certificate verify failed")
    assert not failure_is_retryable(status=0, error="a_fault_nobody_classified: ?")


def test_registry_reject_patterns_propagates_config_errors(monkeypatch) -> None:
    """Discovery never runs without the registry's filters (no silent empty tuple)."""
    from fmd.adapters import links
    from fmd.config import ConfigError

    links.registry_reject_patterns.cache_clear()
    try:
        monkeypatch.setattr(
            "fmd.config.get_registry",
            lambda: (_ for _ in ()).throw(ConfigError("bad registry")),
        )
        with pytest.raises(ConfigError):
            registry_reject_patterns()
    finally:
        links.registry_reject_patterns.cache_clear()
