"""Frontier admission bound: discovery is capped by priority, never dropped.

Offline (fake adapters/fetchers, in-memory frontier). The bound under test is
injected per harness; the production value and its decision record live in
config/acquire.yaml (``web_politeness.crawl.admission_max_queued``).

Contracts pinned here:
* queued depth stays at the bound while discovery keeps offering refs
  (``--limit`` still bounds attempts only, the admission bound bounds depth);
* excess refs stay behind the durable enumeration cursor and are fetched in
  later cycles once the drain lowers the depth - counts stay exact;
* high-priority refs are admitted over the bound, neutral/low are deferred;
* a kill under the bound resumes from the cursor, nothing discovered is lost;
* same-domain fetches stay serial (politeness untouched by admission).
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from test_crawl_durable_enumeration import StreamingAdapter
from test_orchestrate import Harness, _ref
from test_orchestrate_support import FakeFetcher, FakeSource, frontier_rows, response

from fmd.discover.base import DocumentRef
from fmd.fetch.types import FetchResult
from fmd.net.policy import fetch_policy_from_mapping, get_fetch_policy


def _urls(count: int) -> list[str]:
    return [f"https://college.ac.in/files/{index}.txt" for index in range(count)]


def _harness(tmp_path, registry, *, source, adapter, urls, bound: int, fetcher: Any = None):
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: adapter},
        fetcher=fetcher
        or FakeFetcher(
            {
                url: response(url, body=f"body-{index}", headers={"content-type": "text/plain"})
                for index, url in enumerate(urls)
            }
        ),
    )
    harness.orchestrator.crawl_admission_max_queued = bound
    # Round-robin admission contracts; production defaults to depth-first
    # exhaustion (owner ruling 2027-01-02).
    harness.orchestrator.crawl_domain_exhaustion = False
    return harness


def _queued(harness: Harness) -> list[Any]:
    return [row for row in frontier_rows(harness.frontier) if row.state == "queued"]


def test_queue_depth_stays_bounded_while_discovery_continues(tmp_path, registry) -> None:
    urls = _urls(10)
    seed = "https://college.ac.in/"
    source = FakeSource(id="fixture", seeds=[seed])
    adapter = StreamingAdapter([_ref(url) for url in urls])
    harness = _harness(tmp_path, registry, source=source, adapter=adapter, urls=urls, bound=3)

    first = harness.orchestrator.crawl(limit=0)

    # Depth stopped at the bound: the 4th offered ref was refused, counted,
    # and left behind the cursor (index 3 = next ref to offer) - not dropped.
    assert len(_queued(harness)) == 3
    assert first.counts["enqueued"] == 3
    assert first.counts["planned"] == 3
    assert first.counts["deferred_by_cap"] == 1
    assert first.counts.get("attempted", 0) == 0
    assert first.metadata["admission"] == {
        "bound": 3,
        "queued_at_start": 0,
        "deferred_by_cap": 1,
        "deferred_streams": ["fixture"],
    }
    assert first.sources[0]["deferred_by_cap"] == 1
    assert first.sources[0]["exhausted"] is False
    cursor = harness.orchestrator.enumeration.get(source.id, seed)
    assert cursor is not None
    assert cursor.state == "in_progress"
    assert cursor.cursor["index"] == 3

    # Discovery continues next cycle but the queue cannot grow past the bound
    # while nothing drains: one more refusal, still exactly three queued.
    second = harness.orchestrator.crawl(limit=0)
    assert len(_queued(harness)) == 3
    assert second.counts["deferred_by_cap"] == 1
    assert second.counts.get("enqueued", 0) == 0
    assert second.metadata["admission"]["queued_at_start"] == 3


def test_deferred_refs_are_fetched_in_later_cycles(tmp_path, registry) -> None:
    urls = _urls(10)
    source = FakeSource(id="fixture", seeds=["https://college.ac.in/"])
    adapter = StreamingAdapter([_ref(url) for url in urls])
    harness = _harness(tmp_path, registry, source=source, adapter=adapter, urls=urls, bound=3)

    attempts = []
    for _ in range(6):
        summary = harness.orchestrator.crawl(limit=10)
        attempts.append(summary.counts.get("attempted", 0))
        assert len(_queued(harness)) <= 3
        rows_now = frontier_rows(harness.frontier)
        if len(rows_now) == len(urls) and all(row.state == "done" for row in rows_now):
            break

    # Admission admits a bound-sized batch per cycle; the drain fetches it,
    # the next cycle admits the next batch from behind the cursor.
    assert attempts == [3, 3, 3, 1]
    rows = frontier_rows(harness.frontier)
    assert {row.url for row in rows} == set(urls)
    assert len(rows) == len(urls)  # one row per URL, re-admission is idempotent
    assert all(row.state == "done" for row in rows)
    cursor = harness.orchestrator.enumeration.get(source.id, "https://college.ac.in/")
    assert cursor is not None and cursor.state == "done"


def test_high_priority_refs_are_admitted_over_the_bound(tmp_path, registry) -> None:
    # Non-resumable adapter: it re-offers its whole list every fetch, so
    # admission scans on past deferred refs and finds the high-priority one.
    neutral = [f"https://college.ac.in/files/{index}.txt" for index in range(4)]
    high = "https://college.ac.in/admission.txt"
    urls = [*neutral, high]
    source = FakeSource(id="fixture")

    class ListAdapter:
        def fetch(self):
            return [DocumentRef(url=url, source_id="fixture") for url in urls]

    harness = _harness(tmp_path, registry, source=source, adapter=ListAdapter(), urls=urls, bound=2)

    first = harness.orchestrator.crawl(limit=0)

    # Two neutral admitted, two neutral deferred (counted exactly), and the
    # high-priority ref admitted over the bound.
    assert first.counts["enqueued"] == 3
    assert first.counts["deferred_by_cap"] == 2
    assert first.counts["admission_over_cap"] == 1
    assert {row.url for row in frontier_rows(harness.frontier)} == {neutral[0], neutral[1], high}

    harness.orchestrator.crawl(limit=10)
    second = harness.orchestrator.crawl(limit=10)

    # Once drained, the deferred neutral refs are re-offered and admitted.
    assert {row.url for row in frontier_rows(harness.frontier)} == set(urls)
    assert second.metadata["admission"]["deferred_by_cap"] == 0


def test_over_cap_counts_new_high_admission_but_not_terminal_reoffer(tmp_path, registry) -> None:
    # A high-priority ref whose row is already terminal adds no queued work:
    # re-offering it over the bound must not inflate admission_over_cap,
    # while a genuinely new high-priority admission still counts once.
    neutral = [f"https://college.ac.in/files/{index}.txt" for index in range(2)]
    terminal_high = "https://college.ac.in/admission-old.txt"
    new_high = "https://college.ac.in/admission.txt"
    urls = [*neutral, terminal_high, new_high]
    source = FakeSource(id="fixture")

    class ListAdapter:
        def fetch(self):
            return [DocumentRef(url=url, source_id="fixture") for url in urls]

    harness = _harness(tmp_path, registry, source=source, adapter=ListAdapter(), urls=urls, bound=2)
    harness.orchestrator.frontier.enqueue(terminal_high)
    harness.orchestrator.frontier.repo.set_state(terminal_high, "done")

    first = harness.orchestrator.crawl(limit=0)

    assert first.counts["admission_over_cap"] == 1
    rows = {row.url: row for row in frontier_rows(harness.frontier)}
    assert rows[new_high].state == "queued"
    assert rows[terminal_high].state == "done"


class SlowCountingFetcher:
    """Records per-domain overlap with a real in-flight window."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running: dict[str, int] = {}
        self.max_running: dict[str, int] = {}
        self.max_total = 0
        self._total = 0

    def fetch(self, request) -> FetchResult:
        from fmd.fetch.politeness import registrable_domain

        domain = registrable_domain(request.url)
        with self._lock:
            self.running[domain] = self.running.get(domain, 0) + 1
            self.max_running[domain] = max(self.max_running.get(domain, 0), self.running[domain])
            self._total += 1
            self.max_total = max(self.max_total, self._total)
        try:
            time.sleep(0.02)
            return response(
                request.url,
                body=f"body {request.url}",
                headers={"content-type": "text/plain"},
            )
        finally:
            with self._lock:
                self.running[domain] -= 1
                self._total -= 1


def test_same_domain_serialization_still_holds_under_the_bound(tmp_path, registry) -> None:
    urls = [
        "https://alpha.ac.in/a1.txt",
        "https://alpha.ac.in/a2.txt",
        "https://beta.ac.in/b1.txt",
        "https://beta.ac.in/b2.txt",
    ]
    source = FakeSource(id="fixture", seeds=["https://alpha.ac.in/"])
    adapter = StreamingAdapter([_ref(url) for url in urls])
    fetcher = SlowCountingFetcher()
    harness = _harness(
        tmp_path,
        registry,
        source=source,
        adapter=adapter,
        urls=urls,
        bound=10,
        fetcher=fetcher,
    )

    summary = harness.orchestrator.crawl(limit=10)

    assert summary.counts["attempted"] == 4
    # Politeness is per domain: overlap across domains, never within one.
    assert fetcher.max_running == {"alpha.ac.in": 1, "beta.ac.in": 1}
    assert fetcher.max_total == 2


def test_crash_resume_still_works_under_the_bound(tmp_path, registry) -> None:
    urls = _urls(5)
    seed = "https://college.ac.in/"
    source = FakeSource(id="fixture", seeds=[seed])
    adapter = StreamingAdapter([_ref(url) for url in urls], kill_at=1)
    harness = _harness(tmp_path, registry, source=source, adapter=adapter, urls=urls, bound=2)

    import pytest

    with pytest.raises(KeyboardInterrupt):
        harness.orchestrator.crawl(limit=10)

    # The kill kept the one discovered ref and the cursor at the next ref.
    assert {row.url for row in frontier_rows(harness.frontier)} == {urls[0]}
    cursor = harness.orchestrator.enumeration.get(source.id, seed)
    assert cursor is not None
    assert cursor.state == "in_progress"
    assert cursor.cursor["index"] == 1

    # A fresh adapter (a restarted process) resumes from the same cursor and
    # the bound admits the rest across cycles - nothing is lost.
    harness.adapters[source.id] = StreamingAdapter([_ref(url) for url in urls])
    for _ in range(4):
        harness.orchestrator.crawl(limit=10)
        rows_now = frontier_rows(harness.frontier)
        if len(rows_now) == len(urls) and all(row.state == "done" for row in rows_now):
            break
    rows = frontier_rows(harness.frontier)
    assert {row.url for row in rows} == set(urls)
    assert all(row.state == "done" for row in rows)


def test_per_domain_reservation_keeps_distinct_domains_inside_the_bound(tmp_path, registry) -> None:
    """P0-2: 1000 bulk-domain refs must not consume all 1000 admission slots.

    Reproduces the medium-crawl shape (batch1: 623 nabh.co / 345 abvmuup.edu.in
    / 308 pravara.com / 59 amruhp.ac.in queued, peak_running=4 vs W=8, 203
    queued + 1000 pending distinct institution domains behind the cursor).
    Fails on depth-only admission (1 distinct domain admitted) and passes with
    the W-derived per-domain reservation: >=8 distinct domains, no same-domain
    fetch overlap, queued <= bound, and honest deferral/over-cap counters.
    """
    bulk = [f"https://bulk.example.in/files/{index}.txt" for index in range(1000)]
    others = [
        f"https://d{index}.ac.in/files/{page}.txt" for index in range(10) for page in range(100)
    ]
    urls = [*bulk, *others]
    source = FakeSource(id="fixture")

    class ListAdapter:
        def fetch(self):
            return [DocumentRef(url=url, source_id="fixture") for url in urls]

    fetcher = SlowCountingFetcher()
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: ListAdapter()},
        fetcher=fetcher,
    )
    # No bound override: the registry's 1000 / 8 = 125 reservation is under
    # test in round-robin mode (the exhaustion mode has W_eff=1, so no share).
    harness.orchestrator.crawl_domain_exhaustion = False
    summary = harness.orchestrator.crawl(limit=100)

    rows = _queued(harness)
    assert len(rows) <= get_fetch_policy().admission_max_queued
    distinct = {row.domain for row in rows}
    assert len(distinct) >= 8
    cap = get_fetch_policy().admission_per_domain_cap
    counts_by_domain = {domain: sum(row.domain == domain for row in rows) for domain in distinct}
    assert max(counts_by_domain.values()) <= cap
    # Admission was honest: bulk refs beyond the reservation and any depth
    # overflow are counted, not silently dropped; no high-priority over-cap.
    assert summary.counts["admission_over_cap"] == 0
    assert summary.counts["deferred_by_cap"] > 0
    reasons = summary.metadata["admission_deferred_reasons"]
    assert reasons.get("domain_admission_quota", 0) > 0
    assert sum(reasons.values()) == summary.counts["deferred_by_cap"]
    assert summary.metadata["admission"]["deferred_by_cap"] == summary.counts["deferred_by_cap"]
    # The drain uses the distinct-domain width politely: overlap across domains
    # is allowed, overlap within one domain is never.
    assert summary.metadata["drain"]["concurrency"]["distinct_domains"] >= 8
    assert all(running == 1 for running in fetcher.max_running.values())
    assert fetcher.max_total <= get_fetch_policy().crawl_max_in_flight


def test_admission_bound_comes_from_the_registry() -> None:
    assert (
        fetch_policy_from_mapping({"crawl": {"admission_max_queued": 7}}).admission_max_queued == 7
    )
    assert fetch_policy_from_mapping({}).admission_max_queued == 1000
    # A declared-but-invalid registry value fails fast naming the key (CR-50);
    # only an absent key keeps the documented default above.
    with pytest.raises(ValueError, match="crawl.admission_max_queued"):
        fetch_policy_from_mapping({"crawl": {"admission_max_queued": "bad"}})
    assert get_fetch_policy().admission_max_queued == 1000
    # W-derived reservation: ceil(1000 / 8) = 125, overridable and fail-fast.
    assert fetch_policy_from_mapping({}).admission_per_domain_cap == 125
    assert (
        fetch_policy_from_mapping(
            {"crawl": {"admission_per_domain_cap": 40}}
        ).admission_per_domain_cap
        == 40
    )
    with pytest.raises(ValueError, match="crawl.admission_per_domain_cap"):
        fetch_policy_from_mapping({"crawl": {"admission_per_domain_cap": 0}})
    assert get_fetch_policy().admission_per_domain_cap == 125
    # Depth-first exhaustion and the total-domain cap (owner ruling 2027-01-02).
    assert fetch_policy_from_mapping({}).domain_exhaustion is True
    assert fetch_policy_from_mapping({}).max_domains_per_run == 10
    assert get_fetch_policy().domain_exhaustion is True
    assert get_fetch_policy().max_domains_per_run == 10
    assert (
        fetch_policy_from_mapping(
            {"crawl": {"domain_exhaustion": "false", "max_domains_per_run": "3"}}
        ).domain_exhaustion
        is False
    )
    assert (
        fetch_policy_from_mapping(
            {"crawl": {"domain_exhaustion": "false", "max_domains_per_run": "3"}}
        ).max_domains_per_run
        == 3
    )
    for bad in ("sometimes", 1, "1"):
        with pytest.raises(ValueError, match="crawl.domain_exhaustion"):
            fetch_policy_from_mapping({"crawl": {"domain_exhaustion": bad}})
    for bad in (0, -1, "bad", "2.5"):
        with pytest.raises(ValueError, match="crawl.max_domains_per_run"):
            fetch_policy_from_mapping({"crawl": {"max_domains_per_run": bad}})
