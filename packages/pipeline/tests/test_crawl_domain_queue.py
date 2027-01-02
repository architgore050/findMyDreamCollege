"""Institution-domain queue consumption in one crawl cycle (offline).

The queue used to hand the adapter every queued domain, never mark an outcome
for the ones a bounded crawl could not finish, and never promote the pending
backlog: 200 domains stayed queued forever while 1002 more waited and each
cycle completed a handful. These tests pin demand-driven admission (the shared
page budget, not a fixed domain count, bounds a cycle), the promotion, the
per-domain outcome and the queue source's first claim on the crawl budget.
"""

from __future__ import annotations

import json
from typing import Any

from test_orchestrate import FakeInstitutionDomains, Harness, _domain_row, _ref
from test_orchestrate_support import FakeFetcher, FakeSource, frontier_rows, response


class QueueAdapter:
    """Streaming institution walk stand-in with a per-seed cursor.

    Mirrors the real adapter's contract: refs are yielded as pages are read,
    the BFS state is checkpointed after each one and again when the seed ends,
    and a seed that cannot be read checkpoints its error with zero pages.
    """

    def __init__(
        self,
        refs_by_seed: dict[str, list[Any]],
        *,
        errors: dict[str, str] | None = None,
        dead: set[str] | None = None,
        page_cap: int | None = None,
    ) -> None:
        self.refs_by_seed = refs_by_seed
        self.errors = dict(errors or {})
        #: Seeds whose walk is already finished as dead (the real adapter's
        #: no-progress terminal: done with zero pages and a recorded reason).
        self.dead = set(dead or ())
        #: The adapter's own per-cycle page budget (the real adapter has one):
        #: it - not the crawl --limit - is what leaves a walk partial.
        self.page_cap = page_cap
        self.seeds: list[str] = []

    def fetch(
        self,
        *,
        domains: Any = None,
        resume: Any = None,
        checkpoint: Any = None,
        domain_provider: Any = None,
    ):
        pages_total = 0
        extra: dict[str, Any] = {}
        seeds = iter(list(domains or ()))
        while True:
            seed = next(seeds, None)
            if seed is None:
                if domain_provider is None or (
                    self.page_cap is not None and pages_total >= self.page_cap
                ):
                    # No budget left: the next domain is not admitted.
                    return
                provided = domain_provider()
                if provided is None:
                    return
                seed, state = provided
                extra[seed] = state
            self.seeds.append(seed)
            state = dict(extra.get(seed) or (resume or {}).get(seed) or {})
            index = int(state.get("index", 0))
            pages = int(state.get("pages", 0))
            yielded = list(state.get("yielded") or [])
            if seed in self.dead:
                if checkpoint is not None:
                    checkpoint(
                        seed,
                        {
                            "index": 0,
                            "pages": 0,
                            "yielded": [],
                            "done": True,
                            "first_error": "unreachable",
                            "terminal_reason": "no_progress",
                            "failures": {
                                seed: {
                                    "url": seed,
                                    "attempts": 3,
                                    "reason": "unreachable",
                                    "dropped": True,
                                }
                            },
                        },
                    )
                continue
            if seed in self.errors:
                if checkpoint is not None:
                    checkpoint(
                        seed,
                        {
                            "index": 0,
                            "pages": 0,
                            "yielded": [],
                            "done": False,
                            "first_error": self.errors[seed],
                            "failures": {
                                seed: {
                                    "url": seed,
                                    "attempts": 1,
                                    "reason": self.errors[seed],
                                }
                            },
                        },
                    )
                continue
            refs = self.refs_by_seed.get(seed, [])
            while index < len(refs):
                if self.page_cap is not None and pages_total >= self.page_cap:
                    # Out of pages for this call: checkpoint the partial walk
                    # and leave the remaining seeds for the next cycle.
                    if checkpoint is not None:
                        checkpoint(
                            seed,
                            {
                                "index": index,
                                "pages": pages,
                                "yielded": yielded,
                                "done": False,
                                "first_error": None,
                            },
                        )
                    return
                ref = refs[index]
                index += 1
                pages += 1
                pages_total += 1
                yielded.append(ref.url)
                yield ref
                if checkpoint is not None:
                    checkpoint(
                        seed,
                        {
                            "index": index,
                            "pages": pages,
                            "yielded": yielded,
                            "done": index == len(refs),
                            "first_error": None,
                        },
                    )
            if checkpoint is not None:
                checkpoint(
                    seed,
                    {
                        "index": index,
                        "pages": pages,
                        "yielded": yielded,
                        "done": True,
                        "first_error": None,
                    },
                )


def _harness(
    tmp_path,
    registry,
    *,
    domains,
    adapter,
    limit_urls: list[str] | None = None,
):
    source = FakeSource(
        id="institution_sites",
        adapter="institution_site",
        params={},
    )
    urls = list(limit_urls or [])
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: adapter},
        fetcher=FakeFetcher(
            {
                url: response(url, body="body", headers={"content-type": "text/plain"})
                for url in urls
            }
        ),
    )
    harness.orchestrator.institution_domains = domains
    return harness, source


def _queued(domain: str, *, priority: int = 0, entity_id: int = 1):
    return _domain_row(domain, entity_id, priority=priority)


def test_admission_fills_the_page_budget_dynamically(tmp_path, registry) -> None:
    """A finished domain frees its share: admission is bounded by pages, not a count."""
    domains = FakeInstitutionDomains(
        [_queued(f"college{index}.ac.in", priority=index) for index in range(5)]
    )
    # One page each; the adapter's page budget is three, so three domains are
    # walked this cycle (a fixed batch of two left one page unserved).
    refs = {
        f"https://college{index}.ac.in/": [_ref(f"https://college{index}.ac.in/{index}.pdf")]
        for index in range(5)
    }
    adapter = QueueAdapter(refs, page_cap=3)
    harness, _source = _harness(tmp_path, registry, domains=domains, adapter=adapter)

    summary = harness.orchestrator.crawl()

    assert adapter.seeds == [
        "https://college4.ac.in/",
        "https://college3.ac.in/",
        "https://college2.ac.in/",
    ]
    assert summary.metadata["institution_queue"]["admitted"] == 3
    assert domains.states["college1.ac.in"] == "queued"


def test_slow_domain_is_bounded_and_keeps_the_rest_of_the_budget_for_itself(
    tmp_path, registry
) -> None:
    """The per-domain page bound still caps one walk; no domain monopolises a call."""
    domains = FakeInstitutionDomains(
        [_queued("slow.ac.in", priority=1), _queued("next.ac.in", priority=0)]
    )
    slow_urls = [f"https://slow.ac.in/{index}.pdf" for index in range(5)]
    adapter = QueueAdapter({"https://slow.ac.in/": [_ref(url) for url in slow_urls]}, page_cap=3)
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        limit_urls=slow_urls,
    )

    harness.orchestrator.crawl(limit=100)

    # Three of five pages: the budget stopped the walk, not the domain's greed.
    assert adapter.seeds == ["https://slow.ac.in/"]
    assert domains.states["slow.ac.in"] == "queued"
    # The next domain was not admitted: there was no budget left for it.
    assert domains.states["next.ac.in"] == "queued"


def test_pending_domains_are_promoted_on_demand(tmp_path, registry) -> None:
    domains = FakeInstitutionDomains(
        [_queued(f"pending{index}.ac.in") for index in range(5)],
        states={f"pending{index}.ac.in": "pending" for index in range(5)},
    )
    adapter = QueueAdapter({})
    harness, _source = _harness(tmp_path, registry, domains=domains, adapter=adapter)

    summary = harness.orchestrator.crawl()

    # Empty walks spend no page budget, so the whole backlog is promoted and
    # consumed in one cycle: promotion is demand-driven, not an arbitrary batch.
    assert summary.metadata["institution_queue"]["promoted"] == 5
    assert all(domains.states[f"pending{index}.ac.in"] == "planned" for index in range(5))


def test_domain_outcomes_are_planned_partial_skipped_or_deferred(tmp_path, registry) -> None:
    seed_done = "https://done.ac.in/"
    seed_partial = "https://partial.ac.in/"
    seed_broken = "https://broken.ac.in/"
    done_urls = [f"https://done.ac.in/{index}.pdf" for index in range(2)]
    partial_urls = [f"https://partial.ac.in/{index}.pdf" for index in range(5)]
    adapter = QueueAdapter(
        {
            seed_done: [_ref(url) for url in done_urls],
            seed_partial: [_ref(url) for url in partial_urls],
        },
        errors={seed_broken: "http_404"},
        # The adapter's own page budget, not the crawl --limit: done uses 2,
        # partial gets the remaining 2 and is cut off mid-walk.
        page_cap=4,
    )
    domains = FakeInstitutionDomains(
        [
            _queued("done.ac.in", priority=3),
            _queued("broken.ac.in", priority=2),
            _queued("partial.ac.in", priority=1),
            _queued("deferred.ac.in", priority=0),
        ]
    )
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        limit_urls=[*done_urls, *partial_urls],
    )

    # done uses 2 pages, broken checkpoints its error with none, partial fills
    # the adapter's remaining 2: deferred is never admitted and stays queued.
    summary = harness.orchestrator.crawl(limit=100)

    queue = summary.metadata["institution_queue"]
    assert queue["planned"] == 1
    assert queue["partial"] == 1
    assert queue["skipped"] == 1
    assert queue["deferred"] == 0
    assert domains.states["done.ac.in"] == "planned"
    assert domains.states["partial.ac.in"] == "queued"
    assert domains.states["broken.ac.in"] == "skipped"
    assert domains.states["deferred.ac.in"] == "queued"
    assert any(reason.startswith("adapter_no_progress:") for reason in domains.reasons)


def test_queue_source_claims_the_first_rotating_attempt(tmp_path, registry) -> None:
    """The queued institution batch claims first; rotation still feeds the bulk source."""
    institution = FakeSource(
        id="institution_sites",
        adapter="institution_site",
        params={},
    )
    bulk = FakeSource(
        id="bulk_regulator",
        adapter="ncahp",
        kind="regulator",
        seeds=["https://bulk.example.ac.in/"],
    )
    seed = "https://college.ac.in/"
    institution_urls = [f"https://college.ac.in/{index}.pdf" for index in range(2)]
    bulk_urls = [f"https://bulk.example.ac.in/{index}.pdf" for index in range(5)]
    domains = FakeInstitutionDomains([_queued("college.ac.in")])
    harness = Harness(
        tmp_path,
        registry,
        sources=[institution, bulk],
        adapters={
            institution.id: QueueAdapter({seed: [_ref(url) for url in institution_urls]}),
            bulk.id: QueueAdapter(
                {"https://bulk.example.ac.in/": [_ref(url) for url in bulk_urls]}
            ),
        },
        fetcher=FakeFetcher(
            {
                url: response(url, body="body", headers={"content-type": "text/plain"})
                for url in [*institution_urls, *bulk_urls]
            }
        ),
    )
    harness.orchestrator.institution_domains = domains
    # Source rotation is the round-robin mode contract; production defaults to
    # depth-first single-domain exhaustion (owner ruling 2027-01-02).
    harness.orchestrator.crawl_domain_exhaustion = False

    summary = harness.orchestrator.crawl(limit=2)

    # Discovery persists both sources' refs; attempts rotate one per source.
    by_source = [row.source_id for row in frontier_rows(harness.frontier)]
    assert by_source.count("institution_sites") == 2
    assert by_source.count("bulk_regulator") == 5
    assert [request.url for request in harness.fetcher.requests] == [
        institution_urls[0],
        bulk_urls[0],
    ]
    assert summary.metadata["drain"]["attempted_by_source"] == {
        "bulk_regulator": 1,
        "institution_sites": 1,
    }


def test_queue_refs_still_pass_the_registry_reject_gate(tmp_path, registry) -> None:
    """Queue priority changes the budget order, never the URL guards."""
    seed = "https://college.ac.in/"
    stale = "https://college.ac.in/xxxxxxxxx/notice.pdf"
    good = "https://college.ac.in/placement.pdf"
    domains = FakeInstitutionDomains([_queued("college.ac.in")])
    adapter = QueueAdapter({seed: [_ref(stale), _ref(good)]})
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        limit_urls=[good],
    )

    summary = harness.orchestrator.crawl()

    assert summary.counts["stale_skipped"] == 1
    assert [row.url for row in frontier_rows(harness.frontier)] == [good]


def test_skipped_domain_cursor_is_finalised_terminal(tmp_path, registry) -> None:
    """A dead domain's cursor is done with its reason, never left resumable.

    A 404 is an answer about the URL: the domain is marked skipped at once,
    will not be walked again, and an in_progress cursor left behind would keep
    the drain loop alive on work that cannot happen.
    """
    seed = "https://broken.ac.in/"
    adapter = QueueAdapter({}, errors={seed: "http_404"})
    domains = FakeInstitutionDomains([_queued("broken.ac.in")])
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
    )

    summary = harness.orchestrator.crawl()

    assert domains.states["broken.ac.in"] == "skipped"
    assert summary.metadata["institution_queue"]["skipped"] == 1
    cursor = harness.orchestrator.enumeration.get("institution_sites", seed)
    assert cursor is not None
    assert cursor.state == "done"
    assert cursor.cursor["done"] is True
    assert cursor.cursor["terminal_reason"] == "adapter_no_progress:http_404"
    # No other cursor exists, so the sweep is not pending work any more.
    assert harness.orchestrator.enumeration.has_incomplete("institution_sites") is False


def test_a_failed_domain_cools_down_and_returns_after_the_cooldown(tmp_path, registry) -> None:
    """A transient failure is not re-admitted every cycle and not lost either.

    ``unreachable`` is a host condition: the domain is queued with a cooldown,
    skipped by admission while it runs, and resumed with its cursor when it
    elapses. After ``max_domain_attempts`` failed turns it parks for good.
    """
    seed = "https://flaky.ac.in/"
    adapter = QueueAdapter({}, errors={seed: "unreachable"})
    domains = FakeInstitutionDomains([_queued("flaky.ac.in")])
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
    )

    summary = harness.orchestrator.crawl()
    assert domains.states["flaky.ac.in"] == "queued"
    assert summary.metadata["institution_queue"]["cooled"] == 1
    assert summary.metadata["institution_queue"]["skipped"] == 0
    assert domains.attempts["flaky.ac.in"] == 1
    retry_at = domains.retry_after["flaky.ac.in"]

    # Cooling: the same domain is not admitted again in the next cycle.
    harness.orchestrator.crawl()
    assert adapter.seeds == [seed]

    # The cooldown elapses: it is admitted again, with the same cursor.
    domains.now = retry_at
    harness.orchestrator.crawl()
    assert adapter.seeds == [seed, seed]

    # Third failed turn: the attempt bound parks it and finalises its cursor.
    domains.now = domains.retry_after["flaky.ac.in"]
    harness.orchestrator.crawl()
    assert domains.states["flaky.ac.in"] == "skipped"
    cursor = harness.orchestrator.enumeration.get("institution_sites", seed)
    assert cursor is not None and cursor.state == "done"
    assert harness.orchestrator.enumeration.has_incomplete("institution_sites") is False


def test_a_partial_cursor_is_resumed_before_a_fresh_domain(tmp_path, registry) -> None:
    """An incomplete BFS cursor continues before a never-walked domain.

    The rotation ("a domain that got its turn goes behind the ones that never
    had one") let partial walks starve: with a bounded batch they were only
    finished if re-admitted much later. ``max_pages_per_domain`` bounds one
    walk, so resuming first is what makes enumeration converge.
    """
    domains = FakeInstitutionDomains([_queued("a.ac.in"), _queued("b.ac.in")])
    a_urls = [f"https://a.ac.in/{index}.pdf" for index in range(5)]
    b_urls = [f"https://b.ac.in/{index}.pdf" for index in range(2)]
    adapter = QueueAdapter(
        {
            "https://a.ac.in/": [_ref(url) for url in a_urls],
            "https://b.ac.in/": [_ref(url) for url in b_urls],
        },
        page_cap=2,
    )
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        limit_urls=[*a_urls, *b_urls],
    )

    harness.orchestrator.crawl(limit=100)
    # ``a`` made 2 of its 5 pages and stays resumable; ``b`` never had a turn.
    assert adapter.seeds == ["https://a.ac.in/"]
    assert domains.resume_pending == {"a.ac.in"}

    harness.orchestrator.crawl(limit=100)
    harness.orchestrator.crawl(limit=100)
    harness.orchestrator.crawl(limit=100)
    # ``a`` is resumed every turn until its walk finishes (5 pages / 2 per
    # turn); the page its last turn left over admits the fresh domain in the
    # same call (nothing is saved by ending the cycle early).
    assert adapter.seeds == ["https://a.ac.in/"] * 3 + ["https://b.ac.in/"] * 2
    assert "a.ac.in" not in domains.resume_pending


def test_per_domain_yield_is_in_the_crawl_summary(tmp_path, registry) -> None:
    """A 0-ref domain is a visible row, not a silent admitted count."""
    productive = "https://productive.ac.in/"
    dead = "https://dead.ac.in/"
    urls = [f"https://productive.ac.in/{index}.pdf" for index in range(2)]
    adapter = QueueAdapter(
        {productive: [_ref(url) for url in urls]},
        errors={dead: "http_404"},
    )
    domains = FakeInstitutionDomains([_queued("productive.ac.in"), _queued("dead.ac.in")])
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        limit_urls=urls,
    )

    summary = harness.orchestrator.crawl(limit=100)

    queue = summary.metadata["institution_queue"]
    metrics = {entry["domain"]: entry for entry in queue["domains"]}
    assert metrics["productive.ac.in"]["outcome"] == "planned"
    assert metrics["productive.ac.in"]["pages"] == 2
    assert metrics["productive.ac.in"]["refs"] == 2
    assert metrics["dead.ac.in"]["outcome"] == "failed"
    assert metrics["dead.ac.in"]["pages"] == 0
    assert metrics["dead.ac.in"]["refs"] == 0
    assert metrics["dead.ac.in"]["failures"] == {"http_404": 1}
    assert metrics["dead.ac.in"]["reason"] == "adapter_no_progress:http_404"
    assert queue["zero_ref"] == ["dead.ac.in"]
    assert queue["failure_reasons"] == {"http_404": 1}


def test_robots_disallowed_domain_cools_down_instead_of_being_bypassed(tmp_path, registry) -> None:
    """A robots refusal stays a refusal; the queue only bounds the retry.

    The fetch layer is untouched (no robots bypass, no rate-limit change): the
    domain goes into the same cooldown as any transient failure and its reason
    is recorded, so it stops being re-admitted every cycle without pretending
    the site answered.
    """
    seed = "https://blocked.ac.in/"
    adapter = QueueAdapter({}, errors={seed: "robots_disallow"})
    domains = FakeInstitutionDomains([_queued("blocked.ac.in")])
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
    )

    summary = harness.orchestrator.crawl()

    assert domains.states["blocked.ac.in"] == "queued"
    assert domains.attempts["blocked.ac.in"] == 1
    assert domains.retry_after["blocked.ac.in"] > domains.now
    assert "adapter_no_progress:robots_disallow" in domains.reasons
    assert summary.metadata["institution_queue"]["cooled"] == 1
    # Nothing was fetched: a robots refusal is never turned into a request.
    assert harness.fetcher.requests == []


def test_a_done_no_progress_walk_is_skipped_not_planned(tmp_path, registry) -> None:
    """A finished walk that read nothing is parked with its reason and an incident."""
    seed = "https://dead.ac.in/"
    domains = FakeInstitutionDomains([_queued("dead.ac.in")])
    adapter = QueueAdapter({}, dead={seed})
    harness, _source = _harness(tmp_path, registry, domains=domains, adapter=adapter)

    summary = harness.orchestrator.crawl()

    assert domains.states["dead.ac.in"] == "skipped"
    queue = summary.metadata["institution_queue"]
    assert queue["skipped"] == 1
    assert queue["planned"] == 0
    assert queue["failure_reasons"] == {"unreachable": 1}
    # The parked domain is recorded evidence, not a stage failure: the run
    # stays ok and the reason lives in the source outcome + warning + the
    # incident list the logs manager turns into artifacts.
    assert summary.failed is False
    assert json.loads(summary.as_json())["ok"] is True
    assert summary.failures == []
    assert summary.metadata["adapter_failures"] == [
        {
            "stage": "crawl.enumeration",
            "source_id": "institution_sites",
            "domain": "dead.ac.in",
            "reason": "adapter_no_progress:unreachable",
        }
    ]
    assert [
        warning
        for warning in summary.metadata["warnings"]
        if warning["reason"] == "adapter_failure"
    ] == [
        {
            "outcome": "warning",
            "reason": "adapter_failure",
            "stage": "crawl.enumeration",
            "by_reason": {"adapter_no_progress:unreachable": 1},
            "domains": ["dead.ac.in"],
        }
    ]
    source = next(row for row in summary.sources if row["source_id"] == "institution_sites")
    assert source["skipped_domains"] == ["dead.ac.in"]
    assert source["domain_failure_reasons"] == {"adapter_no_progress:unreachable": 1}
    cursor = harness.orchestrator.enumeration.get("institution_sites", seed)
    assert cursor is not None
    assert cursor.state == "done"
    assert cursor.cursor["terminal_reason"] == "adapter_no_progress:unreachable"
    assert harness.orchestrator.enumeration.has_incomplete("institution_sites") is False


def test_one_404_domain_is_a_warning_not_a_stage_failure(tmp_path, registry) -> None:
    """A 404 domain is parked at once; it never kills the autonomous run."""
    seed = "https://gone.ac.in/"
    adapter = QueueAdapter({}, errors={seed: "http_404"})
    domains = FakeInstitutionDomains([_queued("gone.ac.in")])
    harness, _source = _harness(tmp_path, registry, domains=domains, adapter=adapter)

    summary = harness.orchestrator.crawl()

    assert domains.states["gone.ac.in"] == "skipped"
    assert summary.failed is False
    payload = json.loads(summary.as_json())
    assert payload["ok"] is True
    assert payload["failures"] == []
    queue = summary.metadata["institution_queue"]
    assert queue["skipped"] == 1
    assert queue["failure_reasons"] == {"http_404": 1}
    assert summary.metadata["adapter_failures"] == [
        {
            "stage": "crawl.enumeration",
            "source_id": "institution_sites",
            "domain": "gone.ac.in",
            "reason": "adapter_no_progress:http_404",
        }
    ]
    warnings = [w for w in summary.metadata.get("warnings", []) if w["reason"] == "adapter_failure"]
    assert warnings and warnings[0]["by_reason"] == {"adapter_no_progress:http_404": 1}
