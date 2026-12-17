"""Institution-domain queue consumption in one crawl cycle (offline).

The queue used to hand the adapter every queued domain, never mark an outcome
for the ones a bounded crawl could not finish, and never promote the pending
backlog: 200 domains stayed queued forever while 1002 more waited and each
cycle completed a handful. These tests pin the bounded batch, the promotion,
the per-domain outcome and the queue source's first claim on the crawl budget.
"""

from __future__ import annotations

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

    def fetch(self, *, domains: Any = None, resume: Any = None, checkpoint: Any = None):
        pages_total = 0
        for seed in list(domains or ()):
            self.seeds.append(seed)
            state = dict((resume or {}).get(seed) or {})
            index = int(state.get("index", 0))
            pages = int(state.get("pages", 0))
            if seed in self.dead:
                if checkpoint is not None:
                    checkpoint(
                        seed,
                        {
                            "index": 0,
                            "pages": 0,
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
                            "done": False,
                            "first_error": self.errors[seed],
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
                                "done": False,
                                "first_error": None,
                            },
                        )
                    return
                ref = refs[index]
                index += 1
                pages += 1
                pages_total += 1
                yield ref
                if checkpoint is not None:
                    checkpoint(
                        seed,
                        {
                            "index": index,
                            "pages": pages,
                            "done": index == len(refs),
                            "first_error": None,
                        },
                    )
            if checkpoint is not None:
                checkpoint(
                    seed,
                    {"index": index, "pages": pages, "done": True, "first_error": None},
                )


def _harness(
    tmp_path,
    registry,
    *,
    domains,
    adapter,
    limit_urls: list[str] | None = None,
    domains_per_cycle: int = 2,
):
    source = FakeSource(
        id="institution_sites",
        adapter="institution_site",
        params={"domains_per_cycle": domains_per_cycle},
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


def test_admitted_batch_is_bounded_by_domains_per_cycle(tmp_path, registry) -> None:
    domains = FakeInstitutionDomains(
        [_queued(f"college{index}.ac.in", priority=index) for index in range(5)]
    )
    refs = {f"https://college{index}.ac.in/": [] for index in range(5)}
    adapter = QueueAdapter(refs)
    harness, _source = _harness(tmp_path, registry, domains=domains, adapter=adapter)

    summary = harness.orchestrator.crawl()

    # params.domains_per_cycle, highest priority first.
    assert adapter.seeds == ["https://college4.ac.in/", "https://college3.ac.in/"]
    assert summary.metadata["institution_queue"]["admitted"] == 2


def test_pending_domains_are_promoted_in_bounded_batches(tmp_path, registry) -> None:
    domains = FakeInstitutionDomains(
        [_queued(f"pending{index}.ac.in") for index in range(5)],
        states={f"pending{index}.ac.in": "pending" for index in range(5)},
    )
    adapter = QueueAdapter({})
    harness, _source = _harness(tmp_path, registry, domains=domains, adapter=adapter)

    summary = harness.orchestrator.crawl()

    # The queued set was empty: the batch was promoted, then admitted and
    # consumed (an empty walk is a finished one).
    assert summary.metadata["institution_queue"]["promoted"] == 2
    assert domains.states["pending0.ac.in"] == "planned"
    assert domains.states["pending1.ac.in"] == "planned"
    assert domains.states["pending2.ac.in"] == "pending"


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
        errors={seed_broken: "unreachable"},
        # The adapter's own page budget, not the crawl --limit: done uses 2,
        # partial gets the remaining 2 and is cut off mid-walk.
        page_cap=4,
    )
    domains = FakeInstitutionDomains(
        [
            _queued("done.ac.in"),
            _queued("broken.ac.in"),
            _queued("partial.ac.in"),
            _queued("deferred.ac.in"),
        ]
    )
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        limit_urls=[*done_urls, *partial_urls],
        domains_per_cycle=4,
    )

    # done uses 2 pages, broken checkpoints its error with none, partial fills
    # the adapter's remaining 2: deferred is never reached.
    summary = harness.orchestrator.crawl(limit=100)

    queue = summary.metadata["institution_queue"]
    assert queue["planned"] == 1
    assert queue["partial"] == 1
    assert queue["skipped"] == 1
    assert queue["deferred"] == 1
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
        params={"domains_per_cycle": 1},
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

    A robots/unreachable/HTTP-error domain is marked skipped and will not be
    walked again; an in_progress cursor left behind keeps the drain loop alive
    on work that cannot happen.
    """
    seed = "https://broken.ac.in/"
    adapter = QueueAdapter({}, errors={seed: "unreachable"})
    domains = FakeInstitutionDomains([_queued("broken.ac.in")])
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        domains_per_cycle=1,
    )

    summary = harness.orchestrator.crawl()

    assert domains.states["broken.ac.in"] == "skipped"
    assert summary.metadata["institution_queue"]["skipped"] == 1
    cursor = harness.orchestrator.enumeration.get("institution_sites", seed)
    assert cursor is not None
    assert cursor.state == "done"
    assert cursor.cursor["done"] is True
    assert cursor.cursor["terminal_reason"] == "adapter_no_progress:unreachable"
    # No other cursor exists, so the sweep is not pending work any more.
    assert harness.orchestrator.enumeration.has_incomplete("institution_sites") is False


def test_a_partial_walk_rotates_to_the_next_domains(tmp_path, registry) -> None:
    """A domain that got its turn goes behind the ones that never had one.

    The ingest re-selects the same top-N queued domains every cycle; if that
    re-mark refreshed their admission time, list_for_cycle returned the same
    batch forever (drained13s: 4 domains, 13 cycles, 0 refs).
    """
    domains = FakeInstitutionDomains([_queued(f"{name}.ac.in") for name in "abcd"])
    counts = {"a": 1, "b": 5, "c": 1, "d": 1}
    refs = {
        f"https://{name}.ac.in/": [
            _ref(f"https://{name}.ac.in/{index}.pdf") for index in range(count)
        ]
        for name, count in counts.items()
    }
    adapter = QueueAdapter(refs, page_cap=3)
    harness, _source = _harness(
        tmp_path,
        registry,
        domains=domains,
        adapter=adapter,
        limit_urls=[ref.url for rows in refs.values() for ref in rows],
        domains_per_cycle=2,
    )

    harness.orchestrator.crawl(limit=100)
    first = list(adapter.seeds)
    assert first == ["https://a.ac.in/", "https://b.ac.in/"]

    harness.orchestrator.crawl(limit=100)
    second = adapter.seeds[len(first) :]
    # ``b`` finished its (partial) turn and rotated behind ``c``/``d``, which
    # never had one.
    assert second == ["https://c.ac.in/", "https://d.ac.in/"]


def test_a_done_no_progress_walk_is_skipped_not_planned(tmp_path, registry) -> None:
    """A finished walk that read nothing is parked with its reason and an incident."""
    seed = "https://dead.ac.in/"
    domains = FakeInstitutionDomains([_queued("dead.ac.in")])
    adapter = QueueAdapter({}, dead={seed})
    harness, _source = _harness(
        tmp_path, registry, domains=domains, adapter=adapter, domains_per_cycle=1
    )

    summary = harness.orchestrator.crawl()

    assert domains.states["dead.ac.in"] == "skipped"
    queue = summary.metadata["institution_queue"]
    assert queue["skipped"] == 1
    assert queue["planned"] == 0
    assert queue["failure_reasons"] == {"unreachable": 1}
    assert any(
        failure.get("reason") == "adapter_no_progress:unreachable" for failure in summary.failures
    )
    cursor = harness.orchestrator.enumeration.get("institution_sites", seed)
    assert cursor is not None
    assert cursor.state == "done"
    assert cursor.cursor["terminal_reason"] == "adapter_no_progress:unreachable"
    assert harness.orchestrator.enumeration.has_incomplete("institution_sites") is False
