from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fmd.frontier.queue import (
    Frontier,
    InMemoryCrawlStats,
    InMemoryFrontierRepo,
)
from fmd.frontier.state import InMemoryDomainStateStore


class FakeClock:
    def __init__(self) -> None:
        self._now = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


def make_frontier(**kwargs) -> Frontier:
    clock = FakeClock()
    return Frontier(
        InMemoryFrontierRepo(),
        stats=kwargs.pop("stats", InMemoryCrawlStats()),
        domain_state=InMemoryDomainStateStore(),
        clock=clock,
        **kwargs,
    )


def test_priority_order_and_domain_keying() -> None:
    frontier = make_frontier()
    frontier.enqueue("https://college.ac.in/low", priority=1)
    frontier.enqueue("https://college.ac.in/high", priority=9)

    record = frontier.claim()
    assert record is not None
    assert record.url == "https://college.ac.in/high"
    assert record.domain == "college.ac.in"
    assert record.state == "in_progress"


def test_stop_crawl_below_two_percent_after_200_pages() -> None:
    stats = InMemoryCrawlStats()
    frontier = make_frontier(stats=stats)
    stats.record_page(
        "college.ac.in",
        "https://college.ac.in/bulk",
        frontier.clock.now(),
        valuable=1,
        pages=200,
    )
    frontier.enqueue("https://college.ac.in/page")

    assert frontier.yield_score("college.ac.in") == 0.005
    assert frontier.should_stop("college.ac.in")
    assert frontier.stop_reason("college.ac.in") == "yield_below_2%_after_200_pages"
    assert frontier.claim() is None


def test_stop_crawl_not_triggered_at_good_yield() -> None:
    stats = InMemoryCrawlStats()
    frontier = make_frontier(stats=stats)
    stats.record_page(
        "college.ac.in",
        "https://college.ac.in/bulk",
        frontier.clock.now(),
        valuable=40,
        pages=200,
    )
    assert not frontier.should_stop("college.ac.in")
    frontier.enqueue("https://college.ac.in/page")
    assert frontier.claim() is not None


def test_quarantined_domain_is_skipped() -> None:
    clock = FakeClock()
    frontier = Frontier(
        InMemoryFrontierRepo(),
        stats=InMemoryCrawlStats(),
        domain_state=InMemoryDomainStateStore(),
        clock=clock,
    )
    frontier.enqueue("https://college.ac.in/page")
    state = frontier.domain_state.load("college.ac.in")
    state.quarantined_until = clock.now() + timedelta(hours=6)
    frontier.domain_state.save(state)

    assert frontier.claim() is None
    clock.advance(6 * 60 * 60 + 1)
    assert frontier.claim() is not None


def test_completion_persists_yield_and_attempts() -> None:
    frontier = make_frontier()
    frontier.enqueue("https://college.ac.in/report.pdf")
    record = frontier.claim()
    assert record is not None

    done = frontier.complete(record.url, valuable_pages=1, pages=1, tier="httpx")
    assert done is not None
    assert done.state == "done"
    assert done.attempts == 1
    assert done.tier_used == "httpx"
    assert frontier.yield_score("college.ac.in") == 1.0


def test_failure_retries_then_marks_failed() -> None:
    frontier = make_frontier(max_attempts=2)
    frontier.enqueue("https://college.ac.in/flaky")
    record = frontier.claim()
    assert record is not None

    retried = frontier.fail(record.url, retry_after=0)
    assert retried is not None
    assert retried.state == "queued"
    assert retried.attempts == 1

    record = frontier.claim()
    assert record is not None
    failed = frontier.fail(record.url, retry_after=0)
    assert failed is not None
    assert failed.state == "failed"
    assert failed.attempts == 2


def test_failed_row_is_parked_then_revived_after_cooldown() -> None:
    from fmd.net.policy import get_fetch_policy

    frontier = make_frontier(max_attempts=1)
    url = "https://college.ac.in/flaky"
    frontier.enqueue(url)
    assert frontier.claim() is not None

    failed = frontier.fail(url)
    assert failed is not None
    assert failed.state == "failed"
    stamped = frontier.repo.get(url)
    assert stamped is not None
    assert stamped.next_allowed_at == frontier.clock.now() + timedelta(
        seconds=get_fetch_policy().failed_recheck_s
    )

    # A rediscovery must not bypass the cooldown...
    frontier.enqueue(url)
    assert frontier.repo.get(url).state == "failed"
    # ...and the row is not claimable before it elapses.
    assert frontier.revive_due() == 0
    assert frontier.claim() is None

    frontier.clock.advance(get_fetch_policy().failed_recheck_s + 1)
    assert frontier.revive_due() == 1
    assert frontier.repo.get(url).state == "queued"
    assert frontier.claim() is not None


def test_expired_row_is_parked_then_revived_after_its_recheck_cooldown() -> None:
    """A 404 is terminal only until its re-check stamp: a page that returns is retried."""
    frontier = make_frontier()
    url = "https://college.ac.in/returning"
    frontier.enqueue(url)
    assert frontier.claim() is not None

    recheck = frontier.clock.now() + timedelta(days=90)
    expired = frontier.expire(url, recheck_at=recheck)
    assert expired is not None
    assert expired.state == "done"
    assert expired.expired_at == recheck

    # Not claimable (and not revived) before the stamp...
    assert frontier.revive_due() == 0
    assert frontier.claim() is None
    # ...the marker survives a rediscovery...
    frontier.enqueue(url)
    assert frontier.repo.get(url).state == "done"

    # ...and once it elapses the row is fresh work again, marker cleared.
    frontier.clock.advance(90 * 86400 + 1)
    assert frontier.revive_due() == 1
    revived = frontier.repo.get(url)
    assert revived is not None
    assert revived.state == "queued"
    assert revived.expired_at is None
    assert frontier.claim() is not None


def test_revive_due_shares_the_cap_between_failed_and_expired_rows() -> None:
    frontier = make_frontier()
    for index in range(2):
        url = f"https://college.ac.in/failed-{index}"
        frontier.enqueue(url)
        frontier.repo.set_state(url, "failed", attempts=frontier.max_attempts)
        frontier.repo.set_next_allowed_at(url, frontier.clock.now() - timedelta(seconds=1))
        expired = f"https://college.ac.in/expired-{index}"
        frontier.enqueue(expired)
        frontier.expire(expired, recheck_at=frontier.clock.now() - timedelta(seconds=1))

    assert frontier.revive_due(limit=3) == 3
    assert frontier.revive_due(limit=3) == 1


def test_retry_backoff_moves_next_allowed_later() -> None:
    frontier = make_frontier()
    url = "https://college.ac.in/flaky"
    frontier.enqueue(url)
    claimed = frontier.claim()
    assert claimed is not None
    before = frontier.repo.get(url)
    assert before is not None

    retried = frontier.fail(url, retry_after=120)
    assert retried is not None
    after = frontier.repo.get(url)
    assert after is not None

    assert after.next_allowed_at == before.next_allowed_at + timedelta(seconds=120)
    assert after.next_allowed_at > before.next_allowed_at
    assert frontier.claim() is None

    frontier.clock.advance(121)
    assert frontier.claim() is not None


def test_duplicate_enqueue_does_not_push_next_allowed_later() -> None:
    frontier = make_frontier()
    url = "https://college.ac.in/repeat"
    scheduled = frontier.clock.now() + timedelta(seconds=600)

    first = frontier.enqueue(url, next_allowed_at=scheduled)
    duplicate = frontier.enqueue(url)

    assert first.next_allowed_at == scheduled
    assert duplicate.next_allowed_at == frontier.clock.now()
    assert duplicate.next_allowed_at <= scheduled


def test_enqueue_ref_honours_ref_priority() -> None:
    from fmd.discover.base import DocumentRef

    frontier = make_frontier()
    record = frontier.enqueue_ref(DocumentRef("https://college.ac.in/x", priority=9))
    assert record.priority == 9


def test_frontier_counts_are_not_in_memory_only() -> None:
    repo = InMemoryFrontierRepo()
    clock = FakeClock()
    frontier = Frontier(
        repo, stats=InMemoryCrawlStats(), domain_state=InMemoryDomainStateStore(), clock=clock
    )
    frontier.enqueue("https://college.ac.in/a")
    record = frontier.claim()
    assert record is not None
    frontier.complete(record.url)

    # A fresh worker sharing the same repo sees the completed state.
    restarted = Frontier(
        repo, stats=InMemoryCrawlStats(), domain_state=InMemoryDomainStateStore(), clock=clock
    )
    assert restarted.counts().get("done") == 1


def test_enqueue_ref_forwards_the_full_post_request_shape() -> None:
    from fmd.discover.base import DocumentRef

    frontier = make_frontier()
    ref = DocumentRef(
        url="https://nabh.example/admin-ajax.php?page=2",
        priority=4,
        etag='"v7"',
        last_modified="Tue, 13 Oct 2026 10:00:00 GMT",
        metadata={
            "request_method": "POST",
            "request_body": {"action": "hospitals", "page": 2},
            "request_headers": {"X-Requested-With": "XMLHttpRequest"},
        },
    )
    record = frontier.enqueue_ref(ref)
    assert record.priority == 4
    assert record.http_method == "POST"
    assert record.http_body == {"action": "hospitals", "page": 2}
    assert record.request_headers is not None
    assert record.request_headers["X-Requested-With"] == "XMLHttpRequest"
    assert record.request_headers["If-None-Match"] == '"v7"'
    assert record.request_headers["If-Modified-Since"] == "Tue, 13 Oct 2026 10:00:00 GMT"

    # The shape survives a claim (the replayable unit a worker picks up).
    claimed = frontier.claim()
    assert claimed is not None
    assert claimed.http_method == "POST"
    assert claimed.http_body == {"action": "hospitals", "page": 2}


def test_post_shape_is_not_erased_by_a_bare_duplicate_enqueue() -> None:
    from fmd.discover.base import DocumentRef

    repo = InMemoryFrontierRepo()
    clock = FakeClock()
    frontier = Frontier(
        repo, stats=InMemoryCrawlStats(), domain_state=InMemoryDomainStateStore(), clock=clock
    )
    ref = DocumentRef(
        "https://nabh.example/admin-ajax.php?page=3",
        metadata={"request_method": "POST", "request_body": {"action": "states"}},
    )
    frontier.enqueue_ref(ref)
    duplicate = frontier.enqueue_ref(DocumentRef("https://nabh.example/admin-ajax.php?page=3"))
    assert duplicate.http_method == "POST"
    assert duplicate.http_body == {"action": "states"}


def test_list_due_breaks_priority_ties_by_url() -> None:
    """Equal priority and due time: the URL decides, not insertion order."""
    from fmd.db.repositories import FrontierUpsert

    repo = InMemoryFrontierRepo()
    when = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    for url, priority in (
        ("https://college.ac.in/zulu.pdf", 5),
        ("https://college.ac.in/alpha.pdf", 5),
        ("https://college.ac.in/mike.pdf", 0),
    ):
        repo.enqueue(
            FrontierUpsert(url=url, domain="college.ac.in", priority=priority, next_allowed_at=when)
        )

    assert [row.url for row in repo.list_due(when, limit=3)] == [
        "https://college.ac.in/alpha.pdf",
        "https://college.ac.in/zulu.pdf",
        "https://college.ac.in/mike.pdf",
    ]


def test_list_due_rotates_sources_before_taking_a_second_row() -> None:
    """A bulk source enqueued first cannot monopolise the claim batch."""
    from fmd.db.repositories import FrontierUpsert

    repo = InMemoryFrontierRepo()
    when = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    for index in range(3):
        repo.enqueue(
            FrontierUpsert(
                url=f"https://bulk.ac.in/{index}.pdf",
                domain="bulk.ac.in",
                source_id="bulk",
                next_allowed_at=when,
            )
        )
    for index in range(2):
        repo.enqueue(
            FrontierUpsert(
                url=f"https://small.ac.in/{index}.pdf",
                domain="small.ac.in",
                source_id="small",
                next_allowed_at=when,
            )
        )
    # Parked behind a retry stamp: not work now, so it is never claimed or
    # counted as deferred work.
    repo.enqueue(
        FrontierUpsert(
            url="https://bulk.ac.in/parked.pdf",
            domain="bulk.ac.in",
            source_id="bulk",
            next_allowed_at=when + timedelta(minutes=5),
        )
    )

    assert [row.source_id for row in repo.list_due(when, limit=5)] == [
        "bulk",
        "small",
        "bulk",
        "small",
        "bulk",
    ]
    # Two rows per turn before the next source: the registry knob.
    assert [row.source_id for row in repo.list_due(when, limit=5, min_share=2)] == [
        "bulk",
        "bulk",
        "small",
        "small",
        "bulk",
    ]
    assert repo.count_due_by_source(when) == {"bulk": 3, "small": 2}


def test_list_due_priority_still_wins_inside_a_rotation_round() -> None:
    """Rotation decides turns; priority decides order within one turn."""
    from fmd.db.repositories import FrontierUpsert

    repo = InMemoryFrontierRepo()
    when = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    repo.enqueue(
        FrontierUpsert(
            url="https://bulk.ac.in/neutral.pdf",
            domain="bulk.ac.in",
            priority=0,
            source_id="bulk",
            next_allowed_at=when,
        )
    )
    repo.enqueue(
        FrontierUpsert(
            url="https://small.ac.in/programme.pdf",
            domain="small.ac.in",
            priority=9,
            source_id="small",
            next_allowed_at=when,
        )
    )

    assert [row.source_id for row in repo.list_due(when, limit=2)] == ["small", "bulk"]


def test_list_due_excludes_domains_and_sources_already_held() -> None:
    """The drain's cursor: busy/excluded rows are filtered, never buffered."""
    from fmd.db.repositories import FrontierUpsert

    repo = InMemoryFrontierRepo()
    when = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    rows = [
        ("https://alpha.ac.in/1.pdf", "alpha.ac.in", "institution_sites"),
        ("https://alpha.ac.in/2.pdf", "alpha.ac.in", "institution_sites"),
        ("https://beta.ac.in/1.pdf", "beta.ac.in", "institution_sites"),
        ("https://bulk.ac.in/1.pdf", "bulk.ac.in", "bulk_regulator"),
    ]
    for url, domain, source_id in rows:
        repo.enqueue(
            FrontierUpsert(url=url, domain=domain, source_id=source_id, next_allowed_at=when)
        )

    excluded = repo.list_due(when, limit=10, exclude_domains=["alpha.ac.in"])
    assert {row.domain for row in excluded} == {"beta.ac.in", "bulk.ac.in"}
    excluded = repo.list_due(when, limit=10, exclude_source_ids=["bulk_regulator"])
    assert [row.source_id for row in excluded] == ["institution_sites"] * 3
    # Nothing was consumed: an exclusion only hides rows from this query.
    assert len(repo.list_due(when, limit=10)) == 4


def test_low_priority_urls_are_delayed_not_starved() -> None:
    """The bounded queue drains known low-value URLs after the high-value ones."""
    from fmd.discover.base import DocumentRef

    frontier = make_frontier()
    high = [f"https://college.ac.in/admissions/seat-{index}.pdf" for index in range(3)]
    low = "https://college.ac.in/hostel-rules.pdf"
    for url in [*high, low]:
        frontier.enqueue_ref(DocumentRef(url))

    claimed: list[str] = []
    while (record := frontier.claim()) is not None:
        claimed.append(record.url)

    assert claimed[:3] == high
    assert claimed[-1] == low


def test_blocked_row_is_timestamped_and_revived_after_cooldown() -> None:
    # ARCH-18: a blocked (quarantined) row used to strand forever. fail()
    # stamps the registry blocked_recheck_s cooldown, and revive_due wakes
    # the row once it elapses — counts move quarantined -> queued.
    frontier = make_frontier()
    url = "https://college.ac.in/blocked"
    frontier.enqueue(url)
    frontier.claim()

    row = frontier.fail(url, blocked=True)
    assert row is not None and row.state == "quarantined"
    assert row.next_allowed_at > frontier.clock.now()

    assert frontier.revive_due() == 0
    assert frontier.counts().get("quarantined") == 1

    frontier.clock.advance(3600 * 7)  # past the 6h blocked recheck
    assert frontier.revive_due() == 1
    revived = frontier.repo.get(url)
    assert revived is not None and revived.state == "queued"


def test_in_progress_requeue_honours_lease_fresh_claim_untouched() -> None:
    # ARCH-18: drain-start recovery must not steal a live claim. Only a
    # claim untouched past the lease is requeued.
    repo = InMemoryFrontierRepo()
    frontier = Frontier(repo, clock=FakeClock())
    frontier.enqueue("https://college.ac.in/live")
    claimed = frontier.claim()
    assert claimed is not None and claimed.updated_at is not None

    fresh_at = claimed.updated_at
    assert repo.requeue_in_progress(at=fresh_at, lease_s=900) == 0
    assert repo.get(claimed.url).state == "in_progress"  # type: ignore[union-attr]

    stale_at = fresh_at + timedelta(seconds=901)
    assert repo.requeue_in_progress(at=stale_at, lease_s=900) == 1
    assert repo.get(claimed.url).state == "queued"  # type: ignore[union-attr]


def test_done_row_revives_after_source_cadence() -> None:
    # ARCH-18 generic cadence: a source declared cadence_days=30 re-crawls
    # its done rows at day 31, not before, and not without the cadence map.
    from fmd.db.repositories import FrontierUpsert

    frontier = make_frontier()
    start = frontier.clock.now()
    url = "https://college.ac.in/periodic"
    frontier.repo.enqueue(
        FrontierUpsert(
            url=url,
            domain="college.ac.in",
            source_id="periodic-src",
            state="queued",
            next_allowed_at=start,
        )
    )
    frontier.complete(url)
    record = frontier.repo.get(url)
    assert record is not None and record.state == "done"

    day29 = start + timedelta(days=29)
    assert frontier.revive_due(at=day29, source_cadence_days={"periodic-src": 30}) == 0
    assert frontier.repo.get(url).state == "done"  # type: ignore[union-attr]

    day31 = start + timedelta(days=31)
    assert frontier.revive_due(at=day31, source_cadence_days={"periodic-src": 30}) == 1
    revived = frontier.repo.get(url)
    assert revived is not None and revived.state == "queued" and revived.attempts == 0


def test_cadence_clock_starts_at_completion_not_enqueue() -> None:
    # W2-C fixback: cadence age is measured from the completion stamp, not
    # from the discovery/enqueue time stored in next_allowed_at. A row that
    # sat queued for 10 days and completed at T revives at T+cadence, not
    # at enqueue+cadence.
    from fmd.db.repositories import FrontierUpsert

    frontier = make_frontier()
    start = frontier.clock.now()
    url = "https://college.ac.in/late-complete"
    frontier.repo.enqueue(
        FrontierUpsert(
            url=url,
            domain="college.ac.in",
            source_id="periodic-src",
            state="queued",
            next_allowed_at=start,
        )
    )
    frontier.clock.advance(10 * 86400)  # completed 10 days after enqueue
    completed_at = frontier.clock.now()
    frontier.complete(url)
    record = frontier.repo.get(url)
    assert record is not None and record.state == "done"

    just_before = completed_at + timedelta(days=30) - timedelta(seconds=1)
    assert frontier.revive_due(at=just_before, source_cadence_days={"periodic-src": 30}) == 0
    assert frontier.repo.get(url).state == "done"  # type: ignore[union-attr]

    at_cadence = completed_at + timedelta(days=30)
    assert frontier.revive_due(at=at_cadence, source_cadence_days={"periodic-src": 30}) == 1
    revived = frontier.repo.get(url)
    assert revived is not None and revived.state == "queued"


def test_rediscovery_of_done_row_does_not_postpone_cadence_revival() -> None:
    # W2-C fixback: re-enqueueing (rediscovering) a done row refreshes
    # updated_at/next_allowed_at, but must not reset the cadence clock
    # stamped at completion.
    from fmd.db.repositories import FrontierUpsert

    frontier = make_frontier()
    start = frontier.clock.now()
    url = "https://college.ac.in/rediscovered"
    frontier.repo.enqueue(
        FrontierUpsert(
            url=url,
            domain="college.ac.in",
            source_id="periodic-src",
            state="queued",
            next_allowed_at=start,
        )
    )
    frontier.complete(url)
    completed_at = frontier.clock.now()

    frontier.clock.advance(20 * 86400)
    frontier.enqueue(url)  # rediscovery while done
    record = frontier.repo.get(url)
    assert record is not None and record.state == "done"

    just_before = completed_at + timedelta(days=30) - timedelta(seconds=1)
    assert frontier.revive_due(at=just_before, source_cadence_days={"periodic-src": 30}) == 0

    at_cadence = completed_at + timedelta(days=30)
    assert frontier.revive_due(at=at_cadence, source_cadence_days={"periodic-src": 30}) == 1
