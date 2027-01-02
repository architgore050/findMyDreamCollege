"""Postgres-backed crawl frontier (brief §7, §21).

The WS-A contract gives us ``CrawlFrontierRepo`` (enqueue/get/list_due/set_state/
count_by_state). Everything else needed for a restartable crawl — yield score,
stop-crawl rule, quarantine — is kept in small protocols with in-memory
implementations for tests and Postgres implementations in
:mod:`fmd.frontier.state`. No crawler state lives only in a process.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol

from fmd.adapters.links import url_priority
from fmd.db.repositories import CrawlFrontierRepo, DomainCensus, FrontierRecord, FrontierUpsert
from fmd.fetch.politeness import SystemClock, registrable_domain
from fmd.frontier.state import (
    DomainStateStore,
    InMemoryDomainStateStore,
    PostgresDomainStateStore,
)
from fmd.net.policy import canonical_url, get_fetch_policy

logger = logging.getLogger(__name__)

STOP_YIELD_THRESHOLD = 0.02
STOP_AFTER_PAGES = 200
DEFAULT_MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 60.0


class FrontierRepo(Protocol):
    def enqueue(self, item: FrontierUpsert) -> FrontierRecord:  # pragma: no cover
        ...

    def get(self, url: str) -> FrontierRecord | None:  # pragma: no cover
        ...

    def list_due(
        self,
        at: datetime,
        limit: int = 50,
        *,
        source_ids: Iterable[str] | None = None,
        min_share: int = 1,
        exclude_domains: Iterable[str] | None = None,
        exclude_source_ids: Iterable[str] | None = None,
        domain: str | None = None,
    ) -> list[FrontierRecord]:  # pragma: no cover
        ...

    def count_due_by_source(self, at: datetime) -> dict[str, int]:  # pragma: no cover
        ...

    def due_domain_census(
        self,
        at: datetime,
        *,
        exclude_domains: Iterable[str] | None = None,
        exclude_source_ids: Iterable[str] | None = None,
    ) -> list[DomainCensus]:  # pragma: no cover
        ...

    def count_queued_by_domain(self) -> dict[str, int]:  # pragma: no cover
        ...

    def park_domain_queued(self, domain: str, until: datetime) -> int:  # pragma: no cover
        ...

    def set_next_allowed_at(
        self, url: str, when: datetime
    ) -> FrontierRecord | None:  # pragma: no cover
        ...

    def set_state(
        self,
        url: str,
        state,
        tier_used: str | None = None,
        attempts: int | None = None,
    ) -> FrontierRecord | None:  # pragma: no cover
        ...

    def revive_failed(self, at: datetime, limit: int | None = None) -> int:  # pragma: no cover
        ...

    def revive_expired(self, at: datetime, limit: int | None = None) -> int:  # pragma: no cover
        ...

    def revive_quarantined(self, at: datetime, limit: int | None = None) -> int:  # pragma: no cover
        ...

    def revive_cadence_due(
        self,
        at: datetime,
        cadence_days_by_source: dict[str, float],
        limit: int | None = None,
    ) -> int:  # pragma: no cover
        ...

    def requeue_in_progress(
        self, at: datetime | None = None, lease_s: float | None = None
    ) -> int:  # pragma: no cover
        ...

    def expire(
        self, url: str, when: datetime, tier: str | None = None
    ) -> FrontierRecord | None:  # pragma: no cover
        ...

    def count_by_state(self) -> dict[str, int]:  # pragma: no cover
        ...


class CrawlStatsStore(Protocol):
    def record_page(
        self, domain: str, url: str, when: datetime, *, valuable: float, pages: int
    ) -> None:  # pragma: no cover - protocol
        ...

    def domain_yield(self, domain: str) -> tuple[int, float]:  # pragma: no cover
        """Return ``(pages_fetched, valuable_pages)`` for the whole crawl."""
        ...


class Clock(Protocol):
    def now(self) -> datetime:  # pragma: no cover - protocol
        ...


@dataclass
class InMemoryFrontierRepo:
    """Deterministic stand-in for ``CrawlFrontierRepo`` in offline tests."""

    _items: dict[str, FrontierRecord] = field(default_factory=dict)
    #: Completion stamps for cadence revival (W2-C fixback). Cadence age is
    #: measured from when a row completed, not its discovery time; a
    #: rediscovery upsert touches neither this map nor the clock. The
    #: Postgres column/measure is W2-B parity (residual, see Frontier.complete).
    _completed_at: dict[str, datetime] = field(default_factory=dict)

    def stamp_completed_at(self, url: str, when: datetime) -> None:
        """Record the completion time cadence revival is measured from."""
        if url in self._items:
            self._completed_at[url] = when if when.tzinfo is not None else when.replace(tzinfo=UTC)

    def enqueue(self, item: FrontierUpsert) -> FrontierRecord:
        existing = self._items.get(item.url)
        next_allowed = item.next_allowed_at or datetime.now(UTC)
        if existing is None:
            data = item.model_dump()
            data["next_allowed_at"] = next_allowed
            data["updated_at"] = datetime.now(UTC)
            record = FrontierRecord(**data)
        else:
            method = item.http_method
            if (
                existing.http_method == "POST"
                and item.http_method == "GET"
                and item.http_body is None
            ):
                method = "POST"
            # A terminal row's expiry stamp must survive a re-discovery:
            # GREATEST for done/failed, LEAST for live rows (earliest discovery
            # wins). A failed row keeps its recheck cooldown instead of being
            # revived by the next discovery of the same URL.
            schedule = (
                max(existing.next_allowed_at, next_allowed)
                if existing.state in {"done", "failed", "quarantined"}
                else min(existing.next_allowed_at, next_allowed)
            )
            record = existing.model_copy(
                update={
                    "domain": item.domain,
                    "priority": item.priority,
                    "next_allowed_at": schedule,
                    "state": existing.state
                    if existing.state in {"done", "failed", "quarantined"}
                    else item.state,
                    "http_method": method,
                    "http_body": item.http_body
                    if item.http_body is not None
                    else existing.http_body,
                    "request_headers": item.request_headers or existing.request_headers,
                    "document_role": item.document_role or existing.document_role,
                    "updated_at": datetime.now(UTC),
                }
            )
        self._items[item.url] = record
        return record

    def get(self, url: str) -> FrontierRecord | None:
        return self._items.get(url)

    def set_next_allowed_at(self, url: str, when: datetime) -> FrontierRecord | None:
        record = self._items.get(url)
        if record is None:
            return None
        record = record.model_copy(
            update={"next_allowed_at": when, "updated_at": datetime.now(UTC)}
        )
        self._items[url] = record
        return record

    def list_due(
        self,
        at: datetime,
        limit: int = 50,
        *,
        source_ids: Iterable[str] | None = None,
        min_share: int = 1,
        exclude_domains: Iterable[str] | None = None,
        exclude_source_ids: Iterable[str] | None = None,
        domain: str | None = None,
    ) -> list[FrontierRecord]:
        """Due rows in per-source rotation (the SQL window's mirror).

        Each source's rows are ranked by priority, due time and URL; the batch
        is then filled round-robin so one source cannot monopolise it.
        ``min_share`` is how many rows one source takes per round.
        ``exclude_domains``/``exclude_source_ids`` drop rows a drain already
        has in flight, has quarantined or has stopped, so a listed page never
        carries work the caller cannot dispatch (mirror of the SQL filter).
        ``domain`` narrows the listing to one registrable domain.
        """
        wanted = {str(value) for value in (source_ids or ()) if value}
        excluded_domains = {str(value) for value in (exclude_domains or ()) if value}
        excluded_sources = {str(value) for value in (exclude_source_ids or ()) if value}
        due = [
            record
            for record in self._items.values()
            if record.state == "queued"
            and record.next_allowed_at <= at
            and (domain is None or str(record.domain or "") == domain)
            and (not wanted or str(record.source_id or "") in wanted)
            and str(record.domain or "") not in excluded_domains
            and str(record.source_id or "") not in excluded_sources
        ]
        by_source: dict[str, list[FrontierRecord]] = {}
        for record in sorted(
            due, key=lambda r: (str(r.source_id or ""), -r.priority, r.next_allowed_at, r.url)
        ):
            by_source.setdefault(str(record.source_id or ""), []).append(record)
        share = max(1, int(min_share))
        ordered = [
            (rank // share, -record.priority, record.next_allowed_at, record.url, record)
            for rows in by_source.values()
            for rank, record in enumerate(rows)
        ]
        ordered.sort(key=lambda item: item[:4])
        return [item[4] for item in ordered[:limit]]

    def count_due_by_source(self, at: datetime) -> dict[str, int]:
        """Due queued rows per source: what a drain left deferred."""
        counts: dict[str, int] = {}
        for record in self._items.values():
            if record.state == "queued" and record.next_allowed_at <= at:
                key = str(record.source_id or "")
                counts[key] = counts.get(key, 0) + 1
        return counts

    def due_domain_census(
        self,
        at: datetime,
        *,
        exclude_domains: Iterable[str] | None = None,
        exclude_source_ids: Iterable[str] | None = None,
    ) -> list[DomainCensus]:
        """Due work per registrable domain (mirror of the SQL census)."""
        excluded_domains = {str(value) for value in (exclude_domains or ()) if value}
        excluded_sources = {str(value) for value in (exclude_source_ids or ()) if value}
        by_domain: dict[str, list[FrontierRecord]] = {}
        for record in self._items.values():
            if (
                record.state == "queued"
                and record.next_allowed_at <= at
                and str(record.domain or "") not in excluded_domains
                and str(record.source_id or "") not in excluded_sources
            ):
                by_domain.setdefault(str(record.domain or ""), []).append(record)
        census = [
            DomainCensus(
                domain=domain,
                due=len(rows),
                max_priority=max(int(row.priority or 0) for row in rows),
                sum_priority=sum(int(row.priority or 0) for row in rows),
                source_ids=tuple(sorted({str(row.source_id or "") for row in rows})),
            )
            for domain, rows in by_domain.items()
        ]
        census.sort(key=lambda item: item.domain)
        return census

    def count_queued_by_domain(self) -> dict[str, int]:
        """Queued rows per registrable domain (mirror of the SQL admission census)."""
        counts: dict[str, int] = {}
        for record in self._items.values():
            if record.state == "queued":
                key = str(record.domain or "")
                counts[key] = counts.get(key, 0) + 1
        return counts

    def park_domain_queued(self, domain: str, until: datetime) -> int:
        """Stamp every earlier-due queued row of a domain with a cooldown."""
        parked = 0
        for url, record in self._items.items():
            if (
                record.state == "queued"
                and str(record.domain or "") == domain
                and record.next_allowed_at < until
            ):
                self._items[url] = record.model_copy(
                    update={"next_allowed_at": until, "updated_at": datetime.now(UTC)}
                )
                parked += 1
        return parked

    def set_state(
        self,
        url: str,
        state,
        tier_used: str | None = None,
        attempts: int | None = None,
    ) -> FrontierRecord | None:
        record = self._items.get(url)
        if record is None:
            return None
        record = record.model_copy(
            update={
                "state": state,
                "tier_used": tier_used if tier_used is not None else record.tier_used,
                "attempts": attempts if attempts is not None else record.attempts,
                "updated_at": datetime.now(UTC),
            }
        )
        self._items[url] = record
        return record

    def revive_failed(self, at: datetime, limit: int | None = None) -> int:
        due = sorted(
            (
                record
                for record in self._items.values()
                if record.state == "failed" and record.next_allowed_at <= at
            ),
            key=lambda record: (record.next_allowed_at, record.url),
        )
        if limit is not None:
            due = due[:limit]
        for record in due:
            self._items[record.url] = record.model_copy(
                update={"state": "queued", "updated_at": datetime.now(UTC)}
            )
        return len(due)

    def revive_expired(self, at: datetime, limit: int | None = None) -> int:
        due = sorted(
            (
                record
                for record in self._items.values()
                if record.state == "done"
                and record.expired_at is not None
                and record.next_allowed_at <= at
            ),
            key=lambda record: (record.next_allowed_at, record.url),
        )
        if limit is not None:
            due = due[:limit]
        for record in due:
            self._items[record.url] = record.model_copy(
                update={"state": "queued", "expired_at": None, "updated_at": datetime.now(UTC)}
            )
        return len(due)

    def revive_quarantined(self, at: datetime, limit: int | None = None) -> int:
        """Blocked rows whose quarantine recheck stamp has elapsed -> queued."""
        due = sorted(
            (
                record
                for record in self._items.values()
                if record.state == "quarantined" and record.next_allowed_at <= at
            ),
            key=lambda record: (record.next_allowed_at, record.url),
        )
        if limit is not None:
            due = due[:limit]
        for record in due:
            self._items[record.url] = record.model_copy(
                update={"state": "queued", "updated_at": datetime.now(UTC)}
            )
        return len(due)

    def revive_cadence_due(
        self,
        at: datetime,
        cadence_days_by_source: dict[str, float],
        limit: int | None = None,
    ) -> int:
        """``done`` rows older than their source's registry cadence -> queued.

        Cadence is registry data (``sources.cadence_days``, seeded): a source
        declared to be re-crawled every N days must actually be re-crawled,
        not only when someone resets rows by hand (ARCH-18). Age is measured
        from the completion stamp (:meth:`stamp_completed_at`), falling back
        to ``next_allowed_at`` only for rows completed before stamping
        existed. Expired (404) rows are excluded — :meth:`revive_expired`
        owns those. Attempts reset so the revived row gets a fresh retry
        budget for its new cycle.
        """
        due: list[FrontierRecord] = []
        for record in self._items.values():
            if record.state != "done" or record.expired_at is not None:
                continue
            cadence = cadence_days_by_source.get(str(record.source_id or ""))
            if cadence is None:
                continue
            completed_at = self._completed_at.get(record.url, record.next_allowed_at)
            if completed_at.tzinfo is None:
                completed_at = completed_at.replace(tzinfo=UTC)
            if completed_at <= at - timedelta(days=float(cadence)):
                due.append(record)
        due.sort(key=lambda record: (record.next_allowed_at, record.url))
        if limit is not None:
            due = due[:limit]
        for record in due:
            self._completed_at.pop(record.url, None)
            self._items[record.url] = record.model_copy(
                update={"state": "queued", "attempts": 0, "updated_at": datetime.now(UTC)}
            )
        return len(due)

    def requeue_in_progress(self, at: datetime | None = None, lease_s: float | None = None) -> int:
        """Release *stale* claims only (lease semantics, ARCH-18).

        A claim stamps ``updated_at``; a row still inside its lease may be a
        live concurrent drain's work and must not be requeued under it. Only
        claims untouched for at least ``lease_s`` (registry
        ``frontier_lease_s``, default when the caller passes neither) are
        crash residue. Rows with no ``updated_at`` are treated as stale at
        ``at`` only when no lease is in force from the caller — the queue
        layer always supplies one via :meth:`Frontier.recover_in_progress`.
        """
        when = at or datetime.now(UTC)
        lease = get_fetch_policy().frontier_lease_s if lease_s is None else float(lease_s)
        cutoff = when - timedelta(seconds=lease)
        rows = []
        for record in self._items.values():
            if record.state != "in_progress":
                continue
            updated = record.updated_at
            if updated is not None and updated.tzinfo is None:
                updated = updated.replace(tzinfo=UTC)
            if updated is None or updated <= cutoff:
                rows.append(record)
        for record in rows:
            self._items[record.url] = record.model_copy(
                update={"state": "queued", "updated_at": datetime.now(UTC)}
            )
        return len(rows)

    def expire(self, url: str, when: datetime, tier: str | None = None) -> FrontierRecord | None:
        record = self._items.get(url)
        if record is None:
            return None
        record = record.model_copy(
            update={
                "state": "done",
                "next_allowed_at": when,
                "expired_at": when,
                "tier_used": tier if tier is not None else record.tier_used,
                "attempts": record.attempts + 1,
                "updated_at": datetime.now(UTC),
            }
        )
        self._items[url] = record
        return record

    def count_by_state(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self._items.values():
            counts[record.state] = counts.get(record.state, 0) + 1
        return counts


@dataclass
class InMemoryCrawlStats:
    pages: dict[str, int] = field(default_factory=dict)
    valuable: dict[str, float] = field(default_factory=dict)

    def record_page(
        self, domain: str, url: str, when: datetime, *, valuable: float, pages: int
    ) -> None:
        self.pages[domain] = self.pages.get(domain, 0) + pages
        self.valuable[domain] = self.valuable.get(domain, 0.0) + valuable

    def domain_yield(self, domain: str) -> tuple[int, float]:
        return self.pages.get(domain, 0), self.valuable.get(domain, 0.0)


class PostgresCrawlStats:
    """Yield derived from the existing ``crawl_frontier`` rows."""

    def __init__(self, database) -> None:
        self.repo = CrawlFrontierRepo(database)

    def record_page(
        self, domain: str, url: str, when: datetime, *, valuable: float, pages: int
    ) -> None:
        if pages <= 0:
            return
        self.repo.update_yield(domain, url, pages, valuable)

    def domain_yield(self, domain: str) -> tuple[int, float]:
        return self.repo.yield_for_domain(domain)


class Frontier:
    """Priority queue with yield score, stop-crawl rule and quarantine."""

    def __init__(
        self,
        repo: FrontierRepo,
        *,
        stats: CrawlStatsStore | None = None,
        domain_state: DomainStateStore | None = None,
        clock: Clock | None = None,
        stop_yield: float = STOP_YIELD_THRESHOLD,
        stop_after_pages: int = STOP_AFTER_PAGES,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        self.repo = repo
        self.stats = stats or InMemoryCrawlStats()
        self.domain_state = domain_state or InMemoryDomainStateStore()
        self.clock = clock or SystemClock()
        self.stop_yield = stop_yield
        self.stop_after_pages = stop_after_pages
        self.max_attempts = max_attempts

    @classmethod
    def from_database(cls, database) -> Frontier:
        """Production constructor: every queue/stat/breaker field is in Postgres."""
        return cls(
            CrawlFrontierRepo(database),
            stats=PostgresCrawlStats(database),
            domain_state=PostgresDomainStateStore(database),
        )

    # ------------------------------------------------------------------ enqueue
    def enqueue(
        self,
        url: str,
        *,
        priority: int = 0,
        next_allowed_at: datetime | None = None,
        http_method: str = "GET",
        http_body: dict | None = None,
        request_headers: dict | None = None,
    ) -> FrontierRecord:
        # The one enqueue normaliser: canonical_url folds a site-published
        # backslash path (assets\\IQAC\\x.pdf) to its slash form here, where
        # the row is minted — never a rewrite of an already-stored row.
        url = canonical_url(url, prefer_https=False)
        domain = registrable_domain(url)
        method = http_method.upper()
        if method not in {"GET", "POST"}:
            raise ValueError(f"unsupported request method {method!r} (GET or POST)")
        return self.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain=domain,
                priority=priority,
                next_allowed_at=next_allowed_at or self.clock.now(),
                state="queued",
                http_method=method,
                http_body=http_body,
                request_headers=request_headers,
            )
        )

    def enqueue_ref(self, ref, *, priority: int | None = None) -> FrontierRecord:
        """Enqueue any object exposing the ``DocumentRef`` protocol.

        The full request shape is forwarded — method, body, headers and
        conditional validators — so a POST lead is replayable when its turn
        comes, not just the URL.
        """
        canonical = canonical_url(str(ref.url), prefer_https=False)
        if priority is None:
            priority = int(getattr(ref, "priority", 0) or 0) + url_priority(canonical)
        upsert = FrontierUpsert.from_document_ref(
            ref,
            domain=registrable_domain(canonical),
            priority=priority,
            next_allowed_at=self.clock.now(),
            state="queued",
        )
        return self.repo.enqueue(upsert.model_copy(update={"url": canonical}))

    # ------------------------------------------------------------------- yield
    def yield_score(self, domain: str) -> float:
        pages, valuable = self.stats.domain_yield(domain)
        return 0.0 if pages == 0 else min(1.0, valuable / pages)

    def should_stop(self, domain: str) -> bool:
        pages, _ = self.stats.domain_yield(domain)
        return pages >= self.stop_after_pages and self.yield_score(domain) < self.stop_yield

    def stop_reason(self, domain: str) -> str | None:
        if self.should_stop(domain):
            return f"yield_below_{self.stop_yield:.0%}_after_{self.stop_after_pages}_pages"
        return None

    def _quarantined(self, domain: str) -> bool:
        state = self.domain_state.load(domain)
        until = state.quarantined_until
        if until is None:
            return False
        if until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
        return until > self.clock.now()

    # -------------------------------------------------------------------- claim
    def claim(self, *, limit: int = 50, at: datetime | None = None) -> FrontierRecord | None:
        at = at or self.clock.now()
        for record in self.repo.list_due(at, limit):
            if self._quarantined(record.domain):
                continue
            if self.should_stop(record.domain):
                logger.info("stop-crawl for %s: %s", record.domain, self.stop_reason(record.domain))
                continue
            updated = self.repo.set_state(record.url, "in_progress")
            return updated or record
        return None

    def recover_in_progress(
        self, at: datetime | None = None, *, lease_s: float | None = None
    ) -> int:
        """Requeue rows whose claim lease expired (crash recovery, ARCH-18).

        A claim commits ``in_progress`` (stamping ``updated_at``) before its
        fetch for durability. The old unconditional drain-start requeue was
        safe only under a one-process assumption: it requeued *live* claims
        too, so two drains could double-fetch. Now only claims untouched for
        the registry lease (``frontier_lease_s``) are stale; a fresh claim
        is left to its owner.

        The Postgres repo gains the same lease predicate under W2-B; until
        that lands this seam passes only the parameters the repo declares
        (signature inspection, never a silent swallow).
        """
        import inspect

        when = at or self.clock.now()
        lease = get_fetch_policy().frontier_lease_s if lease_s is None else float(lease_s)
        candidates: dict[str, object] = {"at": when, "lease_s": lease}
        try:
            parameters = inspect.signature(self.repo.requeue_in_progress).parameters
        except (TypeError, ValueError):  # pragma: no cover - exotic callables
            parameters = {}
        if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
            kwargs = candidates
        else:
            kwargs = {name: value for name, value in candidates.items() if name in parameters}
        return self.repo.requeue_in_progress(**kwargs)  # type: ignore[arg-type]

    # ------------------------------------------------------------------ outcomes
    def complete(
        self,
        url: str,
        *,
        valuable_pages: float = 0,
        pages: int = 1,
        tier: str | None = None,
    ) -> FrontierRecord | None:
        record = self.repo.get(url)
        if record is None:
            return None
        if pages > 0:
            self.stats.record_page(
                record.domain,
                url,
                self.clock.now(),
                valuable=valuable_pages,
                pages=pages,
            )
        attempts = record.attempts + 1
        result = self.repo.set_state(url, "done", tier_used=tier, attempts=attempts)
        # Stamp completion so cadence revival measures age from the fetch,
        # not the (possibly much earlier) discovery time. Repos without the
        # seam (Postgres until W2-B adds its column) keep the old measure.
        stamper = getattr(self.repo, "stamp_completed_at", None)
        if result is not None and callable(stamper):
            stamper(url, self.clock.now())
        return result

    def expire(
        self,
        url: str,
        *,
        recheck_at: datetime | None = None,
        tier: str | None = None,
    ) -> FrontierRecord | None:
        """Terminal 404/410 outcome: stop planning this dead URL.

        The row is ``done`` (like a completed fetch) but also stamped with a
        registry-declared future re-check time. ``Crawler.plan`` never upserts a
        ``done`` row, so a rediscovery cannot pull the dead URL back into the
        queue with a stale, already-passed ``next_allowed_at``.
        """
        record = self.repo.get(url)
        if record is None:
            return None
        when = recheck_at or self.clock.now() + timedelta(
            seconds=get_fetch_policy().not_found_recheck_s
        )
        return self.repo.expire(url, when, tier)

    def fail(
        self,
        url: str,
        *,
        blocked: bool = False,
        retry_after: float | None = None,
    ) -> FrontierRecord | None:
        record = self.repo.get(url)
        if record is None:
            return None
        attempts = record.attempts + 1
        if blocked:
            # Timestamped quarantine (ARCH-18): stamp the registry recheck
            # cooldown so revive_due can wake the row instead of stranding
            # it in `quarantined` forever.
            self.repo.set_next_allowed_at(
                url,
                self.clock.now() + timedelta(seconds=get_fetch_policy().blocked_recheck_s),
            )
            return self.repo.set_state(url, "quarantined", attempts=attempts)
        if attempts >= self.max_attempts:
            # Parked, not buried: stamp the recheck time exactly like the 404
            # `expire` path. `revive_due` turns the row back into `queued` once
            # the cooldown passes, so a transient outage does not kill a URL.
            self.repo.set_next_allowed_at(
                url,
                self.clock.now() + timedelta(seconds=get_fetch_policy().failed_recheck_s),
            )
            return self.repo.set_state(url, "failed", attempts=attempts)
        if retry_after is not None:
            # A caller-supplied wait (server Retry-After or a timeout cooldown)
            # wins; a computed exponential is capped so one bad host cannot
            # push a row absurdly far into the future (registry-driven ceiling).
            backoff = retry_after
        else:
            backoff = min(
                get_fetch_policy().max_frontier_backoff_s,
                BACKOFF_BASE_SECONDS * (2 ** (attempts - 1)),
            )
        retry_at = self.clock.now() + timedelta(seconds=backoff)
        # Backoff must move the URL later, so it bypasses `enqueue` (whose
        # conflict clause keeps the earlier of two discovery times).
        self.repo.set_next_allowed_at(url, retry_at)
        return self.repo.set_state(url, "queued", attempts=attempts)

    def count_queued_by_domain(self) -> dict[str, int]:
        """Queued frontier depth per registrable domain, for admission."""
        return self.repo.count_queued_by_domain()

    def park_domain_queued(self, domain: str, until: datetime) -> int:
        """Park a domain's earlier-due queued refs until ``until``.

        Used only by transport-failure convergence (``domain_slow_transfer_cooldown``):
        rows stay ``queued`` with a future ``next_allowed_at`` and become due
        again once the cooldown elapses, so no document is dropped.
        """
        return self.repo.park_domain_queued(domain, until)

    def counts(self) -> dict[str, int]:
        return self.repo.count_by_state()

    def revive_due(
        self,
        at: datetime | None = None,
        *,
        limit: int | None = None,
        source_cadence_days: dict[str, float] | None = None,
    ) -> int:
        """Return parked rows whose recheck cooldown has elapsed to the queue.

        Four kinds of rows are parked the same way (a future
        ``next_allowed_at``) and all are real work again once it passes:
        ``failed`` rows that exhausted their attempts, ``done`` rows expired
        by a 404/410, ``quarantined`` (blocked) rows stamped at quarantine
        time, and — when the caller supplies registry cadences — ``done``
        rows older than their source's cadence (ARCH-18 generic cadence;
        the crawl layer reads cadences from the seeded sources and passes
        them in, this layer owns the state machine). ``limit`` caps the
        total waking this run (oldest recheck first per kind, failed and
        expired first) so retries cannot starve new work.
        """
        when = at or self.clock.now()
        total = 0

        def _remain() -> int | None:
            return None if limit is None else max(limit - total, 0)

        total += self.repo.revive_failed(when, _remain())
        total += self.repo.revive_expired(when, _remain())
        revive_quarantined = getattr(self.repo, "revive_quarantined", None)
        if callable(revive_quarantined):
            total += revive_quarantined(when, _remain())
        if source_cadence_days:
            revive_cadence = getattr(self.repo, "revive_cadence_due", None)
            if callable(revive_cadence):
                total += revive_cadence(when, source_cadence_days, _remain())
        return total
