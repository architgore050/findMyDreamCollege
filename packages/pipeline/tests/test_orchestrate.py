from __future__ import annotations

import itertools
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from test_orchestrate_support import (
    FakeAdapter,
    FakeClock,
    FakeFetcher,
    FakeSource,
    MemoryClaims,
    MemoryDocuments,
    MemoryEntities,
    MemoryExtractions,
    MemoryProgrammes,
    MemoryScores,
    MemorySnapshots,
    frontier_rows,
    make_frontier,
    response,
)

from fmd.adapters.base import SourceUnavailable, is_abstention
from fmd.db.repositories import (
    DocumentUpsert,
    FrontierUpsert,
    ProgrammeRecord,
    ScoreCreate,
    SnapshotCreate,
)
from fmd.discover.base import DocumentRef
from fmd.er import EntityCandidate, ERConfig
from fmd.extract.pipeline import build_router
from fmd.orchestrate import JsonFileLedger, Orchestrator
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary
from fmd.orchestrate.retry import RetryPolicy
from fmd.plan import DocumentPlanner
from fmd.store import SnapshotStore

TESTS = Path(__file__).parent
EXTRACT_FIXTURES = TESTS / "fixtures" / "extract"
LLM_FIXTURES = EXTRACT_FIXTURES / "llm"
PLAN_FIXTURES = TESTS / "fixtures" / "plan"
PLAN_LLM_FIXTURES = PLAN_FIXTURES / "llm"


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        registry: Any,
        *,
        sources: list[FakeSource] | None = None,
        adapters: dict[str, Any] | None = None,
        fetcher: FakeFetcher | None = None,
        router: Any = None,
        retry_policy: Any = None,
    ) -> None:
        self.clock = FakeClock()
        self.extractions = MemoryExtractions()
        self.documents = MemoryDocuments()
        self.snapshots = MemorySnapshots(self.extractions, self.documents)
        self.documents.snapshots = self.snapshots
        self.claims = MemoryClaims()
        self.entities = MemoryEntities()
        self.programmes = MemoryProgrammes()
        self.scores = MemoryScores()
        self.store = SnapshotStore(tmp_path / "snapshots")
        self.ledger = JsonFileLedger(tmp_path / "ledger")
        self.frontier = make_frontier(clock=self.clock)
        self.sources = sources or []
        self.adapters = adapters or {}
        self.fetcher = fetcher or FakeFetcher({})
        self.run_ids = itertools.count(1)
        self.orchestrator = Orchestrator(
            registry=registry,
            database=None,
            store=self.store,
            frontier=self.frontier,
            documents=self.documents,
            snapshots=self.snapshots,
            extractions=self.extractions,
            claims=self.claims,
            programmes=self.programmes,
            scores=self.scores,
            entities=self.entities,
            sources=self.sources,
            adapter_factory=self._adapter,
            fetcher=self.fetcher,
            ledger=self.ledger,
            router=router,
            run_id_factory=lambda: f"run-{next(self.run_ids)}",
            score_persist=self._persist,
            retry_policy=retry_policy,
        )

    def _adapter(self, source: FakeSource) -> Any:
        return self.adapters[source.id]

    def _persist(self, _database: Any, result: Any) -> None:
        self.scores.create(ScoreCreate(**result.to_score_create()))


def _ref(url: str, *, source_id: str = "fixture", **metadata: Any) -> DocumentRef:
    return DocumentRef(url=url, source_id=source_id, metadata=dict(metadata))


class FakeInstitutionDomains:
    """Institution-domain queue stand-in: hints, candidates, retry and marks."""

    def __init__(self, rows: list[Any], *, states: dict[str, str] | None = None) -> None:
        self.rows = list(rows)
        self.states = dict(states or {row.domain: "queued" for row in rows})
        self.reasons: list[str] = []
        self.caps_version: str | None = None
        self.turns: dict[str, int] = {}
        self._turn = 0
        # Migration 0028 bookkeeping, mirroring InstitutionDomainsRepo.
        self.attempts: dict[str, int] = {}
        self.retry_after: dict[str, datetime] = {}
        self.resume_pending: set[str] = set()
        self.now = datetime(2026, 1, 1, tzinfo=UTC)
        self.cooled: list[str] = []
        self.parked: list[str] = []

    def _admissible(self, domain: str) -> bool:
        retry = self.retry_after.get(domain)
        return retry is None or retry <= self.now

    def list_by_state(self, state: str, limit: int = 500) -> list[Any]:
        return [row for row in self.rows if self.states.get(row.domain) == state][:limit]

    def list_for_cycle(self, limit: int = 500) -> list[Any]:
        rows = [
            row
            for row in self.rows
            if self.states.get(row.domain) == "queued" and self._admissible(row.domain)
        ]
        # Mirrors the SQL: resumable cursors first, then priority, then the
        # least recently admitted (never admitted sorts first), then domain.
        rows.sort(
            key=lambda row: (
                0 if row.domain in self.resume_pending else 1,
                -getattr(row, "priority", 0),
                self.turns.get(row.domain, -1),
                row.domain,
            )
        )
        return rows[:limit]

    def promote(self, limit: int, *, reason: str | None = None) -> list[str]:
        pending = [row for row in self.rows if self.states.get(row.domain) == "pending"]
        pending.sort(key=lambda row: (-getattr(row, "priority", 0), row.domain))
        promoted = [row.domain for row in pending[:limit]]
        for domain in promoted:
            self.states[domain] = "queued"
            self._turn += 1
            self.turns[domain] = self._turn
        return promoted

    def list_entity_hints(self, limit: int = 5000) -> list[Any]:
        return [row for row in self.rows if row.entity_id is not None][:limit]

    def list_candidates(self, limit: int = 500, **_policy: Any) -> list[Any]:
        return [
            row
            for row in self.rows
            if self.states.get(row.domain) in ("pending", "queued") and self._admissible(row.domain)
        ][:limit]

    def upsert(self, seed: Any) -> Any:
        row = next((row for row in self.rows if row.domain == seed.domain), None)
        if row is None:
            row = _domain_row(seed.domain, seed.entity_id or 0)
            self.rows.append(row)
            self.states.setdefault(seed.domain, "pending")
        row.seed_url = seed.seed_url
        row.priority = getattr(seed, "priority", 0)
        return row

    def set_priority(self, domain: str, priority: int, *, reason: str | None = None) -> None:
        for row in self.rows:
            if row.domain == domain:
                row.priority = max(getattr(row, "priority", 0), priority)
                row.reason = reason
                return

    def counts_by_state(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.rows:
            state = self.states.get(row.domain, "pending")
            counts[state] = counts.get(state, 0) + 1
        return counts

    def mark(
        self,
        domains: list[str],
        state: str,
        *,
        reason: str | None = None,
        caps_version: str | None = None,
        admitted: bool = False,
        resume: bool = False,
    ) -> None:
        self.reasons.append(reason or "")
        self.caps_version = caps_version
        for domain in domains:
            was_queued = self.states.get(domain) == "queued"
            self.states[domain] = state
            # Mirrors InstitutionDomainsRepo.mark: the admission order moves
            # only when a domain enters the queue or finishes a crawl turn.
            if state == "queued" and (not was_queued or admitted):
                self._turn += 1
                self.turns[domain] = self._turn
            if state in ("planned", "skipped") or resume:
                self.attempts[domain] = 0
                self.retry_after.pop(domain, None)
            if state in ("planned", "skipped"):
                self.resume_pending.discard(domain)
            elif resume:
                self.resume_pending.add(domain)

    def record_turn_failure(
        self,
        domains: list[str],
        *,
        reason: str,
        max_attempts: int,
        cooldown_s: float,
        terminal: bool = False,
    ) -> dict[str, list[str]]:
        """Mirrors InstitutionDomainsRepo.record_turn_failure."""
        outcome: dict[str, list[str]] = {"cooled": [], "terminal": []}
        for domain in domains:
            if self.states.get(domain) in ("planned", "skipped"):
                continue
            attempts = self.attempts.get(domain, 0) + 1
            self.attempts[domain] = attempts
            self.reasons.append(reason)
            if terminal or attempts >= max_attempts:
                self.states[domain] = "skipped"
                self.retry_after.pop(domain, None)
                self.resume_pending.discard(domain)
                self.parked.append(domain)
                outcome["terminal"].append(domain)
            else:
                self.retry_after[domain] = self.now + timedelta(seconds=cooldown_s)
                self.cooled.append(domain)
                outcome["cooled"].append(domain)
        return outcome


def _domain_row(domain: str, entity_id: int, *, priority: int = 0) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        domain=domain, seed_url=f"https://{domain}/", entity_id=entity_id, priority=priority
    )


def test_crawl_enqueues_every_source_and_attempts_the_queued_domain_first(
    tmp_path, registry
) -> None:
    """Discovery is durable for every source; --limit only bounds attempts.

    The institution source is still planned first (its domains are queued), so
    its ref is the first attempt, but the UGC ref is not dropped: it is
    enqueued and waits for a later attempt.
    """
    domains = FakeInstitutionDomains([_domain_row("alpha.ac.in", 1)])
    registry_source = FakeSource(id="ugc_registry", adapter="ugc", kind="inventory")
    institution = FakeSource(id="institution_sites")
    early_url = "https://ugc.ac.in/list.json"
    queued_url = "https://www.alpha.ac.in/files/aqar.pdf"
    harness = Harness(
        tmp_path,
        registry,
        sources=[registry_source, institution],
        adapters={
            registry_source.id: FakeAdapter([_ref(early_url)]),
            institution.id: FakeAdapter([_ref(queued_url, source_id=institution.id)]),
        },
        fetcher=FakeFetcher(
            {
                queued_url: response(
                    queued_url, body="text", headers={"content-type": "text/plain"}
                ),
                early_url: response(
                    early_url, body="{}", headers={"content-type": "application/json"}
                ),
            }
        ),
    )
    harness.orchestrator.institution_domains = domains

    summary = harness.orchestrator.crawl(limit=1)

    assert summary.metadata["source_order"] == [institution.id, registry_source.id]
    assert summary.counts["enqueued"] == 2
    assert {row.url for row in frontier_rows(harness.frontier)} == {queued_url, early_url}
    assert [request.url for request in harness.fetcher.requests] == [queued_url]
    assert summary.metadata["drain"]["attempted_by_source"] == {institution.id: 1}
    assert summary.metadata["drain"]["deferred_by_source"] == {registry_source.id: 1}
    assert domains.states == {"alpha.ac.in": "planned"}
    assert domains.reasons == ["adapter_planned"]


def test_crawl_marks_every_domain_whose_refs_were_enqueued(tmp_path, registry) -> None:
    """Unbounded discovery is not truncated: both domains' refs are persisted."""
    domains = FakeInstitutionDomains([_domain_row("alpha.ac.in", 1), _domain_row("beta.ac.in", 2)])
    institution = FakeSource(id="institution_sites")
    first = "https://www.alpha.ac.in/files/one.txt"
    second = "https://beta.ac.in/files/two.txt"
    harness = Harness(
        tmp_path,
        registry,
        sources=[institution],
        adapters={
            institution.id: FakeAdapter(
                [
                    _ref(first, source_id=institution.id),
                    _ref(second, source_id=institution.id),
                ]
            )
        },
        fetcher=FakeFetcher(
            {
                first: response(first, body="one", headers={"content-type": "text/plain"}),
                second: response(second, body="two", headers={"content-type": "text/plain"}),
            }
        ),
    )
    harness.orchestrator.institution_domains = domains

    summary = harness.orchestrator.crawl(limit=1)

    assert summary.counts["enqueued"] == 2
    assert {row.url for row in frontier_rows(harness.frontier)} == {first, second}
    assert [outcome.get("domains") for outcome in summary.sources] == [
        ["https://alpha.ac.in/", "https://beta.ac.in/"]
    ]
    assert domains.states == {"alpha.ac.in": "planned", "beta.ac.in": "planned"}


def test_crawl_happy_path_stores_snapshot_and_document(tmp_path, registry) -> None:
    url = "https://college.ac.in/placement.txt"
    source = FakeSource(id="fixture")
    adapter = FakeAdapter([_ref(url, family="placement_report", entity_id=7)])
    fetcher = FakeFetcher(
        {
            url: response(
                url,
                body="Placement report 2024-25\nB.Sc. Medical Laboratory Technology",
                headers={"content-type": "text/plain", "etag": '"v1"'},
            )
        }
    )
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: adapter},
        fetcher=fetcher,
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.failed is False
    assert summary.counts["enqueued"] == 1
    assert summary.counts["fetched"] == 1
    assert summary.counts["stored"] == 1
    assert len(harness.documents.rows) == 1
    assert len(harness.snapshots.rows) == 1
    snapshot = harness.snapshots.rows[0]
    assert harness.store.exists(snapshot.sha256)
    assert snapshot.content_type == "text/plain"
    document = harness.documents.rows[url]
    assert document.etag == '"v1"'
    # Plan is on the row now, not in request_headers (migration 0003).
    assert document.source_id == "fixture"
    assert document.extraction_family == "placement_report"
    assert document.entity_id == 7
    assert document.plan_state == "linked"
    assert frontier_rows(harness.frontier)[0].source_id == "fixture"
    assert frontier_rows(harness.frontier)[0].state == "done"
    # The ledger was persisted and is greppable JSON.
    recorded = json.loads((harness.ledger.runs_dir / f"{summary.run_id}.json").read_text())
    assert recorded["stage"] == "crawl"
    assert recorded["counts"]["stored"] == 1
    assert json.loads(summary.as_json())["run_id"] == summary.run_id


def test_crawl_records_the_effective_user_agent(tmp_path, registry, caplog, monkeypatch) -> None:
    """The run log must show the exact identity presented to every host."""
    import logging

    monkeypatch.delenv("FMD_USER_AGENT", raising=False)
    monkeypatch.setenv("FMD_CONTACT_EMAIL", "crawler@example.invalid")
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([])},
    )

    with caplog.at_level(logging.INFO, logger="fmd.orchestrate.crawl"):
        harness.orchestrator.crawl(limit=5)

    assert "crawl user-agent: findMyDreamCollege/" in caplog.text
    assert "crawler@example.invalid" in caplog.text


def test_recrawl_already_done_is_reported_as_zero_effective_work(tmp_path, registry) -> None:
    """A second identical crawl is zero work: an honest warning, not a failure.

    A drained frontier is normal. The stage must stay rc 0 so the rest of the
    chain (plan/acquire/extract) still runs, while the summary records the
    zero-work warning so the run can never be read as progress.
    """
    url = "https://college.ac.in/placement.txt"
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)])},
        fetcher=FakeFetcher(
            {url: response(url, body="text", headers={"content-type": "text/plain"})}
        ),
    )

    first = harness.orchestrator.crawl(limit=5)
    assert first.counts["enqueued"] == 1
    assert first.counts["fetched"] == 1
    assert first.zero_effective_work is False

    second = harness.orchestrator.crawl(limit=5)

    assert second.counts["enqueued"] == 1  # idempotent enqueue; done is never reset
    assert second.counts["already_done"] == 1
    assert second.counts["no_due"] == 1
    assert second.counts.get("fetched", 0) == 0
    assert second.effective == 0 and second.zero_effective_work is True
    assert second.failed is False
    assert second.failures == []
    assert second.metadata["warnings"] == [
        {
            "outcome": "warning",
            "reason": "zero_work",
            "already_done": 1,
            "no_due": 1,
        }
    ]
    payload = json.loads(second.as_json())
    assert payload["ok"] is True
    assert payload["effective"] == 0 and payload["zero_effective_work"] is True
    assert frontier_rows(harness.frontier)[0].state == "done"


def test_crawl_terminal_404_only_reports_zero_effective_work(tmp_path, registry) -> None:
    """A 404-only crawl has zero effective work and an honest zero-work warning."""
    url = "https://college.ac.in/missing.pdf"
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)])},
        fetcher=FakeFetcher({url: response(url, status=404)}),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.counts["attempted"] == 1
    assert summary.counts["rejected"] == 1
    assert summary.counts.get("stored", 0) == 0
    assert summary.effective == 0 and summary.zero_effective_work is True
    assert any(w["reason"] == "zero_work" for w in summary.metadata["warnings"])
    assert frontier_rows(harness.frontier)[0].state == "done"
    assert frontier_rows(harness.frontier)[0].expired_at is not None


def test_crawl_one_stored_page_reports_effective_one(tmp_path, registry) -> None:
    """One stored page is one unit of effective work, never two."""
    url = "https://college.ac.in/placement.txt"
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)])},
        fetcher=FakeFetcher(
            {url: response(url, body="text", headers={"content-type": "text/plain"})}
        ),
    )
    lines: list[str] = []

    summary = harness.orchestrator.crawl(limit=5, progress_sink=lines.append)

    assert summary.counts["fetched"] == 1 and summary.counts["stored"] == 1
    assert summary.effective == 1 and summary.zero_effective_work is False
    progress = [json.loads(line) for line in lines]
    assert progress[0]["counts"]["effective"] == 0  # measured zero before fetch
    assert progress[-1]["counts"]["effective"] == 1  # one stored page


def test_crawl_304_bumps_last_seen_without_snapshot(tmp_path, registry) -> None:
    url = "https://college.ac.in/placement.txt"
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)])},
        fetcher=FakeFetcher({url: lambda request: response(url, status=304)}),
    )
    old = datetime(2025, 1, 1, tzinfo=UTC)
    harness.documents.upsert(
        DocumentUpsert(url=url, domain="college.ac.in", etag='"v1"', last_seen=old)
    )
    digest = harness.store.put(b"old body")
    document = harness.documents.rows[url]
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(harness.store.path_for(digest)),
            content_type="text/plain",
        )
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.counts["not_modified"] == 1
    assert summary.counts.get("stored", 0) == 0
    assert summary.effective == 1  # a valid cached snapshot is preserved
    assert len(harness.snapshots.rows) == 1
    assert harness.fetcher.requests[0].etag == '"v1"'
    assert harness.documents.rows[url].last_seen > old
    record = frontier_rows(harness.frontier)[0]
    assert record.state == "done"
    assert record.attempts == 1
    # A 304 credits no yield: it fetched no new page.
    assert harness.frontier.stats.domain_yield("college.ac.in") == (0, 0)


POST_URL = "https://nabh.co/wp-admin/admin-ajax.php?action=get_hospitals&page=2"
POST_BODY = {"action": "get_hospitals", "page": 2}
POST_HEADERS = {"Accept": "application/json", "Referer": "https://nabh.co/"}


def _post_ref(url: str = POST_URL, *, page: int = 2, source_id: str = "fixture") -> DocumentRef:
    return DocumentRef(
        url=url,
        source_id=source_id,
        metadata={
            "request_method": "POST",
            "request_body": {"action": "get_hospitals", "page": page},
            "request_headers": dict(POST_HEADERS),
        },
    )


def test_crawl_replays_persisted_post_method_body_and_headers(tmp_path, registry) -> None:
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_post_ref()])},
        fetcher=FakeFetcher(
            {
                POST_URL: lambda request: response(
                    request.url,
                    body='{"rows":[{"id":2}]}',
                    headers={"content-type": "application/json"},
                )
            }
        ),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.counts["stored"] == 1
    assert summary.metadata["request_methods"] == {"POST": 1}
    request = harness.fetcher.requests[0]
    assert request.method == "POST"
    assert request.body == POST_BODY
    assert request.headers["Accept"] == "application/json"
    document = harness.documents.rows[POST_URL]
    assert document.http_method == "POST"
    assert document.http_body == POST_BODY
    assert document.request_headers["Accept"] == "application/json"
    row = frontier_rows(harness.frontier)[0]
    assert row.http_method == "POST"
    assert row.http_body == POST_BODY


def test_crawl_304_preserves_the_post_shape_and_validators(tmp_path, registry) -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    frontier.repo.enqueue(
        FrontierUpsert.from_document_ref(
            _post_ref(),
            domain="nabh.co",
            next_allowed_at=clock.now(),
            state="queued",
        )
    )
    documents = MemoryDocuments()
    documents.upsert(
        DocumentUpsert(
            url=POST_URL,
            domain="nabh.co",
            etag='"v1"',
            http_method="POST",
            http_body=POST_BODY,
            request_headers=dict(POST_HEADERS),
        )
    )
    snapshots = MemorySnapshots()
    fetcher = FakeFetcher({POST_URL: lambda request: response(request.url, status=304)})
    crawler = Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=None,
        documents=documents,
        snapshots=snapshots,
        adapter_factory=lambda source: None,
    )
    summary = RunSummary(run_id="t", stage="crawl", started_at=datetime.now(UTC))

    crawler.drain(summary=summary)

    assert summary.counts["not_modified"] == 1
    request = fetcher.requests[0]
    assert request.method == "POST"
    assert request.body == POST_BODY
    assert request.headers["If-None-Match"] == '"v1"'
    document = documents.rows[POST_URL]
    assert document.http_method == "POST"
    assert document.http_body == POST_BODY
    assert document.request_headers["Accept"] == "application/json"
    assert document.request_headers["If-None-Match"] == '"v1"'
    assert snapshots.rows == []


def test_crawl_retry_never_downgrades_post_to_get(tmp_path, registry) -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    frontier.repo.enqueue(
        FrontierUpsert.from_document_ref(
            _post_ref(),
            domain="nabh.co",
            next_allowed_at=clock.now(),
            state="queued",
        )
    )
    statuses = iter([500, 200])
    fetcher = FakeFetcher(
        {
            POST_URL: lambda request: response(
                request.url,
                status=next(statuses),
                body='{"rows":[{"id":2}]}',
                headers={"content-type": "application/json"},
            )
        }
    )
    crawler = Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=MemoryDocuments(),
        snapshots=MemorySnapshots(),
        adapter_factory=lambda source: None,
    )
    summary = RunSummary(run_id="t", stage="crawl", started_at=datetime.now(UTC))

    crawler.drain(summary=summary)
    assert summary.counts["failed"] == 1
    clock.advance(120)
    crawler.drain(summary=summary)

    assert len(fetcher.requests) == 2
    assert [request.method for request in fetcher.requests] == ["POST", "POST"]
    assert [request.body for request in fetcher.requests] == [POST_BODY, POST_BODY]
    assert summary.counts["stored"] == 1


def test_paginated_post_pages_return_distinct_rows(tmp_path, registry) -> None:
    """The failure mode is silent page-1 reuse, so compare row ids, not counts."""
    page_one = "https://nabh.co/wp-admin/admin-ajax.php?action=get_hospitals&page=1"
    page_two = POST_URL
    source = FakeSource(id="fixture")

    def page(request):
        page_number = request.body["page"]
        return response(
            request.url,
            body=json.dumps({"rows": [{"id": page_number * 10}]}),
            headers={"content-type": "application/json"},
        )

    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={
            source.id: FakeAdapter(
                [
                    _post_ref(page_one, page=1),
                    _post_ref(page_two, page=2),
                ]
            )
        },
        fetcher=FakeFetcher({page_one: page, page_two: page}),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.counts["stored"] == 2
    ids = {
        json.loads(harness.store.get(snapshot.sha256))["rows"][0]["id"]
        for snapshot in harness.snapshots.rows
    }
    assert ids == {10, 20}
    assert summary.counts.get("pagination_repeat", 0) == 0


def test_identical_consecutive_pages_raise_a_pagination_repeat_warning(tmp_path, registry) -> None:
    page_one = "https://nabh.co/wp-admin/admin-ajax.php?action=get_hospitals&page=1"
    page_two = POST_URL
    source = FakeSource(id="fixture")
    body = json.dumps({"rows": [{"id": 10}]})

    def page(request):
        return response(request.url, body=body, headers={"content-type": "application/json"})

    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={
            source.id: FakeAdapter([_post_ref(page_one, page=1), _post_ref(page_two, page=2)])
        },
        fetcher=FakeFetcher({page_one: page, page_two: page}),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.counts["pagination_repeat"] == 1
    assert summary.counts["deduped"] == 1
    warnings = [row for row in summary.outcomes if row.get("reason") == "pagination_repeat"]
    assert len(warnings) == 1
    assert warnings[0]["previous_url"] == page_one
    assert warnings[0]["url"] == page_two
    assert summary.metadata["warnings"][0]["reason"] == "pagination_repeat"
    # A warning, not a failed run.
    assert summary.failed is False


def test_recrawl_does_not_downgrade_a_post_lead_to_get(tmp_path, registry) -> None:
    source = FakeSource(id="fixture")
    adapter = FakeAdapter([_post_ref()])
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: adapter},
        fetcher=FakeFetcher(
            {
                POST_URL: response(
                    POST_URL,
                    body='{"rows":[{"id":2}]}',
                    headers={"content-type": "application/json"},
                )
            }
        ),
    )
    harness.orchestrator.crawl(limit=5)

    # A later discovery pass that knows only the URL must not erase the shape.
    adapter.refs = [DocumentRef(url=POST_URL, source_id="fixture")]
    harness.orchestrator.crawl(limit=5)

    row = frontier_rows(harness.frontier)[0]
    assert row.http_method == "POST"
    assert row.http_body == POST_BODY
    assert row.request_headers["Accept"] == "application/json"


def test_crawl_dedupes_identical_content_across_urls(tmp_path, registry) -> None:
    first = "https://college.ac.in/a.txt"
    second = "https://college.ac.in/b.txt"
    source = FakeSource(id="fixture")
    body = "identical placement text"
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={
            source.id: FakeAdapter(
                [
                    _ref(first, family="placement_report", entity_id=1),
                    _ref(second, family="placement_report", entity_id=1),
                ]
            )
        },
        fetcher=FakeFetcher(
            {
                first: response(first, body=body, headers={"content-type": "text/plain"}),
                second: response(second, body=body, headers={"content-type": "text/plain"}),
            }
        ),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.counts["fetched"] == 2
    assert summary.counts["stored"] == 1
    assert summary.counts["deduped"] == 1
    assert len(harness.snapshots.rows) == 1
    assert summary.outcomes[-1]["reason"] == "duplicate_sha256"


def test_crawl_source_error_is_isolated_and_surfaced(tmp_path, registry) -> None:
    good = FakeSource(id="good")
    bad = FakeSource(id="bad")
    url = "https://good.ac.in/page.txt"
    harness = Harness(
        tmp_path,
        registry,
        sources=[good, bad],
        adapters={
            good.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)]),
            bad.id: FakeAdapter(error=RuntimeError("boom")),
        },
        fetcher=FakeFetcher(
            {url: response(url, body="text", headers={"content-type": "text/plain"})}
        ),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.failed is False
    assert summary.counts["stored"] == 1
    statuses = {row["source_id"]: row["status"] for row in summary.sources}
    assert statuses == {"good": "ok", "bad": "error"}
    assert any(failure["source_id"] == "bad" for failure in summary.failures)


def test_crawl_plan_abstention_is_recorded_not_failed(tmp_path, registry) -> None:
    """A SourceUnavailable abstention is an outcome with a reason, not a fault."""
    good = FakeSource(id="good")
    abstaining = FakeSource(id="abstaining")
    url = "https://good.ac.in/page.txt"
    harness = Harness(
        tmp_path,
        registry,
        sources=[good, abstaining],
        adapters={
            good.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)]),
            abstaining.id: FakeAdapter(
                error=SourceUnavailable("robots_disallow", detail="disallowed")
            ),
        },
        fetcher=FakeFetcher(
            {url: response(url, body="text", headers={"content-type": "text/plain"})}
        ),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.failed is False
    assert summary.counts["stored"] == 1
    assert summary.counts["plan.abstained.robots_disallow"] == 1
    statuses = {row["source_id"]: row["status"] for row in summary.sources}
    assert statuses == {"good": "ok", "abstaining": "abstained"}
    assert not any(failure.get("source_id") == "abstaining" for failure in summary.failures)


@pytest.mark.parametrize(
    "reason",
    [
        "robots_disallow",
        "unreachable",
        "form_replay_unverified",
        "no_domain",
        "no_snapshot",
        "abstained",
        # A genuinely unavailable source is still an abstention: a dead host
        # (404/500), a missing listing URL or a run of failed pages records its
        # reason on the source outcome instead of failing the stage.
        "http_404",
        "http_500",
        "no_listing_url",
        "page_failures",
    ],
)
def test_crawl_abstain_only_zero_effective_is_a_warning(tmp_path, registry, reason) -> None:
    """Zero effective work made only of abstentions keeps the stage ok."""
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter(error=SourceUnavailable(reason, detail="why"))},
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.effective == 0 and summary.zero_effective_work is True
    assert summary.failed is False
    assert summary.failures == []
    assert summary.sources[0]["status"] == "abstained"
    assert summary.sources[0]["reason"] == reason
    assert summary.counts[f"plan.abstained.{reason}"] == 1
    warnings = summary.metadata["warnings"]
    assert [warning["reason"] for warning in warnings] == ["zero_work", "plan_abstained"]
    assert warnings[1] == {
        "outcome": "warning",
        "reason": "plan_abstained",
        "by_reason": {reason: 1},
    }
    payload = json.loads(summary.as_json())
    assert payload["ok"] is True


def test_crawl_adapter_crash_with_zero_effective_still_fails(tmp_path, registry) -> None:
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter(error=RuntimeError("boom"))},
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.failed is True
    assert summary.sources[0]["status"] == "error"
    assert [failure["stage"] for failure in summary.failures] == ["crawl.plan"]
    assert json.loads(summary.as_json())["ok"] is False


def test_crawl_mixed_abstention_and_error_still_fails(tmp_path, registry) -> None:
    abstaining = FakeSource(id="abstaining")
    broken = FakeSource(id="broken")
    harness = Harness(
        tmp_path,
        registry,
        sources=[abstaining, broken],
        adapters={
            abstaining.id: FakeAdapter(error=SourceUnavailable("unreachable", detail="loss")),
            broken.id: FakeAdapter(error=RuntimeError("boom")),
        },
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.failed is True
    statuses = {row["source_id"]: row["status"] for row in summary.sources}
    assert statuses == {"abstaining": "abstained", "broken": "error"}
    assert [failure["source_id"] for failure in summary.failures] == ["broken"]
    assert summary.counts["plan.abstained.unreachable"] == 1


def test_abstention_is_source_unavailable_and_nothing_else() -> None:
    """SourceUnavailable is an abstention whatever its reason; a crash is not."""
    for reason in (
        "abstained",
        "robots_disallow",
        "unreachable",
        "form_replay_unverified",
        "no_domain",
        "no_snapshot",
        "http_404",
        "http_500",
        "no_listing_url",
        "page_failures",
    ):
        assert is_abstention(SourceUnavailable(reason)) is True, reason
    # Everything that is not the adapter's own unavailability declaration
    # (crash, invalid config, contract violation) stays a fault.
    for error in (
        RuntimeError("boom"),
        ValueError("bad config"),
        KeyError("missing"),
    ):
        assert is_abstention(error) is False, error


def test_crawl_dry_run_plans_urls_and_writes_nothing(tmp_path, registry) -> None:
    url = "https://college.ac.in/placement.txt"
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)])},
        fetcher=FakeFetcher({}),
    )

    summary = harness.orchestrator.crawl(limit=5, dry_run=True)

    assert summary.planned_urls == [url]
    assert summary.counts.get("enqueued", 0) == 0
    assert frontier_rows(harness.frontier) == []
    assert harness.documents.rows == {}
    assert harness.snapshots.rows == []
    assert harness.fetcher.requests == []
    assert not harness.ledger.runs_dir.exists()
    assert list(harness.store.objects.glob("*")) == []


def test_crawl_emits_cumulative_progress_for_planned_and_drained_refs(tmp_path, registry) -> None:
    from fmd.orchestrate.pipeline_progress import parse_progress_line

    urls = [f"https://college.ac.in/{index}.txt" for index in range(2)]
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={
            source.id: FakeAdapter(
                [_ref(url, family="placement_report", entity_id=1) for url in urls]
            )
        },
        fetcher=FakeFetcher(
            {
                url: response(url, body=f"body {url}", headers={"content-type": "text/plain"})
                for url in urls
            }
        ),
    )
    lines: list[str] = []

    summary = harness.orchestrator.crawl(limit=5, progress_sink=lines.append)

    assert len(lines) >= 4  # one planned + one drained line per ref
    parsed = [json.loads(line) for line in lines]
    assert [entry["source"] for entry in parsed] == ["crawl_ref"] * len(parsed)
    assert [entry["event"] for entry in parsed[:2]] == ["planned", "planned"]
    assert "drained" in {entry["event"] for entry in parsed}
    last = parsed[-1]["counts"]
    assert last["planned"] == 2 and last["enqueued"] == 2
    assert last["fetched"] == 2 and last["stored"] == 2
    # Effective counts each distinct stored page once, not fetched + stored.
    assert last["effective"] == 2 == summary.effective
    assert max(len(parse_progress_line(line).raw) for line in lines) <= 240
    assert summary.counts["stored"] == 2  # the final summary is authoritative


def test_crawl_adapter_progress_precedes_crawl_ref_lines(tmp_path, registry) -> None:
    """An adapter declaring progress_sink streams before the ref ledger."""
    url = "https://college.ac.in/placement.txt"
    source = FakeSource(id="fixture")

    class ProgressAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def fetch(self, *, domains=None, progress_sink=None):
            self.calls += 1
            if progress_sink is not None:
                progress_sink(
                    json.dumps(
                        {
                            "counts": {
                                "adapter.domains": 1,
                                "adapter.pages": 1,
                                "adapter.refs": 1,
                                "adapter.failures": 0,
                            },
                            "event": "adapter",
                            "source": "adapter_progress",
                            "stage": "crawl",
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
            return [_ref(url, family="placement_report", entity_id=1)]

    adapter = ProgressAdapter()
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: adapter},
        fetcher=FakeFetcher(
            {url: response(url, body="body", headers={"content-type": "text/plain"})}
        ),
    )
    lines: list[str] = []
    summary = harness.orchestrator.crawl(limit=5, progress_sink=lines.append)

    parsed = [json.loads(line) for line in lines]
    assert adapter.calls == 1
    assert [entry["source"] for entry in parsed][0] == "adapter_progress"
    assert {entry["source"] for entry in parsed[1:]} == {"crawl_ref"}
    # The existing crawl summary assertions still hold with adapter lines mixed in.
    assert summary.failed is False
    assert summary.counts["enqueued"] == 1
    assert summary.counts["fetched"] == 1
    assert summary.counts["stored"] == 1
    assert parsed[-1]["counts"]["planned"] == 1
    assert parsed[-1]["counts"]["stored"] == 1


def test_crawl_limit_bounds_attempts_not_discovery(tmp_path, registry) -> None:
    urls = [f"https://college.ac.in/{index}.txt" for index in range(3)]
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={
            source.id: FakeAdapter(
                [_ref(url, family="placement_report", entity_id=1) for url in urls]
            )
        },
        fetcher=FakeFetcher(
            {
                url: response(url, body=f"body {url}", headers={"content-type": "text/plain"})
                for url in urls
            }
        ),
    )

    summary = harness.orchestrator.crawl(limit=2)

    assert summary.counts["enqueued"] == 3
    assert summary.counts["attempted"] == 2
    assert summary.counts["stored"] == 2
    assert len(frontier_rows(harness.frontier)) == 3
    assert summary.metadata["drain"]["deferred_by_source"] == {"fixture": 1}

    # The next cycle attempts the ref this one deferred; nothing was lost.
    second = harness.orchestrator.crawl(limit=2)

    assert second.counts["attempted"] == 1
    assert second.counts["stored"] == 1


def test_crawl_attempts_rotate_across_sources(tmp_path, registry) -> None:
    """A bulk regulator must not monopolise attempts on a fresh frontier.

    Discovery persists every ref from both sources; the attempt budget is
    rotated one source per turn, so the small source is exhausted instead of
    never being fetched.
    """
    from collections import Counter

    bulk = FakeSource(id="bulk_regulator", adapter="ncahp", kind="regulator")
    small = FakeSource(id="small_registry", adapter="ugc", kind="inventory")
    bulk_urls = [f"https://bulk.example.ac.in/{index}.pdf" for index in range(20)]
    small_urls = [f"https://small.example.ac.in/{index}.json" for index in range(3)]
    harness = Harness(
        tmp_path,
        registry,
        sources=[bulk, small],
        adapters={
            bulk.id: FakeAdapter([_ref(url, source_id=bulk.id) for url in bulk_urls]),
            small.id: FakeAdapter([_ref(url, source_id=small.id) for url in small_urls]),
        },
        fetcher=FakeFetcher(
            {
                url: response(url, body="body", headers={"content-type": "text/plain"})
                for url in [*bulk_urls, *small_urls]
            }
        ),
    )

    summary = harness.orchestrator.crawl(limit=10)

    rows = Counter(row.source_id for row in frontier_rows(harness.frontier))
    # Every offered ref is persisted; only attempts are bounded.
    assert rows[small.id] == 3
    assert rows[bulk.id] == 20
    assert summary.counts["enqueued"] == 23
    attempts = summary.metadata["drain"]["attempted_by_source"]
    assert attempts[small.id] == 3  # exhausted first, then the bulk source
    assert attempts[bulk.id] == 7
    assert summary.counts["attempted"] == 10


def test_crawl_claim_min_share_reads_the_registry(registry) -> None:
    assert registry.sources.crawl.claim_min_share == 1


def test_crawl_claim_min_share_rejects_malformed_registry() -> None:
    """Bad registry data is an error, never a silent zero share."""
    from types import SimpleNamespace

    from fmd.orchestrate.orchestrator import OrchestrationError, Orchestrator

    fake = SimpleNamespace(
        registry=SimpleNamespace(sources=SimpleNamespace(crawl={"claim_min_share": 0}))
    )
    with pytest.raises(OrchestrationError, match="claim_min_share"):
        Orchestrator._crawl_claim_min_share(fake)


def _seed_snapshot(harness: Harness, document, text: str) -> None:
    digest = harness.store.put(text.encode("utf-8"))
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(harness.store.path_for(digest)),
            content_type="text/plain",
        )
    )


def test_crawl_plans_family_and_entity_without_ref_metadata(tmp_path, registry) -> None:
    """The regression this workstream exists for: no metadata, real claims."""
    url = "https://fixture.ac.in/placement-report.txt"
    source = FakeSource(id="fixture", params={"extraction_family": "placement_report"})
    text = (PLAN_FIXTURES / "e2e_placement_report.txt").read_text(encoding="utf-8")
    router = build_router(registry.models, mock=True, fixtures_dir=PLAN_LLM_FIXTURES)
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url)])},
        fetcher=FakeFetcher(
            {url: response(url, body=text, headers={"content-type": "text/plain"})}
        ),
        router=router,
    )
    harness.orchestrator.planner = DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(
                entity_id=42,
                canonical_name="Fixture Institute of Medical Sciences",
                state="Delhi",
            )
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
    )

    crawl = harness.orchestrator.crawl(limit=5)
    assert crawl.counts["stored"] == 1
    document = harness.documents.rows[url]
    assert document.source_id == "fixture"
    assert document.extraction_family == "placement_report"
    assert document.entity_id == 42
    assert document.plan_state == "linked"

    extracted = harness.orchestrator.extract(limit=5)
    assert extracted.counts["extracted"] == 1
    assert extracted.counts["claims"] > 0
    assert {row.entity_id for row in harness.claims.rows} == {42}


def test_domain_entity_hint_links_a_discovered_pdf_to_its_institution(tmp_path, registry) -> None:
    from fmd.orchestrate.crawl import Crawler

    crawler = Crawler(
        frontier=make_frontier(),
        fetcher=FakeFetcher({}),
        store=None,
        documents=MemoryDocuments(),
        snapshots=MemorySnapshots(),
        adapter_factory=lambda source: None,
    )
    refs = crawler._with_entity_hints(
        [
            DocumentRef(url="https://www.alpha.example.ac.in/files/aqar.pdf"),
            DocumentRef(url="https://other.example.ac.in/files/aqar.pdf"),
        ],
        {"https://alpha.example.ac.in/": 7},
    )

    assert refs[0].metadata["entity_id"] == 7
    assert "entity_id" not in refs[1].metadata


def test_domain_entity_hints_include_non_queued_institution_domains(tmp_path, registry) -> None:
    """A planned domain still identifies its institution (doc-892 shape).

    ``www.ruhsraj.org`` was already crawled, so it left the queued tail; the
    hint map used to be built from queued rows only and the institution's own
    documents abstained as ``entity_undetected``.
    """
    domains = FakeInstitutionDomains(
        [_domain_row("www.alpha.ac.in", 1)], states={"www.alpha.ac.in": "planned"}
    )
    harness = Harness(tmp_path, registry, sources=[FakeSource(id="counselling")])
    harness.orchestrator.institution_domains = domains

    hints = harness.orchestrator._entity_hints(harness.sources)
    refs = Crawler(
        frontier=harness.frontier,
        fetcher=harness.fetcher,
        store=None,
        documents=harness.documents,
        snapshots=harness.snapshots,
        adapter_factory=lambda source: None,
    )._with_entity_hints([DocumentRef(url="https://old.alpha.ac.in/uploads/notice.pdf")], hints)

    assert hints == {"https://www.alpha.ac.in/": 1}
    assert refs[0].metadata["entity_id"] == 1


def test_domain_entity_hints_map_a_sources_own_base_url(tmp_path, registry) -> None:
    """A source hosted at an institution domain is linked through the graph.

    The counselling board's ``base_url`` (``alpha.ac.in``) is the parent of the
    inventory row (``admissions.alpha.ac.in``): refs served from the source's
    own host belong to the same institution.
    """
    domains = FakeInstitutionDomains([_domain_row("admissions.alpha.ac.in", 3)])
    source = FakeSource(id="counselling", base_url="https://alpha.ac.in")
    harness = Harness(tmp_path, registry, sources=[source])
    harness.orchestrator.institution_domains = domains

    hints = harness.orchestrator._entity_hints([source])

    assert hints["https://admissions.alpha.ac.in/"] == 3
    assert hints["https://alpha.ac.in"] == 3


def test_ingest_stage_creates_entities_and_domains_from_inventory(tmp_path, registry) -> None:
    """The chain's ingest stage populates a fresh database like the worker loop.

    Before it was a stage, a fresh e2e run had no entities, no aliases and no
    domain queue: the planner's candidate universe was empty and every
    institution document abstained as ``entity_undetected``.
    """
    inventory = registry.sources.by_id("ugc_university_list")
    institution = registry.sources.by_id("institution_sites")
    harness = Harness(tmp_path, registry, sources=[inventory, institution])
    domains = FakeInstitutionDomains([])
    harness.orchestrator.institution_domains = domains

    payload = (TESTS / "fixtures" / "ingest" / "ugc_university_details.json").read_bytes()
    sha = harness.store.put(payload)
    inventory_url = "https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1"
    document = harness.documents.upsert(
        DocumentUpsert(
            url=inventory_url, domain="ugc.gov.in", source_id=inventory.id, role="inventory"
        )
    )
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id, sha256=sha, bytes_path=str(harness.store.path_for(sha))
        )
    )

    summary = harness.orchestrator.ingest(limit=10)

    assert summary.counts["inventory_documents"] == 1
    assert summary.counts["entities_created"] == 3
    assert summary.counts["domains_discovered"] == 2
    assert summary.counts["domains_queued"] == 2
    assert summary.failed is False
    assert {row.domain for row in domains.rows} == {
        "www.alpha-med.example.ac.in",
        "beta-health.example.ac.in",
    }
    assert domains.counts_by_state() == {"queued": 2}
    assert len(harness.entities.rows) == 3


def test_crawl_carries_an_anchor_family_hint_into_the_frontier(tmp_path, registry) -> None:
    """A generic PDF filename is classified by the link text that found it."""
    url = "https://college.ac.in/files/2024-25.pdf"
    source = FakeSource(id="fixture")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={
            source.id: FakeAdapter(
                [
                    DocumentRef(
                        url=url,
                        source_id=source.id,
                        metadata={"anchor_text": "Annual Report 2024-25"},
                    )
                ]
            )
        },
        fetcher=FakeFetcher(
            {url: response(url, body=b"%PDF-1.4", headers={"content-type": "application/pdf"})}
        ),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.counts.get("role.evidence") == 1
    document = harness.documents.rows[url]
    assert document.role == "evidence"
    assert document.extraction_family == "accreditation"


def test_extract_resumes_and_is_idempotent(tmp_path, registry) -> None:
    text = (EXTRACT_FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    router = build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES)
    harness = Harness(tmp_path, registry, router=router)
    first_doc = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/one.txt",
            domain="college.ac.in",
            kind="placement_report",
            extraction_family="placement_report",
            entity_id=1,
        )
    )
    second_doc = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/two.txt",
            domain="college.ac.in",
            kind="placement_report",
            extraction_family="placement_report",
            entity_id=1,
        )
    )
    _seed_snapshot(harness, first_doc, text)
    _seed_snapshot(harness, second_doc, text)

    first = harness.orchestrator.extract(limit=1)
    assert first.counts["extracted"] == 1
    assert len(harness.extractions.rows) == 1
    assert first.counts["claims"] > 0

    second_run = harness.orchestrator.extract(limit=10)
    assert second_run.counts["extracted"] == 1
    assert second_run.counts.get("skipped", 0) == 0
    assert len(harness.extractions.rows) == 2

    third = harness.orchestrator.extract(limit=10)
    assert third.counts.get("extracted", 0) == 0
    assert third.failed is False
    assert len(harness.extractions.rows) == 2


def test_extract_leaves_unplanned_documents_visible_with_a_reason(tmp_path, registry) -> None:
    text = (EXTRACT_FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    router = build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES)
    harness = Harness(tmp_path, registry, router=router)
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/orphan.txt",
            domain="college.ac.in",
            extraction_family="placement_report",
            plan_state="needs_review",
        )
    )
    _seed_snapshot(harness, document, text)

    summary = harness.orchestrator.extract(limit=5)

    # A document with no entity is not selected (never extracted against a
    # guessed institution) and is surfaced as an unplanned bucket instead.
    assert summary.counts.get("extracted", 0) == 0
    assert summary.counts["corpus_unplanned"] == 1
    assert summary.metadata["corpus_unplanned"] == {"needs_review": 1}
    assert summary.outcomes == []
    assert harness.extractions.rows == []
    assert summary.failed is False


def test_extract_abstains_with_reason_for_an_unsupported_family(tmp_path, registry) -> None:
    text = (EXTRACT_FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    router = build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES)
    harness = Harness(tmp_path, registry, router=router)
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/odd.txt",
            domain="college.ac.in",
            extraction_family="not_a_family",
            entity_id=1,
        )
    )
    _seed_snapshot(harness, document, text)

    summary = harness.orchestrator.extract(limit=5)

    assert summary.counts["abstained"] == 1
    assert summary.outcomes[0]["reason"] == "unsupported_family:not_a_family"
    assert harness.extractions.rows == []
    assert summary.failed is True


def test_acquisition_oom_fails_the_run_and_marks_the_document(
    tmp_path, registry, monkeypatch
) -> None:
    """A starved GPU is a visible failure, not ``ok:true`` with zero claims."""
    from fmd.acquire.errors import AcquisitionFailed

    text = (EXTRACT_FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    router = build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES)
    # One attempt: this test is about the exhausted path (the retryable path has
    # its own test), so the first OOM must park.
    harness = Harness(
        tmp_path,
        registry,
        router=router,
        retry_policy=RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0),
    )
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/fee-structure.pdf",
            domain="college.ac.in",
            extraction_family="fee_structure",
            entity_id=1,
        )
    )
    _seed_snapshot(harness, document, text)

    def boom(self: Any, targets: Any) -> Any:
        raise AcquisitionFailed(
            "acquisition_failed:docling_cuda_oom",
            "CUDA out of memory. Tried to allocate 50.00 MiB",
        )

    monkeypatch.setattr("fmd.extract.pipeline.ExtractPipeline.run_batch", boom)

    summary = harness.orchestrator.extract(limit=5)
    payload = summary.as_dict()

    assert payload["ok"] is False
    assert summary.failed is True
    assert summary.counts["acquisition_failed"] == 1
    assert summary.failures[0]["reason"] == "acquisition_failed:docling_cuda_oom"
    assert summary.outcomes[0]["outcome"] == "acquisition_failed"
    assert harness.extractions.rows == []
    updated = harness.documents.get(document.id)
    assert updated is not None
    assert updated.plan_reason == "acquisition_failed:docling_cuda_oom"
    assert updated.plan_state == "needs_review"


def _programme(institution_id: int = 1, programme_id: int | None = None) -> ProgrammeRecord:
    return ProgrammeRecord(
        id=programme_id if programme_id is not None else institution_id,
        institution_id=institution_id,
        name="BSc MLT",
        credential_level="degree",
        recognition_status="unknown",
    )


def test_score_default_limit_is_none_not_a_silent_cap() -> None:
    # W2-C fixback: Orchestrator.score defaulted to limit=500 (and the worker
    # passed ``limit or 500``), silently truncating scoring. No default limit:
    # None drains the programme queue; an explicit limit bounds it.
    import inspect

    from fmd.orchestrate.orchestrator import Orchestrator

    assert inspect.signature(Orchestrator.score).parameters["limit"].default is None
    assert "limit or 500" not in inspect.getsource(Orchestrator.worker)


def test_score_is_idempotent_and_never_persists_profile(tmp_path, registry) -> None:
    scores = MemoryScores()

    def persist(_database, result) -> None:
        scores.create(ScoreCreate(**result.to_score_create()))

    harness = Harness(tmp_path, registry)
    harness.scores = scores
    harness.programmes = MemoryProgrammes([_programme(1)])
    harness.orchestrator.scores = scores
    harness.orchestrator.programmes = harness.programmes

    first = harness.orchestrator.score(profile={"target_field": "mlt"}, persist=persist)
    assert first.counts["written"] == 1
    second = harness.orchestrator.score(profile={"target_field": "mlt"}, persist=persist)
    assert second.counts["written"] == 0
    assert second.counts["skipped"] == 1
    assert len(scores.rows) == 1
    rendered = json.dumps([row.model_dump(mode="json") for row in scores.rows])
    assert "target_field" not in rendered


def test_score_writes_one_row_per_entity_identity(tmp_path, registry) -> None:
    """Two programmes of one institution share one entity-keyed score row."""

    scores = MemoryScores()

    def persist(_database, result) -> None:
        scores.create(ScoreCreate(**result.to_score_create()))

    harness = Harness(tmp_path, registry)
    harness.scores = scores
    harness.programmes = MemoryProgrammes([_programme(1, 1), _programme(1, 2)])
    harness.orchestrator.scores = scores
    harness.orchestrator.programmes = harness.programmes

    summary = harness.orchestrator.score(profile={"target_field": "mlt"}, persist=persist)
    assert summary.counts["written"] == 1
    assert summary.counts["skipped"] == 1
    assert len(scores.rows) == 1
    assert scores.rows[0].entity_id == 1


def test_score_version_bump_creates_a_new_row(tmp_path, registry) -> None:
    """A behaviour change carries a new scorer_version, so its row is distinct."""

    scores = MemoryScores()

    def persist(_database, result) -> None:
        scores.create(ScoreCreate(**result.to_score_create()))

    harness = Harness(tmp_path, registry)
    harness.scores = scores
    harness.programmes = MemoryProgrammes([_programme(1)])
    harness.orchestrator.scores = scores
    harness.orchestrator.programmes = harness.programmes

    first = harness.orchestrator.score(profile={"target_field": "mlt"}, persist=persist)
    assert first.counts["written"] == 1
    assert len(scores.rows) == 1

    harness.orchestrator.registry = replace(
        registry,
        weights=registry.weights.model_copy(update={"scorer_version": "99.0.0"}),
    )
    second = harness.orchestrator.score(profile={"target_field": "mlt"}, persist=persist)
    assert second.counts["written"] == 1
    assert second.counts["skipped"] == 0
    assert len(scores.rows) == 2
    assert {row.scorer_version for row in scores.rows} == {
        registry.weights.scorer_version,
        "99.0.0",
    }


def test_worker_one_tick_then_shutdown(tmp_path, registry) -> None:
    url = "https://college.ac.in/page.txt"
    source = FakeSource(id="fixture")
    router = build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES)
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, family="placement_report", entity_id=1)])},
        fetcher=FakeFetcher(
            {
                url: response(
                    url,
                    body=(EXTRACT_FIXTURES / "placement_report.txt").read_text(encoding="utf-8"),
                    headers={"content-type": "text/plain"},
                )
            }
        ),
        router=router,
    )

    summaries = harness.orchestrator.worker(
        limit=5, idle_seconds=0.0, max_ticks=1, sleep=lambda _seconds: None
    )

    # Canonical chain order (config/pipeline.yaml): programmes materialises
    # between extract and score — score selects from programmes, so a tick
    # without it scores an empty table (ARCH-01).
    assert [summary.stage for summary in summaries] == [
        "crawl",
        "ingest",
        "extract",
        "programmes",
        "score",
    ]
    ingest = summaries[1]
    assert ingest.counts.get("skipped") == 1
    assert ingest.metadata["reason"].startswith("ingest requires")
    programmes = summaries[3]
    assert programmes.counts.get("skipped") == 1
    assert programmes.metadata["reason"].startswith("programmes requires")
    # Patch-review m3: in the worker the programmes stage is required —
    # a miswired tick fails that stage instead of reporting a clean skip.
    assert programmes.failed is True
    heartbeat = json.loads(harness.ledger.heartbeat_path.read_text())
    assert heartbeat["state"] == "stopped"
    assert heartbeat["tick"] == 1
    assert heartbeat["process_id"] > 0
    assert len(list(harness.ledger.runs_dir.glob("*.json"))) == 5


def test_programmes_stage_materialises_rows_through_the_orchestrator(tmp_path, registry) -> None:
    """ARCH-01: Orchestrator.materialise_programmes() runs ProgrammeStage.

    The worker calls this between extract and score; here it is pinned
    directly: verified claims in, programme rows out, counts on the summary.
    """
    from test_programmes_stage import FakeEntities, FakeProgrammes, _claim

    harness = Harness(tmp_path, registry)
    fake_programmes = FakeProgrammes(
        [
            _claim(1, 1, "curriculum.programme_name", "B.Sc. MLT"),
            _claim(2, 1, "seats.intake", 40, "count"),
        ]
    )
    harness.orchestrator.programmes = fake_programmes
    harness.orchestrator.entities = FakeEntities(
        {1: {"kind": "institution", "canonical_name": "One University"}}
    )

    summary = harness.orchestrator.materialise_programmes()

    assert summary.stage == "programmes"
    assert summary.counts["programmes"] == 1
    assert len(fake_programmes.rows) == 1


def test_crawl_stops_honestly_when_network_budget_is_exhausted(tmp_path, registry) -> None:
    """A global outage past its budget aborts the stage with one honest reason.

    It must not degrade into one abstention per remaining ref, and the ref must
    stay requeueable for the next run (the link may be back by then).
    """
    from fmd.net.policy import NetworkUnavailable

    source = FakeSource(id="fixture")
    url = "https://alpha.ac.in/page"

    def outage(_request: Any) -> Any:
        raise NetworkUnavailable("no successful fetch within the outage budget")

    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, source_id=source.id)])},
        fetcher=FakeFetcher({url: outage}),
    )

    summary = harness.orchestrator.crawl(limit=1)

    assert summary.failed is True
    assert summary.metadata["network_abort"] == "network_unavailable"
    assert [failure["reason"] for failure in summary.failures] == ["network_unavailable"]
    assert summary.counts.get("network_aborted") == 1
    row = harness.frontier.repo.get(url)
    assert row is not None and row.state != "in_progress"


def test_crawl_timeout_only_is_ok_and_defers_the_row(tmp_path, registry) -> None:
    """A flaky link (per-URL connect timeout, row deferred) is not a failed run.

    The frontier owns the retry; aborting here made an autonomous chain stop
    before acquire/extract even when they had pending work.
    """
    from fmd.fetch.types import FetchResult

    source = FakeSource(id="fixture")
    url = "http://du.ac.in/uploads/new-web/09082021_PMRF-guidelines.pdf"
    timeout = FetchResult(url=url, final_url=url, status=0, error="connect_timeout: timed out")
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, source_id=source.id)])},
        fetcher=FakeFetcher({url: timeout}),
    )

    summary = harness.orchestrator.crawl(limit=1)

    assert summary.failed is False
    assert summary.failures == []
    assert summary.counts["timeout_deferred"] == 1
    assert summary.counts["fetch_failed.connect_timeout"] == 1
    row = harness.frontier.repo.get(url)
    assert row is not None and row.state == "queued"


def test_crawl_defers_dead_hosts_when_the_probe_proves_the_network_is_up(
    tmp_path, registry
) -> None:
    """Several dead hosts are not a network outage when a known-good endpoint answers.

    The crawl must keep going (rows deferred by the frontier's retry) instead of
    aborting the whole stage; the probe evidence is recorded in the summary.
    """
    import httpx

    from fmd.fetch.ladder import FetchLadder, HttpxFetcher
    from fmd.fetch.politeness import PolitenessManager
    from fmd.fetch.robots import RobotsCache
    from fmd.net.policy import NetworkGuard, ProbeAttempt, ProbeReport
    from fmd.net.policy import RetryPolicy as FetchRetryPolicy

    source = FakeSource(id="fixture")
    urls = ["https://alpha.example/page", "https://beta.example/page"]

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timed out", request=request)

    tier = HttpxFetcher(
        transport=httpx.MockTransport(handler),
        retry=FetchRetryPolicy(max_attempts=1),
        sleeper=lambda _seconds: None,
    )
    guard = NetworkGuard(
        threshold=2,
        min_hosts=2,
        outage_budget_s=0.0,  # would abort on trip without a probe
        probe=lambda: ProbeReport(
            True, (ProbeAttempt("https://probe.example/", True, 0.01, "http_204"),)
        ),
        sleeper=lambda _seconds: None,
    )
    ladder = FetchLadder(
        fetchers=[tier],
        robots=RobotsCache(fetch=lambda url: (404, "")),
        politeness=PolitenessManager(jitter=0.0),
        guard=guard,
        sleeper=lambda _seconds: None,
    )
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={source.id: FakeAdapter([_ref(url, source_id=source.id) for url in urls])},
        fetcher=ladder,
    )
    # Two dead hosts must be observed inside one 5-attempt budget: that is the
    # round-robin outage-probe contract, not depth-first exhaustion.
    harness.orchestrator.crawl_domain_exhaustion = False

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.failed is False
    assert "network_abort" not in summary.metadata
    assert summary.metadata["network_probe"]["last"]["ok"] is True
    assert summary.metadata["network_probe"]["last"]["attempts"][0]["url"] == (
        "https://probe.example/"
    )
    # The dead rows kept their retry state instead of being buried.
    for url in urls:
        row = harness.frontier.repo.get(url)
        assert row is not None and row.state == "queued"


def test_crawl_enqueues_earlier_sources_before_a_plan_network_abort(tmp_path, registry) -> None:
    """An outage in a later adapter must not discard the refs already offered."""
    from fmd.net.policy import NetworkUnavailable

    good = FakeSource(id="good")
    bad = FakeSource(id="bad")
    url = "https://alpha.ac.in/page"
    harness = Harness(
        tmp_path,
        registry,
        sources=[good, bad],
        adapters={
            good.id: FakeAdapter([_ref(url, source_id=good.id)]),
            bad.id: FakeAdapter(error=NetworkUnavailable("outage")),
        },
        fetcher=FakeFetcher({url: response(url, body="x", headers={"content-type": "text/plain"})}),
    )

    summary = harness.orchestrator.crawl(limit=5)

    assert summary.failed is True
    assert summary.metadata["network_abort"] == "network_unavailable"
    row = harness.frontier.repo.get(url)
    assert row is not None and row.state == "queued"


def test_declared_document_role_survives_the_frontier_and_is_honoured(tmp_path, registry) -> None:
    """A ref's declared role is not re-derived from the fetched bytes.

    The health-university adapter marks its college list inventory; a URL that
    also looks like an exam notification PDF must stay inventory.
    """
    source = FakeSource(id="health_universities")
    url = "https://tnmgrmu.ac.in/seat-matrix/exam-notification.pdf"
    harness = Harness(
        tmp_path,
        registry,
        sources=[source],
        adapters={
            source.id: FakeAdapter(
                [
                    _ref(
                        url,
                        source_id=source.id,
                        document_role="inventory",
                        family="exam_notification",
                    )
                ]
            )
        },
        fetcher=FakeFetcher(
            {
                url: response(
                    url,
                    # A real PDF: an HTML body under a .pdf URL is now a recorded
                    # content_mismatch, not a stored document (see
                    # test_fetch_integrity.py).
                    body=(TESTS / "fixtures" / "dedupe" / "annual_report_2023.pdf").read_bytes(),
                    headers={"content-type": "application/pdf"},
                )
            }
        ),
    )

    harness.orchestrator.crawl(limit=2)

    row = next(row for row in frontier_rows(harness.frontier) if row.url == url)
    assert row.document_role == "inventory"
    assert harness.documents.rows[url].role == "inventory"


def test_drain_reserves_a_share_for_the_institution_source(tmp_path, registry) -> None:
    """Bulk regulator rows must not bury institution work in a bounded drain."""
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    bulk_urls = [f"https://bulk.example.ac.in/{index}.txt" for index in range(5)]
    institution_url = "https://college.example.ac.in/b.txt"
    payloads = {
        url: response(url, body="bulk", headers={"content-type": "text/plain"}) for url in bulk_urls
    }
    payloads[institution_url] = response(
        institution_url, body="college", headers={"content-type": "text/plain"}
    )
    for url in bulk_urls:
        frontier.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain="bulk.example.ac.in",
                source_id="bulk_regulator",
                next_allowed_at=clock.now() - timedelta(seconds=60),
            )
        )
    frontier.repo.enqueue(
        FrontierUpsert(
            url=institution_url,
            domain="college.example.ac.in",
            source_id="institution_sites",
            next_allowed_at=clock.now(),
        )
    )
    fetcher = FakeFetcher(payloads)
    crawler = Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=MemoryDocuments(),
        snapshots=MemorySnapshots(),
        adapter_factory=lambda source: None,
        domain_exhaustion=False,  # reserved-share rotation contract
    )
    summary = RunSummary(run_id="t", stage="crawl", started_at=datetime.now(UTC))

    crawler.drain(
        summary=summary,
        limit=2,
        reserve_share=0.5,
        reserved_source_ids=["institution_sites"],
    )

    assert [request.url for request in fetcher.requests] == [institution_url, bulk_urls[0]]


def test_frontier_upsert_adds_the_registry_url_priority() -> None:
    """The queued priority is the adapter hint plus the shared URL score."""
    from fmd.adapters.links import url_priority
    from fmd.orchestrate.crawl import frontier_upsert

    high = "https://college.ac.in/admissions/seat-matrix.pdf"
    neutral = "https://college.ac.in/contact"
    low = "https://college.ac.in/hostel-rules.pdf"

    assert frontier_upsert(DocumentRef(high, priority=5), source_id="s").priority == (
        5 + url_priority(high)
    )
    assert frontier_upsert(DocumentRef(neutral), source_id="s").priority == 0
    assert frontier_upsert(DocumentRef(low), source_id="s").priority < 0
    # The ordering the claim query sees: programme paths first, non-evidence last.
    assert (
        frontier_upsert(DocumentRef(high, priority=5), source_id="s").priority
        > frontier_upsert(DocumentRef(neutral), source_id="s").priority
        > frontier_upsert(DocumentRef(low), source_id="s").priority
    )


def test_drain_reports_claimed_refs_by_url_priority(tmp_path) -> None:
    clock = FakeClock()
    frontier = make_frontier(clock=clock)
    urls = {
        "high": "https://college.example.ac.in/admissions/seat-matrix.txt",
        "neutral": "https://college.example.ac.in/contact.txt",
        "low": "https://college.example.ac.in/hostel-rules.txt",
    }
    payloads = {}
    for url in urls.values():
        frontier.repo.enqueue(
            FrontierUpsert(
                url=url,
                domain="college.example.ac.in",
                source_id="institution_sites",
                next_allowed_at=clock.now(),
            )
        )
        payloads[url] = response(url, body="page", headers={"content-type": "text/plain"})
    crawler = Crawler(
        frontier=frontier,
        fetcher=FakeFetcher(payloads),
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=MemoryDocuments(),
        snapshots=MemorySnapshots(),
        adapter_factory=lambda source: None,
    )
    summary = RunSummary(run_id="t", stage="crawl", started_at=datetime.now(UTC))

    crawler.drain(summary=summary)

    assert summary.counts["url_priority.high"] == 1
    assert summary.counts["url_priority.neutral"] == 1
    assert summary.counts["url_priority.low"] == 1


def test_institution_reserve_share_rejects_malformed_registry(monkeypatch) -> None:
    """Bad registry data is an error, never a silent zero reserve."""
    from types import SimpleNamespace

    from fmd.orchestrate.ingest import INSTITUTION_ADAPTER
    from fmd.orchestrate.orchestrator import OrchestrationError, Orchestrator

    source = SimpleNamespace(adapter=INSTITUTION_ADAPTER, id="institution_sites")
    fake = SimpleNamespace(_all_sources=lambda: [source])
    monkeypatch.setattr(
        "fmd.discover.base.params_from_source",
        lambda _source: {"targeting": {"drain_reserve_share": "lots"}},
    )
    with pytest.raises(OrchestrationError, match="drain_reserve_share"):
        Orchestrator._institution_reserve_share(fake)
