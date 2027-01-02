from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest
from test_orchestrate_support import FakeFetcher, FakeSource, ProbeFetcher, response

from fmd.cli import main
from fmd.config import load_registry
from fmd.db import Database, run_migrations
from fmd.db.repositories import (
    ClaimsRepo,
    DocumentsRepo,
    EntitiesRepo,
    EntityCreate,
    LLMCallsRepo,
    PipelineRunsRepo,
    SnapshotsRepo,
    SourcesRepo,
)
from fmd.discover.base import DocumentRef
from fmd.extract.pipeline import build_router
from fmd.frontier.queue import Frontier
from fmd.orchestrate import JsonFileLedger, Orchestrator
from fmd.orchestrate.crawl import Crawler
from fmd.orchestrate.ledger import RunSummary
from fmd.seed import seed_database
from fmd.store import SnapshotStore

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
EXTRACT_FIXTURES = Path(__file__).parent / "fixtures" / "extract"
LLM_FIXTURES = EXTRACT_FIXTURES / "llm"
PLAN_FIXTURES = Path(__file__).parent / "fixtures" / "plan"
PLAN_LLM_FIXTURES = PLAN_FIXTURES / "llm"


@pytest.fixture
def fresh_database(pg_url: str):
    """A migrated, empty schema so seed -> crawl -> extract -> score starts clean."""
    schema = "test_orc_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=3)
    run_migrations(database)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


class FixtureAdapter:
    """Deterministic crawl source: one placement-report document."""

    def __init__(self, entity_id: int) -> None:
        self.entity_id = entity_id

    def fetch(self):
        return [
            DocumentRef(
                url="https://fixture.ac.in/placement-report.txt",
                source_id="fixture_source",
                metadata={"family": "placement_report", "entity_id": self.entity_id},
            )
        ]


class UnplannedAdapter:
    """A real-world ref: it knows the URL and nothing about the target."""

    def __init__(self, url: str, source_id: str = "fixture_source") -> None:
        self.url = url
        self.source_id = source_id

    def fetch(self):
        return [DocumentRef(url=self.url, source_id=self.source_id)]


def test_seed_crawl_extract_score_on_empty_database(fresh_database, tmp_path) -> None:
    # pg_url skips cleanly when DATABASE_URL is unset or unreachable.
    registry = load_registry(CONFIG_DIR, env={})
    seed_database(fresh_database, registry)
    assert len(SourcesRepo(fresh_database).list()) == len(registry.sources.sources)

    entity = EntitiesRepo(fresh_database).create(
        EntityCreate(kind="institution", canonical_name="Fixture Institute", country="IN")
    )
    text = (EXTRACT_FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    url = "https://fixture.ac.in/placement-report.txt"
    source = FakeSource(id="fixture_source", adapter="institution_site", kind="institution")
    router = build_router(
        registry.models,
        mock=True,
        fixtures_dir=LLM_FIXTURES,
        # Audit every routed call into llm_calls, exactly like the default
        # DB-backed orchestrator router does.
        sink=LLMCallsRepo(fresh_database),
    )
    orchestrator = Orchestrator(
        registry=registry,
        database=fresh_database,
        store=SnapshotStore(tmp_path / "snapshots"),
        frontier=Frontier.from_database(fresh_database),
        sources=[source],
        adapter_factory=lambda _source: FixtureAdapter(entity.id),
        fetcher=FakeFetcher(
            {url: response(url, body=text, headers={"content-type": "text/plain"})}
        ),
        router=router,
        ledger=JsonFileLedger(tmp_path / "ledger"),
        run_id_factory=lambda: f"it-{uuid.uuid4().hex[:8]}",
    )

    crawl = orchestrator.crawl(limit=10)
    assert crawl.counts["stored"] == 1
    assert crawl.failed is False

    extracted = orchestrator.extract(limit=10)
    assert extracted.counts["extracted"] == 1
    assert extracted.counts["claims"] > 0
    assert extracted.failed is False

    # llm_calls telemetry is persisted in the database, not only summed in the
    # summary: the router's sink audited every routed call.
    assert extracted.counts["llm_calls"] >= 1
    with fresh_database.connection() as conn:
        llm_rows = conn.execute("SELECT count(*) AS total FROM llm_calls").fetchone()
    assert int(llm_rows["total"]) > 0

    page = ClaimsRepo(fresh_database).evidence_page(entity.id)
    assert page.total > 0
    assert page.items[0].url == url
    assert len(page.items[0].sha256) == 64
    assert page.items[0].fetched_at is not None

    scored = orchestrator.score()
    assert scored.counts["programmes"] == 0  # no programmes seeded: nothing to do
    assert scored.failed is False

    # Every stage wrote a run record.
    assert len(list((tmp_path / "ledger" / "runs").glob("*.json"))) == 3


def test_default_router_audits_to_llm_calls_when_database_is_present(
    fresh_database, tmp_path
) -> None:
    """A DB-backed Orchestrator's default router carries the llm_calls sink.

    Without it the table stayed at 0 rows for every standalone extract run and
    the only telemetry was the summary counter.
    """
    registry = load_registry(CONFIG_DIR, env={})
    orchestrator = Orchestrator(
        registry=registry,
        database=fresh_database,
        store=SnapshotStore(tmp_path / "snapshots"),
        frontier=Frontier.from_database(fresh_database),
        fetcher=FakeFetcher({}),
    )

    assert isinstance(orchestrator.router.sink, LLMCallsRepo)


def test_crawl_extract_end_to_end_without_ref_metadata(fresh_database, tmp_path) -> None:
    """Real documents have no family/entity metadata; the planner must supply both."""
    registry = load_registry(CONFIG_DIR, env={})
    seed_database(fresh_database, registry)

    entity = EntitiesRepo(fresh_database).create(
        EntityCreate(
            kind="institution",
            canonical_name="Fixture Institute of Medical Sciences",
            country="IN",
        )
    )
    text = (PLAN_FIXTURES / "e2e_placement_report.txt").read_text(encoding="utf-8")
    url = "https://fixture.ac.in/e2e-placement-report.txt"
    source = FakeSource(
        id="fixture_source",
        adapter="institution_site",
        kind="institution",
        params={"extraction_family": "placement_report"},
    )
    router = build_router(registry.models, mock=True, fixtures_dir=PLAN_LLM_FIXTURES)
    orchestrator = Orchestrator(
        registry=registry,
        database=fresh_database,
        store=SnapshotStore(tmp_path / "snapshots"),
        frontier=Frontier.from_database(fresh_database),
        sources=[source],
        adapter_factory=lambda _source: UnplannedAdapter(url),
        fetcher=FakeFetcher(
            {url: response(url, body=text, headers={"content-type": "text/plain"})}
        ),
        router=router,
        run_id_factory=lambda: f"e2e-{uuid.uuid4().hex[:8]}",
    )
    # No ledger injection: the default is the SQL run ledger.

    crawl = orchestrator.crawl(limit=5)
    assert crawl.counts["stored"] == 1

    document = DocumentsRepo(fresh_database).get_by_url(url)
    assert document is not None
    assert document.source_id == "fixture_source"
    assert document.extraction_family == "placement_report"
    assert document.entity_id == entity.id
    assert document.plan_state == "linked"

    extracted = orchestrator.extract(limit=5)
    assert extracted.counts["extracted"] == 1
    assert extracted.counts["claims"] >= 1
    # Phase-3 regression: a successful extraction is real work, never a
    # zero-effective-work no-op (run 48a23a0ae7894a1fa1cbe02fde3d67f1).
    assert extracted.effective == extracted.counts["extracted"] == 1
    assert extracted.zero_effective_work is False
    assert json.loads(extracted.as_json())["zero_effective_work"] is False

    page = ClaimsRepo(fresh_database).evidence_page(entity.id)
    assert page.total >= 1

    runs = PipelineRunsRepo(fresh_database).list(limit=10)
    assert {row.stage for row in runs} == {"crawl", "extract"}
    assert all(row.status == "succeeded" for row in runs)
    crawl_run = PipelineRunsRepo(fresh_database).get(crawl.run_id)
    assert crawl_run is not None
    assert crawl_run.counts["stored"] == 1
    assert crawl_run.finished_at is not None
    assert PipelineRunsRepo(fresh_database).list(stage="extract")[0].counts["claims"] >= 1


def test_bounded_crawl_leaves_a_frontier_backlog_for_the_drain_probe(
    fresh_database, registry, tmp_path
) -> None:
    """Discovery is durable: refs beyond --limit stay queued for the next cycle.

    The institution-domain queue is empty on purpose - the frontier backlog
    alone must keep ``--until-drained`` alive.
    """
    from fmd.orchestrate.pipeline import PendingWork, probe_pending_work

    seed_database(fresh_database, registry)
    urls = [f"https://fixture.ac.in/report-{index}.txt" for index in range(3)]
    source = FakeSource(id="fixture_source", adapter="institution_site", kind="institution")

    class MultiRefAdapter:
        def fetch(self):
            return [DocumentRef(url=url, source_id="fixture_source") for url in urls]

    orchestrator = Orchestrator(
        registry=registry,
        database=fresh_database,
        store=SnapshotStore(tmp_path / "snapshots"),
        frontier=Frontier.from_database(fresh_database),
        sources=[source],
        adapter_factory=lambda _source: MultiRefAdapter(),
        fetcher=FakeFetcher(
            {
                url: response(url, body="text", headers={"content-type": "text/plain"})
                for url in urls
            }
        ),
        ledger=JsonFileLedger(tmp_path / "ledger"),
        run_id_factory=lambda: f"it-{uuid.uuid4().hex[:8]}",
    )

    crawl = orchestrator.crawl(limit=1)

    assert crawl.counts["enqueued"] == len(urls)
    assert crawl.counts["attempted"] == 1
    assert crawl.metadata["drain"]["deferred_by_source"] == {"fixture_source": 2}
    pending = probe_pending_work(fresh_database)
    assert pending == PendingWork(frontier=True)
    assert pending.any is True


def test_post_replay_survives_a_frontier_roundtrip(fresh_database, tmp_path) -> None:
    """The persisted POST shape is replayable after a DB roundtrip, not just in RAM."""
    url = "https://nabh.co/wp-admin/admin-ajax.php?action=get_hospitals&page=2"
    body = {"action": "get_hospitals", "page": 2}
    headers = {"Accept": "application/json"}
    ref = DocumentRef(
        url=url,
        source_id="fixture_source",
        metadata={
            "request_method": "POST",
            "request_body": body,
            "request_headers": headers,
        },
    )
    frontier = Frontier.from_database(fresh_database)
    frontier.enqueue_ref(ref)

    # A later discovery ref carrying only a URL must not erase the POST shape.
    frontier.enqueue_ref(DocumentRef(url=url, source_id="fixture_source"))
    stored = frontier.repo.get(url)
    assert stored is not None
    assert stored.http_method == "POST"
    assert stored.http_body == body

    documents = DocumentsRepo(fresh_database)
    fetcher = FakeFetcher(
        {
            url: lambda request: response(
                request.url,
                body='{"rows":[{"id":2}]}',
                headers={"content-type": "application/json"},
            )
        }
    )
    crawler = Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=documents,
        snapshots=SnapshotsRepo(fresh_database),
        adapter_factory=lambda _source: None,
    )
    summary = RunSummary(run_id="db-post", stage="crawl", started_at=datetime.now(UTC))

    crawler.drain(summary=summary)

    assert summary.counts["stored"] == 1
    request = fetcher.requests[0]
    assert request.method == "POST"
    assert request.body == body
    document = documents.get_by_url(url)
    assert document is not None
    assert document.http_method == "POST"
    assert document.http_body == body
    assert document.request_headers == headers


def test_in_progress_claim_is_resumed_by_the_next_drain(fresh_database, tmp_path) -> None:
    """A crash between claim and outcome is recoverable, not a lost row.

    The claim is committed before the fetch (double-fetch guard), so a killed
    process leaves ``in_progress`` rows. The next drain must requeue them,
    fetch each exactly once, and finish them.
    """
    frontier = Frontier.from_database(fresh_database)
    url = "https://fixture.ac.in/office/resume.txt"
    frontier.enqueue_ref(DocumentRef(url=url, source_id="fixture_source"))
    frontier.repo.set_state(url, "in_progress")
    # Lease semantics (ARCH-18): a fresh claim belongs to its live owner; a
    # crash residue is older than the derived frontier_lease_s (2056s).
    with fresh_database.connection() as conn:
        conn.execute(
            "UPDATE crawl_frontier SET updated_at = now() - interval '3000 seconds' WHERE url = %s",
            (url,),
        )
    # The drain loop must see this row as pending work, not as a dead marker.
    assert frontier.repo.has_pending(datetime.now(UTC)) is True

    fetcher = FakeFetcher(
        {url: response(url, body=b"body", headers={"content-type": "text/plain"})}
    )
    crawler = Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=DocumentsRepo(fresh_database),
        snapshots=SnapshotsRepo(fresh_database),
        adapter_factory=lambda _source: None,
        crawl_concurrency=2,
    )
    summary = RunSummary(run_id="db-resume", stage="crawl", started_at=datetime.now(UTC))

    crawler.drain(summary=summary)

    assert summary.counts["recovered_in_progress"] == 1
    assert len(fetcher.requests) == 1
    row = frontier.repo.get(url)
    assert row is not None and row.state == "done"


def test_distinct_domains_fetch_concurrently_on_the_database_frontier(
    fresh_database, tmp_path
) -> None:
    """The durable frontier does not serialise independent domains.

    The barrier only passes when both hosts are inside fetch together; a
    serial drain would break it after the bounded wait.
    """
    frontier = Frontier.from_database(fresh_database)
    urls = ["https://alpha.ac.in/a.txt", "https://beta.ac.in/b.txt"]
    for url in urls:
        frontier.enqueue_ref(DocumentRef(url=url, source_id="fixture_source"))
    fetcher = ProbeFetcher(gate=threading.Barrier(2, timeout=5))
    crawler = Crawler(
        frontier=frontier,
        fetcher=fetcher,
        store=SnapshotStore(tmp_path / "snapshots"),
        documents=DocumentsRepo(fresh_database),
        snapshots=SnapshotsRepo(fresh_database),
        adapter_factory=lambda _source: None,
        crawl_concurrency=2,
        domain_exhaustion=False,  # cross-domain concurrency contract
    )
    summary = RunSummary(run_id="db-parallel", stage="crawl", started_at=datetime.now(UTC))

    crawler.drain(summary=summary)

    assert fetcher.max_total == 2
    assert summary.counts["stored"] == 2
    for url in urls:
        row = frontier.repo.get(url)
        assert row is not None and row.state == "done"


def test_identical_bytes_under_two_urls_share_one_snapshot_in_the_database(
    fresh_database, tmp_path
) -> None:
    """Store-time identity is durable: a later run links the second URL as an alias."""
    documents = DocumentsRepo(fresh_database)
    snapshots = SnapshotsRepo(fresh_database)
    frontier = Frontier.from_database(fresh_database)
    store = SnapshotStore(tmp_path / "snapshots")
    first = "https://fixture.ac.in/office/notice.pdf"
    second = "https://fixture.ac.in/office/notice-mirror.pdf"
    body = (Path(__file__).parent / "fixtures" / "dedupe" / "annual_report_2023.pdf").read_bytes()
    fetcher = FakeFetcher(
        {
            first: response(first, body=body, headers={"content-type": "application/pdf"}),
            second: response(second, body=body, headers={"content-type": "application/pdf"}),
        }
    )

    summaries = []
    for index, url in enumerate((first, second)):
        frontier.enqueue_ref(DocumentRef(url=url, source_id="fixture_source"))
        crawler = Crawler(
            frontier=frontier,
            fetcher=fetcher,
            store=store,
            documents=documents,
            snapshots=snapshots,
            adapter_factory=lambda _source: None,
        )
        summary = RunSummary(
            run_id=f"db-dedupe-{index}", stage="crawl", started_at=datetime.now(UTC)
        )
        crawler.drain(summary=summary)
        summaries.append(summary)

    assert summaries[0].counts["stored"] == 1
    assert summaries[1].counts["deduped"] == 1
    with fresh_database.connection() as conn:
        total = conn.execute("SELECT count(*) AS n FROM snapshots").fetchone()
    assert int(total["n"]) == 1

    canonical = documents.get_by_url(first)
    alias = documents.get_by_url(second)
    assert canonical is not None and alias is not None
    assert alias.dedupe_reason == "duplicate_sha256"
    assert alias.dedupe_compared_document_id == canonical.id
    assert alias.plan_state == "not_applicable"
    assert (alias.plan_reason or "").startswith(f"duplicate_of:{canonical.id}")


def test_run_ledger_records_a_failed_run_as_failed(fresh_database, tmp_path) -> None:
    registry = load_registry(CONFIG_DIR, env={})
    source = FakeSource(id="broken")
    orchestrator = Orchestrator(
        registry=registry,
        database=fresh_database,
        store=SnapshotStore(tmp_path / "snapshots"),
        frontier=Frontier.from_database(fresh_database),
        sources=[source],
        adapter_factory=lambda _source: UnplannedAdapter("https://fixture.ac.in/x.txt"),
        fetcher=FakeFetcher({}),
        router=build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES),
        run_id_factory=lambda: f"failed-{uuid.uuid4().hex[:8]}",
    )

    summary = orchestrator.crawl(limit=5)

    row = PipelineRunsRepo(fresh_database).get(summary.run_id)
    assert row is not None
    assert row.status == "failed"
    assert row.errors


def _dsn_with_schema(database: Database) -> str:
    option = quote(f"-c search_path={database.search_path}")
    separator = "&" if "?" in database.url else "?"
    return f"{database.url}{separator}options={option}"


def test_cli_extract_and_score_exit_zero_when_nothing_to_do(
    fresh_database, capsys, monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    base = ["--database-url", _dsn_with_schema(fresh_database), "--config-dir", str(CONFIG_DIR)]

    assert main([*base, "extract"]) == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["stage"] == "extract"
    assert payload["ok"] is True

    assert main([*base, "score"]) == 0
    captured = capsys.readouterr().out
    assert "fmd score: wrote 0" in captured
    payload = json.loads(captured.strip().splitlines()[-1])
    assert payload["stage"] == "score"
    assert payload["ok"] is True


def test_pending_work_probe_watches_crawl_and_domain_queues(fresh_database) -> None:
    """--until-drained must see crawl work, not only the extract queue.

    A row parked in retry backoff is not pending: counting it would keep the
    cycle loop running while the cooldown has nothing to do. Once the stamp
    elapses (failed/expired rows revive) it is work again.
    """
    from datetime import timedelta

    from fmd.db.repositories import (
        CrawlEnumerationRepo,
        CrawlEnumerationUpsert,
        CrawlFrontierRepo,
        DocumentsRepo,
        DocumentUpsert,
        FrontierUpsert,
        InstitutionDomainSeed,
        InstitutionDomainsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )
    from fmd.orchestrate.pipeline import PendingWork, probe_pending_work

    database = fresh_database
    seed_database(database, load_registry(CONFIG_DIR, env={}))
    assert probe_pending_work(database) == PendingWork()

    now = datetime.now(UTC)
    frontier = CrawlFrontierRepo(database)
    domain = f"drain-{uuid.uuid4().hex[:8]}.ac.in"
    url = f"https://{domain}/page.pdf"
    frontier.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=now))
    assert probe_pending_work(database) == PendingWork(frontier=True)

    # Backoff-only: parked, so a cycle would do nothing.
    frontier.set_next_allowed_at(url, now + timedelta(minutes=5))
    assert probe_pending_work(database) == PendingWork()

    # A parked failed row is work again once its recheck stamp elapses.
    frontier.set_state(url, "failed")
    frontier.set_next_allowed_at(url, now - timedelta(seconds=1))
    assert probe_pending_work(database) == PendingWork(frontier=True)
    frontier.set_next_allowed_at(url, now + timedelta(minutes=5))
    assert probe_pending_work(database) == PendingWork()

    # Same for a 404-expired done row: only the elapsed stamp wakes it.
    frontier.set_state(url, "queued")
    frontier.expire(url, now + timedelta(days=90))
    assert probe_pending_work(database) == PendingWork()
    frontier.set_next_allowed_at(url, now - timedelta(seconds=1))
    assert probe_pending_work(database) == PendingWork(frontier=True)

    # Terminal rows are drained (revive clears the expired marker).
    frontier.revive_expired(now)
    frontier.set_state(url, "done")
    assert probe_pending_work(database) == PendingWork()

    # The institution-domain queue counts pending/queued, not planned.
    domains = InstitutionDomainsRepo(database)
    seed = InstitutionDomainSeed(
        domain=f"drain2-{uuid.uuid4().hex[:8]}.ac.in", seed_url="https://example.ac.in"
    )
    domains.upsert(seed)
    assert probe_pending_work(database) == PendingWork(institution_domains=True)
    domains.mark([seed.domain], "planned")
    assert probe_pending_work(database) == PendingWork()

    # An incomplete enumeration sweep is pending work of its own: the crawl
    # loop must not stop between two bounded cycles.
    cursors = CrawlEnumerationRepo(database)
    sweep_seed = "https://sweep.ac.in/"
    cursor = CrawlEnumerationUpsert(
        source_id="institution_sites",
        seed_url=sweep_seed,
        state="in_progress",
        cursor={"pages": 1},
    )
    cursors.save(cursor)
    assert probe_pending_work(database) == PendingWork(enumeration=True)
    # ... but a cursor of a terminal domain is not: the domain is not walked
    # again until a recrawl requeues it, so the stale cursor is not work.
    sweep = domains.upsert(InstitutionDomainSeed(domain="sweep.ac.in", seed_url=sweep_seed))
    domains.mark([sweep.domain], "skipped", reason="robots_disallow")
    assert probe_pending_work(database) == PendingWork()
    cursors.save(cursor.model_copy(update={"state": "done"}))
    assert probe_pending_work(database) == PendingWork()

    # And the extract queue still counts: a planned snapshot is work.
    entity = EntitiesRepo(database).create(
        EntityCreate(kind="institution", canonical_name="Drain Institute", country="IN")
    )
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url=f"https://{domain}/evidence.pdf",
            domain=domain,
            extraction_family="placement_report",
            entity_id=entity.id,
            role="evidence",
        )
    )
    SnapshotsRepo(database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="a" * 64,
            bytes_path=f"objects/aa/{'a' * 64}",
            content_type="application/pdf",
            fetched_at=now,
        )
    )
    assert probe_pending_work(database) == PendingWork(extractable=True)


def test_institution_drain_probe_agrees_with_admission(fresh_database) -> None:
    """The probe asks the same questions admission does, never 'rows exist'."""
    from fmd.db.repositories import InstitutionDomainSeed, InstitutionDomainsRepo

    domains = InstitutionDomainsRepo(fresh_database)
    row = domains.upsert(
        InstitutionDomainSeed(
            domain=f"parity-{uuid.uuid4().hex[:8]}.ac.in", seed_url="https://parity.ac.in"
        )
    )
    # Pending is not in list_for_cycle, but admission promotes it: still work.
    assert domains.list_for_cycle(1) == []
    assert domains.has_pending() is True
    domains.promote(1)
    assert domains.has_pending() is True
    # A queued domain cooling down after a failed turn is not work now.
    domains.record_turn_failure([row.domain], reason="unreachable", max_attempts=3, cooldown_s=3600)
    assert domains.list_for_cycle(1) == []
    assert domains.has_pending() is False
    # A pending row behind it is promotable, so the probe reports work again.
    other = domains.upsert(
        InstitutionDomainSeed(
            domain=f"parity-{uuid.uuid4().hex[:8]}.ac.in", seed_url="https://other.ac.in"
        )
    )
    assert domains.has_pending() is True
    domains.mark([other.domain], "planned")
    assert domains.has_pending() is False


def test_pending_work_probe_counts_due_frontier_rows(fresh_database) -> None:
    """A due frontier row is work however many pages the domain already fetched.

    The per-domain daily page cap used to turn this backlog into a stop
    reason (drained13i: nabh.co had 200 done rows today and 672 queued). The
    cap had no documented problem it solved, so it was removed; robots plus
    the per-domain rate limit are the politeness mechanism, and a due row
    stays claimable.
    """
    from fmd.db.repositories import CrawlFrontierRepo, FrontierUpsert
    from fmd.orchestrate.pipeline import PendingWork, probe_pending_work

    now = datetime.now(UTC)
    domain = f"budget-{uuid.uuid4().hex[:8]}.ac.in"
    frontier = CrawlFrontierRepo(fresh_database)
    for index in range(5):
        url = f"https://{domain}/done-{index}.html"
        frontier.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=now))
        frontier.set_state(url, "done")
    queued = f"https://{domain}/next.pdf"
    frontier.enqueue(FrontierUpsert(url=queued, domain=domain, next_allowed_at=now))

    assert probe_pending_work(fresh_database) == PendingWork(frontier=True)
    assert frontier.get(queued).state == "queued"


def test_drain_budget_consumes_a_growing_frontier(fresh_database, tmp_path) -> None:
    """A budget derived from the due backlog keeps a growing frontier flat.

    Discovery is unbounded by design: every adapter ref is enqueued even when
    the attempt budget is spent, so a fixed small budget grows the frontier by
    a batch every cycle (drained13ad: +4016 rows in 2.5 h against 50 attempts).
    A drain derives its budget from the due backlog, so each cycle attempts
    everything due and leaves at most one cycle of discovery behind instead of
    compounding it.
    """
    from fmd.fetch.types import FetchRequest
    from fmd.orchestrate.pipeline import drain_crawl_budget

    per_cycle = 3
    seed_rows = 5
    registry = load_registry(CONFIG_DIR, env={})
    seed_database(fresh_database, registry)

    class GrowingAdapter:
        """Streams a fresh batch of refs on every fetch: discovery never stops."""

        def __init__(self) -> None:
            self.cycle = 0

        def fetch(self):
            self.cycle += 1
            return [
                DocumentRef(
                    url=f"https://grow.ac.in/c{self.cycle}/{index}.txt",
                    source_id="grow_source",
                )
                for index in range(per_cycle)
            ]

    class AnyUrlFetcher(FakeFetcher):
        """Answers every discovered URL: this test is the queue, not fetch failures."""

        def __init__(self) -> None:
            super().__init__({})

        def fetch(self, request):
            req = request if isinstance(request, FetchRequest) else FetchRequest(url=str(request))
            self.requests.append(req)
            return response(req.url, body="body", headers={"content-type": "text/plain"})

    adapter = GrowingAdapter()
    source = FakeSource(id="grow_source", adapter="institution_site", kind="institution")
    frontier = Frontier.from_database(fresh_database)
    orchestrator = Orchestrator(
        registry=registry,
        database=fresh_database,
        store=SnapshotStore(tmp_path / "snapshots"),
        frontier=frontier,
        sources=[source],
        adapter_factory=lambda _source: adapter,
        fetcher=AnyUrlFetcher(),
        ledger=JsonFileLedger(tmp_path / "ledger"),
        run_id_factory=lambda: f"grow-{uuid.uuid4().hex[:8]}",
    )
    for index in range(seed_rows):
        frontier.enqueue(f"https://seed.ac.in/{index}.pdf")

    def queued() -> int:
        return int(frontier.counts().get("queued", 0))

    def due() -> int:
        return sum(frontier.repo.count_due_by_source(datetime.now(UTC)).values())

    # The first cycle consumes the seeded backlog; only its own discovery remains.
    first = orchestrator.crawl(limit=drain_crawl_budget(due()))
    drain = first.metadata["drain"]
    assert drain["budget"] == seed_rows
    assert drain["due_at_start"] >= seed_rows
    assert drain["attempted"] == seed_rows
    assert queued() == per_cycle

    # The next cycle derives its budget from that backlog and stays flat.
    second = orchestrator.crawl(limit=drain_crawl_budget(due()))
    assert second.metadata["drain"]["attempted"] == per_cycle
    assert queued() == per_cycle

    # A fixed small budget is what grows it: discovery adds a batch, one
    # attempt leaves the rest queued.
    orchestrator.crawl(limit=1)
    assert queued() > per_cycle


def test_admission_bound_depth_and_probe_buckets(fresh_database, registry, tmp_path) -> None:
    """Admission caps queued depth in Postgres; deferred work is its own bucket.

    Cycle 1 admits two refs (the bound) and defers the third behind the
    durable cursor, counted ``deferred_by_cap``. After the admitted pair
    drains, the frontier probe is empty while the cursor bucket still reports
    the deferred refs - the drain loop must continue on the enumeration
    bucket, never on frontier rows that were never admitted. Later cycles
    admit and fetch the deferred refs from the resumed cursor.
    """
    from fmd.db.repositories import CrawlEnumerationRepo, CrawlFrontierRepo
    from fmd.orchestrate.pipeline import PendingWork, probe_pending_work

    seed_database(fresh_database, registry)
    urls = [f"https://admit.ac.in/report-{index}.txt" for index in range(5)]
    seed = "https://admit.ac.in/"
    source = FakeSource(
        id="fixture_source", adapter="institution_site", kind="institution", seeds=[seed]
    )

    class ResumableAdapter:
        """Index-cursor adapter like the institution walk (resume+checkpoint)."""

        def fetch(self, *, domains=None, resume=None, checkpoint=None):
            target = (list(domains or ()) or [seed])[0]
            state = dict((resume or {}).get(target) or {})
            index = int(state.get("index", 0))
            while index < len(urls):
                ref = DocumentRef(url=urls[index], source_id="fixture_source")
                index += 1
                yield ref
                if checkpoint is not None:
                    checkpoint(target, {"index": index, "done": index == len(urls)})

    orchestrator = Orchestrator(
        registry=registry,
        database=fresh_database,
        store=SnapshotStore(tmp_path / "snapshots"),
        frontier=Frontier.from_database(fresh_database),
        sources=[source],
        adapter_factory=lambda _source: ResumableAdapter(),
        fetcher=FakeFetcher(
            {
                url: response(url, body=f"text-{index}", headers={"content-type": "text/plain"})
                for index, url in enumerate(urls)
            }
        ),
        ledger=JsonFileLedger(tmp_path / "ledger"),
        run_id_factory=lambda: f"adm-{uuid.uuid4().hex[:8]}",
        crawl_admission_max_queued=2,
    )
    frontier = CrawlFrontierRepo(fresh_database)
    cursors = CrawlEnumerationRepo(fresh_database)

    first = orchestrator.crawl(limit=0)
    assert frontier.count_by_state() == {"queued": 2}
    assert first.counts["enqueued"] == 2
    assert first.counts["deferred_by_cap"] == 1
    assert first.metadata["admission"] == {
        "bound": 2,
        "queued_at_start": 0,
        "deferred_by_cap": 1,
        "deferred_streams": ["fixture_source"],
    }
    cursor = cursors.get("fixture_source", seed)
    assert cursor is not None and cursor.state == "in_progress"
    assert cursor.cursor["index"] == 2
    # Admitted rows are frontier work; deferred refs are cursor work.
    assert probe_pending_work(fresh_database) == PendingWork(frontier=True, enumeration=True)

    second = orchestrator.crawl(limit=2)
    assert second.counts["deferred_by_cap"] == 1
    assert frontier.count_by_state() == {"done": 2}
    # Nothing admitted is claimable now; only the deferred cursor remains.
    assert probe_pending_work(fresh_database) == PendingWork(enumeration=True)

    for _ in range(3):
        orchestrator.crawl(limit=10)
        if frontier.count_by_state().get("queued", 0) == 0 and (
            frontier.count_by_state().get("done", 0) == len(urls)
        ):
            break
    assert frontier.count_by_state() == {"done": len(urls)}
    assert probe_pending_work(fresh_database) == PendingWork()
