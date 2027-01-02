"""Orchestration facade: the one object the CLI and worker drive.

``Orchestrator`` wires the components that already exist — registry, adapters,
frontier, fetch ladder, snapshot store, extract pipeline and scorer — and emits a
:class:`RunSummary` per stage. Dependencies are injectable so the whole thing runs
offline with a fake adapter, fake fetcher, in-memory repositories and a tmp
snapshot store; the production constructor uses Postgres repositories.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import uuid
from collections.abc import Callable, Iterable
from typing import Any

from fmd.config import Registry
from fmd.db.connection import Database
from fmd.db.repositories import (
    AliasesRepo,
    ClaimsRepo,
    CrawlEnumerationRepo,
    CrawlEnumerationUpsert,
    DocumentsRepo,
    EntitiesRepo,
    ExtractionsRepo,
    GapfillCooldownsRepo,
    GapfillRequestsRepo,
    InstitutionDomainsRepo,
    ProgrammesRepo,
    ScoresRepo,
    SectionsRepo,
    SnapshotsRepo,
)
from fmd.extract.prompts import current_prompt_refs
from fmd.extract.schemas import current_schema_versions
from fmd.extract.validate import DERIVATION_VERSION
from fmd.fetch.ladder import FetchLadder
from fmd.frontier.queue import Frontier
from fmd.ingest.targeting import priority_band
from fmd.net.policy import NetworkUnavailable
from fmd.orchestrate.acquire import AcquisitionStage
from fmd.orchestrate.adapters import build_adapter
from fmd.orchestrate.crawl import (
    DEFAULT_SOURCE_FAILURE_BUDGET,
    Crawler,
    canonical_seed,
    entity_hints,
)
from fmd.orchestrate.cuda_env import with_cuda_library_path
from fmd.orchestrate.enumeration import InMemoryEnumerationStore
from fmd.orchestrate.extract import DEFAULT_TOOL_VERSION, Extractor, build_extract_router
from fmd.orchestrate.ingest import INSTITUTION_ADAPTER, InventoryStage, ProgrammeStage
from fmd.orchestrate.ledger import JsonFileLedger, RunLedger, RunSummary, SqlLedger, utcnow
from fmd.orchestrate.plan import PlanStage, programme_evidence_provider, seat_matrix_predicates
from fmd.orchestrate.retry import is_terminal_http_status
from fmd.orchestrate.score import score_programmes
from fmd.paths import resolve_snapshot_dir
from fmd.plan import DocumentPlanner
from fmd.plan.gates import AdmissionPolicy
from fmd.plan.versioning import planner_version
from fmd.store import SnapshotStore

logger = logging.getLogger(__name__)

#: Bound on the domain->entity hint map. The queue is a few thousand rows and
#: only refs planned this run consume a hint, so the whole graph fits.
_ENTITY_HINT_LIMIT = 5000

#: Cap for embedding a failed conversion child's summary in the parent summary
#: when there is no run directory to keep it as an artifact. The summary is the
#: only record of the child's named failures and counters, but most of its bulk
#: is per-document review blobs (measured on the drained13ab acquire summary:
#: 440,544 bytes full, 1,054 bytes for the diagnostic core). Fields are added in
#: a fixed priority order until this cap is reached, and the ``_truncated``
#: record says exactly what was left out.
_CHILD_SUMMARY_EMBED_CAP = 16 * 1024

#: Priority of the fields kept from a failed child summary, most diagnostic
#: first: the verdict and its named failures, then the counters, then context.
_CHILD_SUMMARY_CORE_KEYS = (
    "ok",
    "stage",
    "run_id",
    "failures",
    "counts",
    "effective",
    "zero_effective_work",
    "metadata",
)


def acquire_child_base_argv(
    *, database_url: str | None = None, config_dir: str | None = None
) -> list[str]:
    """Base argv for the no-phased acquisition child (one shared mechanism).

    The child re-enters ``fmd acquire`` with ``--no-phased`` so it never opens
    a server window of its own: the parent owns the stop/start lifecycle and
    the child only converts. It rebuilds its own repositories from config/DB
    (no DB connection is pickled) and dies before the parent restarts the LLM,
    which is how its CUDA context is released. Global flags are forwarded only
    when supplied; otherwise the child inherits them from the parent's env.
    """
    import sys

    argv = [sys.executable, "-m", "fmd.cli"]
    if database_url:
        argv.extend(["--database-url", str(database_url)])
    if config_dir:
        argv.extend(["--config-dir", str(config_dir)])
    argv.extend(["acquire", "--no-phased"])
    return argv


class OrchestrationError(RuntimeError):
    """The orchestrator cannot start with the given inputs."""


class _InstitutionAdmission:
    """Demand-driven admission of institution domains for one crawl cycle.

    The adapter pulls a domain only while its shared page budget has room, so a
    domain that finishes early frees its share for the next queued one instead of
    leaving the cycle half-empty. Admission is the same query in both cases:
    :meth:`InstitutionDomainsRepo.list_for_cycle` for queued domains, and
    :meth:`InstitutionDomainsRepo.promote` when the queued set runs dry. Rows
    admitted this cycle stay ``queued`` in the database until the crawl marks
    their outcome, so the already-admitted set is filtered out here - a domain
    is never admitted (or walked) twice in one cycle.
    """

    def __init__(
        self,
        repo: InstitutionDomainsRepo,
        source_ids: Iterable[str],
        *,
        summary: RunSummary | None = None,
    ) -> None:
        self._repo = repo
        self._source_ids = list(source_ids)
        self._summary = summary
        self._admitted: list[Any] = []
        self._seen: set[str] = set()
        self._promoted = 0
        self._bands: dict[str, int] = {}

    @property
    def by_source(self) -> dict[str, list[Any]]:
        """Every admitted row, attributed to each institution source id."""
        if not self._admitted:
            return {}
        return {source_id: list(self._admitted) for source_id in self._source_ids}

    def take(self, count: int = 1) -> list[Any]:
        """Admit up to ``count`` fresh domains (promoting the pending backlog)."""
        if count <= 0:
            return []
        rows = self._next(count)
        for row in rows:
            band = priority_band(getattr(row, "reason", None) or "")
            self._bands[band] = self._bands.get(band, 0) + 1
            if self._summary is not None:
                self._summary.bump(f"institution_domains.admitted.band.{band}")
        self._admitted.extend(rows)
        self._seen.update(str(row.domain) for row in rows)
        return rows

    def take_one(self) -> Any | None:
        """Admit the next fresh domain, or ``None`` when the backlog is spent."""
        try:
            rows = self.take(1)
        except Exception as exc:  # a queue read error stops admission, never the walk
            logger.warning("could not read queued institution domains: %s", exc)
            return None
        return rows[0] if rows else None

    def _next(self, count: int) -> list[Any]:
        fresh: list[Any] = []
        taken = {str(row.domain) for row in fresh}
        while len(fresh) < count:
            wanted = count - len(fresh)
            # Ask for enough rows to look past the ones already admitted this
            # cycle (their state is only marked after the crawl) and dedupe.
            rows = [
                row
                for row in self._repo.list_for_cycle(len(self._seen) + wanted)
                if str(row.domain) not in self._seen and str(row.domain) not in taken
            ]
            for row in rows[:wanted]:
                fresh.append(row)
                taken.add(str(row.domain))
            if len(fresh) >= count:
                break
            promoted = self._repo.promote(count - len(fresh), reason="promoted_for_crawl")
            if not promoted:
                break
            self._promoted += len(promoted)
        return fresh

    def record_summary(self) -> None:
        """Persist what the cycle admitted (called after the walk stream ends)."""
        if self._summary is None:
            return
        queue = self._summary.metadata.setdefault("institution_queue", {})
        queue.update({"admitted": len(self._admitted), "promoted": self._promoted})
        if self._bands:
            queue["bands"] = dict(self._bands)
            logger.info(
                "admitted %d institution domain(s) by priority band: %s",
                len(self._admitted),
                " ".join(f"{band}={count}" for band, count in sorted(self._bands.items())),
            )
        if self._promoted:
            logger.info("promoted %d institution domain(s) pending -> queued", self._promoted)


class Orchestrator:
    def __init__(
        self,
        *,
        registry: Registry,
        database: Database | None = None,
        store: Any | None = None,
        frontier: Frontier | None = None,
        documents: Any | None = None,
        snapshots: Any | None = None,
        extractions: Any | None = None,
        claims: Any | None = None,
        programmes: Any | None = None,
        scores: Any | None = None,
        entities: Any | None = None,
        aliases: Any | None = None,
        institution_domains: Any | None = None,
        sources: Iterable[Any] | None = None,
        adapter_factory: Callable[[Any], Any] | None = None,
        fetcher: Any | None = None,
        ledger: RunLedger | None = None,
        router: Any | None = None,
        run_id_factory: Callable[[], str] | None = None,
        max_source_failures: int = DEFAULT_SOURCE_FAILURE_BUDGET,
        tool_version: str = DEFAULT_TOOL_VERSION,
        score_persist: Callable[[Any, Any], Any] | None = None,
        planner: Any | None = None,
        sections: Any | None = None,
        parse_cache: Any | None = None,
        t2_parse_cache: Any | None = None,
        t0_parse_cache: Any | None = None,
        t0: Any | None = None,
        t1: Any | None = None,
        retry_policy: Any | None = None,
        enumeration: Any | None = None,
        crawl_admission_max_queued: int | None = None,
        crawl_domain_exhaustion: bool | None = None,
        crawl_max_domains_per_run: int | None = None,
    ) -> None:
        self.registry = registry
        self.database = database
        self.score_persist = score_persist
        self._sources = list(sources) if sources is not None else None
        self.run_id_factory = run_id_factory or (lambda: uuid.uuid4().hex)
        self.tool_version = tool_version
        self.max_source_failures = max_source_failures
        #: Bounded retry policy (migration 0015); None ⇒ each stage loads the
        #: registry's config/pipeline.yaml:retry.
        self.retry_policy = retry_policy
        #: Frontier admission bound override (None ⇒ registry
        #: ``web_politeness.crawl.admission_max_queued``); test seam.
        self.crawl_admission_max_queued = crawl_admission_max_queued
        #: Depth-first domain exhaustion / total-domain cap overrides (None ⇒
        #: registry ``web_politeness.crawl``); test seams.
        self.crawl_domain_exhaustion = crawl_domain_exhaustion
        self.crawl_max_domains_per_run = crawl_max_domains_per_run
        self._parse_cache_instance = parse_cache
        self._t2_parse_cache_instance = t2_parse_cache
        self._t0_parse_cache_instance = t0_parse_cache
        # Injected tier callables (test seams), handed to the extract stage.
        self.t0 = t0
        self.t1 = t1

        self.store = store
        self.documents = (
            documents if documents is not None else self._require_database(DocumentsRepo)
        )
        self.snapshots = (
            snapshots if snapshots is not None else self._require_database(SnapshotsRepo)
        )
        self.extractions = (
            extractions if extractions is not None else self._require_database(ExtractionsRepo)
        )
        self.claims = claims if claims is not None else self._require_database(ClaimsRepo)
        self.sections = sections if sections is not None else self._optional(SectionsRepo)
        self.programmes = (
            programmes if programmes is not None else self._require_database(ProgrammesRepo)
        )
        self.scores = scores if scores is not None else self._require_database(ScoresRepo)
        self.entities = entities if entities is not None else self._optional(EntitiesRepo)
        self.aliases = aliases if aliases is not None else self._optional(AliasesRepo)
        self.institution_domains = (
            institution_domains
            if institution_domains is not None
            else self._optional(InstitutionDomainsRepo)
        )
        # Durable enumeration cursors (migration 0023): Postgres in a DB-backed
        # run, an in-memory store offline (a test can inject one shared instance
        # into two orchestrators to simulate a restart).
        self.enumeration = (
            enumeration
            if enumeration is not None
            else (
                CrawlEnumerationRepo(database)
                if database is not None
                else InMemoryEnumerationStore()
            )
        )
        if frontier is None:
            if database is None:
                raise OrchestrationError("crawl requires a database or an injected frontier")
            frontier = Frontier.from_database(database)
        self.frontier = frontier
        self.fetcher = (
            fetcher
            if fetcher is not None
            else FetchLadder(stage="crawl", domain_state=self.frontier.domain_state)
        )
        self.adapter_factory = adapter_factory or (
            lambda source: build_adapter(
                source,
                ladder=self.fetcher,
                denylisted_domains=self.registry.sources.denied_domains(),
            )
        )
        self.ledger: RunLedger = ledger if ledger is not None else self._default_ledger()
        if router is not None:
            self.router = router
        elif database is not None:
            # Every routed call of a DB-backed run is audited into llm_calls
            # (the sink the router already knows); without it the table stayed
            # empty and llm_calls telemetry existed only in the summary.
            from fmd.db.repositories import LLMCallsRepo

            self.router = build_extract_router(registry, sink=LLMCallsRepo(database))
        else:
            self.router = build_extract_router(registry)
        self.planner = (
            planner
            if planner is not None
            else DocumentPlanner(
                entities=self.entities,
                aliases=self.aliases,
                institution_domains=self.institution_domains,
                er_config=registry.er,
                plan_config=registry.plan,
                programme_evidence=programme_evidence_provider(
                    programmes=self.programmes,
                    claims=self.claims,
                    entities=self.entities,
                    seat_matrix_predicates=seat_matrix_predicates(registry.enabled_sources()),
                ),
            )
        )

    # ------------------------------------------------------------------ helpers
    def close(self) -> None:
        """Release the fetch ladder's pooled resources (clients, MCP server).

        Best-effort and idempotent: an injected fetcher without ``close`` (the
        offline test fakes) is skipped, and a failing close is logged, never
        raised — shutdown must not mask the stage's own outcome.
        """
        closer = getattr(self.fetcher, "close", None)
        if not callable(closer):
            return
        try:
            closer()
        except Exception as exc:  # noqa: BLE001 - shutdown must never raise
            logger.warning("fetcher close failed: %s", exc)

    def _require_database(self, repo: type) -> Any:
        if self.database is None:
            raise OrchestrationError(
                f"{repo.__name__} is required: pass a database or inject the repository"
            )
        return repo(self.database)

    def _optional(self, repo: type) -> Any | None:
        return None if self.database is None else repo(self.database)

    def _store(self) -> Any:
        if self.store is None:
            self.store = SnapshotStore(resolve_snapshot_dir())
        return self.store

    def _parse_cache(self) -> Any | None:
        """The persistent T1 parse cache (W10), or ``None`` without a store.

        Shares the snapshot object store: parse payloads are content-addressed
        objects beside the evidence bytes, looked up through the
        ``document_parses`` table (migration 0011). Explicitly injected caches
        win; a database-less orchestrator runs the legacy fused path.
        """
        if self._parse_cache_instance is not None:
            return self._parse_cache_instance
        if self.database is None:
            return None
        from fmd.acquire.parse_cache import ParseCache
        from fmd.db.repositories import DocumentParsesRepo

        self._parse_cache_instance = ParseCache(DocumentParsesRepo(self.database), self._store())
        return self._parse_cache_instance

    def _t2_parse_cache(self) -> Any | None:
        """The persistent T2 (in-process OCR) parse cache, or ``None``.

        Same store, same table, tier-scoped keys (engine fingerprint inside).
        ``None`` without a database or without a default constructor path —
        an injected T2 cache wins; otherwise T2 caching follows the same
        availability rule as T1.
        """
        if self._t2_parse_cache_instance is not None:
            return self._t2_parse_cache_instance
        if self.database is None:
            return None
        from fmd.acquire.parse_cache import ParseCache
        from fmd.db.repositories import DocumentParsesRepo

        self._t2_parse_cache_instance = ParseCache(
            DocumentParsesRepo(self.database), self._store(), tier="T2"
        )
        return self._t2_parse_cache_instance

    def _t0_parse_cache(self) -> Any | None:
        """The persistent T0 (pdftext text layer) parse cache, or ``None``.

        Same store, same table, tier-scoped keys. ``None`` without a database
        (or with an injected cache); otherwise T0 caching follows the same
        availability rule as T1/T2.
        """
        if self._t0_parse_cache_instance is not None:
            return self._t0_parse_cache_instance
        if self.database is None:
            return None
        from fmd.acquire.parse_cache import ParseCache
        from fmd.db.repositories import DocumentParsesRepo

        self._t0_parse_cache_instance = ParseCache(
            DocumentParsesRepo(self.database), self._store(), tier="T0"
        )
        return self._t0_parse_cache_instance

    def _default_ledger(self) -> RunLedger:
        # With Postgres available the run ledger is the ``pipeline_runs`` table;
        # offline runs keep the JSON file under the snapshot root.
        if self.database is not None:
            return SqlLedger(self.database)
        root = getattr(self.store, "root", None)
        return JsonFileLedger(root) if root is not None else JsonFileLedger(resolve_snapshot_dir())

    def _summary(self, stage: str, *, dry_run: bool = False) -> RunSummary:
        return RunSummary(
            run_id=self.run_id_factory(),
            stage=stage,
            started_at=utcnow(),
            dry_run=dry_run,
        )

    def _all_sources(self) -> list[Any]:
        if self._sources is not None:
            return [source for source in self._sources if getattr(source, "enabled", True)]
        return list(self.registry.enabled_sources())

    def _selected_sources(self, source_ids: Iterable[str] | None) -> list[Any]:
        available = self._all_sources()
        if not source_ids:
            return available
        wanted = list(dict.fromkeys(source_ids))
        found = [source for source in available if str(getattr(source, "id", "")) in wanted]
        missing = [
            source_id
            for source_id in wanted
            if source_id not in {str(getattr(source, "id", "")) for source in found}
        ]
        if missing:
            raise OrchestrationError(
                "unknown or disabled source(s): "
                + ", ".join(missing)
                + ". Enabled: "
                + ", ".join(str(getattr(source, "id", "")) for source in available)
            )
        return found

    def _record(self, summary: RunSummary, *, dry_run: bool) -> RunSummary:
        summary.finish()
        if not dry_run:
            try:
                path = self.ledger.record(summary)
            except Exception as exc:  # observability must not fail a successful run
                logger.warning("could not persist run %s: %s", summary.run_id, exc)
            else:
                if path is not None:
                    logger.info("run %s recorded at %s", summary.run_id, path)
        return summary

    # --------------------------------------------------------------------- crawl
    def crawl(
        self,
        sources: Iterable[str] | None = None,
        limit: int | None = None,
        dry_run: bool = False,
        progress_sink: Callable[[str], None] | None = None,
    ) -> RunSummary:
        summary = self._summary("crawl", dry_run=dry_run)
        selected = self._selected_sources(sources)
        admission = None if dry_run else self._institution_admission(selected, summary=summary)
        queued: dict[str, list[Any]] = {}
        providers: dict[str, Callable[[], Any]] | None = None
        if admission is not None:
            # One domain starts the stream and puts the institution source first
            # in the plan order; the adapter pulls the rest on demand while its
            # shared page budget has room.
            admission.take_one()
            queued = admission.by_source
            providers = dict.fromkeys(queued, admission.take_one)
        # A source with queued runtime domains must be planned before sources
        # that only carry registry seeds: a small --limit otherwise consumes
        # the whole budget on earlier sources and the queued domains are never
        # fetched. The priority set is derived from the queue (registry data),
        # not from a hardcoded source name. Relative order is preserved.
        priority = set(queued)
        selected = [source for source in selected if str(getattr(source, "id", "")) in priority] + [
            source for source in selected if str(getattr(source, "id", "")) not in priority
        ]
        summary.metadata["sources"] = [str(getattr(source, "id", "")) for source in selected]
        summary.metadata["source_order"] = list(summary.metadata["sources"])
        crawler = Crawler(
            frontier=self.frontier,
            fetcher=self.fetcher,
            store=None if dry_run else self._store(),
            documents=self.documents,
            snapshots=self.snapshots,
            adapter_factory=self.adapter_factory,
            denylisted_domains=self.registry.sources.denied_domains(),
            max_source_failures=self.max_source_failures,
            planner=None if dry_run else self.planner,
            sources=selected,
            progress_sink=progress_sink,
            enumeration=None if dry_run else self.enumeration,
            admission_max_queued=self.crawl_admission_max_queued,
            domain_exhaustion=self.crawl_domain_exhaustion,
            max_domains_per_run=self.crawl_max_domains_per_run,
        )
        network_abort: NetworkUnavailable | None = None
        try:
            if not dry_run:
                # Wake cooled-down failures *before* planning: --limit must count
                # refs that will actually be attempted, and the revival itself is
                # capped so retries cannot starve new work.
                crawler.revive(summary=summary)
            crawler.plan(
                selected,
                summary=summary,
                dry_run=dry_run,
                domains={
                    source_id: [row.seed_url for row in rows] for source_id, rows in queued.items()
                },
                domain_provider=providers,
                entity_hints=self._entity_hints(selected),
            )
            if not dry_run:
                crawler.drain(
                    summary=summary,
                    limit=limit,
                    revive=False,
                    reserve_share=self._institution_reserve_share(),
                    reserved_source_ids=[
                        str(getattr(source, "id", ""))
                        for source in selected
                        if getattr(source, "adapter", None) == INSTITUTION_ADAPTER
                    ],
                    min_share=self._crawl_claim_min_share(),
                )
                self._mark_domain_outcomes(
                    admission.by_source if admission else {},
                    summary,
                    attempts=crawler.cycle_attempts,
                )
        except NetworkUnavailable as exc:
            # The outage budget is exhausted with no success. Stop the crawl
            # honestly: the summary carries network_unavailable and the run
            # exits non-zero instead of failing every remaining ref one by one.
            network_abort = exc
            logger.warning("crawl stopped by network outage: %s", exc)
        finally:
            if admission is not None:
                # The admission record is complete once the walk stream ends -
                # also when it ended in an outage.
                admission.record_summary()

        self._record_probe_verdict(summary)

        if network_abort is not None:
            summary.metadata["network_abort"] = str(
                getattr(network_abort, "reason", None) or "network_unavailable"
            )
            if not any(entry.get("reason") == "network_unavailable" for entry in summary.failures):
                summary.fail("crawl.network", "network_unavailable")
            summary.failed = True
        elif dry_run:
            summary.failed = bool(summary.failures) and summary.counts.get("planned", 0) == 0
        else:
            if summary.zero_effective_work:
                # A drained frontier is a normal state, not a failure: every
                # ref was already done or no URL was due. Record it honestly as
                # a warning (never as progress) and keep the stage rc 0 so the
                # chain can continue to the stages that still have work. A hard
                # failure (network abort, adapter crash) still sets
                # summary.failed below and in the network_abort branch above.
                summary.metadata.setdefault("warnings", []).append(
                    {
                        "outcome": "warning",
                        "reason": "zero_work",
                        "already_done": summary.counts.get("already_done", 0),
                        "no_due": summary.counts.get("no_due", 0),
                    }
                )
                abstained = {
                    key.removeprefix("plan.abstained."): count
                    for key, count in sorted(summary.counts.items())
                    if key.startswith("plan.abstained.") and count
                }
                if abstained:
                    # A source that abstained for a documented reason (robots
                    # policy, transport loss, human-supplied vocabulary, no
                    # domain) did not fault: record the counts under their
                    # reasons. Durable enqueued refs, not this warning, decide
                    # whether the run drains.
                    summary.metadata["warnings"].append(
                        {
                            "outcome": "warning",
                            "reason": "plan_abstained",
                            "by_reason": abstained,
                        }
                    )
            # A single unimplemented or unreachable source is not a failed run
            # when real outcomes exist; a run with zero outcomes and recorded
            # failures is.
            summary.failed = bool(summary.failures) and summary.effective == 0
        if not dry_run:
            summary.metadata["frontier"] = self._frontier_counts()
            summary.metadata["roles"] = self._document_roles()
            # Robots decisions are part of the run record: an explicit Disallow
            # is a policy block, an unreachable robots.txt is a loss to retry,
            # and a run that fetched pages while saying "nothing readable" was
            # the observability bug this block exists to prevent.
            robots = getattr(self.fetcher, "robots", None)
            if robots is not None:
                summary.metadata["robots"] = {
                    **robots.summary(),
                    "blocked_domains": list(robots.blocked_domains()),
                    "unreachable_domains": list(robots.unreachable_domains()),
                }
        return self._record(summary, dry_run=dry_run)

    def _record_probe_verdict(self, summary: RunSummary) -> None:
        """Record the connectivity probe's outcome in the crawl summary.

        The probe decides whether a suspected outage is real, so its evidence
        (which URL answered or failed, latency) belongs next to the run's
        counts - a continued crawl and an aborted one are both explainable
        afterwards without the log.
        """
        guard = getattr(self.fetcher, "guard", None)
        history = (
            guard.probe_history() if guard is not None and hasattr(guard, "probe_history") else []
        )
        if not history:
            return
        summary.metadata["network_probe"] = {"checks": len(history), "last": history[-1]}

    def _institution_admission(
        self, selected: Iterable[Any], *, summary: RunSummary | None = None
    ) -> _InstitutionAdmission | None:
        """Demand-driven institution-domain admission for one crawl cycle.

        Admission is the highest-priority, resumable-first, least-recently
        admitted batch of *admissible* queued domains
        (``InstitutionDomainsRepo.list_for_cycle``): a domain cooling down
        after a failed turn is not re-admitted before its ``retry_after``.
        When the queued set runs dry, pending domains are promoted, so the
        backlog is processed over cycles instead of being frozen behind
        cooling rows.

        The adapter pulls one domain at a time while its shared page budget
        has room: the budget - not a fixed domain count - bounds a cycle, and a
        domain that finishes early frees its share for the next one.
        """
        if self.institution_domains is None:
            return None
        source_ids = [
            str(getattr(source, "id", ""))
            for source in selected
            if getattr(source, "adapter", None) == INSTITUTION_ADAPTER
        ]
        if not source_ids:
            return None
        return _InstitutionAdmission(self.institution_domains, source_ids, summary=summary)

    def _entity_hints(self, selected: Iterable[Any]) -> dict[str, int]:
        """Domain -> entity hints from the whole institution graph.

        Hints used to come only from the ``queued`` frontier tail, so a domain
        already crawled (``planned``) lost its entity link and its documents
        abstained as ``entity_undetected``. Every linked domain is included,
        and a selected source's own ``base_url`` host is mapped onto the entity
        of a known domain it covers or sits under (a counselling board serves
        admission PDFs on the university's host). A read failure is logged and
        never aborts a crawl: the planner can still link from text.
        """
        if self.institution_domains is None:
            return {}
        try:
            rows = self.institution_domains.list_entity_hints(limit=_ENTITY_HINT_LIMIT)
        except Exception as exc:  # observability must not abort a crawl
            logger.warning("could not read institution domain hints: %s", exc)
            return {}
        return entity_hints(rows, selected)

    def _mark_domain_outcomes(
        self,
        admitted: dict[str, list[Any]],
        summary: RunSummary,
        *,
        attempts: dict[tuple[str, str], dict[str, Any]] | None = None,
    ) -> None:
        """Give every admitted institution domain a recorded outcome.

        ``planned`` when the walk finished (queue exhausted or the yield rule
        stopped it): stamped with ``last_crawled_at`` and the cap fingerprint so
        the recrawl policy is the only way back.

        ``queued`` when the walk is partial and made progress: the BFS cursor is
        marked resumable (``resume_pending``) and the domain is admitted before a
        fresh one next cycle; ``max_pages_per_domain`` bounds that walk.

        ``queued`` with a cooldown when the turn failed without progress: the
        domain is not re-admitted before ``retry_after`` and comes back after
        it. After ``params.max_domain_attempts`` failed turns - or at once for a
        404/410, an answer about the URL that retrying cannot change - it is
        parked as ``skipped`` with its reason, and its enumeration cursor is
        finalised as done so a dead domain never keeps the drain alive.

        Anything the adapter never reached (page budget spent) is untouched
        and counted as deferred.

        Per-domain yield (pages walked, refs found, failures by reason) is
        recorded in the crawl summary, so a domain that yields nothing is
        visible instead of only showing as a cycle count.

        Without a durable enumeration store the historical attribution is kept:
        a domain counts when one of its refs was enqueued.
        """
        if not admitted or self.institution_domains is None:
            return
        attempts = attempts or {}
        max_attempts, cooldown_s = self._institution_retry_policy()
        enqueued = {
            canonical_seed(str(seed))
            for outcome in summary.sources
            for seed in outcome.get("domains", [])
        }
        planned: list[str] = []
        partial: list[str] = []
        # (reason, terminal) -> [(domain, source_id, seed)] for turns that failed.
        failed: dict[tuple[str, bool], list[tuple[str, str, str]]] = {}
        failure_reasons: dict[str, int] = {}
        deferred = 0
        metrics: list[dict[str, Any]] = []
        zero_ref: list[str] = []
        for source_id, rows in admitted.items():
            for row in rows:
                key = canonical_seed(str(row.seed_url))
                attempt = attempts.get((source_id, key)) or {}
                metric: dict[str, Any] = {"domain": row.domain, "seed": key}
                outcome = "deferred"
                if not attempt:
                    # No durable walk record: the historical attribution (a
                    # domain counts when one of its refs was enqueued) still
                    # holds for adapters without a resumable cursor.
                    if key in enqueued:
                        planned.append(row.domain)
                        outcome = "planned"
                    else:
                        deferred += 1
                else:
                    metric.update(
                        {
                            "pages": int(attempt.get("pages_delta") or 0),
                            "refs": int(attempt.get("refs_delta") or 0),
                            "pages_total": int(attempt.get("pages") or 0),
                            "refs_total": int(attempt.get("refs") or 0),
                            "failures": dict(attempt.get("failure_reasons") or {}),
                        }
                    )
                    for failed_reason, count in (attempt.get("failure_reasons") or {}).items():
                        failure_reasons[failed_reason] = failure_reasons.get(
                            failed_reason, 0
                        ) + int(count)
                    reason = _domain_failure_reason(attempt)
                    if attempt.get("done") and attempt.get("terminal_reason") != "no_progress":
                        planned.append(row.domain)
                        outcome = "planned"
                    elif not attempt.get("done") and int(attempt.get("pages_delta") or 0) > 0:
                        partial.append(row.domain)
                        outcome = "partial"
                    elif reason is not None:
                        failed.setdefault(reason, []).append((row.domain, source_id, key))
                        outcome = "failed"
                        metric["reason"] = reason[0]
                    else:
                        deferred += 1
                metric["outcome"] = outcome
                if (
                    "refs_total" in metric
                    and outcome != "deferred"
                    and int(metric["refs_total"]) == 0
                ):
                    zero_ref.append(row.domain)
                metrics.append(metric)
        cooled: list[str] = []
        terminal: list[str] = []
        terminal_cursors: list[tuple[str, str, str]] = []
        # Parked domains, per source and reason: a bounded failure the queue
        # cooled down/parked is a recorded source outcome, never a stage
        # failure. The list also feeds the logs manager's incident artifacts.
        adapter_failures: list[dict[str, Any]] = []
        source_failures: dict[str, dict[str, list[str]]] = {}
        try:
            if planned:
                self.institution_domains.mark(
                    planned,
                    "planned",
                    reason="adapter_planned",
                    caps_version=self._institution_caps_version(),
                )
            if partial:
                # Resume first next cycle: the cursor is incomplete and
                # max_pages_per_domain bounds the walk, so continuing it is
                # what makes enumeration converge.
                self.institution_domains.mark(partial, "queued", admitted=True, resume=True)
            for (reason, is_terminal), entries in failed.items():
                by_domain = {domain: (source_id, seed) for domain, source_id, seed in entries}
                outcome = self.institution_domains.record_turn_failure(
                    list(by_domain),
                    reason=reason,
                    max_attempts=max_attempts,
                    cooldown_s=cooldown_s,
                    terminal=is_terminal,
                )
                cooled.extend(outcome.get("cooled", []))
                for domain in outcome.get("terminal", []):
                    terminal.append(domain)
                    source_id, seed = by_domain[domain]
                    terminal_cursors.append((source_id, seed, reason))
                    # A parked domain is a negative event, recorded as a
                    # source outcome with an incident artifact - never as a
                    # stage failure: the queue bounded its retries and cooled
                    # it down before parking it, so the run continues.
                    adapter_failures.append(
                        {
                            "stage": "crawl.enumeration",
                            "source_id": source_id,
                            "domain": domain,
                            "reason": reason,
                        }
                    )
                    source_failures.setdefault(source_id, {}).setdefault(reason, []).append(domain)
                if outcome.get("cooled"):
                    logger.warning(
                        "institution domain(s) cooling down after a failed turn: "
                        "reason=%s domains=%s",
                        reason,
                        ",".join(outcome["cooled"]),
                    )
            self._finalise_skipped_cursors(terminal_cursors)
        except Exception as exc:  # pragma: no cover - queue bookkeeping only
            logger.warning("could not mark institution domain outcomes: %s", exc)
            return
        summary.metadata.setdefault("institution_queue", {}).update(
            {
                "planned": len(planned),
                "partial": len(partial),
                "skipped": len(terminal),
                "cooled": len(cooled),
                "deferred": deferred,
                # Per-domain yield of this turn: a 0-ref domain is a visible
                # row, not a silent cycle.
                "domains": metrics,
                "zero_ref": zero_ref,
            }
        )
        if failure_reasons:
            summary.metadata["institution_queue"]["failure_reasons"] = dict(
                sorted(failure_reasons.items())
            )
        if adapter_failures:
            self._note_adapter_failures(summary, adapter_failures, source_failures)

    def _note_adapter_failures(
        self,
        summary: RunSummary,
        adapter_failures: list[dict[str, Any]],
        source_failures: dict[str, dict[str, list[str]]],
    ) -> None:
        """Record parked domains as source outcomes + warnings, not failures.

        Each record names the domain, its source and the stable failure reason
        so the logs manager can keep one incident artifact per parked domain.
        The warning aggregates them by reason; the source outcome carries the
        same numbers next to the rest of that source's plan result.
        """
        summary.metadata["adapter_failures"] = adapter_failures
        by_reason: dict[str, int] = {}
        for record in adapter_failures:
            reason = str(record["reason"])
            by_reason[reason] = by_reason.get(reason, 0) + 1
        summary.metadata.setdefault("warnings", []).append(
            {
                "outcome": "warning",
                "reason": "adapter_failure",
                "stage": "crawl.enumeration",
                "by_reason": dict(sorted(by_reason.items())),
                "domains": sorted({str(record["domain"]) for record in adapter_failures}),
            }
        )
        for outcome in summary.sources:
            source_id = str(outcome.get("source_id") or "")
            reasons = source_failures.get(source_id)
            if not reasons:
                continue
            outcome["skipped_domains"] = sorted(
                domain for domains in reasons.values() for domain in domains
            )
            outcome["domain_failure_reasons"] = {
                reason: len(domains) for reason, domains in sorted(reasons.items())
            }

    def _finalise_skipped_cursors(self, skipped: Iterable[tuple[str, str, str]]) -> None:
        """Make a skipped domain's enumeration cursor terminal, never resumable.

        A domain the adapter could not read (robots disallow, unreachable, HTTP
        error) is marked ``skipped`` and will not be walked again until an
        operator or the recrawl policy requeues it. Its cursor must say the
        same: an ``in_progress`` row left behind keeps ``has_incomplete`` true
        forever, so ``--until-drained`` keeps cycling on work that cannot
        happen. The cursor keeps its page count and first error, with ``done``
        and the terminal reason recorded.
        """
        if self.enumeration is None:
            return
        for source_id, seed, reason in skipped:
            row = self.enumeration.get(source_id, seed)
            if row is None:
                continue
            cursor = dict(getattr(row, "cursor", None) or {})
            cursor.update({"done": True, "terminal_reason": reason})
            self.enumeration.save(
                CrawlEnumerationUpsert(
                    source_id=source_id,
                    seed_url=seed,
                    state="done",
                    pages_read=int(getattr(row, "pages_read", 0) or 0),
                    cursor=cursor,
                )
            )

    def _institution_retry_policy(self) -> tuple[int, float]:
        """Bounded per-domain retry: ``(max_attempts, cooldown_seconds)``.

        ``params.max_domain_attempts`` and ``params.domain_retry_cooldown_hours``
        on the institution-site source (migration 0028). A failed turn that made
        no progress cools the domain down for the cooldown, and after
        ``max_attempts`` failed turns it is parked. A malformed value is a
        registry error, never a silent zero or default.
        """
        from fmd.adapters.institution_site import (
            DEFAULT_DOMAIN_RETRY_COOLDOWN_HOURS,
            DEFAULT_MAX_DOMAIN_ATTEMPTS,
        )
        from fmd.discover.base import params_from_source

        for source in self._all_sources():
            if getattr(source, "adapter", None) != INSTITUTION_ADAPTER:
                continue
            params = params_from_source(source)
            raw_attempts = params.get("max_domain_attempts", DEFAULT_MAX_DOMAIN_ATTEMPTS)
            try:
                max_attempts = int(raw_attempts)
            except (TypeError, ValueError) as exc:
                raise OrchestrationError(
                    f"invalid max_domain_attempts {raw_attempts!r} on source "
                    f"{getattr(source, 'id', '?')!r}"
                ) from exc
            if max_attempts < 1:
                raise OrchestrationError(
                    f"invalid max_domain_attempts {raw_attempts!r} on source "
                    f"{getattr(source, 'id', '?')!r}"
                )
            raw_cooldown = params.get(
                "domain_retry_cooldown_hours", DEFAULT_DOMAIN_RETRY_COOLDOWN_HOURS
            )
            try:
                cooldown_hours = float(raw_cooldown)
            except (TypeError, ValueError) as exc:
                raise OrchestrationError(
                    f"invalid domain_retry_cooldown_hours {raw_cooldown!r} on source "
                    f"{getattr(source, 'id', '?')!r}"
                ) from exc
            if cooldown_hours < 0:
                raise OrchestrationError(
                    f"invalid domain_retry_cooldown_hours {raw_cooldown!r} on source "
                    f"{getattr(source, 'id', '?')!r}"
                )
            return max_attempts, cooldown_hours * 3600.0
        return (
            DEFAULT_MAX_DOMAIN_ATTEMPTS,
            DEFAULT_DOMAIN_RETRY_COOLDOWN_HOURS * 3600.0,
        )

    def _institution_caps_version(self) -> str | None:
        """The institution site's declared cap fingerprint (migration 0016)."""
        from fmd.discover.base import params_from_source

        for source in self._all_sources():
            if getattr(source, "adapter", None) != INSTITUTION_ADAPTER:
                continue
            value = params_from_source(source).get("caps_version")
            if value:
                return str(value)
        return None

    def _crawl_claim_min_share(self) -> int:
        """Rows one source may claim per rotation turn before the next source.

        ``crawl.claim_min_share`` in ``config/sources.yaml``: registry data. A
        missing block or value falls back to the documented default (one row),
        and a value below one is a registry error, never a silent zero (a zero
        share would let one source monopolise every attempt).
        """
        policy = getattr(self.registry.sources, "crawl", None)
        raw = (
            policy.get("claim_min_share", 1)
            if isinstance(policy, dict)
            else getattr(policy, "claim_min_share", 1)
        )
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise OrchestrationError(
                f"invalid crawl.claim_min_share {raw!r} in sources.yaml"
            ) from exc
        if value < 1:
            raise OrchestrationError(f"invalid crawl.claim_min_share {raw!r} in sources.yaml")
        return value

    def _institution_reserve_share(self) -> float:
        """Reserved share of a bounded crawl for the institution source.

        ``params.targeting.drain_reserve_share`` on the institution-site
        source: registry data, clamped to [0, 1]. Zero when undeclared; a
        malformed value is a registry error, never a silent zero.
        """
        from fmd.discover.base import params_from_source

        for source in self._all_sources():
            if getattr(source, "adapter", None) != INSTITUTION_ADAPTER:
                continue
            raw = params_from_source(source).get("targeting") or {}
            if not isinstance(raw, dict):
                raise OrchestrationError(
                    f"source {getattr(source, 'id', '?')!r}: targeting must be a mapping, "
                    f"got {type(raw).__name__}"
                )
            value = raw.get("drain_reserve_share", 0.0)
            try:
                return min(1.0, max(0.0, float(value)))
            except (TypeError, ValueError) as exc:
                raise OrchestrationError(
                    f"source {getattr(source, 'id', '?')!r}: invalid "
                    f"targeting.drain_reserve_share {value!r}"
                ) from exc
        return 0.0

    def _document_roles(self) -> dict[str, int]:
        counter = getattr(self.documents, "counts_by_role", None)
        if counter is None:
            return {}
        try:
            return dict(counter())
        except Exception as exc:  # stats must never fail a crawl
            logger.warning("could not count document roles: %s", exc)
            return {}

    # --------------------------------------------------------------------- ingest
    def ingest(self, limit: int | None = None) -> RunSummary:
        """Inventory documents -> entities -> prioritised institution domains."""
        summary = self._summary("ingest")
        if self.entities is None or self.institution_domains is None:
            summary.bump("skipped")
            summary.metadata["reason"] = "ingest requires a database or injected repositories"
            return self._record(summary, dry_run=False)
        stage = InventoryStage(
            documents=self.documents,
            snapshots=self.snapshots,
            store=self._store(),
            entities=self.entities,
            aliases=self.aliases,
            domains=self.institution_domains,
            sources=self._all_sources(),
            registry=self.registry,
            extractions=self.extractions,
            claims=self.claims,
            programmes=self.programmes,
        )
        stage.run(summary=summary, limit=limit)
        summary.failed = bool(summary.failures)
        return self._record(summary, dry_run=False)

    def _frontier_counts(self) -> dict[str, int]:
        try:
            return dict(self.frontier.counts())
        except Exception as exc:  # stats must never fail a crawl
            logger.warning("could not read frontier counts: %s", exc)
            return {}

    # ------------------------------------------------------------------- extract
    def phase_b_stage(self, *, allow_convert: bool = True) -> PlanStage:
        """The one Phase-B deferral resolver, wired from this orchestrator.

        The fused ``extract``, the batched route and its conversion child all
        run *this* stage: one wiring means the in-process path and the child
        cannot drift apart. ``allow_convert=False`` is the cache-only mode
        (``--from-cache`` / ``--no-acquire``): a miss is recorded, never
        converted.
        """
        from fmd.acquire.tiers import AcquirePolicy

        return PlanStage(
            planner=self.planner,
            documents=self.documents,
            snapshots=self.snapshots,
            store=self._store(),
            sources=self._all_sources(),
            text_sample_chars=self.registry.plan.phase_b.text_sample_chars,
            # Phase B buys its sample through the real acquire path (tier
            # dispatch + parse caches), never a T0-only reader: a scanned
            # document is OCR'd here, not refused for lacking a text layer.
            policy=AcquirePolicy.load(acquire=self.registry.acquire),
            parse_cache=self._parse_cache(),
            t2_parse_cache=self._t2_parse_cache(),
            t0_parse_cache=self._t0_parse_cache(),
            t0=self.t0,
            t1=self.t1,
            allow_convert=allow_convert,
            retry_policy=self.retry_policy,
        )

    def resolve_phase_b(
        self,
        *,
        summary: RunSummary,
        limit: int | None = None,
        allow_convert: bool = True,
    ) -> int:
        """Resolve Phase A text deferrals; no GPU window of its own.

        The caller owns the CUDA window (the batched route) or the child
        process boundary (the acquire conversion child). Returns how many
        deferred documents were re-planned.
        """
        return self.phase_b_stage(allow_convert=allow_convert).run(summary=summary, limit=limit)

    def extract(
        self,
        limit: int | None = None,
        force: bool = False,
        *,
        from_cache: bool = False,
        no_acquire: bool = False,
        dry_run: bool = False,
        record: bool = True,
        controller: Any | None = None,
        gpu_memory_probe: Any | None = None,
    ) -> RunSummary:
        summary = self._summary("extract", dry_run=dry_run)
        if self.router is None:
            raise OrchestrationError("extract requires a model router")
        parse_cache = self._parse_cache()
        summary.metadata["parse_cache"] = parse_cache is not None
        if dry_run:
            # The plan: documents, known pages, expected cache hits. Reads the
            # queue and the cache table; writes nothing and never touches the
            # model URL (which may be unreachable by design in a dry run).
            stage = AcquisitionStage(
                snapshots=self.snapshots,
                documents=self.documents,
                store=self._store(),
                parse_cache=parse_cache,
                t2_parse_cache=self._t2_parse_cache(),
                t0_parse_cache=self._t0_parse_cache(),
                tool_version=self.tool_version,
                prompt_versions=current_prompt_refs(),
                model=self._extract_resume_model(),
                derivation_version=DERIVATION_VERSION,
                schema_versions=current_schema_versions(),
            )
            items = stage.plan(limit=limit)
            summary.bump("selected", len(items))
            for item in items:
                if item.cache_hit:
                    summary.bump("cache_hits_expected")
                    summary.bump("parsed")
                else:
                    summary.bump("to_convert")
                summary.outcomes.append(
                    {
                        **item.as_dict(),
                        "outcome": "cache_hit" if item.cache_hit else "would_convert",
                    }
                )
            summary.metadata["mode"] = "dry_run"
            return self._record(summary, dry_run=True) if record else summary.finish()
        # Evidence documents that Phase A deferred must reach text acquisition
        # before the extract queue is read. This is the only place the sample is
        # bought; the stage's cache makes a re-run idempotent.
        # Phase B can run in-process CUDA (scanned documents go through OCR).
        # The one GPU cannot hold the text model and a CUDA context at once, so
        # when server control is available the phase runs inside the same
        # stop → convert → restart window the batched route uses; without it,
        # the backends' own window guard refuses a resident-server conversion.
        allow_convert = not (from_cache or no_acquire)
        stage = self.phase_b_stage(allow_convert=allow_convert)
        manager = None
        if allow_convert and controller is not None:
            from fmd.orchestrate.gpu_phases import ResourcePhaseManager

            manager = ResourcePhaseManager(
                controller=controller,
                registry=self.registry,
                device="cuda",
                gpu_memory_probe=gpu_memory_probe,
            )
        if manager is not None and stage.pending(limit=limit):
            with manager.acquire_phase(stage="extract_plan_b") as window:
                stage.run(summary=summary, limit=limit)
            summary.metadata["phase_b_gpu_window"] = window.as_dict()
        else:
            stage.run(summary=summary, limit=limit)
        extract_pool = getattr(self.registry.models, "extract", None)
        # Admission gates on the acquired text (relevance + programme), built
        # from the same registry and institution graph the planner reads: a
        # document Phase A linked from URL evidence alone is re-checked before
        # any model call.
        admission = AdmissionPolicy.from_config(
            self.registry.plan,
            programme_evidence=programme_evidence_provider(
                programmes=self.programmes,
                claims=self.claims,
                entities=self.entities,
                seat_matrix_predicates=seat_matrix_predicates(self.registry.enabled_sources()),
            ),
        )
        extractor = Extractor(
            snapshots=self.snapshots,
            documents=self.documents,
            extractions=self.extractions,
            claims=self.claims,
            entities=self.entities,
            store=self._store(),
            router=self.router,
            tool_version=self.tool_version,
            predicates=self.registry.predicates,
            sections=self.sections,
            parse_cache=parse_cache,
            t2_parse_cache=self._t2_parse_cache(),
            t0_parse_cache=self._t0_parse_cache(),
            t0=self.t0,
            t1=self.t1,
            allow_convert=allow_convert,
            retry_policy=self.retry_policy,
            # Bounded pools from models.yaml:extract (absent => serial, 1/1).
            concurrency=max(1, int(getattr(extract_pool, "concurrency", 1) or 1)),
            window_concurrency=max(1, int(getattr(extract_pool, "window_concurrency", 1) or 1)),
            # Pending gap-fill requests run first with a targeted focus; a
            # no-output attempt is parked in the cooldown ledger so the next
            # gap-fill cycle does not re-plan the same gap just to retry it.
            gapfill_requests=self._optional(GapfillRequestsRepo),
            gapfill_cooldowns=self._optional(GapfillCooldownsRepo),
            admission=admission,
            # The rules a refusal is settled against: same version the
            # planning pass reads, so a settlement is only re-opened by an
            # actual rules change.
            planner_version=planner_version(getattr(self.registry, "plan", None)),
        )
        extractor.run(summary=summary, limit=limit, force=force)
        summary.metadata["tool_version"] = self.tool_version
        summary.metadata["force"] = force
        summary.metadata["mode"] = (
            "from_cache" if from_cache else ("no_acquire" if no_acquire else "live")
        )
        attempted = summary.counts.get("extracted", 0) + summary.counts.get("abstained", 0)
        # Preserve failures already recorded per document (e.g. an acquisition
        # OOM): a run that also extracted something is still a failed run.
        summary.failed = summary.failed or (
            attempted > 0
            and summary.counts.get("extracted", 0) == 0
            and summary.counts.get("skipped", 0) == 0
        )
        return self._record(summary, dry_run=False) if record else summary.finish()

    # ------------------------------------------------------------------ gapfill
    def gapfill(
        self,
        *,
        limit: int | None = None,
        run_dir: Any | None = None,
        dry_run: bool = False,
        record: bool = True,
    ) -> RunSummary:
        """Bounded gap-fill: UNKNOWN fields -> discovery or re-extraction requests.

        Never writes a claim value (see :mod:`fmd.gapfill`). Requires a database
        (gaps come from stored extractions, outputs go to the frontier and the
        re-extraction queue) and a run directory for the per-gap incidents.
        """
        from pathlib import Path

        from fmd.gapfill.build import build_gapfill_stage

        if self.database is None:
            raise OrchestrationError("gapfill requires a database")
        summary = self._summary("gapfill", dry_run=dry_run)
        directory = (
            Path(run_dir)
            if run_dir is not None
            else Path("reports") / "gapfill-runs" / summary.run_id
        )
        stage = build_gapfill_stage(
            database=self.database,
            registry=self.registry,
            router=self.router,
            run_dir=directory,
            server_phase=self._gapfill_server_phase(),
        )
        outcome = stage.run(limit=limit, dry_run=dry_run)
        payload = outcome.as_dict()
        for key, value in payload["counts"].items():
            summary.bump(key, int(value))
        summary.metadata["gapfill"] = payload
        summary.metadata["run_dir"] = str(directory)
        summary.outcomes.extend(payload["outcomes"])
        summary.failed = outcome.failed
        for failure in payload["failures"]:
            summary.fail(
                "gapfill",
                str(failure.get("reason") or "failed"),
                **{key: value for key, value in failure.items() if key not in {"code", "reason"}},
            )
        return self._record(summary, dry_run=dry_run) if record else summary.finish()

    def _gapfill_server_phase(self) -> Any | None:
        """The text-model server phase for gapfill's planner calls, when local.

        The planner purpose resolves from ``config/models.yaml``: a hosted
        provider needs no local server, and starting one would be wrong on a
        host without the weights. The stage enters the phase only when a gap
        exists, and the phase always stops the server afterwards.
        """
        from fmd.orchestrate.gpu_phases import local_serve_phase

        return local_serve_phase(self.registry, "gapfill")

    # ------------------------------------------------------------------- acquire
    def _extract_resume_model(self) -> str | None:
        """The model the extract resume key uses (``None`` when tiers vary).

        Selection agreement: the acquisition queue is the extractor's queue,
        so it must use the extractor's resume key fields. Without a router the
        model is unknowable and stays unset (a wider queue, never a narrower
        one than extract's).
        """
        if self.router is None:
            return None
        from fmd.acquire.tiers import AcquirePolicy
        from fmd.extract.pipeline import resume_model_for

        return resume_model_for(self.router, AcquirePolicy.load(acquire=self.registry.acquire))

    def acquire(
        self,
        *,
        limit: int | None = None,
        pages: int | None = None,
        device: str | None = None,
        dry_run: bool = False,
        phased: bool | None = None,
        line_sink: Callable[[str], None] | None = None,
        controller: Any | None = None,
        gpu_memory_probe: Any | None = None,
        child_base_argv: list[str] | None = None,
        child_runner: Callable[..., Any] | None = None,
        record: bool = True,
        snapshot_ids: str | None = None,
        run_dir: Any = None,
        restart_server: bool = True,
    ) -> RunSummary:
        """The acquisition stage (W10): convert and cache, zero LLM calls.

        Selection is the extractor's own queue in the extractor's own order;
        the orchestrator's router is deliberately never handed to the stage.
        ``pages`` is a page budget evaluated only at document boundaries — the
        document that crosses it finishes in full, then acquisition stops.

        ``phased`` (FMD-CLOUD-030): run the stage inside a
        :class:`ResourcePhaseManager` acquire window — the model server is
        stopped automatically for a CUDA window and restarted (ready) after,
        with no manual care and still zero LLM calls. ``None`` defers to the
        caller; a GPU window without server control (or on a starved card)
        raises instead of degrading to CPU (invariant 11), while an explicit
        ``cpu`` device request remains the only CPU path. ``controller`` is the
        test seam (and an embedded-caller override); the default resolves the
        registry's own server script. ``gpu_memory_probe`` is the optional VRAM
        probe seam for the window; production keeps the manager's nvidia-smi
        default.

        ``child_base_argv`` (FMD-CLOUD-030 subprocess isolation): when a phased
        window actually resolves to CUDA, the conversion runs in a *child*
        process started from this argv instead of in this process. Docling's
        CUDA context then dies with the child before the manager restarts the
        LLM; waiting or ``empty_cache`` cannot release that context. The parent
        owns the window (stop → child → restart) and adopts the child's summary.
        An explicit CPU window and ``--no-phased`` keep the in-process path.
        ``child_runner`` is the test seam (defaults to ``subprocess.run``).
        ``restart_server``: whether the window restarts the text model
        server on exit. The caller sets it from its run plan — ``False``
        when no LLM stage follows this acquire (the standalone CLI
        default), so a single-stage run never pays a ~15 s restart that
        holds ~15 GiB VRAM for zero LLM calls and is then killed. This is
        the batched route's ``window.restart`` seam, reused here.
        ``snapshot_ids`` (comma-separated) scopes a batch-cycle child to the
        exact snapshots the parent decided to convert; it is resolved back to
        snapshot rows here so no objects are pickled across the boundary.
        """
        summary = self._summary("acquire", dry_run=dry_run)
        from fmd.acquire.tiers import AcquirePolicy
        from fmd.orchestrate.acquire import AcquisitionStage
        from fmd.orchestrate.gpu_phases import ResourcePhaseManager

        selected: list[Any] | None = None
        if snapshot_ids:
            ids = [int(part) for part in str(snapshot_ids).split(",") if part.strip()]
            selected = [
                row for snapshot_id in ids if (row := self.snapshots.get(snapshot_id)) is not None
            ]

        manager = (
            ResourcePhaseManager(
                controller=controller,
                registry=self.registry,
                device=device or "cuda",
                line_sink=line_sink,
                gpu_memory_probe=gpu_memory_probe,
            )
            if phased and not dry_run
            else None
        )
        stage = AcquisitionStage(
            snapshots=self.snapshots,
            documents=self.documents,
            store=self._store(),
            parse_cache=self._parse_cache(),
            t2_parse_cache=self._t2_parse_cache(),
            t0_parse_cache=self._t0_parse_cache(),
            policy=AcquirePolicy.load(acquire=self.registry.acquire),
            tool_version=self.tool_version,
            # The extractor's own resume key: acquire never skips a snapshot
            # the extract queue selects (its parse would then never be made).
            prompt_versions=current_prompt_refs(),
            model=self._extract_resume_model(),
            derivation_version=DERIVATION_VERSION,
            schema_versions=current_schema_versions(),
            device=device,
            t0=self.t0,
            t1=self.t1,
            progress_sink=line_sink,
            retry_policy=self.retry_policy,
        )
        # Decide whether there is anything to convert BEFORE opening a window:
        # an empty acquire queue must not stop the model server or load the
        # CUDA stack just to run zero documents (invariant 11: the device
        # reported is the device used, and no work means no device).
        has_work = bool(stage.plan(limit=limit, selected=selected))
        if manager is not None and has_work:
            with manager.acquire_phase(stage="acquire") as window:
                # No following LLM stage in the caller's plan ⇒ leave the
                # server stopped (the window's restart seam, as the batched
                # route drives it after Phase B).
                window.restart = bool(restart_server)
                # The converter must follow the window-resolved device, not the
                # requested ``auto``: pinning ``auto`` would skip the CUDA VRAM
                # preflight entirely (Docling would detect the device itself).
                # The resolved device is cuda ⇒ preflighted by t1_extract;
                # explicit cpu ⇒ no CUDA is ever attempted. The child path
                # already receives ``window.device`` explicitly.
                stage.device = window.device
                if window.device.startswith("cuda") and child_base_argv:
                    # Child runs the conversion; its CUDA context is gone by the
                    # time the `with` block exits and the LLM is restarted.
                    self._acquire_via_child(
                        summary=summary,
                        window_device=window.device,
                        child_base_argv=child_base_argv,
                        child_runner=child_runner,
                        line_sink=line_sink,
                        extra_args=self._child_scope_args(pages=pages, snapshot_ids=snapshot_ids),
                        run_dir=run_dir,
                    )
                else:
                    stage.run(
                        summary=summary,
                        limit=limit,
                        pages_budget=pages,
                        dry_run=dry_run,
                        selected=selected,
                    )
            summary.metadata["phased"] = True
            summary.metadata["phase_control"] = window.control
            # The full window record (timeline, VRAM baseline/residual,
            # restart attempts): a standalone acquire summary must prove the
            # stop → convert → restart ordering from its own metadata, the
            # same evidence the batched route's ``phase_b_gpu_window``
            # carries, not just ``phase_control=scripted``.
            summary.metadata["acquire_gpu_window"] = window.as_dict()
            # The window's device is the *resolved request*; the stage's own
            # metadata already carries what the converters actually used.
            summary.metadata["device_requested"] = window.device
            if window.reason:
                summary.metadata["phase_reason"] = window.reason
        else:
            stage.run(
                summary=summary,
                limit=limit,
                pages_budget=pages,
                dry_run=dry_run,
                selected=selected,
            )
            if phased:
                # A dry run, an empty queue (nothing worth a window), or an
                # explicitly requested phase with no server control records why
                # no server lifecycle ran.
                summary.metadata["phased"] = False
                if dry_run:
                    reason = "dry_run"
                elif manager is not None:
                    reason = "no_work"
                    # The device the run asked for, even though no window ran.
                    summary.metadata["device_requested"] = manager.device
                else:
                    reason = "no_server_control"
                summary.metadata["phase_reason"] = reason
        summary.metadata["zero_llm_calls"] = True
        self._settle_acquire_verdict(summary)
        return self._record(summary, dry_run=dry_run) if record else summary.finish()

    @staticmethod
    def _settle_acquire_verdict(summary: RunSummary) -> None:
        """Fail a selection that parsed nothing and lost documents, by name.

        A refusal (document bounds), a T3 park (``needs_review``) and a
        page-budget deferral are recorded document OUTCOMES: the document was
        judged, not lost. Only documents with no recorded outcome at all make a
        zero-parse selection a failure. The failure is named with its counts so
        the reason can never be a bare ``ok: false`` with an empty failure list;
        the real-work gate still judges the parsed count.
        """
        selected = int(summary.counts.get("selected", 0))
        parsed = int(summary.counts.get("parsed", 0))
        refused = int(summary.counts.get("refused", 0))
        needs_review = int(summary.counts.get("needs_review", 0))
        deferred = int(summary.counts.get("deferred", 0))
        if summary.failed or parsed > 0 or selected <= refused + needs_review + deferred:
            return
        summary.fail(
            "acquire",
            "zero_parsed_selection",
            selected=selected,
            parsed=parsed,
            refused=refused,
            needs_review=needs_review,
            deferred=deferred,
            abstained=int(summary.counts.get("abstained", 0)),
        )

    # ------------------------------------------------- phased CUDA child runner

    @staticmethod
    def _adopt_child_summary(summary: RunSummary, payload: dict[str, Any]) -> None:
        """Merge a child's honest result into the parent summary.

        Counts/results come from the child (the parent did not convert); the
        parent keeps its own run id/timing/phase metadata. A child that reported
        failure stays a failure — success is never inferred from an exit code.
        """
        for key in ("counts", "sources", "planned_urls", "outcomes"):
            value = payload.get(key)
            if value:
                setattr(summary, key, value)
        # Keep failures the parent already recorded (e.g. a nonzero child exit)
        # and append the child's own ones — never silently drop either. The
        # failed flag follows the adopted failures (they are already named), so
        # a summary can never carry failures while claiming ok.
        child_failures = payload.get("failures")
        if child_failures:
            summary.failures.extend(child_failures)
            summary.failed = True
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            summary.metadata.update(metadata)
        # A child that reported ok:false WITHOUT a failure entry is not marked
        # by a bare flag here: the caller names it (child_summary_reports_failure)
        # with the child's counters, so the verdict is never unexplained.

    @staticmethod
    def _child_scope_args(*, pages: int | None, snapshot_ids: str | None) -> list[str] | None:
        """Forward the parent's acquire scope to the subprocess.

        The phased parent selects/plans with ``--pages`` and ``--snapshot-ids``,
        but the conversion happens in a child that re-enters ``fmd acquire
        --no-phased``. Without forwarding, the child re-queries its own queue and
        silently ignores the scope the parent reported (e.g. a batch cycle's
        exact snapshot set). Returns ``None`` when unscoped.
        """
        args: list[str] = []
        if pages is not None:
            args.extend(["--pages", str(pages)])
        if snapshot_ids:
            args.extend(["--snapshot-ids", str(snapshot_ids)])
        return args or None

    @staticmethod
    def _json_size(value: Any) -> int:
        """UTF-8 size of ``value`` as JSON (the unit the embed cap is in)."""
        import json

        return len(json.dumps(value, sort_keys=True, default=str).encode("utf-8"))

    @staticmethod
    def _bounded_child_summary(
        payload: dict[str, Any], cap: int = _CHILD_SUMMARY_EMBED_CAP
    ) -> dict[str, Any]:
        """A failed child summary reduced to fit ``cap`` bytes of JSON.

        Fields are taken in :data:`_CHILD_SUMMARY_CORE_KEYS` order while they
        fit, then per-document outcomes one by one. Nothing is dropped
        silently: ``_truncated`` names the omitted fields, how many outcomes
        were kept and the size of the full payload.
        """
        bounded: dict[str, Any] = {}
        omitted: list[str] = []
        for key in _CHILD_SUMMARY_CORE_KEYS:
            if key not in payload:
                continue
            candidate = {**bounded, key: payload[key]}
            if Orchestrator._json_size(candidate) > cap:
                omitted.append(key)
                continue
            bounded = candidate
        outcomes = payload.get("outcomes")
        outcomes = outcomes if isinstance(outcomes, list) else []
        kept: list[Any] = []
        for outcome in outcomes:
            candidate = {**bounded, "outcomes": [*kept, outcome]}
            if Orchestrator._json_size(candidate) > cap:
                break
            kept.append(outcome)
        if kept:
            bounded["outcomes"] = kept
        if omitted or len(kept) < len(outcomes):
            bounded["_truncated"] = {
                "omitted": omitted,
                "outcomes_kept": len(kept),
                "outcomes_total": len(outcomes),
                "full_bytes": Orchestrator._json_size(payload),
                "cap_bytes": cap,
            }
        return bounded

    @staticmethod
    def _keep_child_summary(
        summary: RunSummary,
        text: str,
        payload: dict[str, Any] | None,
        *,
        raw_dir: Any = None,
        raw_prefix: str = "",
    ) -> None:
        """Keep a failed child's own summary instead of discarding it.

        The child writes it inside a TemporaryDirectory; once the parent
        returns, its named failures and counters exist nowhere else. With a run
        directory it becomes a raw artifact next to the child's captured logs;
        without one, a bounded copy is embedded in the parent summary metadata
        (the run summary is the only durable record there). ``payload`` is
        ``None`` when the text is not a JSON object: the exact bytes are still
        kept, because an unreadable summary is itself the incident.
        """
        if raw_dir is not None:
            artifact = raw_dir / f"{raw_prefix}child-summary.json"
            artifact.write_text(text, encoding="utf-8")
            summary.metadata["child_summary_artifact"] = str(artifact)
            return
        encoded = text.encode("utf-8")
        summary.metadata["child_summary_bytes"] = len(encoded)
        if payload is not None:
            summary.metadata["child_summary"] = Orchestrator._bounded_child_summary(payload)
        else:
            summary.metadata["child_summary_unreadable_head"] = text[:_CHILD_SUMMARY_EMBED_CAP]

    @staticmethod
    def _acquire_via_child(
        *,
        summary: RunSummary,
        window_device: str,
        child_base_argv: list[str],
        child_runner: Callable[..., Any] | None,
        line_sink: Callable[[str], None] | None,
        extra_args: list[str] | None = None,
        run_dir: Any = None,
        raw_prefix: str = "",
    ) -> dict[str, Any] | None:
        """Launch one ``acquire --no-phased`` child inside the parent's window.

        The child gets the resolved device explicitly (``auto`` was already
        resolved by the window), any batch-scope flags (``--snapshot-ids``,
        ``--pages``) in ``extra_args``, and a temp summary path. Its stderr is
        inherited so per-document progress streams into the parent's log in real
        time; stdout is discarded (the child writes its summary to
        ``--summary-json`` instead of printing it) so the parent's stdout stays
        one JSON line. When ``run_dir`` is given, the child's stdout/stderr are
        also captured verbatim under ``<run_dir>/raw/`` (the logs manager's raw
        child-log store) and the child is marked ``FMD_ACQUIRE_CHILD=1`` so it
        never tries to capture a run directory of its own. A failed child's
        summary is kept too (``<prefix>child-summary.json``, or bounded in the
        parent metadata without a run directory): it is the only record of the
        child's own named failures. Returns the child's summary dict, or
        ``None`` on failure.
        """
        import json
        import subprocess
        import tempfile
        from pathlib import Path

        runner = child_runner or subprocess.run
        child_env = with_cuda_library_path(os.environ)
        child_env["FMD_ACQUIRE_CHILD"] = "1"
        # The parent owns an open CUDA window (server stopped, VRAM verified):
        # the child converts inside it and must be allowed to build its CUDA
        # context without opening a second window of its own.
        from fmd.orchestrate.gpu_phases import CUDA_WINDOW_ENV

        child_env[CUDA_WINDOW_ENV] = "1"
        raw_dir: Path | None = None
        out_path: Path | None = None
        err_path: Path | None = None
        if run_dir is not None:
            raw_dir = Path(run_dir) / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            out_path = raw_dir / f"{raw_prefix}child.stdout.log"
            err_path = raw_dir / f"{raw_prefix}child.stderr.log"
        out_handle = out_path.open("w", encoding="utf-8") if out_path is not None else None
        err_handle = err_path.open("w", encoding="utf-8") if err_path is not None else None
        with tempfile.TemporaryDirectory(prefix="fmd-acquire-") as tmp_dir:
            summary_path = Path(tmp_dir) / "child-summary.json"
            argv = [
                *child_base_argv,
                "--device",
                window_device,
                *(extra_args or []),
                "--summary-json",
                str(summary_path),
            ]
            if line_sink is not None:
                line_sink(f"[acquire] conversion child: {' '.join(argv)}")
            summary.metadata["child_argv"] = argv
            try:
                completed = runner(
                    argv,
                    stdout=out_handle or subprocess.DEVNULL,
                    stderr=err_handle,
                    text=True,
                    env=child_env,
                )
            except Exception as exc:  # spawn/OS failure is a real failure
                summary.fail("acquire", "child_spawn_failed", detail=f"{type(exc).__name__}: {exc}")
                return None
            finally:
                if out_handle is not None:
                    out_handle.close()
                if err_handle is not None:
                    err_handle.close()

            # Real-time streaming is preserved by the child inheriting the
            # parent's stderr; when we captured it to raw/ instead, replay it to
            # the parent log so per-document progress is not lost from run.log.
            if err_path is not None and line_sink is not None and err_path.is_file():
                for line in err_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    line_sink(line)

            returncode = getattr(completed, "returncode", None)
            if returncode != 0:
                # The child's stderr (traceback included) already streamed to
                # the parent's log; record the honest exit code in the summary.
                summary.fail("acquire", "child_nonzero_exit", returncode=returncode)
            if not summary_path.is_file():
                summary.metadata["child_returncode"] = returncode
                summary.fail("acquire", "child_summary_missing", returncode=returncode)
                return None
            summary_text = summary_path.read_text(encoding="utf-8", errors="replace")
            try:
                payload = json.loads(summary_text)
            except Exception as exc:
                summary.metadata["child_returncode"] = returncode
                summary.fail(
                    "acquire",
                    "child_summary_unreadable",
                    detail=f"{type(exc).__name__}: {exc}",
                )
                Orchestrator._keep_child_summary(
                    summary, summary_text, None, raw_dir=raw_dir, raw_prefix=raw_prefix
                )
                return None
            if not isinstance(payload, dict):
                summary.metadata["child_returncode"] = returncode
                summary.fail("acquire", "child_summary_invalid", detail="not a JSON object")
                Orchestrator._keep_child_summary(
                    summary, summary_text, None, raw_dir=raw_dir, raw_prefix=raw_prefix
                )
                return None
            Orchestrator._adopt_child_summary(summary, payload)
            # The parent's own boundary record wins over anything the child
            # adopted: the exit code observed here is the one this verdict is
            # about (a stale child_returncode from the payload would otherwise
            # leave ok:true next to a nonzero code).
            summary.metadata["child_returncode"] = returncode
            # A zero exit with a failed child summary is still a failed run;
            # failures without ok:false are inconsistent and treated the same.
            child_reasons = [
                str(entry.get("reason"))
                for entry in payload.get("failures") or []
                if isinstance(entry, dict) and entry.get("reason")
            ]
            if payload.get("ok") is False or child_reasons:
                summary.fail(
                    "acquire",
                    "child_summary_reports_failure",
                    returncode=returncode,
                    child_reasons=child_reasons or None,
                    # A child that failed without naming a reason is only
                    # diagnosable from its counters: keep them on the entry.
                    child_counts=(None if child_reasons else dict(payload.get("counts") or {})),
                )
            if returncode != 0 or payload.get("ok") is False or child_reasons:
                # Never discard a negative incident's payload: the child wrote
                # its summary inside a TemporaryDirectory that is about to be
                # deleted, so keep it as a raw artifact (or, with no run
                # directory, embedded and bounded in the parent summary).
                Orchestrator._keep_child_summary(
                    summary, summary_text, payload, raw_dir=raw_dir, raw_prefix=raw_prefix
                )
            return payload

    # ---------------------------------------------------------------- programmes
    def materialise_programmes(
        self, *, dry_run: bool = False, required: bool = False
    ) -> RunSummary:
        """Verified claims -> ``programmes`` rows (canonical chain stage).

        ``config/pipeline.yaml`` seals the order ``... verify, programmes,
        score`` because score selects from ``programmes``: without this
        stage a worker tick scores an empty table and reports green by
        construction (ARCH-01). The worker runs it between extract and
        score, exactly as the chain does. (Named ``materialise_*`` because
        ``self.programmes`` is the repository attribute.)

        ``required=True`` (the worker's call): a miswired stage — no
        entities repo or no ``materialisation_claims`` — fails the stage
        summary instead of reporting a clean skip, so a worker tick can
        never again look green while materialising nothing (patch-review
        m3). Direct callers default to the honest-skip summary.
        """
        summary = self._summary("programmes", dry_run=dry_run)
        if self.entities is None or not callable(
            getattr(self.programmes, "materialisation_claims", None)
        ):
            summary.bump("skipped")
            summary.metadata["reason"] = (
                "programmes requires a database or injected repositories "
                "with materialisation_claims"
            )
            summary.failed = required
            return self._record(summary, dry_run=dry_run)
        stage = ProgrammeStage(
            programmes=self.programmes,
            entities=self.entities,
            registry=self.registry,
            sources=self._all_sources(),
        )
        stage.run(summary=summary)
        summary.failed = bool(summary.failures)
        return self._record(summary, dry_run=dry_run)

    # --------------------------------------------------------------------- score
    def score(
        self,
        profile: dict[str, Any] | None = None,
        dry_run: bool = False,
        *,
        limit: int | None = None,
        force: bool = False,
        persist: Any = None,
    ) -> RunSummary:
        summary = self._summary("score", dry_run=dry_run)
        outcome = score_programmes(
            registry=self.registry,
            profile=profile,
            programmes=self.programmes,
            claims=self.claims,
            scores=self.scores,
            limit=limit,
            dry_run=dry_run,
            force=force,
            persist=persist or self.score_persist,
        )
        summary.bump("selected", outcome.selected)
        summary.bump("programmes", outcome.programmes)
        summary.bump("written", outcome.written)
        summary.bump("skipped", outcome.skipped)
        summary.bump("unknown", outcome.unknown)
        summary.bump("out_of_scope", outcome.out_of_scope)
        summary.bump("needs_review", outcome.needs_review)
        summary.bump("failed", outcome.failed)
        summary.bump("claims_excluded", sum(outcome.claims_excluded.values()))
        for reason, count in outcome.claims_excluded.items():
            summary.bump(f"claim_excluded.{reason}", count)
        for failure in outcome.failures:
            summary.fail("score", str(failure.get("reason")), **failure)
        summary.outcomes.extend({"line": line} for line in outcome.lines)
        summary.failed = outcome.programmes == 0 and bool(outcome.failures)
        return self._record(summary, dry_run=dry_run)

    # -------------------------------------------------------------------- worker
    def worker(
        self,
        *,
        limit: int | None = None,
        idle_seconds: float = 5.0,
        max_ticks: int | None = None,
        sleep: Callable[[float], None] | None = None,
        stop_event: threading.Event | None = None,
        on_summary: Callable[[RunSummary], None] | None = None,
    ) -> list[RunSummary]:
        stop = stop_event or threading.Event()
        wait = sleep if sleep is not None else stop.wait
        restore = _install_signal_handlers(stop)
        last_tick: list[RunSummary] = []
        ticks = 0

        def emit(summary: RunSummary) -> None:
            # Only the current tick is retained: a long-running worker must not
            # accumulate one summary per stage per tick.
            last_tick.append(summary)
            if on_summary is not None:
                on_summary(summary)

        try:
            while not stop.is_set():
                if max_ticks is not None and ticks >= max_ticks:
                    break
                ticks += 1
                last_tick = []
                crawl_summary = self.crawl(limit=limit)
                emit(crawl_summary)
                self._heartbeat(ticks, crawl_summary)
                if stop.is_set():
                    break
                # Inventory -> entities -> queued institution domains. The next
                # tick's crawl consumes the queue; running it here keeps the
                # pipeline's missing link inside one worker loop.
                ingest_summary = self.ingest(limit=limit)
                emit(ingest_summary)
                self._heartbeat(ticks, ingest_summary)
                if stop.is_set():
                    break
                extract_summary = self._worker_extract(limit=limit)
                emit(extract_summary)
                self._heartbeat(ticks, extract_summary)
                if stop.is_set():
                    break
                # Canonical order (config/pipeline.yaml chains.e2e):
                # programmes materialises from the tick's verified claims
                # before score selects from programmes. Without it the
                # worker scored an empty programmes table, green by
                # construction (ARCH-01).
                programmes_summary = self.materialise_programmes(required=True)
                emit(programmes_summary)
                self._heartbeat(ticks, programmes_summary)
                if stop.is_set():
                    break
                score_summary = self.score(limit=limit)
                emit(score_summary)
                self._heartbeat(ticks, score_summary)
                if max_ticks is None or ticks < max_ticks:
                    wait(idle_seconds)
        finally:
            restore()
            self._heartbeat(ticks, None, stopped=True)
            # The stealth tiers own external processes (the MCP browser server);
            # a stopped worker must not leave them running.
            self.close()
        return last_tick

    # -------------------------------------------------------------------- worker
    def _worker_extract(self, *, limit: int | None = None) -> RunSummary:
        """The worker's extract tick: the phased batched route when configured.

        Automatic (FMD-CLOUD-030): with ``acquire.yaml:batch.phased_extract``
        on (default) and a real (non-replay) router, the tick runs
        :class:`BatchedRunner` — per cycle stop server → acquire a page-batch on
        CUDA → start server → extract — so a long worker needs no manual server
        stop/start. A replay router (offline tests) or a config/env opt-out uses
        the fused extract; a missing server controller is a hard error from the
        runner (invariant 11), never a silent CPU fallback.
        """
        if not self._phased_extract_enabled():
            return self.extract(limit=limit)
        from fmd.orchestrate.batched import BatchedRunner

        batch = getattr(self.registry.acquire, "batch", None)
        runner = BatchedRunner(
            orchestrator=self,
            batch_pages=int(getattr(batch, "pages", 100)),
            device=str(getattr(batch, "device", "cuda")),
            keep_server=bool(getattr(batch, "keep_server", False)),
            poll_timeout_s=int(getattr(batch, "poll_timeout_s", 180)),
            prefetch_depth=int(getattr(batch, "prefetch_documents", 4)),
            prefetch_max_mib=int(getattr(batch, "prefetch_max_mib", 512)),
            # Same child isolation as `acquire --phased`: env is inherited, so
            # no global flags are needed for the worker's child conversion.
            child_base_argv=acquire_child_base_argv(),
        )
        summary = runner.run(limit=limit)
        summary.metadata["route"] = "phased_batched"
        return summary

    def _phased_extract_enabled(self) -> bool:
        """Config + environment + router, in that order.

        Server control is not consulted here: when the phased route is chosen
        the batched runner requires it and fails hard without it (invariant 11).
        """
        override = os.environ.get("FMD_PHASED_EXTRACT", "").strip().lower()
        if override in {"off", "0", "false"}:
            return False
        batch = getattr(self.registry.acquire, "batch", None)
        if batch is None or not bool(getattr(batch, "phased_extract", True)):
            return False
        return not self._router_is_replay()

    def _router_is_replay(self) -> bool:
        """True unless some profile provably points at a real provider.

        A replay router never contacts the local model server: batching would
        stop and start a real ``llama-server`` for a run that needs none of
        it. Offline tests (``build_router(..., mock=True)``) and any stub
        router land here — the conservative default is to keep the fused path.
        """
        models = getattr(self.router, "models", None)
        profiles = getattr(models, "profiles", None) or {}
        providers = {str(getattr(profile, "provider", "")) for profile in profiles.values()}
        return not (providers - {"replay", "mock"})

    def _heartbeat(self, tick: int, summary: RunSummary | None, *, stopped: bool = False) -> None:
        payload: dict[str, Any] = {
            "stage": "worker",
            "state": "stopped" if stopped else "running",
            "tick": tick,
            "process_id": _process_id(),
        }
        if summary is not None:
            payload.update(
                {
                    "run_id": summary.run_id,
                    "last_stage": summary.stage,
                    "counts": summary.counts,
                    "ok": not summary.failed,
                }
            )
        try:
            self.ledger.heartbeat(payload)
        except Exception as exc:  # heartbeat must never kill the worker
            logger.warning("heartbeat write failed: %s", exc)


def _process_id() -> int:
    import os

    return os.getpid()


def _domain_failure_reason(attempt: dict[str, Any]) -> tuple[str, bool] | None:
    """The reason a walk turn failed and whether retrying could help.

    A finished walk with ``no_progress`` failed for good (the adapter itself
    concluded the host is dead); a partial turn with no new page failed when the
    cursor recorded an error, and only a 404/410 - an answer about the URL - is
    terminal there. The token is the adapter's stable reason (``http_404``,
    ``robots_disallow``, ``unreachable``, ...), prefixed so the queue reason
    names its origin.
    """
    if attempt.get("done"):
        if attempt.get("terminal_reason") != "no_progress":
            return None
        token = attempt.get("last_error") or attempt.get("first_error") or "no_progress"
        return f"adapter_no_progress:{token}", True
    token = attempt.get("last_error") or attempt.get("first_error")
    if token is None:
        return None
    reason = f"adapter_no_progress:{token}"
    return reason, _is_terminal_domain_reason(reason)


def _is_terminal_domain_reason(reason: str) -> bool:
    """404/410 is an answer about the URL: a retry cannot change it."""
    token = reason.rsplit(":", 1)[-1]
    if not token.startswith("http_"):
        return False
    try:
        return is_terminal_http_status(int(token.removeprefix("http_")))
    except ValueError:
        return False


def _install_signal_handlers(stop: threading.Event) -> Callable[[], None]:
    """Install SIGTERM/SIGINT handlers; return a restore callback.

    Only the main thread may install handlers; tests and embedded callers get a
    no-op restore.
    """

    def handler(signum: int, frame: Any) -> None:  # pragma: no cover - signal path
        logger.info("received signal %s; stopping after the current stage", signum)
        stop.set()

    previous: dict[int, Any] = {}
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, handler)
    except (ValueError, OSError):  # pragma: no cover - non-main interpreter
        return lambda: None

    def restore() -> None:
        for signum, old in previous.items():
            signal.signal(signum, old)

    return restore
