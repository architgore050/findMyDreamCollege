"""Production wiring for the gap-fill stage.

Everything here is an adapter around an existing component: the fetch ladder
(robots + politeness + browser tier only when blocked), SearXNG discovery, the
Postgres frontier, the re-extraction queue and the model router. The stage
itself stays injectable and network-free in tests.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fmd.discover.searxng import SearxngClient, SearxngUnavailable
from fmd.fetch.ladder import FetchLadder
from fmd.fetch.types import FetchResult, TierUnavailable
from fmd.frontier.queue import Frontier
from fmd.frontier.state import PostgresDomainStateStore
from fmd.gapfill.agent import GapFillAgent
from fmd.gapfill.artifacts import GapArtifactWriter
from fmd.gapfill.collect import collect_gaps
from fmd.gapfill.config import GapfillConfig, load_gapfill_config
from fmd.gapfill.planner import LLMPlanner
from fmd.gapfill.search import SearchEndpoint, resolve_searxng_base_url
from fmd.gapfill.stage import GapfillStage, GapfillStageError
from fmd.gapfill.targeting import programme_anchor
from fmd.gapfill.types import Gap, GapfillUnavailable, ReextractionRequest
from fmd.net.policy import NetworkUnavailable
from fmd.score.predicates import PredicateRegistry, PredicateRegistryError

logger = logging.getLogger(__name__)


class SearxngSearcher:
    """``SearchBackend`` over the free, self-hosted SearXNG client."""

    def __init__(self, client: SearxngClient) -> None:
        self.client = client

    def search(self, query: str) -> list[str]:
        try:
            refs = self.client.search(query)
        except (SearxngUnavailable, NetworkUnavailable) as exc:
            raise GapfillUnavailable(f"search unavailable: {exc}") from exc
        return [ref.url for ref in refs]


class UnavailableSearcher:
    """Search backend that cannot run: the stage records a skip per gap.

    Only wired under ``policy.on_unavailable: skip``; with ``fail`` the stage is
    never built and the missing endpoint is a hard error.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def search(self, query: str) -> list[str]:
        raise GapfillUnavailable(f"search unavailable: {self.reason}")


class LadderFetcher:
    """``PageFetcher`` over the normal fetch ladder (never a raw HTTP call)."""

    def __init__(self, ladder: FetchLadder) -> None:
        self.ladder = ladder

    def fetch(self, url: str) -> FetchResult:
        try:
            return self.ladder.fetch(url)
        except (TierUnavailable, NetworkUnavailable) as exc:
            raise GapfillUnavailable(f"fetch unavailable: {exc}") from exc


class RequestSink:
    def __init__(self, repo: Any) -> None:
        self.repo = repo

    def create(self, request: ReextractionRequest, *, max_attempts: int = 1) -> Any:
        from fmd.db.repositories import GapfillRequestCreate

        return self.repo.create(
            GapfillRequestCreate(
                gap_id=request.gap_id,
                snapshot_id=request.snapshot_id,
                extraction_id=request.extraction_id,
                document_id=request.document_id,
                entity_id=request.entity_id,
                family=request.family,
                field=request.field,
                predicate=request.predicate,
                question=request.question,
                hint=request.hint,
            ),
            max_attempts=max_attempts,
        )


class FrontierSink:
    def __init__(self, frontier: Frontier) -> None:
        self.frontier = frontier

    def enqueue(self, url: str, *, priority: int = 0) -> str:
        record = self.frontier.enqueue(url, priority=priority)
        return str(record.url)


class CooldownSink:
    """``GapCooldownSink`` over the cooldown ledger, with registry bounds."""

    def __init__(self, repo: Any, config: GapfillConfig) -> None:
        self.repo = repo
        self.config = config

    def record_stall(self, gap: Gap, *, reason: str) -> None:
        self.repo.record_stall(
            gap.snapshot_id,
            gap.field,
            reason=reason,
            max_attempts=self.config.budgets.stalled_max_attempts,
            backoff_s=self.config.budgets.stalled_backoff_s,
            max_backoff_s=self.config.budgets.stalled_max_backoff_s,
        )


class DbGapContext:
    """``GapContextSource`` over Postgres extractions/documents."""

    def __init__(
        self,
        repo: Any,
        requests: Any | None = None,
        cooldowns: Any | None = None,
    ) -> None:
        self.repo = repo
        self.requests = requests
        self.cooldowns = cooldowns

    def list_gaps(self, limit: int, config: GapfillConfig) -> list[Gap]:
        rows = self.repo.list_latest_extractions(config.budgets.max_extractions_scanned)
        # A pair already queued or parked must not be re-planned: the whole
        # agent loop would run again for nothing. A pending request can only
        # return its own row (queued_now=False), a failed/at-bound one can
        # never queue again, and a stalled pair is inside its cooldown.
        excluded: set[tuple[int, str]] = set()
        if self.requests is not None:
            excluded |= self.requests.failed_pairs(
                max_attempts=config.budgets.max_attempts_per_field
            )
            excluded |= self.requests.pending_pairs()
        due: set[tuple[int, str]] = set()
        if self.cooldowns is not None:
            # Not-yet-due and exhausted pairs stay excluded; due pairs are
            # requeued first by the collector (pending/failed still win).
            excluded |= self.cooldowns.cooled_pairs()
            due = self.cooldowns.due_pairs()
        return collect_gaps(
            rows,
            limit=limit,
            outcomes=config.policy.gap_outcomes,
            skip_reason_codes=config.policy.skip_reason_codes,
            excluded=excluded,
            due=due,
        )

    def context_for(self, gap: Gap) -> tuple[str, str | None]:
        row = self.repo.extraction_context(gap.extraction_id)
        if not row:
            return "", None
        hint = section_hint(row.get("structure_json") or {}, gap)
        if hint is None and gap.window is not None:
            hint = f"window {gap.window}"
        if hint is None and row.get("page_range"):
            hint = f"pages {row['page_range']}"
        return str(row.get("text") or ""), hint

    def held_urls(self, gap: Gap) -> frozenset[str]:
        urls = set(self.repo.held_urls_for_entity(gap.entity_id))
        if gap.url:
            urls.add(gap.url)
        return frozenset(urls)


def section_hint(structure: dict[str, Any], gap: Gap) -> str | None:
    """Nearest printed heading before the gap's offset, with its page."""
    sections = structure.get("sections")
    nodes = sections.get("nodes") if isinstance(sections, dict) else None
    if not isinstance(nodes, list) or gap.char_start is None:
        return None
    best: dict[str, Any] | None = None
    for node in nodes:
        if not isinstance(node, dict):
            continue
        start = node.get("char_start")
        if not isinstance(start, int) or start > gap.char_start:
            continue
        best_start = best.get("char_start") if best is not None else None
        if best is None or (isinstance(best_start, int) and start >= best_start):
            best = node
    if best is None:
        return None
    page = f", page {best['page_no']}" if best.get("page_no") else ""
    return f"section {best.get('title')!r}{page}"


def build_gapfill_stage(
    *,
    database: Any,
    registry: Any,
    router: Any,
    run_dir: str | Path,
    config: GapfillConfig | None = None,
    ladder: FetchLadder | None = None,
    server_phase: Any | None = None,
) -> GapfillStage:
    from fmd.db.repositories import GapfillCooldownsRepo, GapfillRepo, GapfillRequestsRepo

    config = config or load_gapfill_config()
    source = next(
        (
            item
            for item in registry.sources.sources
            if getattr(item, "id", None) == config.policy.search_source_id
        ),
        None,
    )
    if source is None:
        raise GapfillStageError(
            f"search source {config.policy.search_source_id!r} is not in config/sources.yaml"
        )
    endpoint: SearchEndpoint | None = resolve_searxng_base_url(getattr(source, "base_url", None))
    if endpoint is None:
        reason = (
            f"no SearXNG endpoint resolves: set SEARXNG_URL or start the compose "
            f"service ({config.policy.search_source_id})"
        )
        if config.policy.on_unavailable != "skip":
            raise GapfillStageError(reason)
        searcher: Any = UnavailableSearcher(reason)
        logger.warning("gapfill: %s (on_unavailable=skip)", reason)
    else:
        # Recorded in the run summary: a run never silently uses another URL.
        logger.info("gapfill search endpoint: %s (source: %s)", endpoint.base_url, endpoint.source)
        searcher = SearxngSearcher(SearxngClient(endpoint.base_url))
    if ladder is None:
        ladder = FetchLadder(stage="gapfill", domain_state=PostgresDomainStateStore(database))
    try:
        predicates = PredicateRegistry.from_config(registry.predicates)
    except PredicateRegistryError as exc:
        raise GapfillStageError(f"gapfill needs config/predicates.yaml: {exc}") from exc
    agent = GapFillAgent(
        planner=LLMPlanner(router, purpose=config.policy.planner_purpose),
        searcher=searcher,
        fetcher=LadderFetcher(ladder),
        config=config,
        programme=programme_anchor(registry.programmes),
        predicates=predicates,
    )
    requests = GapfillRequestsRepo(database)
    cooldowns = GapfillCooldownsRepo(database)
    return GapfillStage(
        gaps=DbGapContext(GapfillRepo(database), requests=requests, cooldowns=cooldowns),
        agent=agent,
        config=config,
        artifacts=GapArtifactWriter(Path(run_dir) / "gapfill"),
        requests=RequestSink(requests),
        frontier=FrontierSink(Frontier.from_database(database)),
        cooldowns=CooldownSink(cooldowns, config),
        search_endpoint=endpoint.as_dict() if endpoint else None,
        server_phase=server_phase,
        request_census=requests.census,
        cooldown_census=cooldowns.census,
    )


__all__ = [
    "CooldownSink",
    "DbGapContext",
    "FrontierSink",
    "LadderFetcher",
    "RequestSink",
    "SearxngSearcher",
    "UnavailableSearcher",
    "build_gapfill_stage",
    "section_hint",
]
