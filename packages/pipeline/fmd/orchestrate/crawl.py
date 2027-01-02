"""Crawl orchestration: adapters -> frontier -> fetch ladder -> snapshots.

This module owns sequencing only. It does not decide politeness (the frontier and
fetch ladder do), does not parse documents (adapters do), and does not claim to
have succeeded when a fetch failed: every non-2xx outcome becomes a recorded
rejection, abstention or failure with a machine-readable reason.

Planning is a column, not a header: ``documents.source_id``,
``documents.extraction_family`` and ``documents.entity_id`` (migration 0003) are
written here, so ``fmd extract`` and SQL can both see why a document is or is not
extractable. Discovery may *reference* a family/entity in
``DocumentRef.metadata``; when it does not, :class:`fmd.plan.DocumentPlanner`
detects the family from the registry + heuristics and links the entity from the
fetched text.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

from fmd.adapters.base import is_abstention
from fmd.adapters.links import (
    filter_stale_refs,
    registry_reject_patterns,
    url_priority,
    url_priority_band,
)
from fmd.db.repositories import (
    CrawlEnumerationUpsert,
    DocumentRecord,
    DocumentsRepo,
    DocumentUpsert,
    DomainCensus,
    FrontierUpsert,
    SnapshotCreate,
    SnapshotRecord,
    SnapshotsRepo,
)
from fmd.domains import best_entity_match, host_matches, normalise_host
from fmd.fetch.dedupe import (
    DEFAULT_SIMHASH_THRESHOLD,
    DedupeSettings,
    dedupe_settings,
    effective_mode,
    hamming,
    is_pdf_payload,
    pdf_text,
    row_identities,
    simhash64,
    similarity,
    text_sha256,
)
from fmd.fetch.failure_log import failure_kind_for, is_failure
from fmd.fetch.integrity import CONTENT_MISMATCH, content_mismatch
from fmd.fetch.politeness import registrable_domain
from fmd.fetch.robots import CASE_UNREACHABLE_DISALLOW, ROBOTS_TTL
from fmd.fetch.types import FetchRequest, FetchResult, TierUnavailable, http_date
from fmd.frontier.queue import Frontier
from fmd.net.policy import (
    OUTAGE_KINDS,
    TIMEOUT_FAULT_KINDS,
    NetworkUnavailable,
    canonical_url,
    error_fault_kind,
    failure_is_retryable,
    get_fetch_policy,
)
from fmd.orchestrate.adapters import call_fetch, is_discovery_source
from fmd.orchestrate.enumeration import EnumerationStore
from fmd.orchestrate.ledger import (
    CRAWL_EFFECTIVE_COUNT_KEYS,
    MAX_RETAINED_OUTCOMES,
    BoundedDetailList,
    RunSummary,
)
from fmd.orchestrate.plan import bump_entity_hint, bump_programme_gate
from fmd.plan import persist_plan
from fmd.plan.duplicates import duplicate_reason
from fmd.plan.planner import declared_family
from fmd.plan.roles import RoleConfigError, role_for
from fmd.plan.rules import DEFAULT_RULES, detect_family
from fmd.settings import get_settings

logger = logging.getLogger(__name__)

#: Response headers persisted on a snapshot (security §5): validators and
#: cache metadata only. Credentials and cookies are NEVER persisted —
#: ``set-cookie``/``cookie``/``authorization``/``proxy-authorization`` (any
#: casing) are dropped at store time, whatever a tier returned.
PERSISTED_SNAPSHOT_HEADERS: frozenset[str] = frozenset(
    {
        "content-type",
        "content-length",
        "etag",
        "last-modified",
        "cache-control",
        "expires",
        "vary",
        "date",
        "content-disposition",
        "cf-cache-status",
    }
)


def persistable_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """The allowlisted subset of response headers safe to store on a snapshot."""
    if not headers:
        return {}
    return {
        str(key).lower(): str(value)
        for key, value in dict(headers).items()
        if str(key).lower() in PERSISTED_SNAPSHOT_HEADERS
    }


# A source that cannot answer this many times in one run is stopped, not retried
# forever. A block/quarantine is handled per URL by the frontier as well.
DEFAULT_SOURCE_FAILURE_BUDGET = 5
#: Backwards-compatible alias; the effective value is read per source.
SIMHASH_MAX_DISTANCE = DEFAULT_SIMHASH_THRESHOLD
PAGINATION_REPEAT = "pagination_repeat"
#: Defined crawl counters emitted as an explicit zero when nothing bumped
#: them: an absent key reads UNKNOWN (``null``), never a measured zero, so
#: a run with no over-cap admissions, timeout parks, domain quarantines or
#: slow-transfer cooldown parks must say so.
CRAWL_DEFINED_COUNTERS: tuple[str, ...] = (
    "admission_over_cap",
    "parked_timeout",
    "quarantined",
    "domain_slow_transfer_cooldown",
    "domain_exhaustion",
)
#: Frontier rows one drain page holds per worker. A page is claimed before the
#: next one is listed (the durable claim is the cursor), so this only trades SQL
#: round trips against the memory of rows waiting for their domain's turn. Four
#: per worker keeps the pool fed across several completions while a page stays
#: a few hundred KiB (measured ~2.2 KiB per FrontierRecord).
CRAWL_PAGE_PER_WORKER = 4
#: Floor of a page for narrow runs (one or two workers).
CRAWL_PAGE_MIN = 32


@dataclass(frozen=True)
class ReplayRequest(FetchRequest):
    """A fetch request carrying the persisted replay shape.

    ``fmd.fetch.types.FetchRequest`` is declared as a conditional GET and the
    ladder tiers only read ``url``/validators. The frontier, however, persists
    ``http_method``/``http_body``/``request_headers`` per document (migration
    0001) because some sources answer only a POST body. The crawler builds the
    complete request here instead of dropping that shape on the floor.

    Interface gap (reported, not worked around): ``FetchLadder.fetch`` and the
    tier fetchers ignore ``method``/``body`` and always send GET. Until the
    fetch layer accepts these fields, a paginated POST source still serves page
    1; the crawler surfaces that as a ``pagination_repeat`` warning.
    """

    method: str = "GET"
    body: dict[str, Any] | None = None
    headers: dict[str, str] = field(default_factory=dict)


def utc() -> datetime:
    return datetime.now(UTC)


def domain_for(url: str) -> str:
    """Registrable domain, or the hostname when the crawl extra is absent.

    ``tldextract`` is the correct eTLD+1 implementation; the fallback keeps the
    queue usable (and every fetch honestly abstained) in a base install instead
    of aborting the whole run on an import error.
    """
    try:
        return registrable_domain(url)
    except TierUnavailable:
        from urllib.parse import urlsplit

        return (urlsplit(url).hostname or "").lower()


def frontier_upsert(ref: Any, *, source_id: str | None) -> FrontierUpsert:
    """Enqueue a ref with its registry source persisted as a column.

    The frontier priority is the adapter's own hint plus the shared
    registry-driven URL priority (:func:`fmd.adapters.links.url_priority`), so
    the claim query fetches programme-bearing URLs before neutral ones and
    neutral ones before known non-evidence pages. Politeness is untouched: the
    priority only reorders work the frontier was already allowed to do.
    """
    # Enqueue-time canonicalisation (the one normaliser, canonical_url):
    # a backslash path folds to slashes as the row is minted, and priority
    # bands/tokens see the same canonical form the frontier stores.
    canonical = canonical_url(str(ref.url), prefer_https=False)
    upsert = FrontierUpsert.from_document_ref(
        ref,
        domain=domain_for(canonical),
        state="queued",
        next_allowed_at=utc(),
        source_id=source_id,
        priority=int(getattr(ref, "priority", 0) or 0) + url_priority(canonical),
    )
    return upsert.model_copy(update={"url": canonical})


@dataclass
class _SourceStream:
    """One source's live ref stream while planning.

    ``touched_domains`` is the non-resumable attribution (a domain counts when
    one of its refs was enqueued); ``completed_domains`` is the durable one (a
    domain counts only when its cursor walk finished, so a partial walk is never
    marked planned).
    """

    source: Any
    outcome: dict[str, Any]
    iterator: Iterator[Any]
    resumable: bool
    discovered: list[str]
    seen: set[str] = field(default_factory=set)
    touched_domains: list[str] = field(default_factory=list)
    completed_domains: list[str] = field(default_factory=list)
    exhausted: bool = False

    @property
    def source_id(self) -> str:
        return str(getattr(self.source, "id", ""))


@dataclass(frozen=True)
class _CompletedFetch:
    """A finished fetch as the worker pool hands it to ordered application.

    ``result.body`` is stripped to ``b""`` whenever the body was put in the
    snapshot store: the future carries metadata + sha256 only, so a slow
    head cannot pin one body per queued fetch in memory. Application
    rehydrates the single body it is applying from ``sha256``.
    """

    result: FetchResult
    sha256: str | None = None
    bytes_len: int = 0


@dataclass
class _Attempt:
    """One claimed frontier row whose fetch runs in the crawl worker pool.

    Kept in submission order: the fetch is concurrent, but every side effect
    (frontier state, counters, dedupe memory) is applied on the calling thread
    in this order, so the run summary cannot depend on which host answers first.
    """

    record: Any
    request: ReplayRequest
    source_id: str
    future: Future[_CompletedFetch]


def _hostname(url: str) -> str:
    from urllib.parse import urlsplit

    return normalise_host(urlsplit(url).hostname)


def _match_host(host: str, by_host: dict[str, int]) -> int | None:
    """The entity of the longest known domain the host belongs to."""
    return best_entity_match(host, by_host)


def _covering_entity(host: str, by_host: dict[str, int]) -> int | None:
    """The entity of a known domain equal to, under, or above ``host``.

    Downward is the ref rule (``files.alpha.ac.in`` belongs to ``alpha.ac.in``);
    upward covers a source configured at a parent host (``ruhsraj.org``) while
    the inventory row names a subdomain (``www.ruhsraj.org``).
    """
    entity_id = _match_host(host, by_host)
    if entity_id is not None:
        return entity_id
    for seed_host, candidate in by_host.items():
        if host_matches(seed_host, host):
            return candidate
    return None


def entity_hints(
    domains: Iterable[Any] = (),
    sources: Iterable[Any] = (),
) -> dict[str, int]:
    """Domain -> entity hints from the whole institution graph.

    Ingest reasons at the institution level: a domain already crawled
    (``planned``) or skipped still belongs to the same entity, so hints must
    come from every ``institution_domains`` row, never only the ``queued``
    tail. A source's own ``base_url`` is the same evidence from the registry
    side (a counselling board serves admission PDFs on the university's host),
    so its host is mapped onto the entity of any known domain it covers or
    sits under. Keys are URLs; :meth:`Crawler._with_entity_hints` matches by
    host, exact or subdomain.
    """
    hints: dict[str, int] = {}
    by_host: dict[str, int] = {}
    for row in domains:
        entity_id = getattr(row, "entity_id", None)
        seed_url = getattr(row, "seed_url", None)
        if entity_id is None or not seed_url:
            continue
        hints[str(seed_url)] = int(entity_id)
        host = _hostname(str(seed_url))
        if host:
            by_host.setdefault(host, int(entity_id))
    for source in sources:
        base_url = getattr(source, "base_url", None)
        if not base_url:
            continue
        host = _hostname(str(base_url))
        if not host or host in by_host:
            continue
        entity_id = _covering_entity(host, by_host)
        if entity_id is not None:
            hints[str(base_url)] = entity_id
    return hints


def _ref_belongs_to_domain(url: str, seed: str) -> bool:
    """Whether a planned ref came from a discovered runtime domain.

    Runtime domains are seed URLs from the institution-domain queue; a ref is
    attributed when its host equals the seed host or is a subdomain of it. This
    is the same conservative host rule the entity hints use, so a mirrored
    page on an unrelated host can never mark somebody else's domain planned.
    """
    return host_matches(_hostname(url), _hostname(seed))


def canonical_seed(url: str) -> str:
    """The seed key an adapter walks under (same canonical form it derives).

    ``InstitutionSiteAdapter._seeds`` canonicalises host case/trailing dot and
    upgrades http to https per registry; cursor keys and institution-domain
    attribution must use the same form or a resume silently misses.
    """
    return canonical_url(str(url), prefer_https=get_fetch_policy().canonicalise_https)


def _header(result: FetchResult, name: str) -> str | None:
    value = result.headers.get(name)
    return str(value) if value else None


def _http_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class Crawler:
    def __init__(
        self,
        *,
        frontier: Frontier,
        fetcher: Any,
        store: Any,
        documents: DocumentsRepo | Any,
        snapshots: SnapshotsRepo | Any,
        adapter_factory: Any,
        denylisted_domains: Iterable[str] | None = None,
        max_source_failures: int = DEFAULT_SOURCE_FAILURE_BUDGET,
        planner: Any | None = None,
        sources: Iterable[Any] | None = None,
        progress_sink: Callable[[str], None] | None = None,
        url_reject_patterns: Iterable[str] | None = None,
        revive_max_per_run: int | None = None,
        saturation_threshold: float | None = None,
        enumeration: EnumerationStore | None = None,
        crawl_concurrency: int | None = None,
        admission_max_queued: int | None = None,
        submit_window_multiple: int | None = None,
        domain_exhaustion: bool | None = None,
        max_domains_per_run: int | None = None,
    ) -> None:
        self.frontier = frontier
        self.fetcher = fetcher
        self.store = store
        self.documents = documents
        self.snapshots = snapshots
        self.adapter_factory = adapter_factory
        self.denylisted_domains = tuple(denylisted_domains or ())
        self.planner = planner
        self.sources_by_id = {str(getattr(source, "id", "")): source for source in sources or ()}
        self.max_source_failures = max_source_failures
        self.progress_sink = progress_sink
        self._reject_patterns = None if url_reject_patterns is None else tuple(url_reject_patterns)
        # None ⇒ the registry's web_politeness.fetch values (config-driven).
        self.revive_max_per_run = revive_max_per_run
        self.saturation_threshold = saturation_threshold
        # Durable enumeration cursors (migration 0023). None keeps the crawl
        # non-resumable (dry runs, direct unit use); the orchestrator always
        # supplies Postgres or an in-memory store.
        self.enumeration = enumeration
        # None ⇒ registry web_politeness.crawl.max_in_flight. Width across
        # DISTINCT domains only: politeness is per domain, so one fetch per
        # domain is the parallelism that pays.
        self.crawl_concurrency = crawl_concurrency
        # None ⇒ registry web_politeness.crawl.submit_window_multiple: the
        # ordered-application buffer holds this many fetches per worker.
        # Bodies are disk-backed, so the retained cost is metadata only.
        self.submit_window_multiple = submit_window_multiple
        # None ⇒ registry web_politeness.crawl.{domain_exhaustion,
        # max_domains_per_run}. Depth-first exhaustion is the owner-ruled
        # default; both are test seams, never second copies of the constants.
        self.domain_exhaustion = domain_exhaustion
        self.max_domains_per_run = max_domains_per_run
        self._admission_deferred_by_domain: dict[str, int] = {}
        # Frontier admission bound (registry
        # ``web_politeness.crawl.admission_max_queued``; decision record in
        # config/acquire.yaml). None ⇒ the registry value, resolved per plan.
        # 0 disables the bound (operator override only).
        self.admission_max_queued = admission_max_queued
        self._admission_bound: int | None = None
        self._admission_depth = 0
        self._admission_queued_at_start = 0
        self._admission_over_bound = False
        self._admitted_urls: set[str] = set()
        self._admission_domain_counts: dict[str, int] = {}
        self._admission_deferred_reasons: dict[str, int] = {}
        self._deferred_streams: list[str] = []
        # (source_id, canonical seed) -> latest walk state of this cycle.
        self.cycle_attempts: dict[tuple[str, str], dict[str, Any]] = {}
        # (source_id, canonical seed) -> cursor totals at resume time, so a
        # walk's per-turn yield is a delta and not a lifetime total.
        self._resume_baseline: dict[tuple[str, str], dict[str, int]] = {}
        # sha256 -> (url, document_id); identities are scoped per source so a
        # mirrored listing on another host cannot suppress a real page.
        self._seen_sha: dict[str, tuple[str, int]] = {}
        # (payload_kind, text-sha256) -> (url, document_id): identical extracted
        # text under a different byte representation (recompressed/mirrored
        # PDF). Scoped by kind so a PDF's full text is never compared with an
        # HTML page's decoded text.
        self._seen_text_sha: dict[tuple[str, str], tuple[str, int]] = {}
        self._fingerprints: list[tuple[int, str, int, str]] = []
        self._identities: dict[str, set[str]] = {}
        self._identity_owner: dict[str, tuple[str, int, str]] = {}
        self._source_failures: dict[Any, int] = {}
        self._stopped_sources: set[str] = set()
        # Under depth-first exhaustion a dead domain must not consume the whole
        # source's failure budget (which would withhold every other college on
        # that source): the budget is keyed by (source, domain) and parks only
        # the failing domain's queue, moving to the next domain visibly.
        self._stopped_domains: set[str] = set()
        # Per-drain transport failures of outage kinds (DNS/connect/…), reset by
        # drain: all attempts failing this way is a network-unavailable warning.
        self._cycle_transport_failures: dict[str, int] = {}
        # Consecutive `transfer_timeout` aborts per domain in one drain, reset
        # by any success or other outcome. At the registry threshold the rest
        # of that domain's queued refs are parked for a timestamped cooldown.
        self._slow_transfer_aborts: dict[str, int] = {}
        #: Domains parked for slow-transfer cooldown during this drain: added
        # to the drain's exclusion cursor so no further row is claimed for them.
        self._parked_domains: set[str] = set()
        # Consecutive successful pages per source, for pagination diagnostics.
        self._last_ok_sha: dict[str, str] = {}
        self._last_ok_url: dict[str, str] = {}
        # Real concurrency observed by the worker pool (reset per drain): the
        # scheduler may submit ahead of the pool, so only this counts running
        # fetches - the summary records it to prove the width was used.
        self._fetch_probe_lock = threading.Lock()
        self._running_fetches = 0
        self._peak_fetches = 0
        #: Fetch completions observed by worker threads (progress at
        #: completion, not only at ordered application).
        self._fetch_completed_count = 0
        self._fetch_completed_lock = threading.Lock()

    @staticmethod
    def _init_defined_counters(summary: RunSummary) -> None:
        """Seed defined crawl counters at zero so absence never reads UNKNOWN.

        The effective-work keys are seeded too: progress lines derive
        ``effective`` from ``summary.counts`` and must report a measured 0
        before the first page is stored, never an UNKNOWN ``null``.
        """
        for key in (*CRAWL_DEFINED_COUNTERS, *CRAWL_EFFECTIVE_COUNT_KEYS):
            summary.counts.setdefault(key, 0)

    def _emit_progress(self, summary: RunSummary, *, event: str) -> None:
        """One cumulative line per real ref, for the pipeline's progress parser.

        Counts are taken verbatim from the ledger (plus its derived effective
        count): nothing is estimated and no raw document text is included. A
        consumer may ignore these lines; the final ``RunSummary.as_json()`` is
        still the authoritative record.
        """
        if self.progress_sink is None:
            return
        counts = dict(sorted(summary.counts.items()))
        counts["effective"] = summary.effective
        payload = {
            "counts": counts,
            "event": event,
            "source": "crawl_ref",
            "stage": "crawl",
        }
        self.progress_sink(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    # ------------------------------------------------------------------- planning
    def _url_reject_patterns(self) -> tuple[str, ...]:
        """Registry-declared stale/placeholder URL patterns (lazy, cached)."""
        if self._reject_patterns is None:
            self._reject_patterns = registry_reject_patterns()
        return self._reject_patterns

    def plan(
        self,
        sources: Iterable[Any],
        *,
        summary: RunSummary,
        dry_run: bool = False,
        domains: dict[str, list[str]] | None = None,
        domain_provider: dict[str, Callable[[], Any]] | None = None,
        entity_hints: dict[str, int] | None = None,
    ) -> None:
        # Record the exact identity presented to every host this run. The UA is
        # built from FMD_CONTACT_EMAIL (or an explicit FMD_USER_AGENT override);
        # logging it makes a politeness audit possible from the run log alone.
        self._init_defined_counters(summary)
        logger.info("crawl user-agent: %s", get_settings().user_agent)
        # Per-cycle record of what the durable institution walks did, filled by
        # the checkpoint below and read by the orchestrator to mark each
        # admitted domain's outcome (planned / partial / skipped / deferred).
        self.cycle_attempts: dict[tuple[str, str], dict[str, Any]] = {}
        self._resume_baseline = {}
        # Admission bound for this plan: the queued depth discovery may grow
        # the frontier to. Dry runs admit nothing, so the bound is inert there.
        self._admission_bound = None if dry_run else self._resolve_admission_bound()
        self._admission_depth = 0 if dry_run else self._queued_depth()
        self._admission_queued_at_start = self._admission_depth
        self._admission_over_bound = False
        self._admitted_urls = set()
        self._admission_domain_counts = (
            {} if dry_run else self.frontier.repo.count_queued_by_domain()
        )
        self._admission_deferred_reasons = {}
        self._admission_deferred_by_domain = {}
        self._deferred_streams = []
        if not dry_run:
            summary.metadata["admission"] = {
                "bound": self._admission_bound,
                "queued_at_start": self._admission_queued_at_start,
                "deferred_by_cap": 0,
                "deferred_streams": [],
            }
            summary.metadata["admission_per_domain_cap"] = self._per_domain_admission_cap()
            summary.metadata["domain_exhaustion_config"] = {
                "enabled": self._domain_exhaustion(),
                "max_domains_per_run": self._max_domains_per_run(),
            }
        hints = entity_hints or {}
        # One live stream per source. Nothing is materialised: refs are pulled
        # from each adapter and enqueued as they arrive, so a timeout or kill
        # leaves everything already discovered in the frontier.
        streams: list[_SourceStream] = []
        network_abort: NetworkUnavailable | None = None
        for source in sources:
            source_id = str(getattr(source, "id", ""))
            outcome: dict[str, Any] = {
                "source_id": source_id,
                "adapter": getattr(source, "adapter", None),
                "status": "ok",
                "planned": 0,
                "enqueued": 0,
            }
            if is_discovery_source(source):
                # Dispatch separation (CR-72): a discovery backend (searxng /
                # common_crawl / sitemap, kind=discovery) produces leads for a
                # discovery stage, not crawl refs. Enabling it in the
                # registry must not fail this crawl — record the skip with its
                # reason and move on. (Sitemap/CommonCrawl discovery wiring
                # into a discovery stage remains a recorded residual: no
                # production caller exists yet, so the sources stay disabled.)
                outcome["status"] = "skipped_discovery"
                outcome["reason"] = "discovery backend, not a crawl source (CR-72)"
                summary.sources.append(outcome)
                summary.bump("discovery_skipped")
                logger.info(
                    "crawl dispatch: source %s is discovery-only (%s); skipped",
                    source_id,
                    getattr(source, "adapter", None),
                )
                continue
            try:
                adapter = self.adapter_factory(source)
                seeds = list(getattr(source, "seeds", None) or ())
                discovered = list((domains or {}).get(source_id) or ())
                # Discovered domains are appended after registry seeds; both are
                # bounded by the adapter's own page budget.
                targets = [*seeds, *discovered]
                resume = {} if dry_run else self._enumeration_resume(source_id, targets)
                if resume:
                    logger.info("enumeration resumed: source=%s domains=%d", source_id, len(resume))
                completed: list[str] = []
                checkpoint = (
                    None
                    if dry_run or self.enumeration is None
                    else self._enumeration_checkpoint(source_id, completed)
                )
                # Demand-driven admission: the adapter asks for the next queued
                # domain only while its shared page budget has room, so a domain
                # that finishes early frees its share for the next one. The
                # provider owns the queue query; this wrapper only attaches the
                # saved cursor so a mid-cycle domain resumes instead of
                # restarting.
                admit = (domain_provider or {}).get(source_id)

                def more_domains(
                    admit: Callable[[], Any] = admit,
                    source_id: str = source_id,
                    discovered: list[str] = discovered,
                ) -> tuple[str, dict[str, Any]] | None:
                    if admit is None:
                        return None
                    row = admit()
                    if row is None:
                        return None
                    seed = canonical_seed(str(row.seed_url))
                    if seed not in discovered:
                        # Admitted mid-stream: the attribution of a ref to its
                        # domain must know it, exactly like the initial batch.
                        discovered.append(seed)
                    return seed, self._enumeration_resume(source_id, [seed]).get(seed, {})

                stream = call_fetch(
                    adapter,
                    domains=targets,
                    progress_sink=self.progress_sink,
                    resume=resume,
                    checkpoint=checkpoint,
                    domain_provider=(more_domains if admit is not None else None),
                )
            except NetworkUnavailable as exc:
                # The outage budget is spent: stop asking the remaining
                # adapters, but still enqueue what earlier sources offered
                # before re-raising for the stage to record the abort.
                network_abort = exc
                break
            except Exception as exc:  # one bad source never aborts the run
                self._record_plan_exception(outcome, exc, summary=summary)
                summary.sources.append(outcome)
                continue
            streams.append(
                _SourceStream(
                    source=source,
                    outcome=outcome,
                    iterator=stream.iterator,
                    resumable=stream.resumable and checkpoint is not None,
                    discovered=discovered,
                    completed_domains=completed,
                )
            )

        try:
            self._consume_streams(streams, summary, hints=hints, dry_run=dry_run)
        except NetworkUnavailable as exc:
            network_abort = exc
        if not dry_run:
            admission = summary.metadata.setdefault("admission", {})
            admission.update(
                {
                    "bound": self._admission_bound,
                    "queued_at_start": self._admission_queued_at_start,
                    "deferred_by_cap": summary.counts.get("deferred_by_cap", 0),
                    "deferred_streams": list(self._deferred_streams),
                }
            )
            summary.metadata["admission_deferred_reasons"] = dict(
                sorted(self._admission_deferred_reasons.items())
            )
            summary.metadata["admission_deferred_by_domain"] = dict(
                sorted(self._admission_deferred_by_domain.items())
            )

        for stream in streams:
            if not dry_run:
                # Durable streams report only domains whose walk completed (a
                # partial walk must stay queued); legacy ones keep the historical
                # "a domain counts when one of its refs was enqueued" rule.
                stream.outcome["domains"] = (
                    list(stream.completed_domains)
                    if stream.resumable
                    else list(stream.touched_domains)
                )
            stream.outcome["exhausted"] = stream.exhausted
            summary.sources.append(stream.outcome)
        if network_abort is not None:
            # Refs offered before the outage are already enqueued; the stage
            # still records the abort and exits non-zero.
            raise network_abort
        self._note_saturation(summary)
        discovered = {
            band: summary.counts.get(f"url_priority.discovered.{band}", 0)
            for band in ("high", "neutral", "low")
        }
        if any(discovered.values()):
            logger.info(
                "discovered refs by URL priority: high=%d neutral=%d low=%d",
                discovered["high"],
                discovered["neutral"],
                discovered["low"],
            )

    def _record_plan_exception(
        self, outcome: dict[str, Any], exc: Exception, *, summary: RunSummary
    ) -> None:
        """Record one source-plan exception as an abstention or a real fault.

        An abstention is an adapter raising ``SourceUnavailable``: it could not
        produce evidence this run (dead host, robots policy, transport loss,
        human-supplied vocabulary missing, no domain). The source outcome keeps
        the reason and the reason is counted, but nothing is marked failed. A
        fault (adapter crash, invalid config, contract violation) is still
        recorded with ``RunSummary.fail`` so the zero-effective-crawl rule can
        fail the run.
        """
        reason = str(getattr(exc, "reason", None) or type(exc).__name__)
        detail = str(exc)
        source_id = outcome.get("source_id")
        if is_abstention(exc):
            outcome.update({"status": "abstained", "reason": reason, "detail": detail})
            summary.bump(f"plan.abstained.{reason}")
            logger.info("source %s abstained: %s", source_id, detail)
            return
        outcome.update({"status": "error", "reason": reason, "detail": detail})
        summary.fail("crawl.plan", reason, source_id=source_id)
        logger.warning("source %s failed to plan: %s", source_id, detail)

    def _consume_streams(
        self,
        streams: list[_SourceStream],
        summary: RunSummary,
        *,
        hints: dict[str, int],
        dry_run: bool,
    ) -> None:
        """Pull every source stream until exhausted or admission-deferred.

        ``--limit`` bounds what the drain may attempt (claim/fetch); the
        registry admission bound (``web_politeness.crawl.admission_max_queued``,
        decision record in config/acquire.yaml) bounds how deep discovery may
        grow the queued frontier in one cycle, and
        ``web_politeness.crawl.admission_per_domain_cap`` (125 = ceil(1000/8))
        reserves a per-registrable-domain share inside that bound so one bulk
        source cannot starve the W-wide distinct-domain drain. Unbounded
        discovery against a bounded drain grew the queue every cycle
        (drained13ad: 2354-2605 enqueued/cycle vs 50 attempted; a later run
        enqueued 12,794 while fetching 249, ~25k queued vs ~5k done), so past
        the bound refs are deferred by priority instead of enqueued:
        high-priority refs (adapter priority + registry URL priority > 0) are
        still admitted over the bound, neutral/low refs are not unless both
        their domain's reservation and the total bound have room. Deferral is
        never a silent drop - every refused ref is counted as
        ``deferred_by_cap`` (summary count, per-source outcome and
        ``metadata.admission``) with its reason in
        ``metadata.admission_deferred_reasons`` - and the ref stays behind its
        durable enumeration cursor (or, for a non-resumable adapter, is
        re-offered by its next fetch) to be admitted in a later cycle once the
        drain has lowered the depth. Source fairness at claim
        time is unchanged: ``FrontierRepo.list_due`` rotates one source per
        round, so a bulk source cannot monopolise attempts just because it
        enqueued first.
        """
        for stream in streams:
            self._pump(stream, summary=summary, hints=hints, dry_run=dry_run)

    def _pump(
        self,
        stream: _SourceStream,
        *,
        summary: RunSummary,
        hints: dict[str, int],
        dry_run: bool,
    ) -> None:
        """Pull a stream until exhausted or an admission deferral stops it.

        Terminal frontier rows and stale URLs are visible in the counts but are
        no-op re-crawls; they never stop the stream. A ``stop`` verdict (the
        admission bound refused a neutral/low ref on a resumable stream)
        leaves the stream un-exhausted with the generator abandoned: the
        adapter's last persisted cursor is the checkpoint before the
        in-flight page, so the refused ref - and everything behind it - is
        re-offered on the next cycle's resume, exactly as after a kill.
        """
        while True:
            try:
                ref = next(stream.iterator)
            except StopIteration:
                stream.exhausted = True
                return
            except NetworkUnavailable:
                raise
            except Exception as exc:  # one bad source never aborts the run
                self._stream_error(stream, exc, summary)
                return
            verdict = self._accept_ref(stream, ref, summary=summary, hints=hints, dry_run=dry_run)
            if verdict == "stop":
                return

    def _stream_error(self, stream: _SourceStream, exc: Exception, summary: RunSummary) -> None:
        stream.exhausted = True
        self._record_plan_exception(stream.outcome, exc, summary=summary)

    def _accept_ref(
        self,
        stream: _SourceStream,
        ref: Any,
        *,
        summary: RunSummary,
        hints: dict[str, int],
        dry_run: bool,
    ) -> str:
        """Filter, hint, and enqueue one pulled ref.

        Returns ``"stop"`` when the admission bound deferred this ref on a
        resumable stream (the pump must stop: consuming past it would let the
        adapter's cursor checkpoint mark it yielded and lose it), ``"skip"``
        when a non-resumable stream deferred it (no cursor to poison; the
        adapter re-offers it next cycle, and later high-priority refs in the
        same stream may still be admitted), and ``"admitted"`` otherwise.

        Every admitted ref is persisted: enqueue is the durable record, not a
        budget spend. A terminal row (``done``/``failed``) keeps its state and
        recheck stamp through the idempotent upsert, so it is counted as an
        already-terminal re-crawl rather than fresh work.
        """
        url = str(getattr(ref, "url", "") or "").strip()
        if not url or url in stream.seen:
            return "admitted"
        stream.seen.add(url)
        # Registry-driven stale/placeholder gate: dead anchors do not consume a
        # ref slot, a fetch, or a frontier row (invariant 7).
        unique, stale = filter_stale_refs([ref], self._url_reject_patterns())
        if stale:
            summary.bump("stale_skipped", len(stale))
        if not unique:
            return "admitted"
        ref = self._with_entity_hints(self._with_family_hints(unique), hints)[0]
        if "\\" in url and canonical_url(url, prefer_https=False) != url:
            # Recorded where the run summary can see it: enqueue folds the
            # backslash form to slashes (frontier_upsert), so the fold is
            # counted, never silent.
            summary.bump("url_backslash_canonicalized")
            stream.outcome["url_backslash_canonicalized"] = (
                int(stream.outcome.get("url_backslash_canonicalized") or 0) + 1
            )
        if dry_run:
            summary.bump("planned")
            summary.planned_urls.append(
                canonical_url(str(ref.url), prefer_https=False) if "\\" in str(ref.url) else ref.url
            )
            self._emit_progress(summary, event="planned")
            return "admitted"

        verdict = self._admission_verdict(stream, ref, summary=summary)
        if verdict is not None:
            return verdict

        record = self.frontier.repo.enqueue(frontier_upsert(ref, source_id=stream.source_id))
        state = getattr(record, "state", None)
        terminal = state in {"done", "failed"}
        stream.outcome["enqueued"] += 1
        summary.bump("enqueued")
        if terminal:
            summary.bump("already_done" if state == "done" else "already_failed")
            stream.outcome["already_terminal"] = stream.outcome.get("already_terminal", 0) + 1
            self._note_domain_ref(stream, ref)
            return "admitted"
        if state == "queued" and url not in self._admitted_urls:
            self._admitted_urls.add(url)
            self._admission_depth += 1
            domain = str(getattr(record, "domain", None) or domain_for(url))
            self._admission_domain_counts[domain] = self._admission_domain_counts.get(domain, 0) + 1
        stream.outcome["planned"] += 1
        summary.bump("planned")
        # MLT/evidence-shaped discovery is the leading indicator: a ref in the
        # registry's high URL-priority band (admission, course, mlt, medical-lab,
        # paramedical, ...) was found and enqueued. The drain counts the same
        # bands when they are fetched, so "discovered vs fetched" is one pair.
        summary.bump(f"url_priority.discovered.{url_priority_band(url_priority(ref.url))}")
        self._emit_progress(summary, event="planned")
        self._note_domain_ref(stream, ref)
        return "admitted"

    def _resolve_admission_bound(self) -> int | None:
        """The queued-depth bound for this plan (None = unbounded override)."""
        raw = (
            self.admission_max_queued
            if self.admission_max_queued is not None
            else get_fetch_policy().admission_max_queued
        )
        bound = int(raw)
        return bound if bound > 0 else None

    def _per_domain_admission_cap(self) -> int:
        """Reserved queued rows per registrable domain (registry-driven).

        ``web_politeness.crawl.admission_per_domain_cap`` is 125 at the ratified
        bound 1000 / W=8 for round-robin mode. Clamped to the active total
        bound so a small bound is unchanged; 0 total bound means unbounded.

        Under depth-first exhaustion the active domain is the ONLY domain the
        drain works, so effective width W_eff=1 and the W-derived reservation
        ceil(1000/1)=1000 is inert: applying 125 would withhold that domain's
        refs beyond 125 (the defect being fixed). Only the total 1000 depth
        bound applies, so the active domain can exhaust all its due refs; 0
        signals "no per-domain share" here.
        """
        bound = self._admission_bound
        if bound is None or self._domain_exhaustion():
            return 0
        return min(int(get_fetch_policy().admission_per_domain_cap), bound)

    def _queued_depth(self) -> int:
        return int(self.frontier.repo.count_by_state().get("queued", 0))

    def _admission_verdict(
        self, stream: _SourceStream, ref: Any, *, summary: RunSummary
    ) -> str | None:
        """Enforce the total depth bound AND the per-domain admission reservation.

        Both use one canonical rule over the in-memory and Postgres frontier
        repos (``count_queued_by_domain``): a neutral/low ref is admitted only
        while total queued depth < ``admission_max_queued`` AND its registrable
        domain has fewer than ``admission_per_domain_cap`` queued rows. The
        running depth/domain counts seed from one census at plan start and
        increment per newly admitted queued URL, so the common path costs no
        extra query; at the depth bound the census is refreshed authoritatively
        (re-offered pre-existing queued rows can inflate the local counter).
        Without the per-domain share, one bulk source filled all 1000 slots and
        left only 3-4 distinct domains in flight against W=8 (medium-crawl
        batch1/2: peak_running 4/3).

        High-priority refs - combined adapter + registry URL priority above
        zero, the same total the frontier upsert stamps - are admitted over the
        bound; only a NEW admission (no frontier row yet) is counted as
        ``admission_over_cap``, because a re-offered terminal or already-queued
        row adds no queued work. A ref whose row is already terminal is
        admitted too. Every deferral is counted ``deferred_by_cap`` and tagged
        with its reason in ``metadata.admission_deferred_reasons``; the ref
        stays behind its durable enumeration cursor (or is re-offered by a
        non-resumable adapter), never silently dropped.
        """
        bound = self._admission_bound
        if bound is None:
            return None
        url = str(getattr(ref, "url", "") or "")
        # Enqueue stores the canonical form; look the row up under it too.
        existing = self.frontier.repo.get(canonical_url(url, prefer_https=False)) or (
            self.frontier.repo.get(url)
        )
        if existing is not None and getattr(existing, "state", None) in {
            "done",
            "failed",
            "quarantined",
        }:
            return None
        total_priority = int(getattr(ref, "priority", 0) or 0) + url_priority(url)
        if total_priority > 0:
            if existing is None:
                summary.bump("admission_over_cap")
            logger.info(
                "frontier admission over bound for high-priority ref: source=%s queued=%d bound=%d",
                stream.source_id,
                self._admission_depth,
                bound,
            )
            return None
        domain = domain_for(url)
        per_domain = self._per_domain_admission_cap()
        if self._admission_depth >= bound and not self._admission_over_bound:
            # Depth only grows during a plan (the drain runs after it), so one
            # authoritative recount confirms the bound for the rest of the plan.
            self._admission_depth = self._queued_depth()
            self._admission_domain_counts = self.frontier.repo.count_queued_by_domain()
            self._admitted_urls.clear()
            self._admission_over_bound = True
        reason: str | None = None
        if self._admission_depth >= bound:
            reason = "queue_depth_bound"
        elif per_domain > 0 and self._admission_domain_counts.get(domain, 0) >= per_domain:
            reason = "domain_admission_quota"
        if reason is None:
            return None
        summary.bump("deferred_by_cap")
        self._admission_deferred_by_domain[domain] = (
            self._admission_deferred_by_domain.get(domain, 0) + 1
        )
        self._admission_deferred_reasons[reason] = (
            self._admission_deferred_reasons.get(reason, 0) + 1
        )
        stream.outcome["deferred_by_cap"] = int(stream.outcome.get("deferred_by_cap", 0)) + 1
        first = stream.source_id not in self._deferred_streams
        if first:
            self._deferred_streams.append(stream.source_id)
            logger.warning(
                "frontier admission bound reached (queued=%d bound=%d domain=%s "
                "domain_queued=%d domain_cap=%d reason=%s): deferring neutral/low "
                "refs for %s to a later cycle (counted deferred_by_cap)",
                self._admission_depth,
                bound,
                domain,
                self._admission_domain_counts.get(domain, 0),
                per_domain,
                reason,
                stream.source_id,
            )
        return "stop" if stream.resumable else "skip"

    def _note_domain_ref(self, stream: _SourceStream, ref: Any) -> None:
        """Attribute an enqueued ref to the discovered domains it belongs to.

        Only used for adapters without a durable cursor; a resumable source is
        attributed by completed walk instead, so a truncated source is never
        marked planned.
        """
        if stream.resumable:
            return
        for domain in stream.discovered:
            if domain in stream.touched_domains:
                continue
            if _ref_belongs_to_domain(str(getattr(ref, "url", "")), domain):
                stream.touched_domains.append(domain)

    def _enumeration_resume(
        self, source_id: str, seeds: Iterable[str]
    ) -> dict[str, dict[str, Any]]:
        """Saved cursors for seeds whose walk is incomplete (done rows restart).

        A done cursor is not resumed: it belongs to a finished sweep, and the
        domain may be queued again later by the recrawl policy, which must start
        a fresh walk instead of skipping it. The cursor's page/ref totals are
        kept as this turn's baseline so the summary reports the turn's yield,
        not the walk's lifetime total.
        """
        if self.enumeration is None:
            return {}
        resume: dict[str, dict[str, Any]] = {}
        for seed in seeds:
            key = canonical_seed(seed)
            row = self.enumeration.get(source_id, key)
            if row is None or getattr(row, "state", None) == "done":
                continue
            cursor = getattr(row, "cursor", None)
            if isinstance(cursor, dict) and cursor:
                resume[key] = dict(cursor)
                self._resume_baseline[(source_id, key)] = {
                    "pages": int(getattr(row, "pages_read", 0) or 0),
                    "refs": len(cursor.get("yielded") or ()),
                }
        return resume

    def _enumeration_checkpoint(
        self, source_id: str, completed: list[str]
    ) -> Callable[[str, dict[str, Any]], None]:
        """Persist one seed's BFS state; remember the seeds that finished.

        Idempotent by construction: the cursor row is an upsert keyed by
        ``(source_id, seed_url)`` and ``completed`` is a per-run list, so a
        re-walk after a kill cannot duplicate either.
        """

        def save(seed: str, state: dict[str, Any]) -> None:
            if self.enumeration is None:
                return
            done = bool(state.get("done"))
            failure_rows = [
                row for row in (state.get("failures") or {}).values() if isinstance(row, dict)
            ]
            failure_reasons: dict[str, int] = {}
            for row in failure_rows:
                reason = str(row.get("reason") or "unknown")
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            last_error = max(
                failure_rows,
                key=lambda row: int(row.get("attempts") or 0),
                default={},
            ).get("reason")
            key = canonical_seed(str(seed))
            baseline = self._resume_baseline.get((source_id, key), {})
            pages = int(state.get("pages") or 0)
            refs = len(state.get("yielded") or ())
            # A total below the baseline means the adapter discarded the saved
            # cursor (cap change): the walk restarted, so this turn is the walk.
            pages_delta = pages - int(baseline.get("pages", 0))
            if pages_delta < 0:
                pages_delta = pages
            refs_delta = refs - int(baseline.get("refs", 0))
            if refs_delta < 0:
                refs_delta = refs
            # Latest state of this seed in this cycle: the orchestrator marks
            # the admitted domain's outcome from it (a done walk is planned or
            # failed, a partial one stays queued and resumes first, a zero-page
            # failed one follows the retry policy). ``terminal_reason``
            # separates "swept" from "host dead", and the deltas against the
            # resume baseline are the turn's yield for the summary.
            self.cycle_attempts[(source_id, key)] = {
                "done": done,
                "pages": pages,
                "pages_delta": pages_delta,
                "refs": refs,
                "refs_delta": refs_delta,
                "first_error": state.get("first_error"),
                "terminal_reason": state.get("terminal_reason"),
                "last_error": last_error,
                "failure_reasons": failure_reasons,
            }
            self.enumeration.save(
                CrawlEnumerationUpsert(
                    source_id=source_id,
                    seed_url=str(seed),
                    state="done" if done else "in_progress",
                    pages_read=pages,
                    cursor=dict(state),
                )
            )
            if done and seed not in completed:
                completed.append(str(seed))
                logger.info(
                    "enumeration complete: source=%s domain=%s pages=%s yielded=%s",
                    source_id,
                    seed,
                    state.get("pages"),
                    len(state.get("yielded") or ()),
                )

        return save

    def _note_saturation(self, summary: RunSummary) -> None:
        """Make a vacuous scale run visible: a warning, never a failure.

        The ratio is terminal refs over every ref the adapters offered. A high
        value means ``--limit`` mostly replayed the frontier instead of
        exercising current code, so the run cannot be counted as a scale test.
        """
        already_done = summary.counts.get("already_done", 0)
        already_failed = summary.counts.get("already_failed", 0)
        terminal = already_done + already_failed
        planned = summary.counts.get("planned", 0)
        seen = terminal + planned
        if seen == 0:
            return
        threshold = (
            self.saturation_threshold
            if self.saturation_threshold is not None
            else get_fetch_policy().saturation_threshold
        )
        ratio = terminal / seen
        if ratio < threshold:
            return
        summary.metadata["saturated"] = True
        # Keep the ``saturation`` dict shape stable for existing consumers;
        # the scope is an explicit separate key so a plan-candidate warning
        # is never read as "the drain did no work" (batch2 saturated its
        # candidate pool yet fetched 282 effective pages).
        summary.metadata["saturation_scope"] = "plan_candidates"
        summary.metadata["saturation"] = {
            "ratio": round(ratio, 3),
            "threshold": threshold,
            "already_done": already_done,
            "already_failed": already_failed,
            "planned": planned,
        }
        logger.warning(
            "crawl plan saturation: %d of %d seen candidate refs were already terminal "
            "(%.0f%% >= %.0f%%); --limit bought little or no fresh planning work "
            "(drain may still perform fresh fetches)",
            terminal,
            seen,
            ratio * 100.0,
            threshold * 100.0,
        )

    def _with_family_hints(self, refs: list[Any]) -> list[Any]:
        """Carry the discovery anchor's family signal through the frontier.

        A PDF named ``2024-25.pdf`` is evidence when the link said "Annual
        Report" and impossible to classify from the URL alone. The frontier has
        no anchor column, but it already persists ``DocumentRef.metadata["family"]``
        as ``extraction_family`` (migration 0003), so the hint is attached here —
        detection, not invention: the same rule set the planner uses decides it.
        """
        for ref in refs:
            metadata = getattr(ref, "metadata", None)
            if not isinstance(metadata, dict) or metadata.get("family"):
                continue
            anchor = metadata.get("anchor_text")
            if not anchor:
                continue
            family, _score, _signals, _reason = detect_family(
                url=str(getattr(ref, "url", "")),
                anchor_text=str(anchor),
                rules=DEFAULT_RULES,
            )
            if family:
                metadata["family"] = family
        return refs

    def _with_entity_hints(self, refs: list[Any], hints: dict[str, int]) -> list[Any]:
        """Link a discovered document to the institution that owns the seed domain.

        Inventory ingest establishes ``domain -> entity`` from a published
        website. A placement PDF on that domain belongs to that institution; a
        PDF tier cannot tell the planner this, because its text is only readable
        after extraction. The link is *reference* provenance (registry/inventory),
        never an ER guess, and it is only applied when the registrable domain
        matches exactly.
        """
        if not hints:
            return refs
        by_host: dict[str, int] = {}
        for seed, entity_id in hints.items():
            host = _hostname(seed)
            if host:
                by_host[host] = entity_id
        for ref in refs:
            metadata = getattr(ref, "metadata", None)
            if not isinstance(metadata, dict) or metadata.get("entity_id") is not None:
                continue
            entity_id = _match_host(_hostname(str(getattr(ref, "url", ""))), by_host)
            if entity_id is not None:
                metadata["entity_id"] = entity_id
        return refs

    # --------------------------------------------------------------------- drain
    def revive(self, *, summary: RunSummary) -> int:
        """Wake parked rows whose recheck cooldown elapsed, capped per run.

        Failed rows (attempts exhausted) and 404/410-expired rows are both
        parked with a future recheck stamp; both are real work again once it
        passes. Called before planning so ``--limit`` accounting sees the real
        state (a revived row is fresh work again). The cap is registry-driven:
        an unbounded revival would let old failures fill the run and starve
        new discoveries.
        """
        limit = (
            self.revive_max_per_run
            if self.revive_max_per_run is not None
            else get_fetch_policy().revive_max_per_run
        )
        # Generic cadence (ARCH-18): the queue layer revives done rows older
        # than their source's registry cadence. The reader seam is the
        # crawler's own source registry (seeded cadence_days), the same
        # values ingest honours for institution sites.
        cadences: dict[str, float] = {}
        for source_id, source in self.sources_by_id.items():
            cadence = getattr(source, "cadence_days", None)
            if cadence is not None:
                try:
                    cadences[str(source_id)] = float(cadence)
                except (TypeError, ValueError):
                    continue
        revived = self.frontier.revive_due(limit=limit, source_cadence_days=cadences or None)
        if revived:
            summary.bump("revived", revived)
            logger.info("revived %d frontier row(s) after cooldown (cap %s)", revived, limit)
        return revived

    def drain(
        self,
        *,
        summary: RunSummary,
        limit: int | None = None,
        revive: bool = True,
        reserve_share: float = 0.0,
        reserved_source_ids: Iterable[str] = (),
        min_share: int = 1,
    ) -> None:
        """Attempt up to ``limit`` frontier rows.

        ``--limit`` bounds attempts only: discovery already persisted every
        offered ref, so the frontier backlog survives the process.

        Selection follows ``web_politeness.crawl.domain_exhaustion`` (registry,
        owner ruling 2027-01-02): when enabled, ONE active domain is chosen at
        a time in deterministic evidence/source-priority order and ALL of its
        due refs are attempted (or accounted via slow-transfer cooldown,
        quarantine or yield-stop) before opening the next distinct domain.
        Once ``web_politeness.crawl.max_domains_per_run`` distinct domains are
        exhausted, no new domain is admitted and the remaining due census is
        reported honestly. When disabled, claim order rotates one source at a
        time (``list_due(..., min_share=...)``), max-min fair online.

        The unit of parallelism is the registrable DOMAIN, because politeness
        is: robots rules, the token bucket and Crawl-delay all key on it. At
        most one fetch per domain is in flight; under exhaustion that makes
        the active width 1 (one college completely, 1 rps/domain), while
        round-robin mode fills ``crawl_concurrency`` distinct domains. A row
        is claimed (``in_progress``, committed) before its fetch starts, and
        outcomes are applied on this thread in submission order, so frontier
        state and the summary counts do not depend on which host answers first.

        Memory is bounded by the fetch width, not the backlog: the frontier is
        listed one fixed page at a time and every listed row is claimed before
        the next page (the claim is the cursor), the pending buffer never
        exceeds one page, and workers put bodies in the snapshot store so the
        ordered-application buffer holds metadata + sha256 only - a submit
        window of ``submit_window_multiple`` fetches per worker (registry),
        never a body per fetch.
        """
        self._init_defined_counters(summary)
        # Failed rows are parked with a recheck stamp, not buried: wake the ones
        # whose cooldown elapsed before claiming work this run. The orchestration
        # path already revived before planning and passes revive=False.
        if revive:
            self.revive(summary=summary)
        # A crash between claim and outcome leaves its row in_progress. Lease
        # semantics (ARCH-18): only claims untouched past the registry lease
        # are residue and requeued here; a fresh claim may belong to a live
        # concurrent drain and is never stolen.
        recovered = self.frontier.recover_in_progress()
        if recovered:
            summary.bump("recovered_in_progress", recovered)
            logger.warning(
                "requeued %d in-progress frontier row(s) left by a crashed crawl", recovered
            )
        # The queue the budget was derived from, read before anything is
        # claimed: a drain's budget is the due backlog at cycle start, so
        # attempted vs budget vs what discovery added is visible in the summary.
        at = utc()
        counts_at_start = self.frontier.repo.count_by_state()
        due_at_start = sum(self.frontier.repo.count_due_by_source(at).values())
        # Reserved share: a flooded frontier (bulk regulators with thousands of
        # zero-priority rows) must not bury the institution source that
        # discovery just targeted. Within a bounded run, this many slots are
        # filled from the reserved sources first; unclaimed reserve falls back
        # to the general queue so a run is never wasted when they have no work.
        reserved = {str(value) for value in reserved_source_ids if value}
        reserve_target = (
            min(limit, int(math.ceil(limit * reserve_share)))
            if limit is not None and reserve_share > 0 and reserved
            else 0
        )
        reserved_done = 0
        processed = 0
        attempted_by_source: dict[str, int] = {}
        domains_attempted: set[str] = set()
        peak_submitted = 0
        self._running_fetches = 0
        self._peak_fetches = 0
        with self._fetch_completed_lock:
            self._fetch_completed_count = 0
        self._cycle_transport_failures = {}
        self._slow_transfer_aborts = {}
        self._parked_domains = set()
        self._stopped_domains = set()
        self._source_failures = {}
        exhaustion = self._domain_exhaustion()
        domain_cap = self._max_domains_per_run()
        exhausted_domains: list[str] = []
        cooldown_domains: set[str] = set()
        domain_completion: dict[str, dict[str, Any]] = {}
        # Domains given up on this cycle (exhausted, quarantine, yield stop,
        # slow-transfer cooldown): excluded from every later page and census.
        excluded_domains: set[str] = set(self._stopped_domains)
        active_domain: str | None = None
        active_domain_deferred_by_cap = 0

        def _choose_active_domain() -> DomainCensus | None:
            """Next due domain by deterministic evidence/source priority.

            Skips (and visibly accounts) quarantined and yield-stopped domains
            so the drain cannot spin on rows it refuses; the total-domain cap
            stops admission once that many distinct domains are exhausted.
            """
            if len(exhausted_domains) >= domain_cap:
                return None
            for census in self.select_due_domains(
                exclude_domains=excluded_domains, exclude_source_ids=self._stopped_sources
            ):
                domain = census.domain
                if self.frontier._quarantined(domain):
                    summary.bump("quarantined")
                    excluded_domains.add(domain)
                    continue
                if self.frontier.should_stop(domain):
                    summary.bump("yield_stopped")
                    excluded_domains.add(domain)
                    continue
                return census
            return None

        workers = self._crawl_concurrency()
        # The ordered-application buffer is a multiple of the width: bodies
        # are disk-backed by workers (store.put), so a retained attempt is
        # metadata + sha256 (see _CompletedFetch) and a slow head cannot pin
        # bodies behind it (drained13af was OOM-killed at a 9.5 GiB peak
        # retaining bodies in this buffer). The multiple is registry data
        # (web_politeness.crawl.submit_window_multiple, decision record in
        # config/acquire.yaml); application order is unchanged.
        submit_multiple = self._submit_window_multiple()
        backlog = workers * submit_multiple
        # Bounded listing page: the claim is the cursor (claimed rows leave the
        # due set) and busy/excluded domains are filtered in the query, so no
        # rows are buffered just to be skipped, and the whole due backlog is
        # never materialised.
        page = max(CRAWL_PAGE_MIN, workers * CRAWL_PAGE_PER_WORKER)
        pending: deque[Any] = deque()
        pending_urls: set[str] = set()
        attempts: deque[_Attempt] = deque()
        busy_domains: set[str] = set()
        # Exclusion set that already produced an empty page. Exclusions only
        # grow between two claims, and a query over a superset cannot find rows
        # the smaller one missed, so re-listing while the set is unchanged is
        # pure round trips (a one-domain backlog would do one per fetch). The
        # cache is dropped when the set shrinks below it (a domain is freed with
        # nothing pending for it); a row that becomes due meanwhile is listed at
        # the next refill, at most one page of fetches later.
        empty_at: frozenset[str] | None = None
        listed_any = False
        abort: NetworkUnavailable | None = None

        def _finish_active_domain() -> bool:
            """Retire the active domain once all of its due refs are accounted.

            "Accounted" means attempted, parked on slow-transfer cooldown,
            quarantined, yield-stopped or deferred by the admission depth
            bound (never silently dropped). Moving on requires no in-flight
            fetch and no buffered or due row for this domain.
            """
            nonlocal active_domain, active_domain_deferred_by_cap
            if not exhaustion or active_domain is None:
                return False
            if abort is not None or (limit is not None and processed >= limit):
                return False
            remaining = self.frontier.repo.due_domain_census(
                utc(),
                exclude_domains={*excluded_domains, *busy_domains},
                exclude_source_ids=self._stopped_sources,
            )
            has_active = any(census.domain == active_domain for census in remaining)
            has_pending = any(item.domain == active_domain for item in pending)
            if has_active or has_pending or active_domain in busy_domains:
                return False
            comp = domain_completion[active_domain]
            comp["status"] = (
                "stopped"
                if active_domain in self._stopped_domains
                else "cooldown"
                if active_domain in cooldown_domains
                else "quarantined"
                if self.frontier._quarantined(active_domain)
                else "exhausted"
            )
            comp["deferred_by_cap"] = active_domain_deferred_by_cap
            exhausted_domains.append(active_domain)
            excluded_domains.add(active_domain)
            summary.bump("domain_exhaustion")
            logger.info(
                "domain exhausted (%d/%d): domain=%s due=%d attempted=%d stored=%d "
                "failed=%d cooldown=%d deferred_by_cap=%d",
                len(exhausted_domains),
                domain_cap,
                active_domain,
                comp["due"],
                comp["attempted"],
                comp["stored"],
                comp["failed"],
                comp["cooldown"],
                comp["deferred_by_cap"],
            )
            active_domain = None
            active_domain_deferred_by_cap = 0
            pending.clear()
            pending_urls.clear()
            return True

        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fmd-crawl")
        try:
            while True:
                if exhaustion and active_domain is None:
                    if abort is not None or (limit is not None and processed >= limit):
                        break
                    census = _choose_active_domain()
                    if census is None:
                        if processed == 0 and not listed_any:
                            summary.bump("no_due")
                            listed_any = True
                        break
                    active_domain = census.domain
                    active_domain_deferred_by_cap = self._admission_deferred_by_domain.get(
                        active_domain, 0
                    )
                    domain_completion[active_domain] = {
                        "due": census.due,
                        "attempted": 0,
                        "stored": 0,
                        "failed": 0,
                        "cooldown": 0,
                        "deferred_by_cap": active_domain_deferred_by_cap,
                        "status": "active",
                    }
                    empty_at = None
                    pending.clear()
                    pending_urls.clear()
                while (
                    abort is None
                    and len(attempts) < backlog
                    and (limit is None or processed + len(attempts) < limit)
                ):
                    if exhaustion and active_domain in busy_domains:
                        # One active domain, one in-flight fetch per domain:
                        # politeness forbids submitting a second row now.
                        break
                    if excluded_domains:
                        # Rows buffered before a domain was parked (slow-transfer
                        # cooldown, quarantine, yield stop) must not be claimed;
                        # drop them from the pending deque AND its URL set so
                        # they can be re-listed once the domain is eligible.
                        kept: deque[Any] = deque()
                        while pending:
                            item = pending.popleft()
                            if item.domain in excluded_domains:
                                pending_urls.discard(item.url)
                            else:
                                kept.append(item)
                        pending = kept
                    record = self._take_dispatchable(pending, busy_domains)
                    if record is None:
                        if len(pending) >= page:
                            # Every buffered row waits on a busy domain: a
                            # fetch must finish before another page is useful.
                            break
                        exclusions = frozenset(
                            {*busy_domains, *excluded_domains, *self._stopped_sources}
                        )
                        if empty_at is not None and exclusions >= empty_at:
                            break
                        fresh = self._list_more(
                            busy=busy_domains,
                            excluded=excluded_domains,
                            reserved=reserved,
                            reserved_done=reserved_done,
                            reserve_target=reserve_target,
                            min_share=min_share,
                            room=page - len(pending),
                            domain=active_domain if exhaustion else None,
                        )
                        if not fresh:
                            empty_at = exclusions
                            break
                        empty_at = None
                        listed_any = True
                        added = False
                        for item in fresh:
                            if item.url in pending_urls:
                                continue
                            pending_urls.add(item.url)
                            pending.append(item)
                            added = True
                        if not added:
                            # A repo that ignores the exclusions cannot make
                            # the drain spin on the same rows forever.
                            break
                        continue
                    pending_urls.discard(record.url)
                    source_id = str(getattr(record, "source_id", None) or "")
                    if source_id in self._stopped_sources:
                        continue
                    if self.frontier._quarantined(record.domain):
                        summary.bump("quarantined")
                        excluded_domains.add(record.domain)
                        continue
                    if self.frontier.should_stop(record.domain):
                        summary.bump("yield_stopped")
                        excluded_domains.add(record.domain)
                        continue
                    # Durable claim BEFORE the fetch: a crash from here on
                    # leaves in_progress rows the next drain requeues, never a
                    # row fetched twice because nobody remembered it started.
                    self._claim(record)
                    try:
                        request = self._request_for(record)
                    except Exception as exc:  # malformed persisted request shape
                        self._abstain_attempt(record, exc, summary=summary)
                        processed += 1
                        self._emit_progress(summary, event="drained")
                        continue
                    self._note_request(summary, request)
                    attempts.append(
                        _Attempt(
                            record=record,
                            request=request,
                            source_id=source_id,
                            future=executor.submit(self._fetch_probed, request),
                        )
                    )
                    busy_domains.add(record.domain)
                    domains_attempted.add(record.domain)
                    peak_submitted = max(peak_submitted, len(attempts))
                    summary.bump(f"url_priority.{url_priority_band(url_priority(record.url))}")
                    if source_id in reserved and reserved_done < reserve_target:
                        reserved_done += 1
                if not attempts:
                    if _finish_active_domain():
                        continue
                    if processed == 0 and not listed_any:
                        summary.bump("no_due")
                    break
                # Apply in submission order, never completion order: counters,
                # dedupe memory and frontier state must not depend on timing.
                attempt = attempts.popleft()
                busy_domains.discard(attempt.record.domain)
                counts_before = dict(summary.counts)
                try:
                    completed = attempt.future.result()
                except NetworkUnavailable as exc:
                    self._abort_attempt(
                        attempt.record, exc, summary=summary, source_id=attempt.source_id
                    )
                    if abort is None:
                        abort = exc
                except Exception as exc:  # transport/trap: an abstention with a reason
                    self._abstain_attempt(attempt.record, exc, summary=summary)
                else:
                    self._apply(
                        attempt.record,
                        completed.result,
                        summary=summary,
                        source_id=attempt.source_id,
                        body_sha256=completed.sha256,
                    )
                if self._parked_domains - excluded_domains:
                    # Slow-transfer convergence parked this domain's queue;
                    # exclude it from every later page and census in this drain.
                    newly_parked = self._parked_domains - excluded_domains
                    excluded_domains.update(newly_parked)
                    cooldown_domains.update(newly_parked)
                    self._parked_domains.clear()
                if self._stopped_domains - excluded_domains:
                    # A domain that exhausted its failure budget is parked for
                    # this drain; other domains of the same source still drain.
                    excluded_domains.update(self._stopped_domains)
                if exhaustion and active_domain is not None:
                    comp = domain_completion[active_domain]
                    comp["attempted"] += 1
                    comp["stored"] += (
                        summary.counts.get("stored", 0) - counts_before.get("stored", 0)
                    ) + (
                        summary.counts.get("not_modified", 0) - counts_before.get("not_modified", 0)
                    )
                    # The three failure outcomes of one attempt are mutually
                    # exclusive in _apply_outcome / _abstain_attempt: terminal
                    # `rejected`, policy/transport-exception `abstained`, and
                    # `failed` (transport/HTTP error, bumped at frontier.fail).
                    comp["failed"] += (
                        (summary.counts.get("failed", 0) - counts_before.get("failed", 0))
                        + (summary.counts.get("abstained", 0) - counts_before.get("abstained", 0))
                        + (summary.counts.get("rejected", 0) - counts_before.get("rejected", 0))
                    )
                    comp["cooldown"] += summary.counts.get(
                        "domain_slow_transfer_cooldown", 0
                    ) - counts_before.get("domain_slow_transfer_cooldown", 0)
                processed += 1
                attempted_by_source[attempt.source_id] = (
                    attempted_by_source.get(attempt.source_id, 0) + 1
                )
                self._emit_progress(summary, event="drained")
                _finish_active_domain()
        finally:
            executor.shutdown(wait=True)
        if abort is not None:
            # Every other in-flight fetch was still applied above (no work is
            # lost), then the first outage reason stops the stage.
            raise abort
        # A measured zero is recorded explicitly: the stage summary's
        # `attempted` is what the real-work gate bounds, so an empty frontier
        # must read 0, never UNKNOWN.
        summary.bump("attempted", processed)
        # Enqueued vs attempted vs deferred, per source: the plan outcome
        # carries enqueued, this record carries the attempts, and the due
        # backlog left in the frontier is what the next cycle will attempt.
        deferred = self.frontier.repo.count_due_by_source(utc())
        counts_after = self.frontier.repo.count_by_state()
        # The budget is what bounded this drain (None = unbounded): a drain
        # derives it from the due backlog, so recording it next to the queue
        # sizes and the attempts makes the choice auditable per cycle.
        summary.metadata["drain"] = {
            "budget": limit,
            "queued_at_start": int(counts_at_start.get("queued", 0)),
            "due_at_start": due_at_start,
            "attempted": processed,
            "done_at_start": int(counts_at_start.get("done", 0)),
            "done_after": int(counts_after.get("done", 0)),
            "attempted_by_source": dict(sorted(attempted_by_source.items())),
            "deferred_by_source": dict(sorted(deferred.items())),
            # Politeness is per domain, so the effective width is
            # min(max_in_flight, distinct domains attempted). Recording both
            # makes the concurrency choice auditable per cycle.
            "concurrency": {
                "max_in_flight": workers,
                "distinct_domains": len(domains_attempted),
                "peak_submitted": peak_submitted,
                "peak_running": self._peak_fetches,
                "submit_window": backlog,
                "submit_window_multiple": submit_multiple,
            },
        }
        remaining_census = self.select_due_domains(
            exclude_domains=excluded_domains, exclude_source_ids=self._stopped_sources
        )
        if exhaustion and active_domain is not None:
            # The active domain was stopped by --limit (or an abort) with due
            # refs still queued: report them honestly, never as exhausted.
            active_domain_deferred_by_cap += next(
                (census.due for census in remaining_census if census.domain == active_domain), 0
            )
            if active_domain in domain_completion:
                domain_completion[active_domain]["deferred_by_cap"] = active_domain_deferred_by_cap
        summary.metadata["domain_exhaustion"] = {
            "enabled": exhaustion,
            "active_domain": active_domain,
            "domains_exhausted": len(exhausted_domains),
            "domains_remaining": len(remaining_census),
            "domain_cap": domain_cap if exhaustion else None,
            "active_domain_deferred_by_cap": active_domain_deferred_by_cap,
            "exhausted_domains": list(exhausted_domains),
            "domains_remaining_by_domain": {
                census.domain: census.due for census in remaining_census
            },
            "per_domain": dict(domain_completion),
        }
        self._record_network_verdict(summary, attempted=processed)
        for outcome in summary.sources:
            source_id = str(outcome.get("source_id", ""))
            outcome["attempted"] = attempted_by_source.get(source_id, 0)
            outcome["deferred"] = deferred.get(source_id, 0)
        claimed = {
            band: summary.counts.get(f"url_priority.{band}", 0)
            for band in ("high", "neutral", "low")
        }
        if any(claimed.values()):
            logger.info(
                "claimed refs by URL priority: high=%d neutral=%d low=%d",
                claimed["high"],
                claimed["neutral"],
                claimed["low"],
            )

    def _domain_exhaustion(self) -> bool:
        """Depth-first single-domain exhaustion (registry-driven)."""
        if self.domain_exhaustion is not None:
            return bool(self.domain_exhaustion)
        return bool(get_fetch_policy().domain_exhaustion)

    def _max_domains_per_run(self) -> int:
        """Total distinct domains one run may exhaust (registry-driven cap)."""
        if self.max_domains_per_run is not None:
            return max(1, int(self.max_domains_per_run))
        return max(1, int(get_fetch_policy().max_domains_per_run))

    def _domain_order_key(
        self, census: DomainCensus, source_rank: Mapping[str, int]
    ) -> tuple[int, int, int, int, str]:
        """Deterministic domain order: evidence priority, source priority, richness.

        ``max_priority`` is the highest registry URL-priority band on any due
        ref of the domain (admission/fee/mlt/... first); ``source_rank`` is the
        registry order of the best-ranked source with due work on the domain;
        ``sum_priority`` and ``due`` break ties by total evidence richness; the
        domain name makes the order total. No wall-clock or DB row order leaks
        into selection.
        """
        unknown_rank = len(source_rank)
        rank = min(
            (source_rank.get(s, unknown_rank) for s in census.source_ids), default=unknown_rank
        )
        return (-census.max_priority, rank, -census.sum_priority, -census.due, census.domain)

    def select_due_domains(
        self,
        *,
        at: datetime | None = None,
        exclude_domains: Iterable[str] = (),
        exclude_source_ids: Iterable[str] = (),
    ) -> list[DomainCensus]:
        """Due domains in deterministic evidence/source-priority order.

        The one domain-selection input for the depth-first drain: census from
        the frontier repo, ranked by :meth:`_domain_order_key`. Postgres and
        in-memory repos return identical census rows, so selection has parity.
        """
        source_rank = {
            str(getattr(source, "id", "")): rank
            for rank, source in enumerate(self.sources_by_id.values())
        }
        census = self.frontier.repo.due_domain_census(
            at or utc(),
            exclude_domains=exclude_domains,
            exclude_source_ids=exclude_source_ids,
        )
        return sorted(census, key=lambda item: self._domain_order_key(item, source_rank))

    def _crawl_concurrency(self) -> int:
        """Fetch width across distinct domains (registry-driven cap)."""
        if self.crawl_concurrency is not None:
            return max(1, int(self.crawl_concurrency))
        return max(1, int(get_fetch_policy().crawl_max_in_flight))

    def _submit_window_multiple(self) -> int:
        """Ordered-application buffer width per worker (registry-driven)."""
        if self.submit_window_multiple is not None:
            return max(1, int(self.submit_window_multiple))
        return max(1, int(get_fetch_policy().crawl_submit_window_multiple))

    @staticmethod
    def _take_dispatchable(pending: deque[Any], busy: set[str]) -> Any | None:
        """First listed row whose domain has no fetch in flight.

        Order of the remaining rows is preserved, so claim order stays the
        frontier's priority order within a domain and across domains.
        """
        for index, record in enumerate(pending):
            if record.domain in busy:
                continue
            del pending[index]
            return record
        return None

    def _list_more(
        self,
        *,
        busy: set[str],
        excluded: set[str],
        reserved: set[str],
        reserved_done: int,
        reserve_target: int,
        min_share: int,
        room: int,
        domain: str | None = None,
    ) -> list[Any]:
        """List the next bounded page of dispatchable frontier rows.

        The durable claim is the cursor: every listed row is claimed before the
        next page is read, so it leaves the due set and can never be listed
        twice. ``busy`` (one fetch per domain) and ``excluded`` (quarantined or
        yield-stopped domains) are filtered in the query itself, so a page never
        carries rows the caller would have to buffer and skip - the reason the
        page size is fixed instead of growing with the number of known rows.

        The reserved-share query runs first (a flooded frontier must not bury
        the institution source) and the general query fills the rest. ``domain``
        restricts the page to the one active domain under depth-first
        exhaustion.
        """
        if room <= 0:
            return []
        domains = {*busy, *excluded}
        batch: list[Any] = []
        if reserved and reserved_done < reserve_target:
            batch.extend(
                self.frontier.repo.list_due(
                    utc(),
                    min(room, reserve_target - reserved_done),
                    source_ids=reserved,
                    min_share=min_share,
                    exclude_domains=domains,
                    exclude_source_ids=self._stopped_sources,
                    domain=domain,
                )
            )
        remaining = room - len(batch)
        if remaining > 0:
            batch.extend(
                self.frontier.repo.list_due(
                    utc(),
                    remaining,
                    min_share=min_share,
                    exclude_domains=domains,
                    exclude_source_ids=self._stopped_sources,
                    domain=domain,
                )
            )
        fresh: list[Any] = []
        seen: set[str] = set()
        for record in batch:
            if record.url in seen:
                continue
            seen.add(record.url)
            fresh.append(record)
        return fresh

    def _record_network_verdict(self, summary: RunSummary, *, attempted: int) -> None:
        """Surface a dead link without making a flaky one abort the stage.

        A per-URL failure that is retryable is a recorded outcome (the frontier
        keeps the row's retry state), so it never fails the stage. But when
        *every* attempt in the cycle failed with an outage kind (DNS, connect
        timeout, connection error, unreachable), the run must not look like an
        ordinary empty drain: it is recorded as a distinct ``network_unavailable``
        warning. The hard abort stays with the outage breaker
        (:class:`fmd.net.policy.NetworkGuard`), which raises
        ``NetworkUnavailable`` only after its registry budget; a single slow
        host is per-host backoff, exactly as in the fetch policy.
        """
        transport_failed = sum(self._cycle_transport_failures.values())
        if attempted == 0 or transport_failed != attempted:
            return
        reasons = dict(sorted(self._cycle_transport_failures.items()))
        entry = {
            "outcome": "warning",
            "reason": "network_unavailable",
            "attempted": attempted,
            "reasons": reasons,
        }
        summary.bump("network_unavailable")
        summary.metadata["network_unavailable"] = dict(entry)
        summary.metadata.setdefault("warnings", []).append(entry)
        logger.warning(
            "every attempted fetch failed for network reasons (%d/%d: %s); "
            "rows deferred for retry, not aborting",
            transport_failed,
            attempted,
            ", ".join(f"{kind}×{count}" for kind, count in reasons.items()),
        )

    def _process(self, record: Any, *, summary: RunSummary, source_id: str) -> None:
        """Serial one-row path (direct callers and single-row tests).

        ``drain`` runs the same claim/fetch/apply steps through its worker
        pool; keeping this method means one row can still be exercised
        without a scheduler.
        """
        self._claim(record)
        try:
            result = self._fetch(record, summary=summary)
        except NetworkUnavailable as exc:
            self._abort_attempt(record, exc, summary=summary, source_id=source_id)
            raise
        except Exception as exc:  # transport/trap: an abstention with a reason
            self._abstain_attempt(record, exc, summary=summary)
            return
        self._apply(record, result, summary=summary, source_id=source_id)

    def _claim(self, record: Any) -> None:
        """Durable claim: ``in_progress`` is committed before any fetch.

        ``drain`` requeues leftover in-progress rows on its next start, so the
        marker is both a double-fetch guard and the crash-recovery record.
        """
        self.frontier.repo.set_state(record.url, "in_progress")

    @staticmethod
    def _note_request(summary: RunSummary, request: FetchRequest) -> None:
        methods = summary.metadata.setdefault("request_methods", {})
        methods[request.method] = methods.get(request.method, 0) + 1

    def _abstain_attempt(self, record: Any, exc: Exception, *, summary: RunSummary) -> None:
        reason = getattr(exc, "reason", None) or type(exc).__name__
        summary.bump("abstained")
        summary.outcomes.append({"url": record.url, "outcome": "abstained", "reason": str(reason)})
        self.frontier.fail(record.url)

    def _abort_attempt(
        self, record: Any, exc: NetworkUnavailable, *, summary: RunSummary, source_id: str
    ) -> None:
        # The guard's outage budget is exhausted: requeue this ref and stop
        # the stage with the honest reason (invariant 11: no degraded mode).
        reason = str(getattr(exc, "reason", None) or "network_unavailable")
        self.frontier.fail(record.url)
        summary.bump("network_aborted")
        summary.fail("crawl.network", reason, url=record.url, source_id=source_id or None)

    def _apply(
        self,
        record: Any,
        result: FetchResult,
        *,
        summary: RunSummary,
        source_id: str,
        body_sha256: str | None = None,
    ) -> None:
        """Time one apply, then dispatch it (D6 timing covers every branch).

        ``body_sha256`` is the worker's disk-backed body store key (drain
        path): the body itself is rehydrated by :meth:`_handle_ok` only
        when this outcome is applied, one body at a time.
        """
        started = time.perf_counter()
        outcomes_before = len(summary.outcomes)
        counts_before = dict(summary.counts)
        try:
            self._apply_outcome(
                record,
                result,
                summary=summary,
                source_id=source_id,
                body_sha256=body_sha256,
            )
        finally:
            self._record_apply_duration(
                summary,
                record,
                started=started,
                outcomes_before=outcomes_before,
                counts_before=counts_before,
            )

    def _apply_outcome(
        self,
        record: Any,
        result: FetchResult,
        *,
        summary: RunSummary,
        source_id: str,
        body_sha256: str | None = None,
    ) -> None:
        domain = str(getattr(record, "domain", None) or domain_for(record.url))
        if result.not_modified or result.ok:
            # A real answer proves the host is not stuck on slow transfers.
            self._slow_transfer_aborts.pop(domain, None)
        if result.not_modified:
            self._handle_not_modified(record, result, summary=summary)
            return
        if result.ok:
            self._handle_ok(
                record, result, summary=summary, source_id=source_id, body_sha256=body_sha256
            )
            return
        if result.terminal:
            role = self._role(
                record,
                content_type=_header(result, "content-type"),
                source_id=source_id,
                summary=summary,
            )
            self._upsert_document(
                record,
                result,
                status=result.status,
                summary=summary,
                source_id=source_id,
                role=role,
            )
            # A 404/410 is terminal: expire the row with a future re-check
            # stamp and no yield credit. ``plan()`` will not re-enqueue it.
            self.frontier.expire(record.url, tier=result.fetcher_tier)
            summary.bump("rejected")
            summary.outcomes.append(
                {"url": record.url, "outcome": "rejected", "reason": f"http_{result.status}"}
            )
            return

        reason = result.error or f"http_{result.status}"
        if result.status == 0 and reason == "robots_disallowed":
            # An explicit robots Disallow is a policy block (invariant 9); an
            # unreachable robots.txt (DNS/TLS/timeout) is an abstention. They
            # must not share one reason: the first is the site saying no, the
            # second is us failing to read it.
            unreachable = getattr(result.robots, "reason", None) == CASE_UNREACHABLE_DISALLOW
            robots_reason = "unreachable_disallow" if unreachable else "blocked_by_robots"
            summary.bump("abstained")
            summary.bump(robots_reason)
            entry: dict[str, Any] = {
                "url": record.url,
                "outcome": "abstained",
                "reason": robots_reason,
            }
            if source_id:
                entry["source_id"] = source_id
            checked_at = getattr(result.robots, "checked_at", None)
            if checked_at is not None:
                entry["robots_checked_at"] = checked_at.isoformat()
            summary.outcomes.append(entry)
            self._note_robots_source(summary, source_id, unreachable=unreachable)
            # Persisted refusal surface, exactly like the terminal-404 path:
            # the document row carries robots_decision + the decision-time
            # checked_at (see _upsert_document), so a refusal is auditable
            # after the run instead of living only in counters/outcomes.
            # No new table, no parallel frontier reason column.
            role = self._role(
                record,
                content_type=_header(result, "content-type"),
                source_id=source_id,
                summary=summary,
            )
            self._upsert_document(
                record, result, status=0, summary=summary, source_id=source_id, role=role
            )
            if unreachable:
                # Transient (403/5xx/transport): unchanged handling - the
                # frontier's normal short backoff, retried on a later run.
                self.frontier.fail(record.url)
            else:
                # Policy block: park until the robots decision itself is
                # rechecked (fetched_at + ROBOTS_TTL, the domain_politeness
                # TTL), not the frontier's 60-120 s generic backoff.
                self.frontier.fail(record.url, retry_after=self._robots_recheck_after(checked_at))
            return
        # A timed-out ref gets a registry-sized cooldown so a single long run
        # cannot re-queue it every 60 s and spend ~40 s on each retry.
        kind = error_fault_kind(result.error)
        self._consider_slow_transfer_park(
            record, domain=domain, kind=kind, summary=summary, source_id=source_id
        )
        is_timeout = kind in TIMEOUT_FAULT_KINDS
        retryable = failure_is_retryable(status=result.status, error=result.error)
        retry_after = get_fetch_policy().timeout_requeue_s if is_timeout else None
        updated = self.frontier.fail(
            record.url,
            blocked=result.blocked or result.quarantined,
            retry_after=retry_after,
        )
        state = getattr(updated, "state", None)
        if is_timeout:
            # Only an actual requeue is "deferred"; a row parked for
            # failed_recheck_days is off the queue and must not be counted as if
            # the next run would retry it in 30 minutes.
            if state == "failed":
                summary.bump("parked_timeout")
            elif state == "queued":
                summary.bump("timeout_deferred")
        summary.bump("failed")
        summary.bump(f"fetch_failed.{kind or f'http_{result.status}'}")
        self._note_source_failure(source_id, domain)
        entry = {
            "url": record.url,
            "outcome": "failed",
            "reason": reason,
            "retry_state": state,
        }
        summary.outcomes.append(entry)
        if retryable:
            # The row kept its retry_state/backoff: this is a recorded
            # outcome, not a stage failure. A flaky link must not abort an
            # autonomous run; only the outage breaker may, after its budget.
            if result.status == 0 and kind in OUTAGE_KINDS:
                self._cycle_transport_failures[kind] = (
                    self._cycle_transport_failures.get(kind, 0) + 1
                )
            return
        summary.fail("crawl.fetch", reason, url=record.url, source_id=source_id or None)

    def _consider_slow_transfer_park(
        self,
        record: Any,
        *,
        domain: str,
        kind: str | None,
        summary: RunSummary,
        source_id: str,
    ) -> None:
        """Converge on one source-side slow drip in one drain, visibly.

        ``transfer_timeout`` is the coded rate-projection / hard-deadline abort
        issued when a host cannot sustain the bytes its own content-length
        needs inside the registry transfer deadline. Replaying the same giant
        PDFs every cycle without resolving them leaves one domain occupying
        ~98% of the completion span and pins the critical path at 1 rps/domain.
        After ``slow_transfer_domain_aborts`` consecutive aborts on one domain,
        that domain's remaining earlier-due queued refs are stamped
        ``next_allowed_at = now + timeout_requeue_s`` with the explicit reason
        ``domain_slow_transfer_cooldown``; they remain ``queued`` and become
        due again when the cooldown elapses (never dropped or excluded to save
        compute). Any non-timeout outcome resets the streak so a transient
        slow file cannot park a healthy domain.
        """
        threshold = get_fetch_policy().slow_transfer_domain_aborts
        if kind != "transfer_timeout":
            self._slow_transfer_aborts.pop(domain, None)
            return
        count = self._slow_transfer_aborts.get(domain, 0) + 1
        self._slow_transfer_aborts[domain] = count
        if count < threshold:
            return
        cooldown_s = get_fetch_policy().timeout_requeue_s
        until = self.frontier.clock.now() + timedelta(seconds=cooldown_s)
        parked = self.frontier.park_domain_queued(domain, until)
        reason = "domain_slow_transfer_cooldown"
        summary.bump(reason, parked)
        entry = {
            "domain": domain,
            "reason": reason,
            "aborts": count,
            "parked_refs": parked,
            "cooldown_s": cooldown_s,
            "until": until.isoformat(),
            "source_id": source_id or None,
        }
        parks = summary.metadata.setdefault("slow_transfer_cooldown", [])
        parks.append(entry)
        summary.outcomes.append({"url": record.url, "outcome": reason, **entry})
        self._parked_domains.add(domain)
        self._slow_transfer_aborts.pop(domain, None)
        logger.warning(
            "slow-transfer convergence: parked %d queued ref(s) for %s until %s "
            "after %d consecutive transfer_timeout aborts (reason=%s)",
            parked,
            domain,
            until.isoformat(),
            count,
            reason,
        )

    def _record_apply_duration(
        self,
        summary: RunSummary,
        record: Any,
        *,
        started: float,
        outcomes_before: int,
        counts_before: dict[str, int] | None = None,
    ) -> None:
        """Per-attempt apply cost (D6): structured metadata for every branch.

        Apply (dedupe, snapshot, plan) runs on the applying thread behind
        ordered application, so a slow apply is invisible in fetch timings.
        The INFO log line alone is NOT the record (the CLI installs no
        basicConfig, so INFO is suppressed live): the durable surface is
        ``metadata.crawl_apply`` — a bounded detail list keyed by URL with
        ``apply_ms`` + outcome kind, tallying exact ``by_kind`` totals even
        when detail is dropped, like every other bounded list. Stored
        fetches append no outcome, so their kind is inferred from the
        counter delta this apply caused; the dedupe copy in
        ``metadata.dedupe`` is merged here, AFTER timing, because
        ``_handle_ok`` copies the dedupe entry before the apply finishes
        (a copy-before-mutation gap left it without ``apply_ms``).
        """
        apply_ms = round((time.perf_counter() - started) * 1000.0, 3)
        url = str(getattr(record, "url", "") or "")
        kind: str | None = None
        reason: str | None = None
        for outcome in reversed(summary.outcomes[outcomes_before:]):
            if isinstance(outcome, dict) and outcome.get("url") == url:
                outcome["apply_ms"] = apply_ms
                kind = str(outcome.get("outcome") or "") or None
                reason = str(outcome.get("reason") or "") or None
                break
        dedupe_log = summary.metadata.get("dedupe")
        if isinstance(dedupe_log, list):
            for entry in reversed(dedupe_log):
                if isinstance(entry, dict) and entry.get("url") == url:
                    entry["apply_ms"] = apply_ms
                    break
        if kind is None and counts_before is not None:
            for candidate in (
                "stored",
                "not_modified",
                "deduped",
                "rejected",
                "abstained",
                "failed",
            ):
                if summary.counts.get(candidate, 0) > counts_before.get(candidate, 0):
                    kind = candidate
                    break
        if reason is None and counts_before is not None and kind == "failed":
            for key in sorted(summary.counts):
                if key.startswith("fetch_failed.") and summary.counts[key] > counts_before.get(
                    key, 0
                ):
                    reason = key.removeprefix("fetch_failed.")
                    break
        apply_entry: dict[str, Any] = {
            "url": url,
            "outcome": kind or "applied",
            "apply_ms": apply_ms,
        }
        if reason:
            apply_entry["reason"] = reason
        apply_log = summary.metadata.get("crawl_apply")
        if not isinstance(apply_log, BoundedDetailList):
            apply_log = BoundedDetailList(MAX_RETAINED_OUTCOMES)
            summary.metadata["crawl_apply"] = apply_log
        apply_log.append(apply_entry)
        logger.info("crawl apply url=%s apply_ms=%.3f", url, apply_ms)

    def _emit_fetch_completed(
        self, request: FetchRequest, result: FetchResult | None, elapsed_ms: float
    ) -> None:
        """Stage progress at fetch COMPLETION (worker thread), not only at apply.

        Ordered application can hold a completed fetch behind a dripping
        head for its whole deadline; the completion line bounds the visible
        progress gap by real work finished. The pending/outcome counters in
        the run summary are still mutated only on the applying thread - this
        line carries its own cumulative ``fetch_completed`` count.
        """
        with self._fetch_completed_lock:
            self._fetch_completed_count += 1
            completed = self._fetch_completed_count
        if self.progress_sink is None:
            return
        if result is None:
            status, kind, nbytes = 0, "exception", 0
        else:
            status = result.status
            kind = "ok" if not is_failure(result) else failure_kind_for(result)
            nbytes = len(result.body or b"")
        payload = {
            "counts": {"fetch_completed": completed},
            # ISO completion timestamp on the line itself: standalone run.log
            # then supports exact throughput/E[T]/makespan derivation without
            # joining an external completions log by (url, bytes).
            "ts": datetime.now(UTC).isoformat(),
            "event": "fetch_completed",
            "source": "crawl_ref",
            "stage": "crawl",
            "url": request.url,
            "status": status,
            "kind": kind,
            "bytes": nbytes,
            "elapsed_ms": round(elapsed_ms, 3),
        }
        self.progress_sink(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    def _call_fetcher(self, request: FetchRequest) -> FetchResult:
        """One fetcher call with completion progress emitted as it finishes."""
        started = time.monotonic()
        try:
            result = self.fetcher.fetch(request)
        except BaseException:
            self._emit_fetch_completed(request, None, (time.monotonic() - started) * 1000.0)
            raise
        self._emit_fetch_completed(request, result, (time.monotonic() - started) * 1000.0)
        return result

    def _diskback(self, result: FetchResult) -> _CompletedFetch:
        """Put a fetched body in the snapshot store; carry metadata + sha only.

        Runs in the worker thread at fetch completion, so bodies never sit
        in the ordered-application buffer behind a slow head. A store
        without ``put`` (offline fakes) or a missing store keeps the body
        on the result, preserving the previous apply-time behaviour.
        """
        body = result.body or b""
        put = getattr(self.store, "put", None) if self.store is not None else None
        if not body or put is None:
            return _CompletedFetch(result=result, sha256=None, bytes_len=len(body))
        sha256 = put(body)
        return _CompletedFetch(result=replace(result, body=b""), sha256=sha256, bytes_len=len(body))

    def _fetch_probed(self, request: FetchRequest) -> _CompletedFetch:
        """Fetch one request, recording how many fetches ran at once.

        The scheduler submits ahead of the pool (ordered application), so the
        number of claimed rows is not the number actually running; this probe
        is the measured width the drain summary reports. The body is
        disk-backed before the future completes (see :meth:`_diskback`).
        """
        with self._fetch_probe_lock:
            self._running_fetches += 1
            self._peak_fetches = max(self._peak_fetches, self._running_fetches)
        try:
            return self._diskback(self._call_fetcher(request))
        finally:
            with self._fetch_probe_lock:
                self._running_fetches -= 1

    def _fetch(self, record: Any, *, summary: RunSummary | None = None) -> FetchResult:
        """Fetch with the request shape persisted on the frontier row.

        A method-blind GET is what broke NABH's ``admin-ajax.php`` (HTTP 400) and
        silently repeated page 1 for every paginated POST source. The persisted
        shape wins; the stored ``documents`` row is the fallback so a re-crawl
        cannot downgrade a POST because a later discovery ref omitted the body.
        """
        request = self._request_for(record)
        if summary is not None:
            self._note_request(summary, request)
        return self._call_fetcher(request)

    def _request_for(self, record: Any) -> ReplayRequest:
        document = self.documents.get_by_url(record.url)
        document_method = (
            str(getattr(document, "http_method", None) or "GET").upper() if document else "GET"
        )
        method = str(getattr(record, "http_method", None) or document_method).upper()
        body = getattr(record, "http_body", None)
        if body is None and document is not None:
            body = getattr(document, "http_body", None)
        # A frontier row that lost its POST shape must not override a document
        # that still records one (the failure mode this guard prevents).
        if method == "GET" and document_method == "POST" and body is not None:
            method = "POST"
        if method not in {"GET", "POST"}:
            raise ValueError(f"unsupported persisted request method {method!r} (GET or POST)")

        raw_headers = getattr(record, "request_headers", None)
        if not raw_headers and document is not None:
            raw_headers = getattr(document, "request_headers", None)
        headers = {str(key): str(value) for key, value in dict(raw_headers or {}).items()}

        # Conditional re-crawl: the stored validator is the newest one; a header
        # folded in at discovery time is the fallback. Overwrite (not setdefault)
        # so a stale discovery ETag cannot mask the last fetched one.
        etag = (getattr(document, "etag", None) if document else None) or headers.get(
            "If-None-Match"
        )
        last_modified = (
            http_date(getattr(document, "last_modified", None)) if document else None
        ) or headers.get("If-Modified-Since")
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

        referer = headers.get("Referer") or headers.get("referer")
        return ReplayRequest(
            url=record.url,
            etag=etag,
            last_modified=last_modified,
            referer=referer,
            method=method,
            body=dict(body) if isinstance(body, dict) else None,
            headers=headers,
        )

    @staticmethod
    def _robots_recheck_after(checked_at: datetime | None) -> float:
        """Seconds until a policy robots decision is due for recheck.

        The decision ages from its own ``checked_at`` (when robots.txt was
        fetched), so a refusal applied late behind a slow head still parks
        for the remainder of the TTL, never a fresh full TTL from apply.
        A decision without a timestamp parks for one full TTL from now.
        """
        if checked_at is None:
            return ROBOTS_TTL.total_seconds()
        if checked_at.tzinfo is None:
            checked_at = checked_at.replace(tzinfo=UTC)
        remaining = (checked_at + ROBOTS_TTL - utc()).total_seconds()
        return max(0.0, remaining)

    def _note_robots_source(
        self, summary: RunSummary, source_id: str, *, unreachable: bool
    ) -> None:
        """Attribute a robots abstention to its source outcome.

        ``robots_blocked`` (explicit Disallow) and ``robots_unreachable``
        (DNS/TLS/timeout) are different losses; one shared counter hides which
        one a run is paying for.
        """
        key = "robots_unreachable" if unreachable else "robots_blocked"
        for outcome in summary.sources:
            if outcome.get("source_id") == source_id:
                outcome[key] = outcome.get(key, 0) + 1
                return

    def _failure_key(self, source_id: str, domain: str = "") -> Any:
        """Failure budget key: (source, domain) under exhaustion, source otherwise."""
        if self._domain_exhaustion():
            return (str(source_id), str(domain)) if domain else ""
        return str(source_id)

    def _note_source_failure(self, source_id: str, domain: str = "") -> None:
        key = self._failure_key(source_id, domain)
        if not key:
            return
        count = self._source_failures.get(key, 0) + 1
        self._source_failures[key] = count
        if count >= self.max_source_failures:
            if self._domain_exhaustion() and domain:
                self._stopped_domains.add(domain)
                logger.warning(
                    "domain %s stopped after %d failures (budget %d); moving to next domain",
                    domain,
                    count,
                    self.max_source_failures,
                )
            else:
                self._stopped_sources.add(source_id)
                logger.warning(
                    "source %s stopped after %d failures (budget %d)",
                    source_id,
                    count,
                    self.max_source_failures,
                )

    # ------------------------------------------------------------------ outcomes
    def _handle_not_modified(
        self, record: Any, result: FetchResult, *, summary: RunSummary
    ) -> None:
        self._upsert_document(record, result, status=304, summary=summary, last_seen=utc())
        self.frontier.complete(record.url, valuable_pages=0, pages=0, tier=result.fetcher_tier)
        summary.bump("not_modified")

    def _handle_ok(
        self,
        record: Any,
        result: FetchResult,
        *,
        summary: RunSummary,
        source_id: str,
        body_sha256: str | None = None,
    ) -> None:
        content_type = _header(result, "content-type")
        body = result.body or b""
        if body_sha256 is not None and not body and self.store is not None:
            get = getattr(self.store, "get", None)
            if get is not None:
                body = get(body_sha256)
                result = replace(result, body=body)
        mismatch = content_mismatch(record.url, content_type=content_type, body=body)
        if mismatch is not None:
            # A 2xx is not the requested resource: BBAU's "Office Notice ... .pdf"
            # URLs answered with the homepage HTML and were stored as the notices.
            # Never snapshot it: poisoned bytes would be planned and extracted as
            # the document. The URL stays retryable through the frontier.
            summary.bump(CONTENT_MISMATCH)
            summary.outcomes.append(mismatch.as_outcome(source_id=source_id))
            summary.fail(
                "crawl.fetch",
                CONTENT_MISMATCH,
                url=record.url,
                source_id=source_id or None,
                content_type=mismatch.content_type,
                detected=mismatch.detected,
            )
            self.frontier.fail(record.url)
            return
        summary.bump("fetched")
        # The worker already put a disk-backed body; only the serial path
        # (no sha carried) puts here, at apply time as before.
        sha = body_sha256 or self.store.put(body)
        self._note_page_content(record, sha, summary=summary, source_id=source_id)
        role = self._role(record, content_type=content_type, source_id=source_id, summary=summary)

        document = self._upsert_document(
            record,
            result,
            status=result.status,
            summary=summary,
            last_seen=utc(),
            source_id=source_id,
            role=role,
        )
        latest = self._latest(document)
        summary.bump(f"role.{role}")
        decision = self._dedupe_decision(
            record,
            result,
            sha=sha,
            content_type=content_type,
            source_id=source_id,
            latest=latest,
            document_id=document.id,
        )
        mode = decision["mode"]
        duplicate = decision["duplicate"]
        reason = decision["reason"]

        if duplicate:
            summary.bump("deduped")
            entry = {
                "url": record.url,
                "outcome": "deduped",
                "reason": reason,
                "sha256": sha,
                "mode": mode,
                "basis": decision["basis"],
                "similarity": decision["similarity"],
                "compared_document_id": decision["compared_document_id"],
                "compared_url": decision["compared_url"],
                "text_sha256": decision["text_sha256"],
                "payload_kind": decision["payload_kind"],
                "text_extraction": decision["text_extraction"],
            }
            if decision["hamming_distance"] is not None:
                entry["hamming_distance"] = decision["hamming_distance"]
            if source_id:
                entry["source_id"] = source_id
            summary.outcomes.append(entry)
            # A near-duplicate must never look like "sparse data" in a run
            # summary: keep the threshold, the compared document, the basis and
            # the text hash so a review can tell boilerplate from a real mirror.
            # The list is bounded (exact totals by reason survive in the
            # truncation marker): one entry per duplicate was per-ref detail.
            dedupe_log = summary.metadata.get("dedupe")
            if not isinstance(dedupe_log, BoundedDetailList):
                dedupe_log = BoundedDetailList(MAX_RETAINED_OUTCOMES)
                summary.metadata["dedupe"] = dedupe_log
            dedupe_log.append(dict(entry))
        else:
            self.snapshots.create(
                SnapshotCreate(
                    document_id=document.id,
                    sha256=sha,
                    bytes_path=str(self.store.path_for(sha)),
                    fetched_at=utc(),
                    fetcher_tier=result.fetcher_tier,
                    content_type=content_type,
                    headers=persistable_headers(result.headers),
                    text_sha256=decision["text_sha256"],
                    dedupe_basis=decision["basis"],
                )
            )
            summary.bump("stored")
            self._remember(
                sha=sha,
                text_sha=decision["text_sha256"],
                payload_kind=decision["payload_kind"],
                url=record.url,
                document_id=document.id,
                fingerprint=decision["fingerprint"],
                identities=decision["identities"],
                source_id=source_id,
            )

        # Persist the decision on the document row itself. A dropped document
        # has no snapshot, so this is the only durable answer to "why".
        document = self._record_decision(document, decision)

        self.frontier.complete(
            record.url,
            valuable_pages=0 if duplicate else 1,
            pages=1 if result.costs_budget else 0,
            tier=result.fetcher_tier,
        )
        if duplicate and reason == "duplicate_sha256":
            document = self._mark_exact_alias(
                document, decision["compared_document_id"], summary=summary
            )
        else:
            document = self._plan(
                document,
                source_id=source_id,
                text_sample=self._plan_text_sample(result, payload_kind=decision["payload_kind"]),
                summary=summary,
            )
        domain = str(getattr(record, "domain", None) or domain_for(record.url))
        key = self._failure_key(source_id, domain)
        if key:
            self._source_failures[key] = 0

    def _mark_exact_alias(
        self, document: DocumentRecord, canonical_id: int | None, *, summary: RunSummary
    ) -> DocumentRecord:
        """Link a byte-identical document to its canonical at store time.

        Exact bytes under a second URL are one document with an alias, never two
        independent documents: the alias keeps its row (append-only provenance)
        but is planned ``not_applicable``/``duplicate_of:<id>`` so it is never
        extracted on its own. The canonical is the earliest stored snapshot for
        these bytes, which makes the relation stable across runs.
        """
        setter = getattr(self.documents, "set_plan", None)
        canonical = self.documents.get(int(canonical_id)) if canonical_id is not None else None
        if setter is None or canonical is None:
            return document
        updated = setter(
            document.id,
            source_id=getattr(document, "source_id", None),
            extraction_family=getattr(canonical, "extraction_family", None),
            entity_id=getattr(canonical, "entity_id", None),
            plan_state="not_applicable",
            plan_confidence=getattr(canonical, "plan_confidence", None),
            plan_reason=duplicate_reason(int(canonical_id)),
            role=getattr(document, "role", None),
            kind=getattr(canonical, "kind", None),
        )
        summary.bump("alias")
        summary.bump("plan.not_applicable")
        return updated if updated is not None else document

    def _dedupe_decision(
        self,
        record: Any,
        result: FetchResult,
        *,
        sha: str,
        content_type: str | None,
        source_id: str,
        latest: SnapshotRecord | None,
        document_id: int,
    ) -> dict[str, Any]:
        """Decide whether this fetch is a duplicate, and say exactly why.

        The policy is registry-driven. Structured payloads default to exact
        matching because simhash on a paginated JSON wrapper compares
        boilerplate, not rows. ``identity`` mode additionally compares row
        identities so two pages of one listing stay distinct.

        A PDF is never fingerprinted from ``result.text``: that is the container
        bytes decoded as UTF-8. Its fingerprint is the *complete* extracted
        text. If extraction is unavailable the decision degrades to exact
        sha256 (``basis='raw_bytes'``) and the document is stored. A PDF is only
        dropped on *identical* full extracted text: two editions of one
        template share their first pages and differ later, so a bounded sample
        must never authorise the drop.
        """
        settings: DedupeSettings = dedupe_settings(self.sources_by_id.get(source_id))
        payload_kind = "pdf" if is_pdf_payload(content_type, result.body) else "text"
        text: str
        text_digest: str | None
        if payload_kind == "pdf":
            # Complete extracted text, never a bounded sample: a PDF may only be
            # dropped when its whole text is identical to a stored document's.
            full_text = pdf_text(result.body)
            if full_text is None:
                text = ""
                text_digest = None
                text_extraction = "unavailable"
            else:
                text = full_text
                text_digest = text_sha256(full_text)
                text_extraction = "extracted"
        else:
            text = result.text
            text_digest = text_sha256(text) if text.strip() else None
            text_extraction = "decoded" if text_digest else "unavailable"

        mode = effective_mode(settings, content_type=content_type, text=text)
        # No text basis: the only defensible comparison is the exact bytes.
        if mode == "simhash" and not text:
            mode = "exact"
        fingerprint = simhash64(text) if mode == "simhash" else None
        identities = (
            row_identities(text, settings.identity_fields) if mode == "identity" else frozenset()
        )
        if mode == "identity":
            basis = "identity"
        elif mode == "simhash":
            basis = "extracted_text"
        else:
            basis = "raw_bytes"

        decision: dict[str, Any] = {
            "mode": mode,
            "basis": basis,
            "fingerprint": fingerprint,
            "simhash_hex": f"{fingerprint:016x}" if fingerprint is not None else None,
            "identities": identities,
            "text_sha256": text_digest,
            "text_extraction": text_extraction,
            "payload_kind": payload_kind,
            "duplicate": False,
            "reason": "",
            "similarity": None,
            "hamming_distance": None,
            "compared_document_id": None,
            "compared_url": None,
        }

        if latest is not None and latest.sha256 == sha:
            decision.update(
                {
                    "duplicate": True,
                    "reason": "unchanged_content",
                    "basis": "raw_bytes",
                    "similarity": 1.0,
                    "compared_document_id": latest.document_id,
                    "compared_url": record.url,
                }
            )
            return decision

        owner = self._seen_sha.get(sha)
        if owner is None:
            owner = self._stored_sha_owner(sha, document_id=document_id)
        if owner is not None:
            decision.update(
                {
                    "duplicate": True,
                    "reason": "duplicate_sha256",
                    "basis": "raw_bytes",
                    "similarity": 1.0,
                    "compared_document_id": owner[1],
                    "compared_url": owner[0],
                }
            )
            return decision

        # Same text under different bytes: a recompressed or mirrored PDF. Only
        # meaningful when the mode actually uses text. The digest is scoped by
        # payload kind: a PDF's full extracted text and an HTML page's decoded
        # text are different bases and must never be compared as equal.
        if mode == "simhash" and text_digest is not None:
            text_owner = self._seen_text_sha.get((payload_kind, text_digest))
            if text_owner is not None:
                decision.update(
                    {
                        "duplicate": True,
                        "reason": "duplicate_text_sha256",
                        "similarity": 1.0,
                        "compared_document_id": text_owner[1],
                        "compared_url": text_owner[0],
                    }
                )
                return decision

        # A PDF is only dropped when its *full* extracted text matches. Simhash
        # is still computed and recorded, but a different edition of the same
        # template differs in a handful of tokens (a year, a seat count), which
        # sits at distance 0 and is nonetheless a different document. Approximate
        # similarity may never authorise dropping document evidence.
        if mode == "simhash" and fingerprint is not None and payload_kind != "pdf":
            closest = min(
                self._fingerprints,
                key=lambda row: hamming(fingerprint, row[0]),
                default=None,
            )
            if closest is not None:
                distance = hamming(fingerprint, closest[0])
                if distance <= settings.simhash_threshold:
                    decision.update(
                        {
                            "duplicate": True,
                            "reason": "near_duplicate_simhash",
                            "similarity": similarity(fingerprint, closest[0]),
                            "hamming_distance": distance,
                            "compared_document_id": closest[2],
                            "compared_url": closest[1],
                        }
                    )
            return decision

        if mode == "identity" and identities:
            key = source_id or ""
            seen = self._identities.get(key, set())
            if seen and identities <= seen:
                sample = next(identity for identity in identities if identity in seen)
                owner = self._identity_owner.get(f"{key}\x00{sample}")
                decision.update(
                    {
                        "duplicate": True,
                        "reason": "near_duplicate_identity",
                        "similarity": len(identities & seen) / len(identities),
                        "compared_document_id": owner[1] if owner else None,
                        "compared_url": owner[0] if owner else None,
                    }
                )
            return decision

        return decision

    def _record_decision(
        self, document: DocumentRecord, decision: dict[str, Any]
    ) -> DocumentRecord:
        """Persist the dedupe decision on the document row (migration 0007)."""
        payload = DocumentUpsert(
            **document.model_copy(
                update={
                    "text_sha256": decision["text_sha256"],
                    "dedupe_mode": decision["mode"],
                    "dedupe_basis": decision["basis"],
                    "dedupe_similarity": decision["similarity"],
                    "dedupe_reason": decision["reason"] or None,
                    "dedupe_compared_document_id": decision["compared_document_id"],
                    "dedupe_simhash": decision["simhash_hex"],
                }
            ).model_dump()
        )
        return self.documents.upsert(payload)

    def _remember(
        self,
        *,
        sha: str,
        text_sha: str | None,
        payload_kind: str,
        url: str,
        document_id: int,
        fingerprint: int | None,
        identities: frozenset[str],
        source_id: str,
    ) -> None:
        """Record what a stored snapshot represents, for future comparisons."""
        self._seen_sha.setdefault(sha, (url, document_id))
        if text_sha is not None:
            self._seen_text_sha.setdefault((payload_kind, text_sha), (url, document_id))
        if fingerprint is not None:
            self._fingerprints.append((fingerprint, url, document_id, source_id))
        if identities:
            key = source_id or ""
            self._identities.setdefault(key, set()).update(identities)
            for identity in identities:
                self._identity_owner.setdefault(
                    f"{key}\x00{identity}", (url, document_id, source_id)
                )

    def _stored_sha_owner(self, sha: str, *, document_id: int) -> tuple[str, int] | None:
        """Exact bytes already stored under another URL (durable identity).

        ``_seen_sha`` only remembers what this process fetched; a mirror or a
        second URL for the same bytes in a later run would otherwise become an
        independent document. ``snapshots.sha256`` is the durable identity and
        the earliest row is the canonical owner.
        """
        finder = getattr(self.snapshots, "find_by_sha256", None)
        if finder is None:
            return None
        # Evidence only: an inventory/navigation row must never shadow the
        # evidence bytes (alias would be planned not_applicable and never read).
        stored = finder(sha, exclude_document_id=document_id, evidence_only=True)
        if stored is None:
            return None
        document = self.documents.get(stored.document_id)
        url = str(getattr(document, "url", "") or "")
        return (url, int(stored.document_id))

    def _note_page_content(
        self, record: Any, sha: str, *, summary: RunSummary, source_id: str
    ) -> None:
        """Flag consecutive pages of one source that are byte-identical.

        A paginated POST source whose page parameter is dropped answers page 1
        forever with HTTP 200. Counts look plausible and the data looks sparse;
        this warning makes the repeat explicit in the run summary instead. It is
        a warning, not a failure: a mirror that legitimately serves one body
        under two URLs must not fail the run.
        """
        if not source_id:
            return
        previous_sha = self._last_ok_sha.get(source_id)
        previous_url = self._last_ok_url.get(source_id)
        if previous_sha == sha and previous_url != str(getattr(record, "url", "")):
            entry = {
                "url": getattr(record, "url", None),
                "previous_url": previous_url,
                "outcome": "warning",
                "reason": PAGINATION_REPEAT,
                "source_id": source_id,
                "sha256": sha,
            }
            summary.bump(PAGINATION_REPEAT)
            summary.outcomes.append(entry)
            summary.metadata.setdefault("warnings", []).append(entry)
        self._last_ok_sha[source_id] = sha
        self._last_ok_url[source_id] = str(getattr(record, "url", ""))

    def _role(
        self,
        record: Any,
        *,
        content_type: str | None,
        source_id: str,
        summary: RunSummary,
    ) -> str:
        """Classify the fetched document (migration 0004).

        A registry typo in ``params.document_role`` is surfaced as a recorded
        outcome, never as a crashed run; the conservative fallback is evidence
        so the planner still gets a chance to abstain honestly.
        """
        try:
            source = self.sources_by_id.get(source_id)
            return role_for(
                url=str(getattr(record, "url", "")),
                content_type=content_type,
                source=source,
                family=getattr(record, "extraction_family", None)
                or declared_family(source, url=str(getattr(record, "url", ""))),
                # Discovery's declaration survives the frontier (migration
                # 0017): a college list stays inventory even when its URL
                # looks like an exam notification.
                document_role=getattr(record, "document_role", None),
            )
        except RoleConfigError as exc:
            summary.outcomes.append(
                {
                    "url": getattr(record, "url", None),
                    "outcome": "role_config_error",
                    "reason": str(exc),
                }
            )
            logger.warning("role classification fell back to evidence: %s", exc)
            return "evidence"

    def _plan_text_sample(self, result: FetchResult, *, payload_kind: str) -> str | None:
        """Bounded text sample for planning; PDFs never decode their container.

        A PDF body decoded as text is container junk, and decoding a large
        one at apply time is pure waste: PDFs go phase-a (``None``), the
        planner's existing deferred path, and are read by the acquisition
        stage. Text payloads decode only the planner's own sample bound of
        prefix bytes (``thresholds.text_sample_chars``), never the whole
        body. No planner means no sample: ``_plan`` is a no-op anyway.
        """
        if self.planner is None or payload_kind == "pdf":
            return None
        bound: int | None = None
        thresholds = getattr(self.planner, "thresholds", None)
        raw_bound = getattr(thresholds, "text_sample_chars", None)
        if raw_bound is None:
            raw_bound = getattr(self.planner, "text_sample_chars", None)
        if raw_bound:
            bound = int(raw_bound)
        if bound is None:
            return result.text
        body = result.body or b""
        encoding = "utf-8"
        content_type = _header(result, "content-type") or ""
        marker = "charset="
        if marker in content_type.lower():
            encoding = content_type.lower().split(marker, 1)[1].split(";", 1)[0].strip()
        return body[:bound].decode(encoding, errors="replace")

    def _plan(
        self,
        document: DocumentRecord,
        *,
        source_id: str,
        text_sample: str | None,
        summary: RunSummary | None = None,
    ) -> DocumentRecord:
        """Fill family/entity columns for a document the planner can see.

        Runs after the snapshot is stored because PDF/HTML signals live in the
        fetched text. A plan that cannot link an entity leaves ``entity_id`` NULL
        and records ``needs_review``; extraction then refuses to guess.
        """
        if self.planner is None:
            return document
        # HTTP text is readable immediately (HTML/plain). A PDF's HTTP body is
        # not its text: that document stays deferred until the acquisition stage
        # can read it, instead of being abstained on from the URL alone.
        phase = "b" if text_sample and text_sample.strip() else "a"
        plan = self.planner.plan(
            document,
            source=self.sources_by_id.get(source_id),
            family_hint=getattr(document, "extraction_family", None),
            entity_id_hint=getattr(document, "entity_id", None),
            text_sample=text_sample if phase == "b" else None,
            role=getattr(document, "role", None),
            phase=phase,
        )
        updated = persist_plan(self.documents, document, plan)
        if summary is not None:
            summary.bump(f"plan.{plan.state}")
            if plan.deferred:
                summary.bump("plan.deferred")
            if plan.abstain_reason:
                summary.bump(f"plan.reason.{plan.abstain_reason}")
            bump_entity_hint(summary, plan)
            bump_programme_gate(summary, plan)
        return updated if updated is not None else document

    def _upsert_document(
        self,
        record: Any,
        result: FetchResult,
        *,
        status: int,
        summary: RunSummary,
        last_seen: datetime | None = None,
        source_id: str | None = None,
        role: str | None = None,
    ) -> DocumentRecord:
        robots = result.robots
        source_id = source_id or getattr(record, "source_id", None)
        try:
            shape = self._request_for(record)
            http_method, http_body, request_headers = (
                shape.method,
                shape.body,
                shape.headers,
            )
        except ValueError:  # malformed persisted method: never rewrite the row
            http_method = getattr(record, "http_method", "GET")
            http_body = getattr(record, "http_body", None)
            request_headers = getattr(record, "request_headers", None)
        document = DocumentUpsert(
            url=record.url,
            domain=record.domain,
            kind=None,
            last_seen=last_seen,
            etag=_header(result, "etag"),
            last_modified=_http_datetime(_header(result, "last-modified")),
            robots_decision=getattr(robots, "reason", None),
            # Decision time, not apply time: a cached robots.txt fetched an
            # hour ago was checked then, however long ordered application
            # waited behind it. Hand-built decisions without a timestamp
            # fall back to the apply-time stamp.
            robots_checked_at=(
                getattr(robots, "checked_at", None) or (utc() if robots is not None else None)
            ),
            http_status=status,
            http_method=http_method,
            http_body=http_body,
            request_headers=request_headers,
            source_id=source_id,
            extraction_family=getattr(record, "extraction_family", None),
            entity_id=getattr(record, "entity_id", None),
            role=role,
        )
        return self.documents.upsert(document)

    def _latest(self, document: DocumentRecord) -> SnapshotRecord | None:
        return self.snapshots.latest_for_document(document.id)
