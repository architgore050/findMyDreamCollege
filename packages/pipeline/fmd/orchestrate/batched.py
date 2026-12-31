"""Batched orchestrator (W10): stop server → acquire page-batch on CUDA →
start server → extract that batch from cache → repeat.

Why batching exists (measured, runbook §6): Docling converts 2–6× faster on
CUDA (0.166 vs 1.31 s/page) but OOMs while the 26B text model holds its 64k KV
cache (589 MiB free after the CUDA context; Docling needs ~1.0–1.3 GiB), so the
fused loop ran conversions on CPU while the GPU idled. With the persistent
parse cache the two phases separate cleanly and the one resident GPU resource
is time-shared instead:

    per cycle:  ensure server stopped
                → acquire one page-batch on CUDA (zero LLM calls)
                → ensure server started, /health ready (poll with timeout)
                → extract that batch from cache
                → repeat

Batch sizing is **by pages, evaluated only at document boundaries**. Completed
documents accumulate until the converted page total reaches ``batch_pages``;
the document that crosses the limit is always finished — converted in full and
extracted in the same cycle — and no further document starts. A document larger
than ``batch_pages`` runs alone. A document is never truncated, never dropped,
never split across cycles, and never cached or extracted while incomplete.

Server control is injected, not hardcoded: any object with ``stop()``,
``start()`` and ``wait_ready(timeout_s)`` works; the default adapter shells out
to ``scripts/serve_local.sh`` (``config/acquire.yaml:batch.server_script``).
The lifecycle itself lives in :mod:`fmd.orchestrate.gpu_phases`
(:class:`ResourcePhaseManager`) so ``fmd acquire --phased`` and the worker's
automatic phased route drive the identical stop → acquire → restart window.
Every exit path — conversion failure, LLM failure, SIGINT, a start failure —
leaves the server **stopped** (try/finally) unless ``keep_server`` is set.

There is no degraded mode (invariant 11): a missing server controller is a hard
``ServerControlError``, never a CPU/inline-extraction run. An explicit
``--device cpu`` request is the only CPU path (nothing asked for the GPU).
"""

from __future__ import annotations

import contextlib
import logging
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fmd.acquire.errors import AcquisitionFailed
from fmd.acquire.parse_cache import cacheable
from fmd.acquire.tiers import (
    apply_anomaly_guard,
    finalize_t0,
    plan_tiers,
    probe,
    t0_extract,
)
from fmd.db.repositories import GapfillCooldownsRepo, GapfillRequestsRepo
from fmd.extract.pdf import _is_pdf
from fmd.extract.pipeline import resume_model_for, target_for_document
from fmd.extract.prompts import current_prompt_refs
from fmd.extract.schemas import current_schema_versions
from fmd.extract.validate import DERIVATION_VERSION
from fmd.gapfill.config import load_gapfill_config
from fmd.obs.metrics import emit as metrics_emit
from fmd.orchestrate.acquire import AcquisitionStage
from fmd.orchestrate.extract import (
    DEFAULT_TOOL_VERSION,
    Extractor,
    defer_missing_parse,
    fetch_extractable,
)
from fmd.orchestrate.gpu_phases import (  # noqa: F401 — re-exported (tests import from here)
    SCRIPTED,
    InsufficientVramError,
    PhaseWindow,
    ResourcePhaseManager,
    ScriptServerController,
    ServerControlError,
    ServerController,
    is_resource_short_reason,
    is_vram_short_reason,
    pin_device_env,
    reject_server_control_off,
    resolve_controller,
    resolve_script,
)
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.plan import (
    programme_evidence_provider,
    seat_matrix_predicates,
)
from fmd.orchestrate.retry import RETRY_BACKOFF, RETRY_EXHAUSTED, retry_gate
from fmd.orchestrate.slots import (
    SlotPhase,
    SlotPolicy,
    SlotServer,
    plan_slot_phases,
    served_slot_phases,
)
from fmd.plan.gates import AdmissionPolicy
from fmd.plan.versioning import planner_version


@dataclass(frozen=True)
class WorkItem:
    """One queued snapshot resolved against its document plan."""

    snapshot: Any
    document: Any
    url: str | None
    cache_hit: bool
    known_pages: int | None


def _install_sigint(stop: threading.Event):
    """SIGINT sets the stop flag; the runner checks it between documents.

    Only the main thread can install handlers; embedded callers and tests on
    worker threads get a no-op. The previous handler is always restored.
    """
    previous: dict[int, Any] = {}

    def handler(signum: int, frame: Any) -> None:
        stop.set()

    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    try:
        previous[signal.SIGINT] = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, handler)
    except (ValueError, OSError):  # pragma: no cover - non-main interpreter
        return lambda: None

    def restore() -> None:
        with contextlib.suppress(ValueError, OSError):  # interpreter teardown
            signal.signal(signal.SIGINT, previous[signal.SIGINT])

    return restore


def plan_batch(
    work: list[WorkItem],
    *,
    batch_pages: int,
    pages_for: Any,
    probe_cap: int | None = None,
) -> tuple[list[tuple[WorkItem, int | None]], int]:
    """One cycle's planned scope: ``(item, known_pages)`` pairs + unknown count.

    The single sizing rule shared by dry-run planning, the live cycle and
    prefetch (CR-65/CR-62): known-page documents charge their pages against
    ``batch_pages`` exactly as before; *unknown-page* documents are bounded
    by ``probe_cap`` per cycle — each unknown document may still be probed
    (T0 window decision / store reads) and converted in full, but planning
    never scans the whole queue just to learn that. Probe reads per cycle
    are therefore independent of queue size beyond the cap. ``probe_cap``
    defaults to ``batch_pages`` documents (one probe-slot per page of
    budget). The caller reports the unplanned remainder.
    """
    cap = max(1, int(batch_pages)) if probe_cap is None else max(0, int(probe_cap))
    planned: list[tuple[WorkItem, int | None]] = []
    planned_pages = 0
    unknown = 0
    for item in work:
        if planned_pages >= batch_pages:
            break
        known = item.known_pages
        if known is None and pages_for is not None:
            known = pages_for(item.snapshot.sha256)
        if known is not None:
            if planned_pages > 0 and planned_pages + int(known) > batch_pages:
                break  # known-size document would cross: never started, deferred
            planned.append((item, int(known)))
            planned_pages += int(known)
        else:
            if unknown >= cap:
                break  # probe budget for this cycle spent; remainder reported
            unknown += 1
            planned.append((item, None))
    return planned, unknown


def take_batch(
    work: list[WorkItem],
    *,
    batch_pages: int,
    pages_for: Any,
    probe_cap: int | None = None,
) -> list[WorkItem]:
    """A planned page-batch, sized only at document boundaries (dry runs).

    Same rule the live cycle applies (see :func:`plan_batch`): known pages
    charge the budget, unknown-page documents are bounded by ``probe_cap``,
    and the first document of an empty batch is always taken — that is how
    a 434-page document runs alone.
    """
    planned, _unknown = plan_batch(
        work, batch_pages=batch_pages, pages_for=pages_for, probe_cap=probe_cap
    )
    return [item for item, _known in planned]


logger = logging.getLogger(__name__)


class PrefetchBuffer:
    """CPU-side double buffer (wave v1-w4): reads the *next* batch's snapshot
    bytes off the main thread while the current cycle's extraction phase keeps
    the GPU busy. The worker touches nothing but the object store — no
    converter, no model server, no network — so the one-CUDA-consumer rule
    (runbook §6) is untouched and every conversion still runs inside the
    server-stopped window.

    Bounded twice: by ``depth`` documents and by ``max_bytes`` of buffered
    bytes. A document that would cross the byte cap is simply not buffered
    (``take`` misses and the acquire loop reads it live) - prefetch is an
    optimisation, never a correctness dependency. ``submit`` also drops
    buffered bytes that the next window no longer needs, so a long run cannot
    accumulate every document's PDF forever.

    ``take`` is non-blocking: a byte set that has not landed yet simply falls
    back to a live read in the acquire loop. Correctness never depends on the
    prefetch winning the race; only the wall clock does.
    """

    def __init__(
        self,
        *,
        store: Any,
        depth: int = 4,
        max_bytes: int | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        self._store = store
        self._depth = max(int(depth), 1)
        self._max_bytes = int(max_bytes) if max_bytes is not None else None
        self._stop = stop if stop is not None else threading.Event()
        self._queue: queue.Queue[str] = queue.Queue()
        self._submitted: set[str] = set()
        self._bytes: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        #: Observable read order (sha256 of every byte set landed off-thread).
        self.reads: list[str] = []
        #: Bytes dropped because they would cross the cap (visible, not silent).
        self.evicted = 0

    def _buffered_bytes(self) -> int:
        return sum(len(chunk) for chunk in self._bytes.values())

    def submit(self, sha256s: list[str]) -> None:
        """Queue byte reads for the given snapshots, skipping known ones."""
        keep = set(sha256s[: self._depth])
        with self._lock:
            # The next window needs exactly these documents: anything buffered
            # for an older window is dead weight (a deferred document used to
            # stay in memory for the whole run).
            for sha in [key for key in self._bytes if key not in keep]:
                del self._bytes[sha]
            fresh: list[str] = []
            for sha in sha256s[: self._depth]:
                if sha in self._submitted:
                    continue
                self._submitted.add(sha)
                fresh.append(sha)
        if not fresh:
            return
        for sha in fresh:
            self._queue.put(sha)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._work, name="fmd-prefetch", daemon=True)
            self._thread.start()

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                sha = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if sha is None:
                return
            try:
                data = self._store.get(sha)
            except Exception as exc:
                # A prefetch miss is never a run failure — take() returns None
                # and the acquire loop reads live — but it must not be silent:
                # a persistently failing store otherwise degrades to 100% live
                # reads with zero observability.
                logger.warning("prefetch read failed for %s: %s", sha[:12], exc)
                continue
            with self._lock:
                if (
                    self._max_bytes is not None
                    and self._buffered_bytes() + len(data) > self._max_bytes
                ):
                    # Over the byte cap: drop it (the live read still works)
                    # but count it, so the cap is visible in the summary.
                    self.evicted += 1
                    continue
                self._bytes[sha] = data
                self.reads.append(sha)

    def take(self, sha256: str) -> bytes | None:
        """The prefetched bytes, or ``None`` when not ready (live read wins)."""
        with self._lock:
            return self._bytes.pop(sha256, None)

    def close(self) -> None:
        """Stop the worker and join it; an interrupted run never leaks a thread."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)


class BatchedRunner:
    """Drives the stop → acquire → start → extract cycles."""

    def __init__(
        self,
        *,
        orchestrator: Any,
        controller: ServerController | None = None,
        batch_pages: int = 100,
        device: str = "cuda",
        keep_server: bool = False,
        poll_timeout_s: float = 180,
        server_script: str | Path | None = None,
        tool_version: str = DEFAULT_TOOL_VERSION,
        from_cache: bool = False,
        no_acquire: bool = False,
        force: bool = False,
        line_sink: Any | None = None,
        t0: Any = None,
        t1: Any = None,
        prefetch_depth: int = 4,
        prefetch_max_mib: int = 512,
        gpu_memory_probe: Any | None = None,
        restart_sleep: Any | None = None,
        child_base_argv: list[str] | None = None,
        child_runner: Callable[..., Any] | None = None,
        run_dir: str | Path | None = None,
        prompt_size_of: Callable[[WorkItem], int | None] | None = None,
        server_pid_probe: Any | None = None,
        probe_cap: int | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        #: Double buffering (wave v1-w4): while one cycle's extraction phase
        #: keeps the GPU busy, this many next-batch documents' bytes are read
        #: off-thread, so the next server-stopped window spends its seconds on
        #: conversion, not on disk I/O.
        self.prefetch_depth = max(int(prefetch_depth), 0)
        #: Byte ceiling for the prefetch buffer (the depth alone does not bound
        #: memory: a few large PDFs can be GiBs).
        self.prefetch_max_mib = max(int(prefetch_max_mib), 1)
        self._prefetch_buffer: PrefetchBuffer | None = None
        self.batch_pages = max(int(batch_pages), 1)
        #: Per-cycle bound on unknown-page documents planned/probed (CR-65):
        #: planning and window-decision store reads stay bounded by this cap
        #: however large the queue is. Derived from batch_pages when unset.
        self.probe_cap = max(1, int(batch_pages)) if probe_cap is None else max(0, int(probe_cap))
        self.device = device
        self.keep_server = bool(keep_server)
        self.poll_timeout_s = float(poll_timeout_s)
        self.tool_version = tool_version
        #: ``--from-cache`` / ``--no-acquire``: a missing cached parse is
        #: recorded as a deferral (``missing_parse_cache`` + ``deferred`` with a
        #: bounded retry row), never converted inline — the batched extractor
        #: runs with ``allow_convert=False`` so the "guaranteed to invoke no
        #: Docling" promise holds here too.
        self.from_cache = bool(from_cache)
        self.no_acquire = bool(no_acquire)
        #: ``--force``: re-extract snapshots already processed at this version.
        self.force = bool(force)
        # Injected tier callables (test seams and the native text-only probe);
        # passed straight through to the acquisition stage and the extractor.
        self.t0 = t0
        self.t1 = t1
        # Injected VRAM probe for the shared phase manager (test seam; the
        # default in production stays the manager's own nvidia-smi probe).
        self._gpu_memory_probe = gpu_memory_probe
        # Test seam for the phase manager's bounded VRAM/retry waits: real
        # runs keep its time.sleep, offline tests inject a no-op recorder.
        self._restart_sleep = restart_sleep
        # CUDA isolation: when supplied, each cycle's conversion runs in a
        # `fmd acquire --no-phased` child whose CUDA context dies before the
        # restart. None keeps the original in-process path (manual/CPU runs).
        self.child_base_argv = child_base_argv
        self.child_runner = child_runner
        #: Standalone run directory (logs manager): when set, each cycle's
        #: conversion child stdout/stderr are captured under ``raw/``. ``None``
        #: keeps the old behaviour (child output discarded / inherited).
        self.run_dir = Path(run_dir) if run_dir is not None else None
        #: Residency seam for the phase manager: the live pid of the managed
        #: text model server (default reads the same pid file the controller
        #: stops). Tests inject a fake so they never depend on host state.
        self._server_pid_probe = server_pid_probe
        self._stop: threading.Event | None = None
        self._sizing_policy_instance: Any = None
        self._retry_policy_instance: Any = None
        self._corpus_counted = False
        self._token_counter_instance: Any = None
        #: Size-aware slot scheduling: the policy is read from
        #: ``models.yaml:extract.slots`` and the server is driven per phase.
        #: ``prompt_size_of`` is the test seam for the served-tokenizer estimate.
        self._prompt_size_of = prompt_size_of or self._prompt_tokens_for
        self._slot_server: SlotServer | None = None
        self.line_sink = line_sink or _stderr_line
        self.controller = (
            controller
            if controller is not None
            else resolve_controller(
                server_script=server_script,
                registry=getattr(self.orchestrator, "registry", None),
            )
        )
        #: The shared phase manager is built lazily in ``_run_cycles`` so a
        #: caller that swaps ``runner.controller`` after construction (tests,
        #: the worker) is honoured at cycle time, not frozen at init.
        self._phases: ResourcePhaseManager | None = None

    # ------------------------------------------------------------------ wiring

    def _parse_cache(self) -> Any | None:
        getter = getattr(self.orchestrator, "_parse_cache", None)
        if getter is not None:
            return getter()
        return None

    def _t2_parse_cache(self) -> Any | None:
        getter = getattr(self.orchestrator, "_t2_parse_cache", None)
        if getter is not None:
            return getter()
        return None

    def _t0_parse_cache(self) -> Any | None:
        getter = getattr(self.orchestrator, "_t0_parse_cache", None)
        if getter is not None:
            return getter()
        return None

    def _store_for_prefetch(self) -> Any:
        store = self.orchestrator.store
        if store is None:
            store = self.orchestrator._store()
        return store

    def _tier_caches(self) -> list[Any]:
        """The tier caches in lookup order (T1, T2, then T0).

        Sizing consults every tier cache a document's parse may live in: since
        wave v1-w3 a scanned document's parse is a T2 row, and a T0 parse is
        now cached too, so a sizer that reads one tier only would treat the
        others as unknown-pages forever (converted in full every cycle it
        appears, never deferred whole).
        """
        caches = [self._parse_cache(), self._t2_parse_cache(), self._t0_parse_cache()]
        return [cache for cache in caches if cache is not None]

    def _has_parse(self, snapshot_sha256: str) -> bool:
        policy = self._sizing_policy()
        for cache in self._tier_caches():
            try:
                if cache.has_parse(snapshot_sha256, policy):
                    return True
            except Exception as exc:  # a sizing peek must never fail a cycle
                logger.warning(
                    "parse-cache peek failed on %s for %s: %s",
                    type(cache).__name__,
                    snapshot_sha256[:12],
                    exc,
                )
                continue
        return False

    def _pages_for(self, snapshot_sha256: str) -> int | None:
        """The cached page count, first hit across the tier caches (T1, T2, T0)."""
        policy = self._sizing_policy()
        for cache in self._tier_caches():
            try:
                if cache.has_parse(snapshot_sha256, policy):
                    return cache.pages_for(snapshot_sha256, policy)
            except Exception as exc:  # a sizing peek must never fail a cycle
                logger.warning(
                    "parse-cache page count failed on %s for %s: %s",
                    type(cache).__name__,
                    snapshot_sha256[:12],
                    exc,
                )
                continue
        return None

    @property
    def _allow_convert(self) -> bool:
        """Does this run manage a conversion window at all?

        ``--from-cache`` / ``--no-acquire`` take the cache-only route (no
        Docling, no server lifecycle); every other run takes the cycle route.
        Inside a cycle, extraction is cache-only after a CUDA window: the text
        model is resident again, so a missing parse is recorded, never
        re-converted beside it (see ``_run_cycle``).
        """
        return not (self.from_cache or self.no_acquire)

    def _extractor(self, *, allow_convert: bool) -> Extractor:
        orchestrator = self.orchestrator
        document_pool, window_pool = self._extract_pools()
        optional = getattr(orchestrator, "_optional", None)
        gapfill_requests = optional(GapfillRequestsRepo) if optional is not None else None
        gapfill_cooldowns = optional(GapfillCooldownsRepo) if optional is not None else None
        registry = getattr(orchestrator, "registry", None)
        # Same admission gates as the non-batched route: relevance + programme
        # on the acquired text before any model call, for every document.
        admission = AdmissionPolicy.from_config(
            getattr(registry, "plan", None),
            programme_evidence=programme_evidence_provider(
                programmes=getattr(orchestrator, "programmes", None),
                claims=getattr(orchestrator, "claims", None),
                entities=getattr(orchestrator, "entities", None),
                seat_matrix_predicates=(
                    seat_matrix_predicates(registry.enabled_sources()) if registry else ()
                ),
            ),
        )
        return Extractor(
            snapshots=orchestrator.snapshots,
            documents=orchestrator.documents,
            extractions=orchestrator.extractions,
            claims=orchestrator.claims,
            entities=orchestrator.entities,
            store=orchestrator.store if orchestrator.store is not None else orchestrator._store(),
            router=orchestrator.router,
            tool_version=self.tool_version,
            predicates=getattr(orchestrator.registry, "predicates", None),
            sections=orchestrator.sections,
            parse_cache=self._parse_cache(),
            t2_parse_cache=self._t2_parse_cache(),
            t0_parse_cache=self._t0_parse_cache(),
            t0=self.t0,
            t1=self.t1,
            allow_convert=allow_convert,
            concurrency=document_pool,
            window_concurrency=window_pool,
            # Pending gap-fill re-extractions run first, exactly as in the
            # non-batched Extractor: one chain closes the gap-fill loop. A
            # no-output attempt is parked in the cooldown ledger.
            gapfill_requests=gapfill_requests,
            gapfill_cooldowns=gapfill_cooldowns,
            admission=admission,
            # Same planning-rules version as the planning pass: a refusal is
            # re-opened only by an actual rules change, never by a hint.
            planner_version=planner_version(getattr(registry, "plan", None)),
        )

    def _drain_gapfill_requests(
        self, summary: RunSummary, *, controller: Any | None = None
    ) -> None:
        """Run pending gap-fill re-extractions when there is no document work.

        A request targets a snapshot that was already extracted, so it never
        appears in the extractable queue. Without this drain a chain whose
        extract stage has nothing new would leave the request pending forever.
        Cache-only: the origin document was extracted before, so its parse is
        stored; a missing parse is recorded, never re-converted here.

        ``controller`` (the live-cycle route) brings the text model back when
        the last cycle stopped it: ``start`` is a no-op on a healthy server and
        the caller's final stop tears it down again, so ``extract --batched``
        closes the gap-fill loop with or without ``--keep-server``. The
        cache-only route passes ``None`` and leaves the server exactly as the
        operator left it.

        The controller is started only for a request that can actually run:
        a pending request whose target is still backed off (or spent) is
        refused by the extractor before any model call, so loading the text
        model for it is pure waste - measured in drained13t: the server held
        14.8 GiB in every extract cycle while four requests deferred on their
        retry clock. The deferral is still recorded by the extractor run.
        """
        if self.force:
            # --force re-extracts everything and never consumes requests.
            return
        extractor = self._extractor(allow_convert=False)
        requests = extractor.gapfill_requests
        if requests is None:
            return
        pending = requests.list_pending()
        if not pending:
            return
        # A request whose target is still in retry backoff cannot run yet. When
        # the backoff expires inside the run's remaining budget, wait for it
        # here (the server is not started until then) instead of ending the run
        # minutes before the work becomes runnable. A later due time stays
        # pending for the next run, recorded with its due time by the extractor.
        waited = self._wait_for_gapfill_retries(pending)
        if waited:
            summary.metadata["gapfill_retry_wait_s"] = round(waited, 3)
        claimable = [
            request
            for request in pending
            if self._request_claimable(request, now=datetime.now(UTC))
        ]
        summary.metadata["gapfill_requests_claimable"] = len(claimable)
        if controller is not None and claimable:
            try:
                controller.start()
                controller.wait_ready(self.poll_timeout_s)
            except Exception as exc:
                summary.fail("gapfill_drain", f"server unavailable for drain: {exc}")
                return
        try:
            extractor.run(summary=summary, selected=[], force=self.force, count_unplanned=False)
        except Exception as exc:  # recorded, never hidden; the run exits non-zero
            summary.fail("gapfill_drain", f"{type(exc).__name__}: {exc}")

    def _wait_for_gapfill_retries(self, pending: list[Any]) -> float:
        """Sleep until the earliest pending request's retry is due, if short.

        The horizon is ``gapfill.budgets.retry_wait_s`` (registry): a retry due
        further out is left to the next run instead of holding this one. Returns
        the seconds waited (0 when nothing was waited for), so the decision is
        testable and never implicit.
        """
        now = datetime.now(UTC)
        due = self._earliest_gapfill_due(pending, now=now)
        if due is None:
            return 0.0
        delay = (due - now).total_seconds()
        horizon = float(load_gapfill_config().budgets.retry_wait_s)
        if delay <= 0 or delay > horizon:
            return 0.0
        (self._restart_sleep or time.sleep)(delay)
        return delay

    def _earliest_gapfill_due(self, pending: list[Any], *, now: datetime) -> datetime | None:
        """The soonest retry clock a pending request waits on, or ``None``.

        Each request's target is gated by its snapshot's extract row and its
        document's acquire row (the same two gates ``list_extractable``
        applies); the request can run only when both are due, so a target's
        due time is the later of the two. An exhausted row is no wait: the
        extractor parks or fails the request instead.
        """
        earliest: datetime | None = None
        for request in pending:
            due = self._request_retry_due(request, now=now)
            if due is not None and (earliest is None or due < earliest):
                earliest = due
        return earliest

    def _request_gates(self, request: Any) -> tuple[tuple[Any, int, str], ...]:
        """The ``(repo, subject_id, stage)`` retry gates a request waits on.

        Its snapshot's extract row and its document's acquire row: exactly the
        two gates ``SnapshotsRepo.list_extractable`` applies.
        """
        orchestrator = self.orchestrator
        return (
            (getattr(orchestrator, "snapshots", None), int(request.snapshot_id), "extract"),
            (
                getattr(orchestrator, "documents", None),
                int(getattr(request, "document_id", 0) or 0),
                "acquire",
            ),
        )

    def _request_retry_due(self, request: Any, *, now: datetime) -> datetime | None:
        dues: list[datetime] = []
        for repo, subject_id, stage in self._request_gates(request):
            getter = getattr(repo, "get_retry", None)
            row = getter(subject_id, stage=stage) if callable(getter) else None
            gate = retry_gate(row, now=now)
            if gate == RETRY_EXHAUSTED:
                return None
            if gate == RETRY_BACKOFF:
                dues.append(row.next_retry_at)
        return max(dues) if dues else None

    def _request_claimable(self, request: Any, *, now: datetime) -> bool:
        """Can this request reach a model call now?

        Both target gates must be open: a row in backoff refuses the request
        before any model call and a spent row parks it, so neither is work the
        text model should be loaded for. A missing row (or a terminal one)
        stays claimable: the extractor decides that, and a needless load is
        safer than a model call against a dead endpoint.
        """
        for repo, subject_id, stage in self._request_gates(request):
            getter = getattr(repo, "get_retry", None)
            row = getter(subject_id, stage=stage) if callable(getter) else None
            if retry_gate(row, now=now) in (RETRY_BACKOFF, RETRY_EXHAUSTED):
                return False
        return True

    def _extract_pools(self) -> tuple[int, int]:
        """``(document, window)`` extraction pools from models.yaml ``extract``.

        Absent block => (1, 1): the serial path, unchanged.
        """
        pool = getattr(getattr(self.orchestrator, "registry", None), "models", None)
        pool = getattr(pool, "extract", None)
        return (
            max(1, int(getattr(pool, "concurrency", 1) or 1)),
            max(1, int(getattr(pool, "window_concurrency", 1) or 1)),
        )

    def _slot_policy(self) -> SlotPolicy:
        """The size-aware slot policy (``models.yaml:extract.slots``).

        Absent block => the module's documented defaults (64k total, 2 slots,
        floor 1), which mirror the served configuration; the registry in this
        repo always sets it explicitly.
        """
        models = getattr(getattr(self.orchestrator, "registry", None), "models", None)
        slots = getattr(getattr(models, "extract", None), "slots", None)
        if slots is None:
            return SlotPolicy()
        return SlotPolicy(
            total_context=int(slots.total_context),
            max_slots=int(slots.max_slots),
            min_slots=int(slots.min_slots),
        )

    # ------------------------------------------------------------------ slots
    def _chunking_config(self) -> Any:
        """The extraction sizing config for the currently served slots.

        Reads the live environment (``FMD_MAX_MODEL_LEN`` / the slot count the
        scheduler pinned) so a phase's budget always matches what the server
        serves at that moment - the same rule the pipeline itself applies.
        """
        from fmd.extract.chunking import ChunkingConfig

        models = self.orchestrator.registry.models
        profile = (getattr(models, "profiles", None) or {}).get("bulk_extract")
        return ChunkingConfig.from_models(models, profile)

    def _token_counter(self) -> Any:
        if self._token_counter_instance is None:
            self._token_counter_instance = self._chunking_config().token_counter()
        return self._token_counter_instance

    def _reserve_tokens(self) -> int:
        """Output reservation + prompt headroom: what one call needs beyond text."""
        config = self._chunking_config()
        return int(config.output_tokens) + int(config.prompt_headroom_tokens)

    def _cached_text(self, snapshot_sha256: str) -> str | None:
        """The stored parse text, first hit across the tier caches (T1, T2, T0)."""
        policy = self._sizing_policy()
        for cache in self._tier_caches():
            try:
                doc, _hit = cache.lookup(snapshot_sha256, policy)
            except Exception as exc:  # a sizing peek must never fail a cycle
                logger.warning(
                    "parse-cache text lookup failed on %s for %s: %s",
                    type(cache).__name__,
                    snapshot_sha256[:12],
                    exc,
                )
                continue
            if doc is not None:
                return doc.text
        return None

    def _prompt_tokens_for(self, item: WorkItem) -> int | None:
        """Prompt-token estimate for one document (served tokenizer when available).

        ``None`` when no cached parse text exists yet: the document is
        converted inline in this cycle and the pipeline's own token guard
        chunks whatever overflows, so an unmeasurable size is admitted rather
        than skipped (never truncated, never dropped).
        """
        text = self._cached_text(item.snapshot.sha256)
        if text is None:
            return None
        return int(self._token_counter().count(text))

    def _slot_phases(
        self,
        acquired: list[WorkItem],
        cycle: RunSummary,
        *,
        still_queued: Sequence[WorkItem] = (),
    ) -> Iterator[SlotPhase]:
        """Plan and enter each slot phase, reconfiguring the server as needed.

        The generator is consumed by the extractor: a phase's stop -> start at
        a different ``-np`` happens exactly when that group is about to run, so
        the server is only ever reconfigured between groups, never while a
        generation is in flight. The geometry is kept across cycles (a change is
        a full 26B reload): ``served_slot_phases`` caps each phase at a count
        the rest of the queue can use, so one cycle changes the count at most
        once per real requirement change. The restore is the run's finally,
        never a cycle's.

        The served-slot floor is carried across cycles within the run:
        derived from the still-queued run queue (every document not yet
        acquired), the count is never raised while a later large document
        remains queued — the alternating small/large queue that used to
        ping-pong 1->2->1->2 (four 26B reloads) now drops once and raises
        only when nothing large is left.
        """
        server = self._slot_server
        if server is None:
            raise ServerControlError("size-aware slot scheduler is not initialised")
        reserve = self._reserve_tokens()
        counter = self._token_counter()
        sizes = [self._prompt_size_of(item) for item in acquired]
        planned = plan_slot_phases(
            [item.snapshot for item in acquired],
            sizes,
            server.policy,
            reserve_tokens=reserve,
        )
        floor_slots = int(server.policy.max_slots)
        for item in still_queued:
            size = self._prompt_size_of(item)
            if size is None:
                # Unmeasurable yet (no cached parse): admitted optimistically,
                # exactly as the planner admits it; the pipeline's token
                # guard chunks anything that overflows the served context.
                continue
            fits = server.policy.slots_for(size, reserve_tokens=reserve)
            floor_slots = min(
                floor_slots,
                fits if fits is not None else int(server.policy.min_slots),
            )
        cycle.metadata.setdefault(
            "slot_sizing",
            {
                "tokenizer": getattr(counter, "source", None),
                "detail": getattr(counter, "detail", None),
                "total_context": server.policy.total_context,
                "max_slots": server.policy.max_slots,
                "min_slots": server.policy.min_slots,
                "reserve_tokens": reserve,
                "run_floor_slots": floor_slots,
            },
        )
        for phase in served_slot_phases(planned, server.current_slots, floor_slots=floor_slots):
            change = server.ensure(phase.slots)
            if change is not None:
                cycle.metadata.setdefault("slot_restarts", []).append(change)
                self.line_sink(
                    f"[slots] restart slots={change['from_slots']}->{change['to_slots']} "
                    f"stop_s={change['stop_s']} start_s={change['start_s']} "
                    f"wait_ready_s={change['wait_ready_s']}"
                )
            cycle.metadata.setdefault("slot_phases", []).append(phase.as_dict())
            yield phase

    def _restore_slots(self, summary: RunSummary, *, interrupted: bool = False) -> None:
        """Return the served slots to ``max_slots`` at the end of the batched run.

        Called once from ``_run_cycles``'s finally, never per cycle: between
        cycles the next conversion window stops the server anyway, so a restore
        there is a full 26B reload with the same weights in and out. The
        gapfill drain has already run inside the try by the time this finally
        fires, so no post-cycle LLM consumer remains in this run: when the
        server will be stopped immediately after anyway (``keep_server`` is
        False) the end-of-run restoration is skipped — a wasted full reload
        for geometry nothing will use. A kept server is always restored so
        its geometry matches the env for whatever runs next. ``interrupted``
        is retained for the call site; the keep_server decision subsumes it
        (an interrupted non-kept run stopped the server either way).
        ``SlotServer.close`` restores the environment either way. A failed
        restore is recorded and fails the run - the server state is unknown,
        so continuing would be a lie.
        """
        server = self._slot_server
        if server is None:
            return
        # Restart only for a kept server: teardown stops a non-kept server
        # immediately after this finally, gapfill drain included.
        restart = self.keep_server
        try:
            change = server.restore(restart=restart)
        except Exception as exc:
            summary.fail("server_control", f"slot restore failed: {exc}")
            return
        if change is not None:
            summary.metadata.setdefault("slot_restarts", []).append(change)
            self.line_sink(
                f"[slots] restart slots={change['from_slots']}->{change['to_slots']} "
                f"stop_s={change['stop_s']} start_s={change['start_s']} "
                f"wait_ready_s={change['wait_ready_s']}"
            )

    def _record_slot_restart_cost(self, summary: RunSummary) -> None:
        """Per-run slot reload accounting: count and total stop/start/wait_ready.

        Every entry of ``slot_restarts`` already carries its own seconds; the
        totals make the price of one geometry decision readable from the run
        summary alone (a reload is ~8-10 s of a stopped text model).
        """
        restarts = summary.metadata.get("slot_restarts") or []
        if not restarts:
            return
        totals: dict[str, Any] = {"count": len(restarts)}
        for key in ("stop_s", "start_s", "wait_ready_s"):
            totals[key] = round(sum(float(entry.get(key) or 0.0) for entry in restarts), 3)
        totals["total_s"] = round(totals["stop_s"] + totals["start_s"] + totals["wait_ready_s"], 3)
        summary.metadata["slot_restart_cost"] = totals
        self.line_sink(
            f"[slots] restarts={totals['count']} total_s={totals['total_s']} "
            f"stop_s={totals['stop_s']} start_s={totals['start_s']} "
            f"wait_ready_s={totals['wait_ready_s']}"
        )

    def _acquisition_stage(self, *, device: str | None = None) -> AcquisitionStage:
        orchestrator = self.orchestrator
        from fmd.acquire.tiers import AcquirePolicy

        policy = AcquirePolicy.load(acquire=orchestrator.registry.acquire)
        return AcquisitionStage(
            snapshots=orchestrator.snapshots,
            documents=orchestrator.documents,
            store=orchestrator.store if orchestrator.store is not None else orchestrator._store(),
            parse_cache=self._parse_cache(),
            t2_parse_cache=self._t2_parse_cache(),
            t0_parse_cache=self._t0_parse_cache(),
            policy=policy,
            tool_version=self.tool_version,
            # Exactly the extractor's resume key: acquire must never skip a
            # snapshot the extract queue selects, or its parse is never made.
            prompt_versions=current_prompt_refs(),
            model=self._resume_model(),
            derivation_version=DERIVATION_VERSION,
            schema_versions=current_schema_versions(),
            device=device if device is not None else self.device,
            t0=self.t0,
            t1=self.t1,
        )

    def _phase_manager(self, *, on_restarted: Any = None) -> ResourcePhaseManager:
        """The shared phase manager for this run's CUDA windows.

        Registry supplies the batch restart policy (server VRAM floor, grace,
        attempts, delays) so every route (cycle, Phase B deferral bridge, the
        worker tick) drives the same configured lifecycle.
        """
        return ResourcePhaseManager(
            controller=self.controller,
            registry=getattr(self.orchestrator, "registry", None),
            device=self.device,
            poll_timeout_s=self.poll_timeout_s,
            keep_server=self.keep_server,
            line_sink=self.line_sink,
            gpu_memory_probe=self._gpu_memory_probe,
            sleep_fn=self._restart_sleep,
            on_restarted=on_restarted,
            server_pid_probe=self._server_pid_probe,
        )

    # ------------------------------------------------------------------ public
    def _plan_deferrals(self, summary: RunSummary, *, limit: int | None) -> None:
        """Resolve Phase A deferrals before the extract queue is read.

        The non-batched ``orchestrator.extract`` has always run
        :class:`PlanStage`; the batched route (``extract --batched`` and the
        worker's phased tick) did not, so a document persisted as ``planned`` /
        ``defer_for_text`` was stranded forever. Phase B buys its sample through
        the real acquisition dispatcher (T0 → T1 → T2/T3, parse caches), so
        a scanned document is OCR'd on the GPU inside a phase window instead of
        being refused by a T0-only read. No window is opened when nothing is
        pending: an empty deferral queue must not load the CUDA stack.
        """
        orchestrator = self.orchestrator
        planner = getattr(orchestrator, "planner", None)
        if planner is None:  # a minimal test double without a planner
            return
        stage = orchestrator.phase_b_stage(allow_convert=self._allow_convert)
        if not stage.pending(limit=limit):
            return
        if not self._allow_convert:
            # Cache-only mode: read stored parses, never convert. A miss stays
            # deferred with its reason recorded.
            stage.run(summary=summary, limit=limit)
            self._fold_phase_b_pages(summary)
            return
        manager = self._phase_manager()
        with manager.acquire_phase(device=self.device, stage="extract") as window:
            if window.device.startswith("cuda"):
                if not self.child_base_argv:
                    # One way (invariant 12): an in-process CUDA context keeps
                    # its VRAM past this window (empty_cache cannot drop a live
                    # context), so the text-model restart would OOM. Without the
                    # child mechanism there is no Phase-B CUDA conversion.
                    raise ServerControlError(
                        "Phase B CUDA conversion requires the conversion child "
                        "(child_base_argv): in-process CUDA keeps its context past "
                        "the window and starves the text-model restart"
                    )
                # Same short-lived conversion child the cycle path uses, so the
                # CUDA context dies with that process before this window
                # restarts the text model. An in-process Docling context keeps
                # its VRAM after empty_cache(); that residual is what failed the
                # restart (drained13g: 14.98/15.00 GiB free).
                # The gate re-checks residency immediately before the child
                # (server pid gone, nvidia-smi floor free) and records
                # child_start/child_end on the window timeline: an overlap with
                # a restart or slot change is then provable, and a card that is
                # still held fails with the holder named instead of starting
                # the child into a guaranteed OOM.
                with manager.conversion_child(window, context="phase_b"):
                    self._plan_deferrals_in_child(summary, window=window, limit=limit)
            else:
                stage.run(summary=summary, limit=limit)
            # Restart the text model only when extraction actually has work:
            # phase B may resolve every deferral to a non-extractable plan
            # (measured: ~10 s and 13-15 GiB held for zero LLM calls). The
            # cycle path starts the server itself when its batch needs it.
            window.restart = bool(self._pending_snapshots(1))
        summary.metadata["phase_b_gpu_window"] = window.as_dict()
        self._fold_phase_b_pages(summary)

    def _fold_phase_b_pages(self, summary: RunSummary) -> None:
        """Count Phase-B converted pages in the run's acquire counters.

        Phase B converts inside its own window (child or in-process), before
        the extract cycles start, and records its pages only under
        ``plan.phase_b.pages_converted_only_when_plausible``. The run summary
        must also carry them as ``pages_converted`` — the counter of the
        window that converted them — or the run's conversion accounting
        silently drops every Phase-B page (the cycles that later read those
        parses are cache hits and correctly convert nothing).
        """
        pages = int(summary.counts.get("plan.phase_b.pages_converted_only_when_plausible") or 0)
        if pages:
            summary.bump("pages_converted", pages)

    def _plan_deferrals_in_child(
        self, summary: RunSummary, *, window: PhaseWindow, limit: int | None
    ) -> None:
        """Run the Phase-B pass in the acquire conversion child.

        Reuses the one child mechanism (``fmd acquire --no-phased`` with a
        summary file, inside the parent's CUDA window): the child resolves the
        deferrals and exits, its CUDA context dies with it, and only then does
        the window restart the text model. A child that cannot run is a hard
        failure carrying the child's own cause (a VRAM reason stays a VRAM
        reason) - never a CPU fallback or a silent continue.
        """
        from fmd.orchestrate.orchestrator import Orchestrator

        extra = ["--phase-b"]
        if limit is not None:
            extra.extend(["--limit", str(limit)])
        payload = Orchestrator._acquire_via_child(
            summary=summary,
            window_device=window.device,
            child_base_argv=self.child_base_argv or [],
            child_runner=self.child_runner,
            line_sink=self.line_sink,
            extra_args=extra,
            run_dir=self.run_dir,
            raw_prefix="phase-b-",
        )
        if payload is None or payload.get("ok") is False or summary.failed:
            reasons = [
                str(entry["reason"])
                for entry in (payload or {}).get("failures", [])
                if isinstance(entry, dict) and entry.get("reason")
            ]
            if not reasons:
                # The child died before writing a summary: the helper recorded
                # the reason (spawn failed / summary missing/unreadable).
                reasons = [
                    str(entry["reason"])
                    for entry in summary.failures
                    if isinstance(entry, dict) and entry.get("reason")
                ]
            cause = reasons[-1] if reasons else "child_summary_unavailable"
            raise ServerControlError(f"Phase B acquisition child failed: {cause}")

    def run(
        self,
        *,
        limit: int | None = None,
        dry_run: bool = False,
        stop_event: threading.Event | None = None,
    ) -> RunSummary:
        orchestrator = self.orchestrator
        self._corpus_counted = False
        summary = RunSummary(
            run_id=orchestrator.run_id_factory(),
            stage="extract",
            started_at=utcnow(),
            dry_run=dry_run,
        )
        # Mirror the non-batched ``orchestrator.extract`` mode label so a
        # ``--batched --from-cache`` / ``--no-acquire`` run reports the same
        # ``metadata.mode`` the operator expects (dry runs override to dry_run).
        summary.metadata["mode"] = (
            "from_cache" if self.from_cache else ("no_acquire" if self.no_acquire else "live")
        )
        reject_server_control_off()
        if not dry_run and self._allow_convert and self.controller is None:
            raise ServerControlError(
                "the batched extractor needs a server controller: configure "
                "acquire.yaml:batch.server_script (or pass a controller). The "
                "CPU/degraded mode was removed (invariant 11)."
            )
        if not dry_run:
            # A deferral is never terminal: resolve it before the queue is read,
            # in every route (chain, standalone --batched, worker tick).
            self._plan_deferrals(summary, limit=limit)
        work = self._resolve_queue(limit=limit, summary=summary)
        if dry_run:
            return self._run_dry(summary, work)
        if not self._allow_convert:
            # --from-cache / --no-acquire: never convert (no Docling/OCR). The
            # acquire phase is skipped entirely — cached parses are extracted,
            # uncached documents are recorded missing_parse_cache + abstained.
            return self._run_cache_only(summary, work, stop_event=stop_event)
        return self._run_cycles(summary, work, stop_event=stop_event)

    # ------------------------------------------------------------------ cache only
    def _run_cache_only(
        self,
        summary: RunSummary,
        work: list[WorkItem],
        *,
        stop_event: threading.Event | None = None,
    ) -> RunSummary:
        """Extract from cached parses only — zero conversion, zero Docling.

        The batched ``--from-cache`` / ``--no-acquire`` path: there is no GPU
        window to manage (nothing converts), so the server is left as the
        operator left it — exactly like the non-batched ``extract`` — and the
        run is labelled ``server_control: cache_only`` so it is never mistaken
        for a server-managed batch. A document without a cached parse is
        deferred to acquire (``missing_parse_cache`` + a bounded retry row,
        parked at the bound), never converted and never a stage failure.
        """
        stop = stop_event if stop_event is not None else threading.Event()
        self._stop = stop
        summary.bump("selected", len(work))
        cached = [item for item in work if item.cache_hit]
        uncached = [item for item in work if not item.cache_hit]
        for item in uncached:
            # No parse is a deferral to acquire, never a stage failure: record
            # the bounded retry row (parked at the bound) and keep going.
            defer_missing_parse(
                summary,
                item.snapshot,
                item.document,
                snapshots=self.orchestrator.snapshots,
                documents=self.orchestrator.documents,
                retry_policy=self._retry_policy(),
                url=item.url,
            )
        if cached and not stop.is_set():
            extractor = self._extractor(allow_convert=False)
            extractor.run(
                summary=summary,
                selected=[item.snapshot for item in cached],
                force=self.force,
            )
        elif not stop.is_set():
            # No cached document this run, but a pending gap-fill request is
            # work of its own (it targets an already-extracted snapshot).
            self._drain_gapfill_requests(summary)
        summary.bump("cycles", 1 if cached else 0)
        summary.metadata["batch_pages"] = self.batch_pages
        summary.metadata["device"] = self.device
        summary.metadata["keep_server"] = self.keep_server
        summary.metadata["server_control"] = "cache_only"
        attempted = summary.counts.get("extracted", 0) + summary.counts.get("abstained", 0)
        summary.failed = summary.failed or (
            attempted > 0
            and summary.counts.get("extracted", 0) == 0
            and summary.counts.get("skipped", 0) == 0
        )
        return self._finish(summary, dry_run=False)

    # ------------------------------------------------------------ queue selection
    def _pending_snapshots(self, limit: int | None) -> list[Any]:
        """The extract queue, exactly as ``_resolve_queue`` selects it.

        ``--force`` widens the queue (no resume-key filter); the same arguments
        feed the drain decision after Phase B and the work plan itself, so the
        two can never disagree about whether extraction has something to do.
        ``limit=None`` drains the queue (no silent 500, ARCH-21) via the one
        shared ``fetch_extractable`` selection.
        """
        return fetch_extractable(
            self.orchestrator.snapshots,
            None if self.force else self.tool_version,
            limit=limit,
            prompt_versions=None if self.force else current_prompt_refs(),
            model=None if self.force else self._resume_model(),
            prefer_unprocessed=self.force,
            derivation_version=None if self.force else DERIVATION_VERSION,
            schema_versions=None if self.force else current_schema_versions(),
        )

    def _resolve_queue(self, *, limit: int | None, summary: RunSummary) -> list[WorkItem]:
        orchestrator = self.orchestrator
        # --force widens the queue exactly like non-batched orchestrator.extract:
        # no resume-key filter, so snapshots already extracted are selected
        # again (the extractor then runs the ForcedExtractPipeline, which never
        # skips via _already_extracted). Never-extracted snapshots come first,
        # so --force cannot re-mine the same oldest ids forever while fresh
        # documents wait behind them.
        pending = self._pending_snapshots(limit)
        # The queue at cycle start: the real-work gate waives its minimum when
        # nothing was queued (a drained stage), and still fails a non-empty
        # queue that extracted nothing.
        summary.bump("queued", len(pending))
        cache = self._parse_cache()
        work: list[WorkItem] = []
        for snapshot in pending:
            document = orchestrator.documents.get(snapshot.document_id)
            target, reason = (
                (None, "missing_document")
                if document is None
                else target_for_document(document, snapshot.id)
            )
            if target is None:
                summary.bump("abstained")
                summary.outcomes.append(
                    {
                        "snapshot_id": snapshot.id,
                        "document_id": snapshot.document_id,
                        "url": getattr(document, "url", None),
                        "outcome": "abstained",
                        "reason": reason,
                    }
                )
                continue
            cache_hit = False
            known_pages: int | None = None
            if cache is not None:
                try:
                    cache_hit = self._has_parse(snapshot.sha256)
                    if cache_hit:
                        known_pages = self._pages_for(snapshot.sha256)
                except Exception as exc:  # plan only: cache trouble is not a plan failure
                    logger.warning(
                        "cache peek failed while planning %s: %s", snapshot.sha256[:12], exc
                    )
                    cache_hit = False
            work.append(
                WorkItem(
                    snapshot=snapshot,
                    document=document,
                    url=getattr(document, "url", None),
                    cache_hit=cache_hit,
                    known_pages=known_pages,
                )
            )
        return work

    # ------------------------------------------------------------------ dry run
    def _run_dry(self, summary: RunSummary, work: list[WorkItem]) -> RunSummary:
        """The cycle plan: documents, known pages, expected cache hits.

        Nothing is written and no model URL is contacted: dry-run reads the
        queue and the cache table only. Pages of uncached documents are
        reported as unknown (they become known exactly when conversion does).
        """
        cycles: list[dict[str, Any]] = []
        remaining = list(work)
        cycle_index = 0
        while remaining:
            cycle_index += 1
            # Same sizing rule as the live cycle (CR-62/CR-65): measured
            # cached pages via _pages_for and the same probe cap, so a dry
            # plan's first cycle composes exactly like the live first cycle.
            batch = take_batch(
                remaining,
                batch_pages=self.batch_pages,
                pages_for=self._pages_for,
                probe_cap=self.probe_cap,
            )
            if not batch:
                break
            remaining = remaining[len(batch) :]
            known = sum(int(item.known_pages or 0) for item in batch)
            cycles.append(
                {
                    "cycle": cycle_index,
                    "documents": [
                        {
                            "snapshot_id": item.snapshot.id,
                            "document_id": item.snapshot.document_id,
                            "url": item.url,
                            "cache_hit": item.cache_hit,
                            "known_pages": item.known_pages,
                        }
                        for item in batch
                    ],
                    "known_pages": known,
                    "unknown_pages_documents": sum(1 for item in batch if not item.known_pages),
                    "expected_cache_hits": sum(1 for item in batch if item.cache_hit),
                    "expected_conversions": sum(1 for item in batch if not item.cache_hit),
                }
            )
            summary.bump("planned", len(batch))
            summary.bump("cache_hits_expected", sum(1 for item in batch if item.cache_hit))
            summary.bump("to_convert", sum(1 for item in batch if not item.cache_hit))
        summary.bump("cycles", len(cycles))
        summary.metadata["cycles"] = cycles
        summary.metadata["batch_pages"] = self.batch_pages
        summary.metadata["mode"] = "dry_run"
        summary.metadata["server_control"] = SCRIPTED if self.controller is not None else "none"
        return self._finish(summary, dry_run=True)

    # ------------------------------------------------------------------ cycles
    def _run_cycles(
        self,
        summary: RunSummary,
        work: list[WorkItem],
        *,
        stop_event: threading.Event | None = None,
    ) -> RunSummary:
        # SIGINT (or an injected stop event, e.g. a worker shutting down) ends
        # the run between documents and cycles; the finally below still stops
        # the server, so an interrupt never leaves one running.
        stop = stop_event if stop_event is not None else threading.Event()
        self._stop = stop  # visible to the child-runner seam for interrupt checks
        restore_signal = _install_sigint(stop)
        controller = self.controller
        if controller is None:
            raise ServerControlError(
                "the batched extractor needs a server controller (invariant 11)"
            )
        stage = self._acquisition_stage()
        self._prefetch_buffer = (
            PrefetchBuffer(
                store=self._store_for_prefetch(),
                depth=self.prefetch_depth,
                max_bytes=self.prefetch_max_mib * 1024 * 1024,
                stop=stop,
            )
            if self.prefetch_depth > 0
            else None
        )
        # The shared phase manager owns the per-cycle server lifecycle. The
        # prefetch hook runs between the restart and the readiness poll — the
        # GPU window is open and the poll loop leaves the CPU idle — exactly
        # where the inline version used to submit it.
        cycle_index = 0
        converter_devices: dict[str, int] = {}
        conversion_seconds = 0.0
        window_skipped_reasons: dict[str, int] = {}
        try:
            remaining = list(work)
            self._phases = self._phase_manager(
                on_restarted=lambda window: self._submit_prefetch(remaining, self._prefetch_buffer)
            )
            # Size-aware slots: during extraction the text model owns the card,
            # and the useful parallelism depends on each document's prompt
            # size (llama.cpp -c is TOTAL across -np slots). The server is
            # reconfigured per phase through the same controller, recorded.
            self._slot_server = SlotServer(
                controller=controller,
                policy=self._slot_policy(),
                poll_timeout_s=self.poll_timeout_s,
            )
            while remaining and not stop.is_set():
                cycle_index += 1
                # The configured batch.pages is the ceiling; under measured
                # VRAM pressure this cycle retries with fewer pages/documents
                # (halved, floor one document), never on another device.
                budget = self.batch_pages
                queue_before = list(remaining)
                attempt = 0
                while True:
                    attempt += 1
                    cycle_summary = self._run_cycle(
                        cycle_index,
                        remaining,
                        stage,
                        stop,
                        summary=summary,
                        page_budget=budget,
                        attempt=attempt,
                        can_shrink=budget > 1,
                    )
                    retry = cycle_summary.metadata.get("vram_retry")
                    if not isinstance(retry, dict):
                        break
                    shrunk = max(1, budget // 2)
                    if shrunk >= budget:  # defensive: one page is the floor
                        break
                    self._record_vram_shrink(
                        summary,
                        cycle=cycle_index,
                        attempt=attempt,
                        from_pages=budget,
                        to_pages=shrunk,
                        detail=retry,
                    )
                    budget = shrunk
                    # Retry the same work: parses written by the aborted attempt
                    # are cached, so the smaller window sees them as cache hits.
                    remaining[:] = queue_before
                _merge(summary, cycle_summary)
                for device, count in (
                    cycle_summary.metadata.get("converter_devices") or {}
                ).items():
                    converter_devices[str(device)] = converter_devices.get(str(device), 0) + int(
                        count
                    )
                conversion_seconds += float(cycle_summary.metadata.get("conversion_seconds") or 0.0)
                window = cycle_summary.metadata.get("gpu_window")
                if isinstance(window, dict) and not window.get("opened", True):
                    reason = str(window.get("reason") or "unknown")
                    window_skipped_reasons[reason] = window_skipped_reasons.get(reason, 0) + 1
                if cycle_summary.metadata.get("abort"):
                    summary.fail(
                        "extract",
                        str(cycle_summary.metadata.get("abort_reason") or "cycle aborted"),
                        cycle=cycle_index,
                    )
                    break
                if not stop.is_set() and int(cycle_summary.counts.get("selected", 0)) == 0:
                    # Nothing was consumed: the child deferred its whole
                    # selection on the page budget. A deferral is an outcome,
                    # not a failure, but retrying the same queue would spin
                    # forever - leave the documents queued for the next run.
                    stalled = {
                        "cycle": cycle_index,
                        "queued": len(remaining),
                        "deferred": int(cycle_summary.counts.get("deferred", 0)),
                        "needs_review": int(cycle_summary.counts.get("needs_review", 0)),
                        "reason": "no_documents_consumed",
                    }
                    summary.metadata["stalled_cycle"] = stalled
                    self.line_sink(
                        f"[batch] cycle={cycle_index} consumed no documents "
                        f"(deferred={stalled['deferred']}); {len(remaining)} left queued"
                    )
                    break
            # A pending gap-fill re-extraction is real work even when the
            # document queue was empty. Drain it on every non-interrupted run,
            # not only when --keep-server left the text model up: the drain
            # starts the server itself when the last cycle stopped it, and the
            # final stop below tears it down. One command closes the loop.
            if not stop.is_set() and not summary.failed:
                self._drain_gapfill_requests(summary, controller=controller)
        finally:
            # Snapshot the interruption BEFORE tearing down: PrefetchBuffer.close
            # sets the same event to end its worker, which is not a run interrupt.
            interrupted = stop.is_set()
            restore_signal()
            if self._prefetch_buffer is not None:
                self._prefetch_buffer.close()
                if self._prefetch_buffer.evicted:
                    # The byte cap did its job: these documents were read live
                    # instead of being buffered. Visible, never silent.
                    summary.metadata["prefetch_evicted"] = self._prefetch_buffer.evicted
                self._prefetch_buffer = None
            if self._slot_server is not None:
                # ONE restore per run, after every conversion window: the
                # geometry is kept between cycles because a change is a full
                # 26B reload and the next window stops the server anyway.
                self._restore_slots(summary, interrupted=interrupted)
                self._slot_server.close()
                self._slot_server = None
            if not self.keep_server:
                try:
                    controller.stop()
                except Exception as exc:
                    summary.fail("server_control", f"final stop failed: {exc}")
        self._record_slot_restart_cost(summary)
        summary.bump("cycles", cycle_index)
        summary.metadata["batch_pages"] = self.batch_pages
        # What the converters ACTUALLY used this run (T0 is CPU-only), next to
        # what the operator asked for. Never one presented as the other.
        summary.metadata["device_requested"] = self.device
        summary.metadata["converter_devices"] = dict(sorted(converter_devices.items()))
        summary.metadata["device"] = (
            "+".join(sorted(converter_devices)) if converter_devices else "none"
        )
        # The execution path, not a device: a run that only replayed cached
        # parses used no converter at all and must not report one.
        summary.metadata["execution_path"] = "conversion" if converter_devices else "cache_only"
        summary.metadata["conversion_seconds"] = round(conversion_seconds, 3)
        if window_skipped_reasons:
            summary.metadata["gpu_window_skipped_reasons"] = dict(
                sorted(window_skipped_reasons.items())
            )
        summary.metadata["keep_server"] = self.keep_server
        summary.metadata["server_control"] = SCRIPTED
        attempted = summary.counts.get("extracted", 0) + summary.counts.get("abstained", 0)
        summary.failed = summary.failed or (
            attempted > 0
            and summary.counts.get("extracted", 0) == 0
            and summary.counts.get("skipped", 0) == 0
        )
        return self._finish(summary, dry_run=False)

    def _sizing_policy(self) -> Any:
        """The acquire policy the cache keys are derived from (lazy, cached)."""
        if self._sizing_policy_instance is None:
            from fmd.acquire.tiers import AcquirePolicy

            self._sizing_policy_instance = AcquirePolicy.load(
                acquire=self.orchestrator.registry.acquire
            )
        return self._sizing_policy_instance

    def _resume_model(self) -> str | None:
        """The model every extracting tier uses (``None`` when it varies)."""
        router = getattr(self.orchestrator, "router", None)
        if router is None:
            return None
        return resume_model_for(router, self._sizing_policy())

    def _retry_policy(self) -> Any:
        """The bounded retry policy (orchestrator override, else the registry)."""
        if self._retry_policy_instance is None:
            configured = getattr(self.orchestrator, "retry_policy", None)
            if configured is None:
                from fmd.orchestrate.retry import RetryPolicy

                configured = RetryPolicy.load()
            self._retry_policy_instance = configured
        return self._retry_policy_instance

    def _window_decision(self, to_convert: list[Any]) -> tuple[bool, str]:
        """Does this batch justify stopping the text model for a CUDA window?

        Every cache-missing document is probed with the CPU T0 parser: only a
        document that would escalate to T1/T2 can use CUDA. A batch that is all
        cache hits or all T0 conversions therefore never pays the stop/restart
        (measured: 14.1 s restart + 18.3 s window for 0.143 s of conversion).
        A probe that cannot decide (unreadable bytes, T0 unavailable) opens the
        window: a CUDA tier is never silently run on CPU (invariant 11).
        """
        requested = (self.device or "").split(":", 1)[0].lower()
        if requested not in {"cuda", "auto"}:
            # Explicit cpu: the manager resolves cpu without stopping the
            # server, so the existing window path is kept unchanged.
            return True, "device_explicit"
        if not to_convert:
            return False, "all_cache_hits"
        policy = self._sizing_policy()
        probe_t0 = self.t0 or t0_extract
        store = self._store_for_prefetch()
        buffer = self._prefetch_buffer
        for snapshot in to_convert:
            # Prefer bytes the double buffer already read (off-thread, inside
            # the previous window) over a fresh store read.
            data = buffer.take(snapshot.sha256) if buffer is not None else None
            if data is None:
                try:
                    data = store.get(snapshot.sha256)
                except Exception as exc:
                    logger.warning(
                        "store read failed while deciding the CUDA window for %s: %s",
                        snapshot.sha256[:12],
                        exc,
                    )
                    return True, "probe_unavailable"
            if not _is_pdf(data, snapshot.content_type):
                # Text/HTML decode is CPU-only by construction (no tier run).
                continue
            try:
                base = apply_anomaly_guard(probe_t0(data), policy)
            except Exception as exc:
                logger.warning(
                    "T0 probe failed while deciding the CUDA window for %s: %s",
                    snapshot.sha256[:12],
                    exc,
                )
                return True, "probe_failed"
            if base.ocr_anomaly:
                continue
            decision = plan_tiers(probe(base, policy), policy)
            if decision.tier != "T0":
                return True, f"tier_{decision.tier.lower()}"
            # T0 is the final tier for these bytes: keep the probe parse so the
            # conversion that follows is a cache hit, never a second read of
            # the same document (the probe + convert double parse).
            t0_cache = self._t0_parse_cache()
            if t0_cache is not None:
                parsed = finalize_t0(base, policy=policy)
                if cacheable(parsed):
                    t0_cache.store_parse(snapshot.sha256, parsed, policy)
        return False, "t0_only_batch"

    @contextlib.contextmanager
    def _kept_server_phase(self, cycle: RunSummary, reason: str, stop_event: Any = None):
        """The no-CUDA equivalent of an acquire window: the server stays up.

        A batch whose cache-missing documents all plan to T0 converts on CPU,
        so stopping and restarting the 26B text model around it buys nothing
        and the server is needed right after for extraction. The device is
        pinned to cpu for the body (a conversion can never touch CUDA while the
        model holds the card), and readiness is ensured before extraction.
        """
        window = PhaseWindow(
            requested=self.device,
            device="cpu",
            control="none",
            reason=f"window_skipped:{reason}",
            restart=False,
        )
        restore = pin_device_env("cpu")
        try:
            yield window
        finally:
            restore()
        if stop_event is not None and stop_event.is_set():
            cycle.metadata.setdefault("gpu_window", {})["server"] = "not_started_interrupted"
            return
        controller = self.controller
        assert controller is not None
        try:
            started = time.perf_counter()
            controller.start()
            window.start_s = time.perf_counter() - started
            started = time.perf_counter()
            controller.wait_ready(self.poll_timeout_s)
            window.wait_ready_s = time.perf_counter() - started
            window.ready = True
        except Exception:
            # Never leave a half-started server behind.
            with contextlib.suppress(Exception):
                controller.stop()
            raise
        cycle.metadata.setdefault("gpu_window", {}).update(
            {
                "server_start_s": round(window.start_s or 0.0, 3),
                "server_wait_ready_s": round(window.wait_ready_s or 0.0, 3),
            }
        )

    def _submit_prefetch(self, remaining: list[WorkItem], buffer: PrefetchBuffer) -> None:
        """Candidates for the next cycle's acquire phase, read off-thread.

        Only *uncached* documents need bytes: a cached parse goes straight to
        the extract phase without touching the store. Batch sizing follows the
        same boundary rule the live cycle applies, so the prefetch covers what
        the next window will plausibly convert (a bounded guess; a miss only
        costs a live read later).
        """
        candidates = take_batch(
            remaining,
            batch_pages=self.batch_pages,
            pages_for=self._pages_for,
            probe_cap=self.probe_cap,
        )
        shas = [
            item.snapshot.sha256
            for item in candidates
            if self._pages_for(item.snapshot.sha256) is None
        ]
        buffer.submit(shas[: self.prefetch_depth])

    def _record_vram_shrink(
        self,
        summary: RunSummary,
        *,
        cycle: int,
        attempt: int,
        from_pages: int,
        to_pages: int,
        detail: dict[str, Any],
    ) -> None:
        """Record one measured shrink: halve the batch, never change device.

        The record (cycle, attempt, before/after pages, measured free and
        required GiB) lands on the run summary so the decision is auditable
        from the ledger alone, and one line makes it visible in the run log.
        """
        record = {
            "cycle": cycle,
            "attempt": attempt,
            "from_pages": from_pages,
            "to_pages": to_pages,
            "scope_documents": detail.get("scope_documents"),
            "free_gib": detail.get("free_gib"),
            "required_gib": detail.get("required_gib"),
            "waited_s": detail.get("waited_s"),
            "reason": detail.get("reason"),
        }
        summary.metadata.setdefault("batch_shrinks", []).append(record)
        metrics_emit(
            "extract",
            "vram_shrink",
            status="ok",
            batch_pages_from=from_pages,
            batch_pages_to=to_pages,
            free_gib=record["free_gib"],
            required_gib=record["required_gib"],
        )
        self.line_sink(
            f"[batch] vram_pressure cycle={cycle} attempt={attempt} "
            f"batch_pages={from_pages}->{to_pages} "
            f"free_gib={record['free_gib']} required_gib={record['required_gib']} "
            f"reason={record['reason']}"
        )

    @staticmethod
    def _vram_short_from_rows(rows: Any, current: dict[str, Any] | None) -> dict[str, Any] | None:
        """The first VRAM-short failure among outcome rows, else ``current``.

        Reads the same stable reasons the window and the OCR preflight emit
        (prefixed or bare), so a mid-window shortfall is retried smaller
        instead of being mistaken for a document verdict.
        """
        if current is not None:
            return current
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            reason = row.get("reason")
            if reason and is_resource_short_reason(reason):
                return {
                    "reason": str(reason),
                    "detail": row.get("detail"),
                    "free_gib": row.get("free_gib"),
                    "required_gib": row.get("required_gib"),
                    "snapshot_id": row.get("snapshot_id"),
                    "document_id": row.get("document_id"),
                }
        return None

    def _run_cycle(
        self,
        cycle_index: int,
        remaining: list[WorkItem],
        stage: AcquisitionStage,
        stop: threading.Event,
        *,
        summary: RunSummary,
        page_budget: int | None = None,
        attempt: int = 1,
        can_shrink: bool = False,
    ) -> RunSummary:
        """One cycle: stop → acquire a page-batch → start → extract from cache.

        The batch grows **during the acquisition phase**, one document at a
        time: a document is taken only while the converted page total is below
        the limit; its pages join the total exactly when its conversion (or
        cache hit) completes. A document with a *known* page count (cached
        row) that would cross the limit is never started — it stays at the
        head of the queue for the next cycle. An uncached document's size is
        unknowable before conversion, so it is taken, converted **in full**
        (never truncated), and if it crosses the limit it is the last document
        of the cycle. No document is ever split, and extraction covers exactly
        the documents that acquired a parse this cycle.
        """
        controller = self.controller
        if controller is None:
            raise ServerControlError(
                "the batched extractor needs a server controller (invariant 11)"
            )
        manager = self._phases
        if manager is None:
            raise ServerControlError(
                "the batched extractor has no phase manager: run() must build it first"
            )
        cycle = RunSummary(
            run_id=self.orchestrator.run_id_factory(),
            stage="extract",
            started_at=utcnow(),
        )
        cycle.metadata["cycle"] = cycle_index
        started = time.perf_counter()
        remaining_before = len(remaining)
        abort: str | None = None
        acquired: list[WorkItem] = []
        total_pages = 0
        line_pages = 0
        #: Conversion-only wall time (the acquire window body, excluding the
        #: server stop/restart around it): the honest denominator for pages/min.
        conversion_seconds = 0.0
        #: Run-local facts for this cycle, one entry per acquired document:
        #: the page count, whether it came from cache or live conversion, and
        #: the device its converter actually used (never the env pin).
        acquired_pages: dict[int, int] = {}
        cache_hit_ids: set[int] = set()
        converted_ids: set[int] = set()
        converter_devices: dict[str, int] = {}
        #: This attempt's page ceiling: the configured batch.pages, halved by
        #: the caller on each measured VRAM shortfall (never a static cap).
        budget = max(int(page_budget if page_budget is not None else self.batch_pages), 1)
        #: Set when this attempt could not get enough VRAM: the caller retries
        #: with a smaller budget, or the cycle fails honestly when it cannot.
        vram_short: dict[str, Any] | None = None
        # Plan the batch before any window: the plan reads cached page counts
        # only, and the CUDA decision below must be made *before* the text model
        # is stopped. Boundary rule: known/cache-hit documents consume pages in
        # the parent; uncached ones are the conversion scope. The child enforces
        # the page budget itself (a document that crosses is finished in full),
        # so an uncached document is never split.
        # Bounded planning (CR-65): one shared rule (plan_batch) — known
        # pages charge the budget, unknown-page documents are capped at
        # probe_cap for this cycle, so _pages_for peeks and window-decision
        # probes never scale with the whole queue. The rest stays in
        # `remaining` for later cycles and is reported, never lost.
        planned, unknown_planned = plan_batch(
            remaining,
            batch_pages=budget,
            pages_for=self._pages_for,
            probe_cap=self.probe_cap,
        )
        to_convert = [item.snapshot for item, known in planned if known is None]
        cycle.metadata["planning"] = {
            "probe_cap": self.probe_cap,
            "unknown_planned": unknown_planned,
            "planned_documents": len(planned),
            "remaining_documents": max(len(remaining) - len(planned), 0),
        }
        if len(remaining) > len(planned):
            cycle.bump("deferred_by_probe_cap", len(remaining) - len(planned))
        open_window, window_reason = self._window_decision(to_convert)
        # Shrinking is only work reduction when the conversion scope holds
        # more than one document: a single document runs in full (never
        # truncated), so a smaller page budget cannot make it fit. At that
        # floor VRAM pressure is an honest failure (invariant 11).
        shrinkable = can_shrink and len(to_convert) > 1
        cycle.metadata["gpu_window"] = {
            "opened": open_window,
            "reason": window_reason,
            "requested_device": self.device,
        }
        cycle.bump("gpu_windows" if open_window else "gpu_window_skipped")
        try:
            # 1-2) acquisition for this batch. A conversion that may need CUDA
            #      gets the shared phase manager's window: ensure stopped → pin
            #      the device env → acquire (zero LLM calls) → restart the
            #      server and wait for /health. A T0-only batch runs on CPU and
            #      never stops/restarts the server (it is needed right after).
            if open_window:
                phase = manager.acquire_phase(device=self.device, stage="extract", stop_event=stop)
            else:
                phase = self._kept_server_phase(cycle, window_reason, stop_event=stop)
            with phase as window:
                conversion_started = time.perf_counter()
                # The converter follows the window-resolved device, never the
                # raw request (auto/cuda:N would otherwise bypass the preflight).
                stage.device = window.device
                if window.vram_wait_s:
                    cycle.metadata.setdefault("gpu_window", {})["vram_wait_s"] = round(
                        window.vram_wait_s, 3
                    )
                use_child = window.device.startswith("cuda") and self.child_base_argv
                inline_stage = stage if open_window else self._acquisition_stage(device="cpu")

                child_outcomes: dict[int, dict[str, Any]] = {}
                child_attempted: set[int] = set()
                if use_child and to_convert and not stop.is_set():
                    from fmd.orchestrate.orchestrator import Orchestrator

                    # ONE child for the whole window: its CUDA context dies on
                    # exit, before the manager restarts the 26B + 64k server.
                    extra = [
                        "--snapshot-ids",
                        ",".join(str(snapshot.id) for snapshot in to_convert),
                        "--pages",
                        str(budget),
                    ]
                    # Same residency gate as the Phase-B child: re-check the
                    # server is stopped and the card is free right before the
                    # CUDA context is built, and record the child on the
                    # window timeline.
                    with manager.conversion_child(window, context="cycle"):
                        payload = Orchestrator._acquire_via_child(
                            summary=cycle,
                            window_device=window.device,
                            child_base_argv=self.child_base_argv or [],
                            child_runner=self.child_runner,
                            # The cycle's own `[batch] cycle=` line is the one that
                            # matters; the child streams progress to stderr.
                            line_sink=None,
                            extra_args=extra,
                            run_dir=self.run_dir,
                            # One file pair per attempt: a retry never overwrites
                            # the captured logs of the attempt that hit VRAM
                            # pressure.
                            raw_prefix=(
                                f"cycle-{cycle_index}-"
                                if attempt <= 1
                                else f"cycle-{cycle_index}-retry-{attempt}-"
                            ),
                        )
                    vram_short = self._vram_short_from_rows(
                        (payload or {}).get("outcomes", []), vram_short
                    )
                    if (
                        payload is None or payload.get("ok") is False or cycle.failed
                    ) and vram_short is None:
                        # Never continue as if the batch converted: a failed
                        # child is an honest cycle failure (abort below) —
                        # unless the card was short, in which case the cycle
                        # retries smaller instead (never on CPU).
                        abort = "child_conversion_failed"
                        cycle.fail("acquire", abort, cycle=cycle_index)
                        cycle.metadata["abort"] = True
                        cycle.metadata["abort_reason"] = abort
                    for outcome in (payload or {}).get("outcomes", []):
                        snapshot_id = outcome.get("snapshot_id")
                        if snapshot_id is None:
                            continue
                        child_attempted.add(int(snapshot_id))
                        # needs_review converted its pages too (and was parked):
                        # carry it so the page budget and the not-extractable
                        # report stay honest, while it is never extracted. A
                        # known page count of 0 is still a known outcome.
                        if (
                            outcome.get("outcome")
                            in {
                                "converted",
                                "cache_hit",
                                "needs_review",
                            }
                            and outcome.get("pages") is not None
                        ):
                            child_outcomes[int(snapshot_id)] = outcome

                # Resolve in priority order. An outcome of "abstained",
                # "acquisition_failed" or "refused" was attempted and failed ⇒
                # pop but do not acquire; no outcome at all means the child's
                # page budget left that document for the next cycle ⇒ keep it
                # at the queue head.
                # Child path only: the in-process path below consumes the same
                # planned prefix itself.
                for item, known in planned:
                    if not use_child or total_pages >= budget:
                        break
                    if known is not None:
                        remaining.pop(0)
                        total_pages += known
                        line_pages += known
                        acquired.append(item)
                        acquired_pages[int(item.snapshot.id)] = known
                        cache_hit_ids.add(int(item.snapshot.id))
                        continue
                    outcome = child_outcomes.get(int(item.snapshot.id))
                    if outcome is None:
                        if int(item.snapshot.id) not in child_attempted:
                            # The child's page budget deferred this document:
                            # leave it at the queue head for the next cycle.
                            break
                        # Attempted but failed (abstained / acquisition_failed):
                        # pop it, exactly as the in-process path did, and carry
                        # on with the next document in the batch.
                        remaining.pop(0)
                        continue
                    remaining.pop(0)
                    pages_after = int(outcome["pages"])
                    total_pages += pages_after
                    line_pages += pages_after
                    acquired.append(item)
                    acquired_pages[int(item.snapshot.id)] = pages_after
                    if outcome.get("outcome") == "cache_hit":
                        cache_hit_ids.add(int(item.snapshot.id))
                    else:
                        converted_ids.add(int(item.snapshot.id))
                    device = outcome.get("device")
                    if device:
                        converter_devices[str(device)] = converter_devices.get(str(device), 0) + 1

                if not use_child:
                    # In-process conversion: an explicit CPU request, or a
                    # caller that supplied no child argv. The stage already
                    # follows the window's resolved device. The batch was
                    # planned at document boundaries above, so this consumes
                    # exactly that prefix: a known-size document that would
                    # cross is never started.
                    for item, known in planned:
                        if stop.is_set() or total_pages >= budget:
                            break
                        if known is not None:
                            remaining.pop(0)
                            total_pages += int(known)
                            line_pages += int(known)
                            acquired.append(item)
                            acquired_pages[int(item.snapshot.id)] = int(known)
                            cache_hit_ids.add(int(item.snapshot.id))
                            continue
                        buffer = self._prefetch_buffer
                        data_for = (
                            (lambda sha, b=buffer: b.take(sha)) if buffer is not None else None
                        )
                        outcomes_before = len(cycle.outcomes)
                        inline_stage.run(
                            summary=cycle,
                            selected=[item.snapshot],
                            dry_run=False,
                            data_for=data_for,
                        )
                        # Only this document's own row: a document the stage
                        # skipped (parked between queue resolution and now)
                        # appends nothing, and the previous row is not its.
                        row = cycle.outcomes[-1] if len(cycle.outcomes) > outcomes_before else {}
                        pages_after = row.get("pages")
                        if pages_after is None:
                            pages_after = self._pages_for(item.snapshot.sha256)
                        remaining.pop(0)
                        if pages_after is None:
                            continue
                        total_pages += int(pages_after)
                        line_pages += int(pages_after)
                        acquired.append(item)
                        acquired_pages[int(item.snapshot.id)] = int(pages_after)
                        if row.get("outcome") == "cache_hit":
                            cache_hit_ids.add(int(item.snapshot.id))
                        elif row.get("outcome") in {"converted", "needs_review"}:
                            # needs_review converted its pages too: the page
                            # budget must see them even though no parse stored.
                            converted_ids.add(int(item.snapshot.id))
                        device = row.get("device")
                        if device:
                            converter_devices[str(device)] = (
                                converter_devices.get(str(device), 0) + 1
                            )
                # One detection point for both routes: the child's adopted
                # outcomes and the in-process stage's rows carry the same
                # stable reasons. A VRAM shortfall here means "the card ran
                # out mid-window", never "the document is bad".
                vram_short = self._vram_short_from_rows(cycle.outcomes, vram_short)
                conversion_seconds = time.perf_counter() - conversion_started
            # The window's timeline is per-cycle evidence (stop time, verified
            # free VRAM, child start/end, restart): keep it on the cycle so an
            # overlap is provable, never inferred from log interleaving.
            cycle.metadata.setdefault("gpu_window", {}).update(
                {
                    "timeline": list(window.timeline),
                    "vram_baseline_gib": window.vram_baseline_gib,
                    "vram_after_gib": window.vram_after_gib,
                    "vram_at_child_start_gib": window.vram_at_child_start_gib,
                    "child_seconds": window.child_seconds,
                    "vram_conversion_peak_mib": window.vram_conversion_peak_mib,
                    "vram_conversion_samples": window.vram_conversion_samples,
                }
            )
            if not open_window and abort is None:
                escalated = sorted(
                    {
                        str(row.get("tier"))
                        for row in cycle.outcomes
                        if row.get("outcome") == "converted" and row.get("tier") in {"T1", "T2"}
                    }
                )
                if escalated:
                    # The T0 probe said no CUDA tier would run, but conversion
                    # escalated. Never quietly run a CUDA tier on CPU while the
                    # text model holds the card (invariant 11): record and stop.
                    abort = "cuda_tier_outside_window"
                    cycle.fail("acquire", abort, cycle=cycle_index, tiers=escalated)
                    cycle.metadata["abort"] = True
                    cycle.metadata["abort_reason"] = abort
            # The window exited: the manager has restarted the server (or
            # skipped it for an interrupt) and the prefetch hook already ran.
            # 4) extract exactly the documents whose parse the cache holds.
            #    After a CUDA window the text model is resident again, so that
            #    extraction is CACHE-ONLY: a parse that was not stored (T3/
            #    needs_review, a stale policy digest, a store refusal) cannot
            #    be extracted and is reported with its exact reason + pages
            #    instead of a misleading missing_parse_cache abstain. An inline
            #    CUDA conversion there is a guaranteed VRAM abort (the card
            #    keeps <1 GiB with the server up) and shrinking cannot help a
            #    single document; a cache miss is resolved by the next acquire
            #    window. The kept-server route is the one exception: the T0
            #    probe proved every document converts on CPU and extraction
            #    needs the text. A cacheable T0 parse was stored by the probe,
            #    so this is a cache hit; conversion stays allowed so a
            #    non-cacheable T0 parse (review/anomaly) is recorded, not
            #    silently dropped.
            if acquired and not stop.is_set() and abort is None and vram_short is None:
                # The kept-server route still converts inline, so every acquired
                # document is usable there; after a window extraction is
                # cache-only and only a stored parse is extractable.
                extractable = (
                    self._extractable_after_acquire(acquired, acquired_pages, cycle)
                    if open_window
                    else list(acquired)
                )
                if extractable:
                    extractor = self._extractor(allow_convert=not open_window)
                    snapshots = [item.snapshot for item in extractable]
                    # The acquire counters were already recorded by the window (or
                    # are normalised below): the extractor must not count the same
                    # parse again. The whole-corpus unplanned tally is counted once
                    # per run, never once per cycle.
                    count_unplanned = not self._corpus_counted
                    extractor.run(
                        summary=cycle,
                        selected=snapshots,
                        force=self.force,
                        count_acquire=False,
                        count_unplanned=count_unplanned,
                        phases=self._slot_phases(extractable, cycle, still_queued=list(remaining)),
                    )
                    if count_unplanned:
                        self._corpus_counted = True
        except InsufficientVramError as exc:
            # The window could not open: the card stayed below the converter
            # floor after the bounded wait. Retry smaller, or fail honestly.
            vram_short = exc.as_dict()
        except ServerControlError as exc:
            abort = f"server_control_failed: {exc}"
            cycle.fail("server_control", str(exc), cycle=cycle_index)
            cycle.metadata["abort"] = True
            cycle.metadata["abort_reason"] = abort
        except AcquisitionFailed as exc:
            reason = str(getattr(exc, "reason", None) or exc)
            if is_resource_short_reason(reason) and shrinkable:
                # A starved card is not a document verdict: retry the cycle
                # with fewer pages/documents, never on another device.
                vram_short = {"reason": reason, "detail": str(exc)}
            else:
                abort = f"acquisition_failed: {reason}"
                cycle.fail("acquire", abort, cycle=cycle_index)
                cycle.metadata["abort"] = True
                cycle.metadata["abort_reason"] = abort
        finally:
            # A window-owning cycle stops the server on every exit path unless
            # explicitly kept: a start failure, a conversion abort, an LLM
            # failure, Ctrl-C mid-cycle. A no-window cycle never stopped it, so
            # it leaves it running for extraction and the next cycle; the
            # run-final finally still stops it.
            if open_window and not self.keep_server:
                try:
                    controller.stop()
                except Exception as exc:
                    cycle.fail("server_control", f"stop after cycle failed: {exc}")
        if vram_short is not None and abort is None:
            # Measured VRAM pressure. With room to shrink, hand the cycle back
            # to the caller for a smaller retry; at the floor (one document/
            # window) fail honestly with the measured numbers. There is no
            # CPU branch here on purpose (invariant 11).
            if shrinkable:
                cycle.metadata["vram_retry"] = {**vram_short, "scope_documents": len(to_convert)}
            else:
                detail = str(vram_short.get("detail") or vram_short.get("reason") or "")
                abort = f"insufficient_vram: {detail}" if detail else "insufficient_vram"
                cycle.fail(
                    "acquire",
                    abort,
                    cycle=cycle_index,
                    **{
                        key: vram_short[key]
                        for key in ("free_gib", "required_gib", "waited_s", "snapshot_id")
                        if vram_short.get(key) is not None
                    },
                )
                cycle.metadata["abort"] = True
                cycle.metadata["abort_reason"] = abort
        seconds = time.perf_counter() - started
        selected_count = remaining_before - len(remaining)
        converted_pages = sum(acquired_pages.get(sid, 0) for sid in converted_ids)
        # One authoritative, run-local value per acquire-owned counter. The
        # stage/child and the extractor both wrote into these keys; the cycle's
        # own bookkeeping is the only source that is disjoint by construction
        # (selected ≥ parsed = cache_hits + converted, pages = processed).
        cycle.counts["selected"] = selected_count
        cycle.counts["parsed"] = len(acquired)
        cycle.counts["cache_hits"] = len(cache_hit_ids)
        cycle.counts["converted"] = len(converted_ids)
        cycle.counts["pages"] = line_pages
        cycle.counts["pages_converted"] = converted_pages
        cycle.metadata["converter_devices"] = dict(sorted(converter_devices.items()))
        cycle.metadata["conversion_seconds"] = round(conversion_seconds, 3)
        cycle.metadata["device_requested"] = self.device
        # No converter ran (all cache hits): the honest device is "none", and
        # the execution path says why. "cache" is a path, never a device.
        device_label = "+".join(sorted(converter_devices)) if converter_devices else "none"
        cycle.metadata["device"] = device_label
        cycle.metadata["execution_path"] = "conversion" if converter_devices else "cache_only"
        self._emit_line(
            cycle_index,
            documents=len(acquired),
            pages=line_pages,
            pages_converted=converted_pages,
            cache_hits=len(cache_hit_ids),
            seconds=seconds,
            conversion_seconds=conversion_seconds,
            device=device_label,
        )
        metrics_emit(
            "extract",
            f"cycle:{cycle_index}",
            device=device_label,
            documents=len(acquired),
            pages=line_pages,
            cache_hits=len(cache_hit_ids),
            duration_ms=int(seconds * 1000),
            status=(
                "interrupted"
                if stop.is_set()
                else ("aborted" if abort else ("vram_retry" if vram_short is not None else "ok"))
            ),
        )
        cycle.metadata["abort"] = cycle.metadata.get("abort", False)
        if stop.is_set():
            cycle.metadata["interrupted"] = True
        summary.bump("llm_calls", cycle.counts.get("llm_calls", 0))
        return cycle

    def _extractable_after_acquire(
        self,
        acquired: list[WorkItem],
        acquired_pages: dict[int, int],
        cycle: RunSummary,
    ) -> list[WorkItem]:
        """Acquired documents whose parse the cache actually holds.

        A window-owning cycle is followed by a CACHE-ONLY extraction, so a
        parse the cache refused (T3/``needs_review``, a store refusal, a stale
        policy digest) cannot be extracted. Re-running the extractor on it
        would only record a misleading ``missing_parse_cache`` abstain; the
        refusal is reported with its exact reason and the pages it cost
        instead, so the waste is visible in the summary. A document with no
        acquisition row is kept: absence of a row is not evidence that nothing
        was stored.
        """
        rows = {
            int(row["snapshot_id"]): row
            for row in cycle.outcomes
            if isinstance(row, dict) and row.get("snapshot_id") is not None
        }
        extractable: list[WorkItem] = []
        for item in acquired:
            snapshot_id = int(item.snapshot.id)
            row = rows.get(snapshot_id)
            if row is None:
                # Absence of a row is not evidence that nothing was stored, but
                # the cache is: a document whose parse it does not hold is not
                # extractable. Defer it to acquire instead of producing a
                # misleading missing_parse_cache abstain.
                if self._has_parse(item.snapshot.sha256):
                    extractable.append(item)
                    continue
                defer_missing_parse(
                    cycle,
                    item.snapshot,
                    item.document,
                    snapshots=self.orchestrator.snapshots,
                    documents=self.orchestrator.documents,
                    retry_policy=self._retry_policy(),
                    url=item.url,
                )
                continue
            if row.get("outcome") == "cache_hit" or row.get("stored"):
                extractable.append(item)
                continue
            not_cached = row.get("not_cached") or {}
            reason = str(not_cached.get("reason") or row.get("reason") or "not_stored")
            pages = int(acquired_pages.get(snapshot_id) or row.get("pages") or 0)
            cycle.bump(f"not_extractable:{reason}")
            cycle.bump("pages_not_extractable", pages)
            review = row.get("review") or {}
            cycle.outcomes.append(
                {
                    "snapshot_id": item.snapshot.id,
                    "document_id": item.snapshot.document_id,
                    "url": item.url,
                    "outcome": "not_extractable",
                    "reason": reason,
                    "pages": pages,
                    "tier": row.get("tier"),
                    # The specific T3 cause (artifacts unavailable, Indic
                    # fallback, legacy font, sparse scan, ...), never lost.
                    "review_reason": not_cached.get("review_reason"),
                    "review_detail": not_cached.get("review_detail"),
                    "reasons": list(review.get("reasons") or []),
                }
            )
        return extractable

    def _emit_line(
        self,
        cycle: int,
        *,
        documents: int,
        pages: int,
        pages_converted: int,
        cache_hits: int,
        seconds: float,
        conversion_seconds: float,
        device: str,
    ) -> None:
        # Throughput is converted pages over conversion time: cached pages cost
        # no conversion, and the LLM extraction after the window is not
        # conversion work. The old line divided all pages by the whole cycle.
        per_min = (
            (pages_converted / (conversion_seconds / 60.0))
            if conversion_seconds > 0 and pages_converted
            else 0.0
        )
        self.line_sink(
            f"[batch] cycle={cycle} documents={documents} pages={pages} "
            f"pages_converted={pages_converted} cache_hits={cache_hits} "
            f"seconds={seconds:.1f} conversion_seconds={conversion_seconds:.1f} "
            f"pages_per_min={per_min:.1f} device={device}"
        )

    def _finish(self, summary: RunSummary, *, dry_run: bool) -> RunSummary:
        summary.finish()
        recorder = getattr(self.orchestrator, "_record", None)
        if recorder is not None:
            return recorder(summary, dry_run=dry_run)
        return summary


def _merge(master: RunSummary, cycle: RunSummary) -> None:
    for key, value in cycle.counts.items():
        if key == "llm_calls":
            continue  # already forwarded by the cycle
        master.bump(key, value)
    master.outcomes.extend(cycle.outcomes)
    master.failures.extend(cycle.failures)
    # Whole-corpus tallies are computed once per run; keep the by-reason detail
    # on the outer summary (metadata is not merged wholesale). Slot scheduling
    # records are per-phase evidence: accumulate them across cycles so the run
    # summary alone shows every server reconfiguration and document group.
    for key in ("corpus_unplanned", "slot_sizing"):
        if key in cycle.metadata:
            master.metadata[key] = cycle.metadata[key]
    # A failed conversion child's kept summary (artifact path, or the bounded
    # embed when the run has no directory) is incident evidence: the cycle that
    # produced it is merged into the run summary, so it must survive the merge.
    for key in ("child_summary", "child_summary_bytes", "child_summary_artifact"):
        if key in cycle.metadata:
            master.metadata[key] = cycle.metadata[key]
    for key in ("slot_restarts", "slot_phases"):
        if key in cycle.metadata:
            master.metadata.setdefault(key, []).extend(cycle.metadata[key])
    # CUDA-window timelines are per-cycle proof (stop, verified VRAM, child
    # start/end, restart): accumulate them so the run summary alone can prove
    # no restart or slot change overlapped a conversion child.
    gpu_window = cycle.metadata.get("gpu_window")
    if isinstance(gpu_window, dict) and gpu_window.get("timeline"):
        master.metadata.setdefault("gpu_window_timelines", []).append(
            {
                "cycle": cycle.metadata.get("cycle"),
                **{
                    key: gpu_window.get(key)
                    for key in (
                        "opened",
                        "device",
                        "vram_baseline_gib",
                        "vram_after_gib",
                        "vram_at_child_start_gib",
                        "child_seconds",
                        "vram_conversion_peak_mib",
                        "vram_conversion_samples",
                        "timeline",
                    )
                },
            }
        )
    if cycle.failed:
        master.failed = True


def _stderr_line(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


__all__ = [
    "BatchedRunner",
    "PrefetchBuffer",
    "SCRIPTED",
    "ScriptServerController",
    "ServerControlError",
    "ServerController",
    "WorkItem",
    "plan_batch",
    "resolve_script",
    "take_batch",
]
