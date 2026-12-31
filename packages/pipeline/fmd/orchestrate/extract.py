"""Extract orchestration: pick planned snapshots, run the extract pipeline.

The pipeline itself (WS-D) owns PDF tiering, guided JSON and span validation.
This module owns the queue: which snapshot to process, which entity and family
it belongs to, and what to do when those are not resolvable. A document that
cannot be extracted is recorded as an abstention with a reason code; it is never
written as a silent empty success.

Since migration 0003 the queue is SQL, not JSON-in-a-header: selection reads
``documents.extraction_family`` / ``documents.entity_id``, and
:func:`fmd.extract.pipeline.target_for_document` turns those columns into an
``ExtractTarget``. Documents that were never planned are counted separately
(``unplanned``) so the run ledger shows exactly how much evidence the crawl
stage left behind.

Resumability: selection is ``snapshots.list_extractable(tool_version)`` and the
pipeline skips a snapshot already extracted at the same
``tool_version + prompt_version``, so re-running after an interruption resumes
instead of duplicating evidence.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from fmd.acquire.errors import ACQUISITION_FAILED_PREFIX
from fmd.concurrency import ordered_parallel_map
from fmd.db.repositories import ClaimsRepo, ExtractionsRepo, SectionsRepo, SnapshotsRepo
from fmd.extract.chunking import CHUNK_BUDGET_EXHAUSTED, CHUNK_FAILED_PREFIX
from fmd.extract.pipeline import (
    ExtractFocus,
    ExtractPipeline,
    ExtractTarget,
    build_router,
    focus_already_answered,
    target_for_document,
)
from fmd.extract.prompts import current_prompt_refs
from fmd.extract.schemas import current_schema_versions
from fmd.extract.validate import DERIVATION_VERSION, Rejection
from fmd.gapfill.config import load_gapfill_config
from fmd.orchestrate.ledger import RunSummary
from fmd.orchestrate.retry import (
    RETRY_BACKOFF,
    RETRY_EXHAUSTED,
    RetryPolicy,
    clear_failure,
    is_exhausted,
    park_document,
    reason_with_settlement,
    record_and_maybe_park,
    record_failure,
    retry_gate,
    review_park_reason,
    settle_terminal,
)
from fmd.orchestrate.slots import SlotPhase
from fmd.plan.gates import AdmissionPolicy
from fmd.plan.versioning import PLANNER_VERSION_FALLBACK

logger = logging.getLogger(__name__)

DEFAULT_TOOL_VERSION = "1.0.0"

#: Page size for queue-drain reads. A page is not a cap: with no explicit
#: limit the queue is read in full (ARCH-21) — this only bounds one fetch.
EXTRACTABLE_PAGE_SIZE = 500


def fetch_extractable(
    snapshots: Any,
    tool_version: Any,
    *,
    limit: int | None = None,
    **kwargs: Any,
) -> list[Any]:
    """The extract queue: explicit ``limit`` bounds it, ``None`` drains it.

    One shared selection for acquire / extract / batched so the three stages
    can never disagree about the queue (and no silent Python-default 500
    truncates a run — CR-70/ARCH-21). With ``limit=None`` the repo query is
    re-read with a doubling page until a short page proves the queue ended;
    rows are deduped by snapshot id in case the queue moved between reads.
    """
    if limit is not None:
        return list(snapshots.list_extractable(tool_version, int(limit), **kwargs))
    page = EXTRACTABLE_PAGE_SIZE
    seen: set[Any] = set()
    rows: list[Any] = []
    while True:
        fetched = list(snapshots.list_extractable(tool_version, page, **kwargs))
        for row in fetched:
            key = getattr(row, "id", None)
            if key is None or key not in seen:
                seen.add(key)
                rows.append(row)
        if len(fetched) < page:
            return rows
        page *= 2


#: Plan reason written when a snapshot's chunk windows exhausted their retries.
EXTRACT_RETRY_EXHAUSTED_PREFIX = "extract_retry_exhausted:"

#: Stable reason for a queue document whose parse is not in the cache. The
#: parse is the acquisition stage's job, so this is a deferral, never a failure.
MISSING_PARSE_REASON = "missing_parse_cache"


@dataclass
class _DocumentWork:
    """One document's resolved unit of work, handed from a worker to the ledger.

    Built on a worker thread (target resolution + the pipeline call), consumed
    on the main thread: ``result`` or ``error`` is set, never both, and a
    document without a target carries its abstention ``reason``.
    """

    snapshot: Any
    document: Any
    target: ExtractTarget | None = None
    reason: str | None = None
    result: Any = None
    error: BaseException | None = None
    #: A bounded retry attempt was written to the ledger before this run; the
    #: post-run settlement must not count the same attempt twice.
    attempt_recorded: bool = False
    #: This unit came from the focused gap-fill drain, not the document queue:
    #: a successful extraction is counted as a focused re-extraction as well
    #: as in the ``extracted`` total (which truthfully reports all work).
    focused: bool = False


class ForcedExtractPipeline(ExtractPipeline):
    """``extract --force`` re-runs a snapshot even at the same tool version.

    Only the skip predicate changes; validation, spans, cost and audit are the
    pipeline's own code, never duplicated here.
    """

    def _already_extracted(
        self,
        snapshot_id: int,
        prompt_ref: str,
        model: str | None = None,
        schema_version: str | None = None,
    ) -> bool:
        return False


class CountingRouter:
    """Delegating router wrapper that counts LLM calls for the run summary.

    ``llm_calls`` in the extract summary counts every routed call of the run —
    extraction, chunk windows and the verification pass alike. Everything else
    (``models``, budgets, providers) delegates untouched, so the pipeline and
    verifier cannot tell the difference.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        #: Workers call concurrently; the counter is the summary's llm_calls.
        self._lock = threading.Lock()
        self.calls = 0

    @property
    def models(self) -> Any:
        return self._inner.models

    def call(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            self.calls += 1
        return self._inner.call(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class Extractor:
    def __init__(
        self,
        *,
        snapshots: SnapshotsRepo | Any,
        documents: Any,
        extractions: ExtractionsRepo | Any,
        claims: ClaimsRepo | Any,
        entities: Any,
        store: Any,
        router: Any,
        tool_version: str = DEFAULT_TOOL_VERSION,
        pipeline_factory: Any = None,
        verifier: Any | None = None,
        verifier_factory: Any = None,
        verify: bool = True,
        predicates: Any | None = None,
        sections: SectionsRepo | Any | None = None,
        parse_cache: Any | None = None,
        t2_parse_cache: Any | None = None,
        t0_parse_cache: Any | None = None,
        t0: Any = None,
        t1: Any | None = None,
        allow_convert: bool = True,
        retry_policy: RetryPolicy | None = None,
        concurrency: int = 1,
        window_concurrency: int = 1,
        gapfill_requests: Any | None = None,
        gapfill_max_attempts: int | None = None,
        gapfill_cooldowns: Any | None = None,
        admission: AdmissionPolicy | None = None,
        planner_version: str | None = None,
    ) -> None:
        self.snapshots = snapshots
        self.documents = documents
        self.extractions = extractions
        self.claims = claims
        self.entities = entities
        self.store = store
        self.router = router
        self.tool_version = tool_version
        #: Bounded retry for failed/uncovered chunk windows (migration 0015).
        self.retry_policy = retry_policy or RetryPolicy.load()
        self.pipeline_factory = pipeline_factory
        self.verifier = verifier
        self.verifier_factory = verifier_factory
        self.verify = verify
        self.predicates = predicates
        #: Section-tree repo (W8); ``None`` keeps the outline audit-only.
        self.sections = sections
        #: Parse cache (W10). ``None`` keeps the fused inline-conversion path.
        self.parse_cache = parse_cache
        #: T2 parse cache (wave v1-w3); threaded into the pipeline.
        self.t2_parse_cache = t2_parse_cache
        #: T0 parse cache; threaded into the pipeline.
        self.t0_parse_cache = t0_parse_cache
        #: Injected T0/T1 tier callables (test seams), passed to the pipeline.
        self.t0 = t0
        self.t1 = t1
        #: ``False`` for ``--from-cache`` / ``--no-acquire``: a missing cached
        #: parse is recorded (``missing_parse_cache``), never converted inline.
        self.allow_convert = allow_convert
        #: Bounded pools (models.yaml ``extract``): documents in flight at once
        #: and chunk windows prefetched inside one document. 1 is the serial
        #: path, byte-for-byte the pre-concurrency behaviour.
        self.concurrency = max(1, int(concurrency))
        self.window_concurrency = max(1, int(window_concurrency))
        #: Gap-fill re-extraction queue (migration 0020). Pending requests run
        #: first, with a targeted focus, through the normal pipeline.
        self.gapfill_requests = gapfill_requests
        #: Durable attempt bound per (snapshot, field) request (config/gapfill.yaml
        #: ``budgets.max_attempts_per_field``): a request at the bound that
        #: produced no value is settled failed at consume time instead of
        #: staying consumed forever. ``None`` reads the registry, like
        #: ``RetryPolicy.load()`` above.
        gapfill_budgets = (
            load_gapfill_config().budgets
            if gapfill_max_attempts is None or gapfill_cooldowns is not None
            else None
        )
        self.gapfill_max_attempts = (
            int(gapfill_max_attempts)
            if gapfill_max_attempts is not None
            else gapfill_budgets.max_attempts_per_field
        )
        #: Cooldown ledger for gap-fill pairs whose attempt produced no value.
        #: A retryable no-value consume leaves the request ``consumed``, and the
        #: only requeue path is gap-fill re-planning the same gap - a whole agent
        #: loop per cycle for no output. Parking the pair here keeps it out of
        #: collection until its backoff elapses (or forever once spent), using
        #: the same ledger and bounds as a stalled planner. ``None`` (a minimal
        #: test fake) keeps the ledger inert.
        self.gapfill_cooldowns = gapfill_cooldowns
        #: The registry's cooldown bounds, read once; only needed with the ledger.
        self._gapfill_budgets = gapfill_budgets if gapfill_cooldowns is not None else None
        #: Post-acquisition admission gates (relevance + programme) applied to
        #: every acquired text before any model call. Built from the registry by
        #: the orchestrator; ``None`` keeps minimal test doubles inert.
        self.admission = admission
        #: Version of the planning rules (config/plan.yaml). A terminal
        #: admission refusal records it in its settlement fingerprint, so a
        #: later rules change re-opens the verdict exactly once while an
        #: unrelated entity hint never does. Production threads the registry's.
        self.planner_version = str(planner_version or PLANNER_VERSION_FALLBACK)
        #: A human decision outranks the automatic admission gate (the repo
        #: reads the append-only review audit; fakes may not implement it).
        self.human_reviewed = getattr(self.documents, "has_human_review", None)
        self._counting_router: CountingRouter | None = None
        self._verifier_ready = False
        self._verifier_cost = 0.0
        self._verifier_exhausted = False
        self._verifier_error: str | None = None

    def _pipeline(self, *, force: bool, allow_convert: bool | None = None) -> ExtractPipeline:
        cls = ForcedExtractPipeline if force else ExtractPipeline
        if self.pipeline_factory is not None:
            return self.pipeline_factory(cls)
        router = self._counting_router if self._counting_router is not None else self.router
        return cls(
            router,
            snapshots=self.snapshots,
            extractions=self.extractions,
            claims=self.claims,
            store=self.store,
            tool_version=self.tool_version,
            sections=self.sections,
            entities=self.entities,
            parse_cache=self.parse_cache,
            t2_parse_cache=self.t2_parse_cache,
            t0_parse_cache=self.t0_parse_cache,
            t0=self.t0,
            t1=self.t1,
            allow_convert=self.allow_convert if allow_convert is None else allow_convert,
            window_concurrency=self.window_concurrency,
            predicates=self.predicates,
            admission=self.admission,
            human_reviewed=self.human_reviewed if callable(self.human_reviewed) else None,
        )

    def run(
        self,
        *,
        summary: RunSummary,
        limit: int | None = None,
        force: bool = False,
        selected: list[Any] | None = None,
        count_acquire: bool = True,
        count_unplanned: bool = True,
        phases: Iterable[SlotPhase] | None = None,
    ) -> None:
        # Explicit zeros for the contract §3 extract counters: an absent key
        # reads as "not looked" downstream, so a clean run must say t3=0
        # (not omit t3) for the coverage equation queued = accounted to be
        # checkable from the summary alone.
        for key in (
            "t3",
            "skipped",
            "reused",
            "deferred",
            "abstained",
            "acquisition_failed",
            "chunk_failed_windows",
            "chunk_budget_exhausted",
            "abstain_unflagged",
            "refused",
        ):
            summary.counts.setdefault(key, 0)
        if count_unplanned:
            self._count_unplanned(summary)
        # One counter for every routed call of this run (extraction, chunk
        # windows, verification): the summary's ``llm_calls``.
        self._counting_router = CountingRouter(self.router) if self.router is not None else None
        pipeline = self._pipeline(force=force)
        if selected is not None:
            # Batched mode (W10): the runner hands over exactly the snapshots
            # of one page-batch; the queue is not re-read here.
            pending = list(selected)
        else:
            # Selection and the per-document skip share one resume key:
            # (tool_version, prompt_version, model, schema_version,
            # derivation_version). A document extracted with a different
            # prompt, model, schema or derivation stays in the queue instead
            # of being hidden by a tool_version-only SQL filter.
            resume = getattr(pipeline, "resume_model", None)
            # No silent 500 (ARCH-21): limit=None drains the queue.
            pending = fetch_extractable(
                self.snapshots,
                None if force else self.tool_version,
                limit=limit,
                prompt_versions=None if force else current_prompt_refs(),
                model=None if force else (resume() if callable(resume) else None),
                derivation_version=None if force else DERIVATION_VERSION,
                schema_versions=None if force else current_schema_versions(),
            )
        verifier = self._get_verifier()
        if verifier is not None:
            verifier.start_run()
        # One in-flight extraction per snapshot: a snapshot queued twice (a
        # stale frontier row, a partial resume plus a gap-fill request) would
        # otherwise be read twice and its claims superseded by its own repeat.
        pending, deduplicated = _dedupe_by_snapshot(pending)
        if deduplicated:
            summary.bump("queue_deduplicated", deduplicated)
        # Targeted re-extractions first: a gap-fill request is a normal extract
        # call with a narrower focus, never a direct claim write.
        handled: set[int] = set()
        if self.gapfill_requests is not None and not force:
            handled = self._consume_gapfill_requests(
                pipeline, summary, verifier, count_acquire=count_acquire
            )
        if handled:
            before = len(pending)
            pending = [snapshot for snapshot in pending if int(snapshot.id) not in handled]
            if before != len(pending):
                summary.bump("queue_deduplicated", before - len(pending))
        if selected is None:
            # The documents handed to the extraction loop, after dedupe and
            # gap-fill handling: the real-work gate waives its minimum when
            # nothing was queued (a drained stage) and judges every queued
            # document against its recorded outcome. A caller that hands over
            # `selected` items already counted them (batched mode).
            summary.bump("queued", len(pending))
        # Documents are independent units (own snapshot, own extraction row, own
        # claims), so they run in a bounded pool of ``concurrency`` against the
        # server's slots. Outcomes are consumed in queue order: counters and
        # outcome records stay deterministic whatever finishes first, and every
        # side effect (verification, summary, verifier budget) runs on this
        # thread, never in a worker.
        #
        # ``phases`` (the size-aware slot scheduler) overrides the single pool:
        # each phase carries its own slot count and document group, and the
        # per-phase worker cap is the smaller of the configured pool and the
        # slots actually served - never more requests than the server can hold,
        # never a chunk-window prefetch wider than one slot.
        groups: Iterable[SlotPhase]
        if phases is not None:
            groups = phases
        else:
            groups = (SlotPhase(slots=self.concurrency, items=tuple(pending)),)
        for phase in groups:
            items = list(phase.items)
            if not items:
                continue
            workers = max(1, min(self.concurrency, int(phase.slots)))
            if phases is not None:
                # A phase served by one slot must not prefetch two chunk windows:
                # they would queue behind the single slot, not run in parallel.
                pipeline.window_concurrency = max(1, min(self.window_concurrency, int(phase.slots)))
            for _snapshot, work, error in ordered_parallel_map(
                lambda snapshot: self._extract_one(pipeline, snapshot),
                items,
                max_workers=workers,
            ):
                if error is not None:  # scheduler-level failure: never swallowed
                    raise error
                assert work is not None
                self._handle_outcome(summary, work, verifier, count_acquire=count_acquire)

        if verifier is not None:
            summary.metadata["verifier"] = {
                "model": getattr(verifier, "model", None),
                "prompt_version": getattr(getattr(verifier, "prompt", None), "ref", None),
                "estimated_cost_usd": round(self._verifier_cost, 6),
                "budget_exhausted": self._verifier_exhausted,
                "error": self._verifier_error,
            }
        if self._counting_router is not None:
            summary.bump("llm_calls", self._counting_router.calls)
            self._counting_router = None

    # ------------------------------------------------------------------ gap-fill requests
    def _consume_gapfill_requests(
        self,
        pipeline: ExtractPipeline,
        summary: RunSummary,
        verifier: Any | None,
        *,
        count_acquire: bool,
    ) -> set[int]:
        """Run every pending focused re-extraction, then settle each request.

        Requests are grouped by snapshot: one focused call answers every field
        pending for that document, so N gaps cost one read, not N whole-document
        re-reads. ``--limit`` bounds document extraction only: the request queue
        is drained whole (live run #4 left requests pending because the limit was
        applied here too).

        Cache-only by contract: the origin document was extracted before, so its
        parse is stored; a missing parse is deferred to acquire, never converted
        here. Conversion is CUDA work and the text model is resident whenever
        this runs (it is the same extractor), so a converting focused read would
        put Docling/OCR beside the 26B on the one GPU - measured in drained13w as
        ``cuda_unavailable_vram`` at 1.04 GiB free for 4 requests. The focused
        pipeline is therefore built with ``allow_convert=False`` regardless of
        the run's setting.

        A request the held extraction already answered (resolved, or a terminal
        ``not_in_source``/``not_requested``) is settled against that extraction
        with no model call. A request that needs a new look reuses the existing
        extraction row where one exists (no duplicate row, hinted windows only)
        and is ledgered as a bounded retry attempt first. The resulting claims
        are ordinary claims - validated spans, supersede, verification - because
        this is the same pipeline. Returns the snapshot ids handled here so the
        document queue does not extract them a second time.
        """
        if self.allow_convert:
            # Same factory as the run (test doubles included), but a focused
            # re-read must never start a CUDA conversion beside the resident
            # text model: a miss is recorded and deferred, not converted.
            pipeline = self._pipeline(force=False, allow_convert=False)
        pending = self.gapfill_requests.list_pending()
        if not pending:
            return set()
        summary.bump("gapfill_requests_pending", len(pending))
        groups: dict[int, list[Any]] = {}
        order: list[int] = []
        for request in pending:
            snapshot_id = int(request.snapshot_id)
            if snapshot_id not in groups:
                order.append(snapshot_id)
            groups.setdefault(snapshot_id, []).append(request)
        handled: set[int] = set()
        for snapshot_id in order:
            requests = groups[snapshot_id]
            snapshot = self.snapshots.get(snapshot_id)
            document = self.documents.get(snapshot.document_id) if snapshot is not None else None
            target, reason = (
                self._target(snapshot, document)
                if snapshot is not None
                else (None, "missing_snapshot")
            )
            if target is None:
                for request in requests:
                    self.gapfill_requests.fail(request.id, reason or "unresolved_target")
                    summary.bump("gapfill_request_failed")
                continue
            handled.add(snapshot_id)
            existing = self._latest_extraction(pipeline, target)
            remaining = self._settle_answered_requests(requests, existing, summary)
            if not remaining:
                continue
            focus = ExtractFocus.merge(
                [
                    ExtractFocus(
                        field=request.field,
                        question=request.question,
                        hint=request.hint,
                        predicate=request.predicate,
                        gap_id=request.gap_id,
                    )
                    for request in remaining
                ]
            )
            if len(remaining) > 1:
                summary.bump("gapfill_requests_merged", len(remaining) - 1)
            recorded = False
            if existing is not None:
                refusal = self._reserve_extract_attempt(
                    snapshot, reason=f"gapfill_focus:{focus.field}"
                )
                if refusal is not None:
                    if refusal.startswith(EXTRACT_RETRY_EXHAUSTED_PREFIX):
                        park_document(self.documents, document, reason=refusal)
                        for request in remaining:
                            self.gapfill_requests.fail(request.id, refusal)
                            summary.bump("gapfill_request_failed")
                    else:
                        # Still backing off: the requests stay pending for the
                        # next cycle instead of being settled as failures, and
                        # the deferral records WHY with the retry's due time -
                        # a bare counter hides when the work can run again.
                        row = self._retry_row(self.snapshots, snapshot_id, stage="extract")
                        self._record_gapfill_deferral(
                            summary,
                            snapshot,
                            document,
                            remaining,
                            reason="extract_retry_backoff",
                            detail=refusal,
                            due_at=getattr(row, "next_retry_at", None),
                        )
                    continue
                recorded = True
            try:
                if existing is not None:
                    result = pipeline.run(target, focus=focus, reuse_extraction=True)
                else:
                    result = pipeline.run(target, focus=focus)
            except Exception as exc:  # per-request isolation; reported, never hidden
                for request in remaining:
                    self.gapfill_requests.fail(request.id, f"{type(exc).__name__}: {exc}")
                    summary.bump("gapfill_request_failed")
                self._handle_outcome(
                    summary,
                    _DocumentWork(
                        snapshot=snapshot, document=document, target=target, error=exc, focused=True
                    ),
                    verifier,
                    count_acquire=count_acquire,
                )
                continue
            extraction_id = getattr(result, "extraction_id", None)
            if extraction_id is None:
                acquire = getattr(result, "acquire", None)
                reason = getattr(result, "refused", None) or (
                    acquire.get("reason") if isinstance(acquire, dict) else None
                )
                if reason == MISSING_PARSE_REASON:
                    # The parse is acquire's job: keep the requests pending for
                    # the next run instead of settling them failed. The acquire
                    # retry row (recorded here) bounds the repeats; at the bound
                    # the document parks and its requests are settled against
                    # the park. The deferral carries the due time.
                    row = self._defer_missing_parse(summary, snapshot, document, recorded=recorded)
                    if is_exhausted(row):
                        # The acquire budget is spent and the document is now
                        # parked: no later run can read it, so the requests are
                        # terminal too. Leaving them pending made an exhausted
                        # field look like queued work forever (the drain probe
                        # already reports no work for a spent retry row).
                        for request in remaining:
                            self.gapfill_requests.fail(
                                request.id,
                                f"{ACQUISITION_FAILED_PREFIX}{MISSING_PARSE_REASON}",
                            )
                            summary.bump("gapfill_request_failed")
                        continue
                    self._record_gapfill_deferral(
                        summary,
                        snapshot,
                        document,
                        remaining,
                        reason=MISSING_PARSE_REASON,
                        due_at=getattr(row, "next_retry_at", None),
                    )
                    continue
                else:
                    for request in remaining:
                        self.gapfill_requests.fail(request.id, reason or "no_extraction")
                        summary.bump("gapfill_request_failed")
            else:
                for request in remaining:
                    produced = _focus_resolved(
                        result.outcomes,
                        field=request.field,
                        predicate=request.predicate,
                    )
                    settled = self.gapfill_requests.consume(
                        request.id,
                        int(extraction_id),
                        produced_value=produced,
                        max_attempts=self.gapfill_max_attempts,
                    )
                    if settled.status == "failed":
                        summary.bump("gapfill_request_failed")
                        summary.bump("gapfill_request_field_exhausted")
                    else:
                        summary.bump("gapfill_requests_consumed")
                        if not produced:
                            self._cool_gapfill_retry(request, summary)
            self._handle_outcome(
                summary,
                _DocumentWork(
                    snapshot=snapshot,
                    document=document,
                    target=target,
                    result=result,
                    attempt_recorded=recorded,
                    focused=True,
                ),
                verifier,
                count_acquire=count_acquire,
            )
        return handled

    @staticmethod
    def _retry_row(repo: Any, subject_id: int, *, stage: str) -> Any | None:
        """One subject's retry row, or ``None`` (repository without a ledger)."""
        getter = getattr(repo, "get_retry", None)
        return getter(int(subject_id), stage=stage) if callable(getter) else None

    def _record_gapfill_deferral(
        self,
        summary: RunSummary,
        snapshot: Any,
        document: Any,
        requests: list[Any],
        *,
        reason: str,
        detail: str | None = None,
        due_at: Any | None = None,
    ) -> None:
        """Record one pending gap-fill group that could not run, with its due time.

        A deferral is not a settlement: the requests stay pending, so the next
        cycle or run can run them. But a bare counter cannot answer *when* -
        the drained13t run deferred four requests every cycle while their
        target's retry quietly ran out hours later. The outcome names the
        requests, why they were deferred and the retry clock they wait on.
        """
        entry: dict[str, Any] = {
            "snapshot_id": snapshot.id,
            "document_id": snapshot.document_id,
            "url": getattr(document, "url", None),
            "outcome": "deferred",
            "reason": reason,
            "gapfill_request_ids": [int(request.id) for request in requests],
            "fields": [request.field for request in requests],
        }
        if detail is not None:
            entry["detail"] = detail
        if due_at is not None:
            entry["due_at"] = due_at.isoformat() if hasattr(due_at, "isoformat") else str(due_at)
        summary.outcomes.append(entry)
        summary.bump("gapfill_requests_deferred", len(requests))

    def _cool_gapfill_retry(self, request: Any, summary: RunSummary) -> None:
        """Park a retryable no-output request so gap-fill does not re-plan it.

        A focused re-read that produced no value leaves the request
        ``consumed`` with one bounded attempt left, and the only requeue path is
        gap-fill planning the same gap again - a whole agent loop per cycle for
        no output (drained13ad: the same gaps planned twice with 0 searches,
        0 fetches, 0 observations, 0 frontier appends). The cooldown ledger
        already parks pairs that returned nothing, with the registry's
        exponential backoff and bound, so the attempt is recorded there: the
        pair stays out of collection until the backoff elapses and the retry,
        when it comes, is real gap-fill work instead of a tight loop. The
        request itself stays ``consumed``: at the attempt bound the next
        consume settles it ``failed``/``field_exhausted`` instead.

        The cooldown bound (``stalled_max_attempts``, 3) is above the request
        attempt bound (2), so a retryable request is never parked permanently
        before its retry: at most one no-output attempt per pair exists.
        """
        if self.gapfill_cooldowns is None:
            return
        budgets = self._gapfill_budgets
        if budgets is None:  # the ledger is only wired together with its bounds
            raise RuntimeError("gapfill cooldown ledger wired without its registry bounds")
        self.gapfill_cooldowns.record_stall(
            int(request.snapshot_id),
            str(request.field),
            reason="reextract_no_output",
            max_attempts=budgets.stalled_max_attempts,
            backoff_s=budgets.stalled_backoff_s,
            max_backoff_s=budgets.stalled_max_backoff_s,
        )
        summary.bump("gapfill_retry_cooled")

    def _latest_extraction(self, pipeline: ExtractPipeline, target: ExtractTarget) -> Any | None:
        """The row a focused re-ask would reuse, when the pipeline exposes it."""
        lookup = getattr(pipeline, "latest_extraction", None)
        return lookup(target) if callable(lookup) else None

    def _settle_answered_requests(
        self, requests: list[Any], existing: Any | None, summary: RunSummary
    ) -> list[Any]:
        """Settle requests the held extraction already answers; return the rest.

        Reuse is the cheapest correct answer: the same bytes cannot produce a
        different verdict for a terminal abstain or an already resolved field.
        """
        if existing is None:
            return list(requests)
        structure = getattr(existing, "structure", None)
        remaining: list[Any] = []
        for request in requests:
            focus = ExtractFocus(
                field=request.field,
                question=request.question,
                hint=request.hint,
                predicate=request.predicate,
                gap_id=request.gap_id,
            )
            if focus_already_answered(structure, focus):
                produced = _focus_resolved(
                    (structure or {}).get("outcomes") or (),
                    field=request.field,
                    predicate=request.predicate,
                )
                settled = self.gapfill_requests.consume(
                    request.id,
                    int(existing.id),
                    produced_value=produced,
                    max_attempts=self.gapfill_max_attempts,
                )
                summary.bump("gapfill_request_reused")
                if settled.status == "failed":
                    summary.bump("gapfill_request_failed")
                    summary.bump("gapfill_request_field_exhausted")
                else:
                    summary.bump("gapfill_requests_consumed")
                    if not produced:
                        self._cool_gapfill_retry(request, summary)
            else:
                remaining.append(request)
        return remaining

    def _reserve_extract_attempt(self, snapshot: Any, *, reason: str) -> str | None:
        """Ledger one bounded attempt before repeating an extraction.

        A repeat (partial resume, focused re-ask) is not free: the snapshot's
        ``retry_state`` row counts it, and a spent budget or an unelapsed
        backoff refuses the repeat. Returns the refusal reason or ``None`` when
        the attempt may run now. The caller owns parking a refused document
        (main thread), so no side effect beyond the ledger happens here. A
        repository without the ledger (minimal test fake) is inert: the
        pre-ledger behaviour, unchanged.
        """
        snapshot_id = int(snapshot.id)
        getter = getattr(self.snapshots, "get_retry", None)
        row = getter(snapshot_id, stage="extract") if callable(getter) else None
        gate = retry_gate(row)
        if gate == RETRY_EXHAUSTED:
            return f"{EXTRACT_RETRY_EXHAUSTED_PREFIX}{reason}"
        if gate == RETRY_BACKOFF:
            return f"extract_retry_backoff:{reason}"
        record_failure(
            self.snapshots,
            subject_id=snapshot_id,
            stage="extract",
            reason=reason,
            policy=self.retry_policy,
        )
        return None

    def _defer_missing_parse(
        self, summary: RunSummary, snapshot: Any, document: Any, *, recorded: bool = False
    ) -> Any | None:
        """A queue document without a cached parse is deferred to acquire."""
        return defer_missing_parse(
            summary,
            snapshot,
            document,
            snapshots=self.snapshots,
            documents=self.documents,
            retry_policy=self.retry_policy,
            recorded=recorded,
        )

    # ------------------------------------------------------------------ one document
    def _extract_one(self, pipeline: ExtractPipeline, snapshot: Any) -> _DocumentWork:
        """Resolve and extract one snapshot (worker thread; never raises)."""
        document = self.documents.get(snapshot.document_id)
        target, reason = self._target(snapshot, document)
        work = _DocumentWork(snapshot=snapshot, document=document, target=target, reason=reason)
        if target is None:
            return work
        # A partial extraction resumes only under the bounded retry budget:
        # the attempt is ledgered before any window is re-read.
        pending_resume = getattr(pipeline, "pending_resume", None)
        resume = pending_resume(target) if callable(pending_resume) else None
        if resume is not None and getattr(resume, "has_failures", False):
            refusal = self._reserve_extract_attempt(snapshot, reason="chunk_resume")
            if refusal is not None:
                work.reason = refusal
                return work
            work.attempt_recorded = True
        try:
            work.result = pipeline.run_batch([target])[0]
        except Exception as exc:  # per-document isolation; handled on the main thread
            work.error = exc
        return work

    def _handle_outcome(
        self,
        summary: RunSummary,
        work: _DocumentWork,
        verifier: Any | None,
        *,
        count_acquire: bool = True,
    ) -> None:
        """Fold one document's outcome into the summary (main thread only)."""
        snapshot = work.snapshot
        document = work.document
        target = work.target
        if target is None:
            summary.bump("abstained")
            summary.outcomes.append(
                {
                    "snapshot_id": snapshot.id,
                    "document_id": snapshot.document_id,
                    "url": getattr(document, "url", None),
                    "outcome": "abstained",
                    "reason": work.reason,
                }
            )
            return
        if work.error is not None:
            exc = work.error
            reason = getattr(exc, "reason", None) or type(exc).__name__
            if str(reason).startswith(ACQUISITION_FAILED_PREFIX):
                # A starved GPU is a failed run, not an empty success. The
                # document is parked for review with the stable reason and
                # the summary is marked failed so the CLI exits non-zero.
                self._mark_acquisition_failed(document, str(reason))
                summary.bump("acquisition_failed")
                summary.fail(
                    "extract",
                    str(reason),
                    snapshot_id=snapshot.id,
                    document_id=snapshot.document_id,
                    url=getattr(document, "url", None),
                    detail=str(exc),
                )
                summary.outcomes.append(
                    {
                        "snapshot_id": snapshot.id,
                        "document_id": snapshot.document_id,
                        "url": getattr(document, "url", None),
                        "outcome": "acquisition_failed",
                        "reason": str(reason),
                        "detail": str(exc),
                    }
                )
                logger.error("acquisition failed for snapshot %s: %s", snapshot.id, exc)
                return
            # A failed pass is retried with backoff instead of being retried
            # every run forever; the queue honours the ledger.
            self._settle_extract_retry(
                snapshot, document, reason=str(reason), recorded=work.attempt_recorded
            )
            logger.warning("extraction abstained for snapshot %s: %s", snapshot.id, exc)
            summary.bump("abstained")
            summary.outcomes.append(
                {
                    "snapshot_id": snapshot.id,
                    "document_id": snapshot.document_id,
                    "url": getattr(document, "url", None),
                    "outcome": "abstained",
                    "reason": str(reason),
                    "detail": str(exc),
                }
            )
            return

        if work.reason is not None and work.result is None:
            # The repeat was refused by the bounded retry budget (backoff or a
            # spent ledger): no extraction ran, and the reason is the answer.
            if work.reason.startswith(EXTRACT_RETRY_EXHAUSTED_PREFIX):
                park_document(self.documents, document, reason=work.reason)
            summary.bump("abstained")
            summary.outcomes.append(
                {
                    "snapshot_id": snapshot.id,
                    "document_id": snapshot.document_id,
                    "url": getattr(document, "url", None),
                    "outcome": "abstained",
                    "reason": work.reason,
                }
            )
            return

        result = work.result
        if result.skipped:
            if getattr(result, "reused", False):
                # The focused re-ask was answered by an extraction we already
                # hold: no new row, no new claims, no supersession.
                clear_failure(self.snapshots, subject_id=int(snapshot.id), stage="extract")
                summary.bump("reused")
                summary.outcomes.append(
                    {
                        "snapshot_id": snapshot.id,
                        "document_id": snapshot.document_id,
                        "url": getattr(document, "url", None),
                        "outcome": "reused",
                        "reason": "existing_extraction",
                        "extraction_id": result.extraction_id,
                    }
                )
                return
            refused = getattr(result, "refused", None)
            if refused:
                # The acquired text failed the admission gates (no MLT
                # programme named, or the institution runs none): no model
                # call, no extraction row. Record the terminal reason on the
                # document so the queue stops re-acquiring it, and keep the
                # gate's signals in the outcome for analysis.
                self._settle_extract_retry(snapshot, document)
                recorded = self._record_refusal(document, refused)
                summary.bump("refused")
                summary.bump(f"extract.refused.{refused}")
                if recorded:
                    # Counted apart from the refusal itself: "answered and
                    # settled" is what stops the next cycle from re-offering it.
                    summary.bump("extract.refusal_settled")
                summary.outcomes.append(
                    {
                        "snapshot_id": snapshot.id,
                        "document_id": snapshot.document_id,
                        # The snapshot sha travels with the refused outcome
                        # too (as it does for extracted outcomes below), so
                        # refused_doc incidents stamp artifact refs instead
                        # of reading no_snapshot_sha256.
                        "sha256": getattr(snapshot, "sha256", None),
                        "url": getattr(document, "url", None),
                        "outcome": "refused",
                        "reason": refused,
                        "signals": getattr(result, "refusal", None) or {},
                        "plan_recorded": recorded,
                    }
                )
                return
            acquire = getattr(result, "acquire", None)
            reason = acquire.get("reason") if isinstance(acquire, dict) else None
            if reason == MISSING_PARSE_REASON:
                # No cached parse: a deferral, not a failure. The parse is the
                # acquisition stage's job; this document is retried with
                # backoff (bounded, parked at the limit) and never fails the run.
                self._defer_missing_parse(
                    summary, snapshot, document, recorded=work.attempt_recorded
                )
                return
            if getattr(result, "needs_review", False):
                # T3 (human queue): a decoder loop or a failed script
                # self-check is not evidence. Record the T3 count + anomaly
                # reasons (no claims) — never mislabel it as already-done.
                review = getattr(result, "review", None) or {}
                reasons = list(review.get("reasons") or ["tier_escalation"])
                summary.bump("t3")
                for anomaly in reasons:
                    summary.bump(f"t3_reason:{anomaly}")
                # T3 is a human verdict, not a transient failure: park it once
                # (the queue then skips it) and never clear the retry ledger as
                # if it succeeded. A human review clears the ledger.
                park_reason = review_park_reason(reasons)
                parked = park_document(self.documents, document, reason=park_reason)
                if not parked:
                    # A human decision outranks the park, but the T3 refusal is
                    # still bounded by the snapshot retry ledger.
                    self._settle_extract_retry(snapshot, document, reason=park_reason)
                summary.outcomes.append(
                    {
                        "snapshot_id": snapshot.id,
                        "document_id": snapshot.document_id,
                        "url": getattr(document, "url", None),
                        "outcome": "t3",
                        "tier": "T3",
                        "reason": reasons[0] if reasons else None,
                        "detail": review.get("review_detail"),
                        "reasons": reasons,
                        "review": review,
                        "parked": parked,
                        "park_reason": park_reason if parked else None,
                    }
                )
                return
            # Already extracted with nothing left to resume: settled.
            self._settle_extract_retry(snapshot, document)
            summary.bump("skipped")
            summary.outcomes.append(
                {
                    "snapshot_id": snapshot.id,
                    "document_id": snapshot.document_id,
                    "outcome": "skipped",
                    "reason": "already_extracted",
                }
            )
            return

        rejected = len(result.rejections)
        verification = self._verify(result, verifier)
        summary.bump("extracted")
        if work.focused:
            # Every focused-drain extraction success counts once here, whether
            # or not the document was chunked: keying this on the drain path
            # (not on chunking.focused) is what makes the counter honest for
            # single-window re-reads too. `extracted` above stays the total.
            summary.bump("focused_reextractions")
        summary.bump("claims", len(result.claims))
        summary.bump("rejected_claims", rejected)
        superseded = len(getattr(result, "superseded", None) or [])
        if superseded:
            summary.bump("superseded", superseded)
        superseded_without_successor = int(getattr(result, "superseded_without_successor", 0) or 0)
        if superseded_without_successor:
            summary.bump("superseded_without_successor", superseded_without_successor)
        unknown_breakdown = _unknown_breakdown(result)
        unknown = None if unknown_breakdown is None else sum(unknown_breakdown.values())
        if unknown is not None:
            summary.bump("unknown", unknown)
        flags = _abstain_flags(result)
        flags_by_reason = _flags_by_reason(flags)
        for reason, count in flags_by_reason.items():
            summary.bump(f"abstain_reason:{reason}", count)
        unflagged = _unflagged_abstentions(result)
        if unflagged:
            summary.bump("abstain_unflagged", unflagged)
        acquire = self._record_acquire(summary, result, count=count_acquire)
        entry: dict[str, Any] = {
            "snapshot_id": snapshot.id,
            "document_id": snapshot.document_id,
            # The snapshot sha travels with the outcome so incident
            # artifact_refs can resolve the exact bytes offline (the DB
            # join the logs manager already makes is the fallback).
            "sha256": getattr(snapshot, "sha256", None),
            "url": getattr(document, "url", None),
            "content_type": getattr(snapshot, "content_type", None),
            "outcome": "extracted",
            "extraction_id": result.extraction_id,
            "family": target.family,
            "entity_id": target.entity_id,
            "claims": len(result.claims),
            "rejected": rejected,
        }
        if superseded:
            entry["superseded"] = superseded
        if superseded_without_successor:
            entry["superseded_without_successor"] = superseded_without_successor
        doc = getattr(result, "doc", None)
        if doc is not None:
            # INPUT footprint the extractor actually read: the logs manager
            # turns it into per-document context tokens (char/4 estimate
            # unless a served tokenizer measures the stored text).
            entry["input_chars"] = len(doc.text)
        if unknown is not None:
            entry["unknown"] = unknown
            entry["unknown_by_outcome"] = unknown_breakdown
        if flags:
            entry["flags"] = flags
            entry["flags_by_reason"] = flags_by_reason
        if unflagged:
            entry["abstain_unflagged"] = unflagged
        if isinstance(acquire, dict):
            entry["acquire"] = acquire
        chunking = getattr(result, "chunking", None)
        if isinstance(chunking, dict) and chunking.get("mode") == "chunked":
            # W4: a long document was windowed. Surface the chunk outcome so
            # a partial pass (some windows failed) or a capped pass (the
            # window budget stopped early) never reads as a clean pass.
            summary.bump("chunked_documents")
            summary.bump("chunk_windows", int(chunking.get("window_count") or 0))
            failed_windows = chunking.get("failed_windows") or []
            if failed_windows:
                summary.bump("chunk_failed_windows", len(failed_windows))
                entry["chunk_failed_windows"] = list(failed_windows)
                entry["reason"] = f"{CHUNK_FAILED_PREFIX}{len(failed_windows)}"
            if chunking.get("budget_exhausted"):
                # The window cap stopped the plan. A document can also be
                # incomplete because a window failed (above) or a split did
                # not recover it; that is chunk_failed, not a budget cap.
                summary.bump("chunk_budget_exhausted")
                entry["reason"] = entry.get("reason") or CHUNK_BUDGET_EXHAUSTED
            entry["chunking"] = {
                "window_count": chunking.get("window_count"),
                "pages_covered": chunking.get("pages_covered"),
                "pages_total": chunking.get("pages_total"),
                "pages_uncovered": chunking.get("pages_uncovered"),
                "truncated": chunking.get("truncated"),
                "incomplete": chunking.get("incomplete"),
                "failed_windows": failed_windows,
                "split_windows": chunking.get("split_windows"),
                "deduped_claims": chunking.get("deduped_claims"),
                "resumed": chunking.get("resumed"),
            }
            if chunking.get("focused"):
                # A focused re-ask reused its extraction row: it is not a new
                # extraction of the snapshot. The focused_reextractions count
                # itself is bumped once at the extracted point above (keyed on
                # the drain path, not on chunking), never here as well.
                entry["reused_extraction_id"] = chunking.get("reused_extraction_id")
                entry["focus"] = chunking.get("focus")
                entry["focus_windows"] = chunking.get("focus_windows")
                entry["chunking"]["focused"] = True
                entry["chunking"]["focus_windows"] = chunking.get("focus_windows")
        if verification is not None:
            counts = verification.counts()
            summary.bump("verified", counts["supported"])
            summary.bump("verification_rejected", counts["rejected"])
            summary.bump("unverified", counts["unverified"])
            summary.bump("verifier_calls", verification.calls)
            summary.bump("verifier_repairs", verification.repairs)
            self._verifier_cost += verification.estimated_cost_usd
            self._verifier_exhausted = self._verifier_exhausted or verification.budget_exhausted
            self._verifier_error = self._verifier_error or verification.error
            entry["verified"] = counts["supported"]
            entry["verification_rejected"] = counts["rejected"]
            entry["unverified"] = counts["unverified"]
            entry["verifier_calls"] = verification.calls
        elif verifier is not None and result.claims:
            # A verifier that raised leaves every claim unverified; say so
            # rather than letting a missing count look like a clean pass.
            summary.bump("unverified", len(result.claims))
            self._verifier_error = self._verifier_error or "verification_failed"
            entry["unverified"] = len(result.claims)
        if rejected:
            entry["reasons"] = [_rejection_reason(item) for item in result.rejections]
            # Every rejected claim is a durable incident input: the reason
            # alone cannot answer source-vs-pipeline, so the field, attempted
            # quote and the resolver's classification travel with it. The
            # DB row's structure_json rejections are authoritative when
            # readable (they carry the window); in-memory matching is the
            # fallback for repositories without a lookup.
            entry["rejections"] = _rejection_records(
                result.rejections,
                result.outcomes,
                db_tuples=self._db_rejection_tuples(result.extraction_id),
            )
        # Complete pass ⇒ settled; failed/uncovered windows ⇒ scheduled
        # retry (and a park once the bounded budget is spent).
        self._settle_extract_retry(
            snapshot, document, result=result, recorded=work.attempt_recorded
        )
        summary.outcomes.append(entry)

    # ------------------------------------------------------------------ provenance
    def _db_rejection_tuples(self, extraction_id: Any) -> list[dict[str, Any]] | None:
        """The extraction row's stored rejection tuples, or ``None``.

        ``structure_json.rejections`` is the authoritative record (it
        carries field/quote/window per rejection). ``None`` — repository
        without a lookup, row unreadable, no rejections key — falls back
        to matching the in-memory result, never to dropping the records.
        """
        getter = getattr(self.extractions, "get", None)
        if not callable(getter) or extraction_id is None:
            return None
        try:
            row = getter(int(extraction_id))
        except Exception as exc:  # observability must not fail a run
            logger.warning("could not read extraction %s rejections: %s", extraction_id, exc)
            return None
        structure = getattr(row, "structure", None)
        if not isinstance(structure, Mapping):
            return None
        rejections = structure.get("rejections")
        if not isinstance(rejections, list):
            return None
        return [dict(item) for item in rejections if isinstance(item, Mapping)]

    @staticmethod
    def _record_acquire(
        summary: RunSummary, result: Any, *, count: bool = True
    ) -> dict[str, Any] | None:
        """Fold one document's parse provenance into the run summary (W10).

        ``parsed`` counts every document that produced a usable parse this run
        (cache hit or live conversion); ``cache_hits`` counts the lookups the
        cache satisfied — zero converter invocations; ``pages_converted`` counts
        pages actually converted live this run. Cached pages were counted when
        their cycle converted them and never again.

        ``count=False`` (batched extract) returns the provenance for the outcome
        record but bumps nothing: the acquisition phase of the same cycle owns
        those counters, and counting the extractor's re-read of the just-written
        cache a second time is what made ``parsed`` exceed the documents
        processed.
        """
        info = getattr(result, "acquire", None)
        if not isinstance(info, dict):
            return None
        if info.get("reason") == "missing_parse_cache":
            return info
        if not count:
            return info
        if info.get("cache_hit"):
            summary.bump("cache_hits")
            summary.bump("parsed")
            return info
        if info.get("mode") == "live":
            summary.bump("parsed")
            pages = info.get("pages")
            if isinstance(pages, int) and pages > 0:
                summary.bump("pages_converted", pages)
        return info

    # ------------------------------------------------------------------ verification
    def _get_verifier(self) -> Any | None:
        """Build the second pass once per run, or return ``None`` if unconfigured.

        Verification is optional: no ``verify`` profile means every claim stays
        ``unverified``, which is the honest state. But once a verifier IS
        configured, a construction failure is a run failure (invariant 11):
        silently disabling verification would degrade the whole run.
        """
        if not self.verify:
            return None
        if self._verifier_ready:
            return self.verifier
        self._verifier_ready = True
        if self.verifier is not None:
            return self.verifier
        router = self._counting_router if self._counting_router is not None else self.router
        if self.verifier_factory is not None:
            self.verifier = self.verifier_factory(router)
        else:
            models = getattr(router, "models", None)
            if models is None or "verify" not in models.profiles:
                return None
            from fmd.verify import Verifier

            self.verifier = Verifier(
                router,
                claims=self.claims,
                predicates=self.predicates,
            )
        return self.verifier

    def _verify(self, result: Any, verifier: Any | None) -> Any | None:
        if verifier is None or not result.claims:
            return None
        text = result.doc.text if result.doc is not None else ""
        try:
            return verifier.verify_claims(result.claims, text=text)
        except Exception as exc:  # one bad page must not lose the extracted claims
            logger.warning("verification failed for extraction %s: %s", result.extraction_id, exc)
            return None

    # ------------------------------------------------------------------ failures
    def _mark_acquisition_failed(self, document: Any, reason: str) -> None:
        """Record a retryable acquisition failure; park only at the last attempt.

        ``plan_state`` stays inside migration 0003's closed set. Until the
        bounded retry budget (migration 0015) is spent the document keeps its
        plan and is retried after a backoff; on the final attempt the stable
        ``acquisition_failed:<reason>`` is written to ``plan_reason`` with
        ``needs_review``. A human decision recorded in ``review_audit`` is never
        overwritten.
        """
        record_and_maybe_park(
            self.documents,
            document,
            stage="acquire",
            reason=reason,
            park_reason=reason,
            policy=self.retry_policy,
        )

    def _settle_extract_retry(
        self,
        snapshot: Any,
        document: Any,
        result: Any = None,
        *,
        reason: str | None = None,
        recorded: bool = False,
    ) -> None:
        """Record or clear one snapshot's chunk-window retry row.

        ``reason`` wins when the caller already classified the failure (an
        exception, ``missing_parse_cache``); otherwise the result's chunking
        summary decides: failed windows or a capped plan are incomplete and get
        a retry, a complete pass clears the row. At the bounded limit the
        document is parked ``needs_review`` with ``extract_retry_exhausted:`` so
        a permanently failing window stops instead of looping.

        ``recorded`` means the attempt was already written to the ledger before
        the run (a repeat must be bounded *before* it spends work): this settles
        the outcome without counting the same attempt twice.
        """
        if reason is None and result is not None:
            reason = _chunk_retry_reason(result)
        snapshot_id = int(snapshot.id)
        if reason is None:
            clear_failure(self.snapshots, subject_id=snapshot_id, stage="extract")
            return
        if recorded:
            getter = getattr(self.snapshots, "get_retry", None)
            row = getter(snapshot_id, stage="extract") if callable(getter) else None
            if is_exhausted(row):
                park_document(
                    self.documents,
                    document,
                    reason=f"{EXTRACT_RETRY_EXHAUSTED_PREFIX}{reason}",
                )
            return
        record = record_failure(
            self.snapshots,
            subject_id=snapshot_id,
            stage="extract",
            reason=reason,
            policy=self.retry_policy,
        )
        if is_exhausted(record):
            park_document(
                self.documents,
                document,
                reason=f"{EXTRACT_RETRY_EXHAUSTED_PREFIX}{reason}",
            )

    def _record_refusal(self, document: Any, reason: str) -> bool:
        """Persist a terminal admission refusal; never overwrite a human decision.

        ``plan_state='abstained'`` with the gate's own reason code is the same
        shape the planner writes for the same verdicts, so the corpus ledger
        reads it as an answer, not a failure. ``list_extractable`` excludes
        these reasons (unless ``--force``), so the document is not re-acquired
        on every run. Returns whether the row was written.
        """
        setter = getattr(self.documents, "set_plan", None)
        if document is None or not callable(setter):
            return False
        document_id = int(getattr(document, "id", 0) or 0)
        if callable(self.human_reviewed) and self.human_reviewed(document_id):
            return False
        setter(
            document_id,
            extraction_family=getattr(document, "extraction_family", None),
            entity_id=getattr(document, "entity_id", None),
            plan_state="abstained",
            plan_confidence=0.0,
            plan_reason=reason,
            role=getattr(document, "role", None),
        )
        # A terminal refusal is an answer: any earlier plan or acquisition
        # attempt row is superseded by it, never advanced into a backoff. The
        # settlement carries the refusal code and the planner version, so the
        # planning pass can tell a verdict decided by these rules (settled)
        # from one they have moved past (stale) instead of re-opening it
        # because an entity hint appeared: a text-level refusal does not
        # depend on the hint.
        settle_terminal(
            self.documents,
            document,
            reason=reason_with_settlement(
                reason,
                planner_version=self.planner_version,
                entity_hint=None,
            ),
            stages=("plan", "acquire"),
        )
        return True

    # ------------------------------------------------------------------ linkage
    def _target(self, snapshot: Any, document: Any) -> tuple[ExtractTarget | None, str | None]:
        if document is None:
            return None, "missing_document"
        return target_for_document(document, snapshot.id)

    def _count_unplanned(self, summary: RunSummary) -> None:
        """Surface documents extraction will skip, with an honest reason per bucket.

        These are **whole-corpus** counts (the entire documents table), not
        run-local work: they are recorded under ``corpus_*`` keys so a 5-document
        run never reads as if it processed 246 unplanned documents.
        ``not_applicable`` (inventory / navigation, migration 0004) is counted
        separately and never as an extraction failure: those documents were
        never candidates. ``settled`` / ``parked`` rows are answers the
        automatic path will not revisit (terminal or spent retry), so they get
        their own counters instead of inflating the actionable backlog.
        """
        counter = getattr(self.documents, "count_unplanned", None)
        if counter is None:
            return
        try:
            reasons = dict(counter())
        except Exception as exc:  # observability must not fail a run
            logger.warning("could not count unplanned documents: %s", exc)
            return
        not_applicable = int(reasons.pop("not_applicable", 0) or 0)
        if not_applicable:
            summary.bump("corpus_not_applicable", not_applicable)
        # Settled and parked documents left the automatic path (terminal or
        # spent retry row): they are reported, never folded into the actionable
        # backlog, so corpus_unplanned measures work left, not corpus size.
        parked = int(reasons.pop("parked", 0) or 0)
        if parked:
            summary.bump("corpus_parked", parked)
        settled = int(reasons.pop("settled", 0) or 0)
        if settled:
            summary.bump("corpus_settled", settled)
        total = sum(reasons.values())
        if total:
            summary.bump("corpus_unplanned", total)
            summary.metadata["corpus_unplanned"] = dict(sorted(reasons.items()))


def build_extract_router(
    registry: Any,
    *,
    mock: bool = False,
    fixtures_dir: str | None = None,
    sink: Any | None = None,
) -> Any:
    """Router factory used by the orchestrator (offline replay when ``mock``).

    ``sink`` (an ``LLMCallSink``, normally ``LLMCallsRepo``) audits every routed
    call; it is optional so offline/test routers stay sink-free.
    """
    return build_router(registry.models, mock=mock, fixtures_dir=fixtures_dir, sink=sink)


def summarise_rejections(items: Iterable[Rejection]) -> list[str]:
    return [_rejection_reason(item) for item in items]


def _model_output_of(outcome: Any) -> dict[str, Any]:
    return {
        "quote": getattr(outcome, "quote", None),
        "disambiguation": getattr(outcome, "disambiguation", None),
        "scope": getattr(outcome, "scope", None),
        "repaired": getattr(outcome, "repaired", None),
        "window": getattr(outcome, "window", None),
        "outcome": getattr(outcome, "outcome", None),
    }


def _rejection_records(
    items: Iterable[Any],
    outcomes: Iterable[Any],
    *,
    db_tuples: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Serialise every rejected claim with the model's own output for the field.

    The run summary feeds the logs manager's incident artifacts: a bare reason
    string cannot answer whether the source or the pipeline produced the
    rejection, so each record keeps the field, the attempted quote and the
    resolver's classification beside the reason.

    Matching is exact on ``(field, quote, window)`` and only over outcomes
    that ARE rejections (``resolved``/``abstained`` outcomes never enter
    the pools — pairing by field alone over every outcome shifted chunked
    records onto a resolved window's quote, measured 6/23 misattributed).
    When ``db_tuples`` are supplied (the extraction row's stored
    ``structure_json.rejections``) they are authoritative: records are
    built from them in DB order, and ``model_output`` attaches only from
    an outcome matching the tuple's field+quote+window exactly.
    """
    by_exact: dict[tuple[Any, Any, Any], list[Any]] = {}
    by_field_quote: dict[tuple[Any, Any], list[Any]] = {}
    by_field: dict[str, list[Any]] = {}
    for outcome in outcomes or ():
        kind = str(getattr(outcome, "outcome", "") or "")
        if kind in ("resolved", "abstained"):
            continue
        name = getattr(outcome, "field", None)
        if not isinstance(name, str):
            continue
        quote = getattr(outcome, "quote", None)
        window = getattr(outcome, "window", None)
        by_exact.setdefault((name, quote, window), []).append(outcome)
        by_field_quote.setdefault((name, quote), []).append(outcome)
        by_field.setdefault(name, []).append(outcome)

    def take_exact(field: Any, quote: Any, window: Any) -> Any | None:
        queue = by_exact.get((field, quote, window)) or []
        return queue.pop(0) if queue else None

    def take_any(field: Any, quote: Any) -> Any | None:
        queue = by_field_quote.get((field, quote)) or []
        if queue:
            # Keep the exact pool consistent with this consumption.
            taken = queue.pop(0)
            exact = by_exact.get((field, quote, getattr(taken, "window", None))) or []
            if taken in exact:
                exact.remove(taken)
            return taken
        field_queue = by_field.get(str(field)) or []
        return field_queue.pop(0) if field_queue else None

    records: list[dict[str, Any]] = []
    if db_tuples is not None:
        for payload in db_tuples:
            record = dict(payload)
            outcome = take_exact(record.get("field"), record.get("quote"), record.get("window"))
            if outcome is not None:
                record["model_output"] = _model_output_of(outcome)
            else:
                record["model_output"] = {
                    "quote": record.get("quote"),
                    "window": record.get("window"),
                }
            records.append(record)
        return records
    for item in items:
        payload = (
            item.as_dict()
            if hasattr(item, "as_dict")
            else {"reason": str(getattr(item, "reason", "rejected"))}
        )
        outcome = take_any(payload.get("field"), payload.get("quote"))
        if outcome is not None:
            payload.setdefault("window", getattr(outcome, "window", None))
            payload["model_output"] = _model_output_of(outcome)
        records.append(payload)
    return records


def defer_missing_parse(
    summary: Any,
    snapshot: Any,
    document: Any,
    *,
    snapshots: Any,
    documents: Any,
    retry_policy: RetryPolicy,
    recorded: bool = False,
    url: str | None = None,
) -> Any | None:
    """Defer a document whose parse is not cached: retry, never a stage failure.

    The parse belongs to the acquisition stage, so a queue document without one
    is not a failed extraction: the bounded ``retry_state`` row is written on
    the DOCUMENT, stage ``acquire`` - the stage that can convert it, and the
    row ``SnapshotsRepo.list_extractable`` gates both queues on. The snapshot's
    extract row is cleared when it was reserved for this attempt
    (``recorded``) or was written for the same condition by the pre-routing
    code; a chunk-window row (a different reason) still bounds extraction. At
    the bound the document is parked ``needs_review`` with the stable
    ``acquisition_failed:missing_parse_cache`` reason. Counted as ``deferred``,
    never ``abstained``: an all-deferred run extracted nothing and failed
    nothing. Returns the acquire retry row (``None`` for a repository without
    the ledger), so callers can report the due time.

    ``recorded`` means an extract attempt was reserved before the run (a
    bounded repeat). That reservation is returned here - no extraction
    happened - and the single attempt is counted on the acquire ledger
    instead, never in both.
    """
    snapshot_id = int(snapshot.id)
    getter = getattr(snapshots, "get_retry", None)
    extract_row = getter(snapshot_id, stage="extract") if callable(getter) else None
    if extract_row is not None and (
        recorded or getattr(extract_row, "last_reason", None) == MISSING_PARSE_REASON
    ):
        clear_failure(snapshots, subject_id=snapshot_id, stage="extract")
    row = None
    if document is not None:
        # At the bound the row is settled terminal and the document parked:
        # record_and_maybe_park is the one exhaustion mechanism (acquire,
        # plan, and this acquire leg of extract alike).
        row = record_and_maybe_park(
            documents,
            document,
            stage="acquire",
            reason=MISSING_PARSE_REASON,
            park_reason=f"{ACQUISITION_FAILED_PREFIX}{MISSING_PARSE_REASON}",
            policy=retry_policy,
        )
    summary.bump(MISSING_PARSE_REASON)
    summary.bump("deferred")
    outcome = {
        "snapshot_id": snapshot.id,
        "document_id": getattr(snapshot, "document_id", None),
        "url": url if url is not None else getattr(document, "url", None),
        "outcome": "deferred",
        "reason": MISSING_PARSE_REASON,
        "retry_stage": "acquire",
    }
    due_at = getattr(row, "next_retry_at", None)
    if due_at is not None:
        outcome["due_at"] = due_at.isoformat()
    summary.outcomes.append(outcome)
    return row


def _chunk_retry_reason(result: Any) -> str | None:
    """Why a chunked extraction is not done yet, or ``None`` when complete.

    Failed windows are the obvious case; a capped plan (``budget_exhausted``)
    also leaves text uncovered, so it resumes too (with backoff, so an operator
    can raise the window cap first). A non-chunked extraction is always whole.
    """
    chunking = getattr(result, "chunking", None)
    if not isinstance(chunking, dict) or chunking.get("mode") != "chunked":
        return None
    failed = chunking.get("failed_windows") or []
    if failed:
        return f"{CHUNK_FAILED_PREFIX}{len(failed)}"
    if chunking.get("truncated"):
        return CHUNK_BUDGET_EXHAUSTED
    return None


#: UNKNOWN decomposition buckets, in report order. A parse-rejected field
#: ("rejected" / "rejected_guard:*" outcomes) is downstream-UNKNOWN exactly
#: like an abstain: the value never became a claim, so the honest total
#: includes it. abstained + ambiguous + unresolved + rejected_outcome sums
#: to the unknown total by construction.
_UNKNOWN_BUCKETS = ("abstained", "ambiguous", "unresolved", "rejected_outcome")


def _unknown_breakdown(result: Any) -> dict[str, int] | None:
    """Per-outcome UNKNOWN split for one extraction (None when no outcomes)."""
    outcomes = getattr(result, "outcomes", None)
    if not outcomes:
        return None
    breakdown = dict.fromkeys(_UNKNOWN_BUCKETS, 0)
    for item in outcomes:
        outcome = str(getattr(item, "outcome", None) or "")
        if outcome in breakdown:
            breakdown[outcome] += 1
        elif outcome == "rejected" or outcome.startswith("rejected_guard"):
            breakdown["rejected_outcome"] += 1
    return breakdown


def _unknown_count(result: Any) -> int | None:
    """Value-level UNKNOWN count for one extraction (None when no outcomes).

    A field whose value could not be resolved to a printed number is UNKNOWN —
    a first-class value the logs manager aggregates, never a silent 0 or 50.
    Parse-rejected fields count: downstream they are UNKNOWN too.
    """
    breakdown = _unknown_breakdown(result)
    return None if breakdown is None else sum(breakdown.values())


def _abstain_flags(result: Any) -> list[dict[str, Any]]:
    """Structured abstain flags from one extraction, enriched for the ledger.

    Each flag keeps the model's ``reason_code``/``reason_text``/
    ``pages_examined`` and gains the predicate, the attempted quote and the
    chunk window (when any): the logs manager routes exactly these into the
    incident artifacts, so the source-vs-pipeline question is answerable from
    the run directory alone.
    """
    flags: list[dict[str, Any]] = []
    for item in getattr(result, "outcomes", None) or []:
        payload = getattr(item, "abstain", None)
        if not isinstance(payload, dict):
            continue
        flag = dict(payload)
        flag["predicate"] = getattr(item, "predicate", None)
        flag["quote"] = getattr(item, "quote", None)
        flag["outcome_detail"] = getattr(item, "detail", None)
        window = getattr(item, "window", None)
        if window is not None:
            flag["window"] = window
        flags.append(flag)
    return flags


def _flags_by_reason(flags: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Count abstain flags by reason code (never a bare total)."""
    counts: dict[str, int] = {}
    for flag in flags:
        reason = str(flag.get("reason_code") or "unclassified")
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


def _unflagged_abstentions(result: Any) -> int:
    """Abstained fields with no structured flag: the remaining silent nulls."""
    return sum(
        1
        for item in getattr(result, "outcomes", None) or []
        if getattr(item, "outcome", None) == "abstained" and getattr(item, "abstain", None) is None
    )


def _focus_resolved(outcomes: Iterable[Any], *, field: str, predicate: str | None) -> bool:
    """Did the focused extraction produce a value for this field?

    ``outcomes`` is a fresh ``ExtractResult.outcomes`` (FieldOutcome objects) or
    a persisted ``structure["outcomes"]`` (mappings). Only a ``resolved``
    outcome is a value: an abstain or a rejected claim is not. A request that
    produced none must not stay ``consumed`` at its attempt bound.
    """
    names = {name for name in (field, predicate) if name}
    for item in outcomes:
        if isinstance(item, Mapping):
            name = item.get("field")
            pred = item.get("predicate")
            outcome = item.get("outcome")
        else:
            name = getattr(item, "field", None)
            pred = getattr(item, "predicate", None)
            outcome = getattr(item, "outcome", None)
        if outcome == "resolved" and (name in names or pred in names):
            return True
    return False


def _rejection_reason(item: Any) -> str:
    reason = getattr(item, "reason", None)
    if reason:
        return str(reason)
    if hasattr(item, "as_dict"):
        payload = item.as_dict()
        return str(payload.get("reason") or payload.get("code") or "rejected")
    return "rejected"


def _dedupe_by_snapshot(snapshots: Iterable[Any]) -> tuple[list[Any], int]:
    """One entry per snapshot id, first occurrence wins, with the merged count.

    The snapshot is the unit of extraction: two queue entries for one snapshot
    would run the same document twice (and supersede its own claims). Keeping
    the first is deterministic because the queue is ordered.
    """
    seen: set[int] = set()
    kept: list[Any] = []
    dropped = 0
    for snapshot in snapshots:
        snapshot_id = int(snapshot.id)
        if snapshot_id in seen:
            dropped += 1
            continue
        seen.add(snapshot_id)
        kept.append(snapshot)
    return kept, dropped
