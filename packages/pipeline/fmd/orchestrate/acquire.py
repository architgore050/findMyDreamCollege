"""Acquisition stage (W10): convert documents into cached parses — zero LLM calls.

``fmd acquire`` is the conversion half of the phase split: it runs the tier
dispatcher for every planned snapshot and writes complete T1 parses to the
persistent parse cache (migration 0011 + object store). It never touches the
model router — callers may hand one over (the orchestrator's) and it stays
untouched, which is exactly what the zero-LLM-call test asserts.

Selection is the extractor's own queue, in the extractor's own order:
``snapshots.list_extractable(tool_version, limit)`` resolved through
``target_for_document`` — the same priority the extractor uses today, so a
parse written here is the parse the next ``fmd extract`` run consumes.

A conversion that fails writes nothing (a cache entry represents a complete
document only), the document is recorded with a stable reason and the run
continues with the next one. ``AcquisitionFailed`` splits by cause: a
per-document refusal (``acquisition_budget_exceeded``: the document cannot
finish under the configured bounds) keeps the document's failure/retry record
but does not fail the stage, while an infrastructure failure (CUDA/device,
runner crash) additionally parks the document ``needs_review`` and fails the
run summary — the runbook contract, not a new decision.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fmd.acquire.errors import (
    ACQUISITION_FAILED_PREFIX,
    AcquisitionFailed,
    document_refusal_code,
)
from fmd.acquire.parse_cache import (
    CACHED_TIERS,
    ParseCache,
    acquire_document,
    guard_conversion_error,
)
from fmd.acquire.tiers import AcquirePolicy
from fmd.extract.pipeline import target_for_document
from fmd.obs.metrics import emit as metrics_emit
from fmd.orchestrate.extract import DEFAULT_TOOL_VERSION, fetch_extractable
from fmd.orchestrate.ledger import RunSummary, counter_code
from fmd.orchestrate.retry import (
    RetryPolicy,
    clear_failure,
    park_document,
    record_and_maybe_park,
    record_failure,
    review_park_reason,
    settle_exhausted,
)
from fmd.store import SnapshotNotFound, SnapshotStore

logger = logging.getLogger(__name__)

#: Env var honoured by ``docling_device``; the stage sets it around the run so
#: ``--device`` and the batched runner can pin CUDA for the acquisition phase
#: without editing config. The previous value is always restored.
DEVICE_ENV = "FMD_DOCLING_DEVICE"

#: Tiers whose parser is pure Python and never touches the GPU (the native
#: text/PDF parser). A T0 conversion is a CPU conversion even when the phase
#: window pinned CUDA for the Docling tiers. ROOM FOR IMPROVEMENT: approved
#: CPU exception because no GPU text-extraction path exists; see
#: docs/product-development-cycle/decisions/cpu-exceptions.md (row 1).
CPU_ONLY_TIERS = frozenset({"T0"})


def converter_device(tier: str | None, requested: str | None) -> str:
    """The device the *converter* actually used for one document.

    ``requested`` is the window-resolved device (``cuda``/``cuda:N``); it is
    only meaningful for tiers that can use it. T0 is CPU-only by construction
    (an approved exception: the PDF text layer is pure CPU), so reporting the
    env pin for it (the old ``_current_device``) claimed CUDA work that never
    happened. Nothing else may resolve to CPU: an unset device is reported as
    ``unset``, never silently labelled ``cpu`` (invariant 11).
    """
    if tier in CPU_ONLY_TIERS:
        return "cpu"
    return requested or _current_device() or "unset"


#: Stable reason recorded when the stored snapshot bytes are unreadable.
SNAPSHOT_MISSING = "snapshot_bytes_missing"

#: ``_acquire_one`` result for a recorded per-document refusal: nothing was
#: converted, but the host is fine, so the stage stays ok and the run continues.
REFUSED: dict[str, Any] = {"refused": True}


@dataclass(frozen=True)
class AcquisitionItem:
    """One selected snapshot with what the parse cache already knows."""

    snapshot_id: int
    document_id: int
    url: str | None
    sha256: str
    content_type: str | None
    #: Cached-parse status: ``True`` ⇒ this document is a guaranteed cache hit
    #: and would convert zero pages; ``False`` ⇒ live conversion needed, with
    #: ``pages`` unknown until it completes (never guessed, never truncated).
    cache_hit: bool
    pages: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "document_id": self.document_id,
            "url": self.url,
            "sha256": self.sha256,
            "content_type": self.content_type,
            "cache_hit": self.cache_hit,
            "pages": self.pages,
        }


class AcquisitionStage:
    """Convert planned snapshots into cached parses. No router, no LLM."""

    def __init__(
        self,
        *,
        snapshots: Any,
        documents: Any,
        store: SnapshotStore | Any,
        parse_cache: ParseCache | Any | None,
        policy: AcquirePolicy | None = None,
        tool_version: str = DEFAULT_TOOL_VERSION,
        t0: Any = None,
        t1: Any = None,
        device: str | None = None,
        t2_parse_cache: ParseCache | Any | None = None,
        t0_parse_cache: ParseCache | Any | None = None,
        progress_sink: Any | None = None,
        retry_policy: RetryPolicy | None = None,
        prompt_versions: Sequence[str] | None = None,
        model: str | None = None,
        derivation_version: str | None = None,
        schema_versions: Sequence[str] | None = None,
    ) -> None:
        self.snapshots = snapshots
        self.documents = documents
        self.store = store
        self.parse_cache = parse_cache
        self.t2_parse_cache = t2_parse_cache
        self.t0_parse_cache = t0_parse_cache
        self.policy = policy
        self.tool_version = tool_version
        self.t0 = t0
        self.t1 = t1
        self.device = device
        #: Bounded retry for acquisition failures (config/pipeline.yaml:retry).
        self.retry_policy = retry_policy or RetryPolicy.load()
        #: Per-document progress lines (id, pages, device, seconds, cache hit),
        #: flushed immediately so a long run's log says what happened instead
        #: of only "still running". None ⇒ silent (tests, batched inner loop).
        self.progress_sink = progress_sink
        #: The extractor's resume key (prompt refs + model + schema +
        #: derivation), when the caller knows it: selection must be the
        #: extract queue, never narrower. A caller without a router passes
        #: None and keeps the tool-version key.
        self.prompt_versions = prompt_versions
        self.model = model
        self.derivation_version = derivation_version
        self.schema_versions = schema_versions

    # ------------------------------------------------------------------ selection
    def plan(
        self, *, limit: int | None = None, selected: list[Any] | None = None
    ) -> list[AcquisitionItem]:
        """The would-convert queue with cached-parse status, touching nothing.

        Same selection and order as the extractor. Page counts are reported
        only where the cache already knows them; uncached pages stay ``None``
        (the honest state — they become known exactly when conversion does).
        """
        # No silent 500 (ARCH-21): limit=None drains the whole queue;
        # an explicit limit still bounds the run.
        pending = (
            list(selected)
            if selected is not None
            else fetch_extractable(
                self.snapshots,
                self.tool_version,
                limit=limit,
                prompt_versions=self.prompt_versions,
                model=self.model,
                derivation_version=self.derivation_version,
                schema_versions=self.schema_versions,
            )
        )
        items: list[AcquisitionItem] = []
        for snapshot in pending:
            document = self.documents.get(snapshot.document_id)
            target, _reason = self._target(snapshot, document)
            if target is None:
                continue
            hit, pages = self._cache_status(snapshot.sha256)
            items.append(
                AcquisitionItem(
                    snapshot_id=snapshot.id,
                    document_id=snapshot.document_id,
                    url=getattr(document, "url", None),
                    sha256=snapshot.sha256,
                    content_type=snapshot.content_type,
                    cache_hit=hit,
                    pages=pages,
                )
            )
        return items

    def _cached_tiers(self) -> frozenset[str]:
        """Tiers this stage actually has a cache for (honest not-cached reason)."""
        pairs = (
            ("T0", self.t0_parse_cache),
            ("T1", self.parse_cache),
            ("T2", self.t2_parse_cache),
        )
        return frozenset(tier for tier, cache in pairs if cache is not None)

    def _cache_status(self, sha256: str) -> tuple[bool, int | None]:
        """Cached-parse status across the tier caches (T1, T2, then T0).

        A T2 row means these exact bytes were read completely by the pinned
        OCR engine under the current policy, and a T0 row means the text layer
        was already read and accepted: either way the snapshot converts zero
        pages in this stage, exactly like a T1 hit.
        """
        for cache in (self.parse_cache, self.t2_parse_cache, self.t0_parse_cache):
            if cache is None:
                continue
            try:
                if cache.has_parse(sha256, self.policy):
                    return True, cache.pages_for(sha256, self.policy)
            except Exception as exc:  # a plan must not fail on cache trouble
                logger.warning("parse-cache peek failed for snapshot %s: %s", sha256, exc)
        return False, None

    # ------------------------------------------------------------------ execution
    def run(
        self,
        *,
        summary: RunSummary,
        limit: int | None = None,
        pages_budget: int | None = None,
        selected: list[Any] | None = None,
        dry_run: bool = False,
        data_for: Any = None,
    ) -> None:
        restore = _set_device_env(self.device)
        try:
            self._run(
                summary=summary,
                limit=limit,
                pages_budget=pages_budget,
                selected=selected,
                dry_run=dry_run,
                data_for=data_for,
            )
        finally:
            restore()

    def _run(
        self,
        *,
        summary: RunSummary,
        limit: int | None,
        pages_budget: int | None,
        selected: list[Any] | None,
        dry_run: bool,
        data_for: Any = None,
    ) -> None:
        if not dry_run:
            # Legacy repair: acquire rows that spent their bound before the
            # bound was settled keep the extract queue shut forever. One
            # bounded page per pass, idempotent (a settled row no longer
            # matches).
            # settle_exhausted takes a page size, not a total cap: with no
            # explicit limit, page until a short page proves the backlog
            # settled (never a silent one-page truncation, ARCH-21).
            settled = 0
            page_size = limit if limit is not None else 500
            while True:
                page = settle_exhausted(self.documents, stages=("acquire",), limit=page_size)
                settled += page
                if limit is not None or page < page_size:
                    break
            if settled:
                summary.bump("exhausted_settled", settled)
        items = self.plan(limit=limit, selected=selected)
        summary.bump("selected", len(items))
        # Explicit zeros: every recorded outcome counter is present at 0, so
        # a reader never has to guess whether an absent key meant "zero" or
        # "not measured". With deferred/abstained these are exactly the
        # per-document outcomes the selection reconciles against:
        # selected = parsed + refused + needs_review + failed + deferred
        # + abstained (every planned item ends in exactly one of them).
        for key in ("refused", "needs_review", "failed", "deferred", "abstained", "cache_misses"):
            summary.counts.setdefault(key, 0)
        converted_pages = 0
        parsed = 0
        conversion_seconds = 0.0
        tier_pages: dict[str, int] = {}
        tier_seconds: dict[str, float] = {}
        converter_devices: dict[str, int] = {}
        for item in items:
            # Page budgets are evaluated only at document boundaries: a budget
            # already reached stops *taking new documents*; the document that
            # crossed it was finished in full before this check runs again.
            if pages_budget is not None and converted_pages >= pages_budget:
                summary.bump("deferred")
                continue
            if dry_run:
                self._record_plan(summary, item)
                continue
            self._progress_started(item)
            started = time.perf_counter()
            outcome = self._acquire_one(item, summary, data_for=data_for)
            seconds = time.perf_counter() - started
            # Cache accounting, one site: a document that was not a verified
            # cache hit is a miss — planned misses and corrupt-hit
            # reconverts alike (the old counter counted only the latter).
            # Its seconds are conversion time; a verified hit spent none.
            verified_hit = bool(outcome and outcome.get("verified_cache_hit"))
            if not verified_hit:
                summary.bump("cache_misses")
                conversion_seconds += seconds
            if outcome is None:
                self._progress(item, pages=None, seconds=seconds, outcome="failed_or_abstained")
                continue
            if outcome.get("refused"):
                # Recorded per-document refusal (budget/oversize): the run
                # continues and the stage stays ok; the summary carries the
                # refusal by reason.
                self._progress(item, pages=None, seconds=seconds, outcome="refused")
                continue
            # The pages were really converted (and count against the budget)
            # even when the parse was refused for review and never cached.
            pages = int(outcome.get("pages") or 0)
            if pages:
                summary.bump("pages", pages)
            if not item.cache_hit:
                converted_pages += pages
            device = str(
                outcome.get("device") or converter_device(outcome.get("tier"), self.device)
            )
            converter_devices[device] = converter_devices.get(device, 0) + 1
            if not verified_hit and outcome.get("tier"):
                # Per-tier conversion throughput from the same measured
                # seconds/pages: live conversions only, never cache hits.
                tier_key = str(outcome["tier"])
                tier_pages[tier_key] = tier_pages.get(tier_key, 0) + pages
                tier_seconds[tier_key] = tier_seconds.get(tier_key, 0.0) + seconds
            if outcome.get("needs_review"):
                # Parked T3: converted, but no usable parse. Not ``parsed``.
                self._progress(
                    item,
                    pages=pages,
                    seconds=seconds,
                    outcome="needs_review",
                    tier=outcome.get("tier"),
                    device=device,
                )
                continue
            parsed += 1
            self._progress(
                item,
                pages=pages,
                seconds=seconds,
                outcome="converted_or_cached",
                tier=outcome.get("tier"),
                device=device,
            )
        summary.bump("parsed", parsed)
        # What the converters actually used, never the request: T0 is CPU-only
        # and a run with no document to convert used no device at all.
        summary.metadata["device_requested"] = self.device or _current_device() or "unset"
        summary.metadata["converter_devices"] = dict(sorted(converter_devices.items()))
        summary.metadata["device"] = (
            "+".join(sorted(converter_devices)) if converter_devices else "none"
        )
        summary.metadata["execution_path"] = "conversion" if converter_devices else "no_conversion"
        summary.metadata["pages_budget"] = pages_budget
        summary.metadata["zero_llm_calls"] = True
        # Conversion timing, derived from the per-document seconds measured
        # above (the batched route's conversion_seconds, which the logs
        # manager reads as conversion_s): live-conversion wall time and
        # pages, overall and per tier. A tier with no converted pages or no
        # measured seconds reports None (UNKNOWN), never 0.
        summary.counts["pages_converted"] = int(sum(tier_pages.values()))
        summary.metadata["conversion_seconds"] = round(conversion_seconds, 3)
        summary.metadata["conversion_s"] = round(conversion_seconds, 3)
        summary.metadata["tier_pages_per_s"] = {
            tier: (
                round(tier_pages[tier] / tier_seconds[tier], 3)
                if tier_seconds.get(tier, 0.0) > 0 and tier_pages.get(tier, 0) > 0
                else None
            )
            for tier in sorted(tier_seconds)
        }

    def _progress_started(self, item: AcquisitionItem) -> None:
        """One flushed line before a document converts, so long work is visible.

        The line carries ``status=started`` and no output count — it signals
        activity, not completion. Without it a single slow PDF (e.g. a 182-page
        scan at 4.4 s/page) looks like an idle gap in the run log and insights.
        """
        if self.progress_sink is None:
            return
        with contextlib.suppress(Exception):  # progress must never fail the doc
            self.progress_sink(
                f"[acquire] doc={item.document_id} "
                f"pages={item.pages if item.pages is not None else '-'} "
                f"device={self.device or _current_device() or 'unset'} seconds=0.0 "
                f"cache_hit={item.cache_hit} status=started"
            )

    def _progress(
        self,
        item: AcquisitionItem,
        *,
        pages: int | None,
        seconds: float,
        outcome: str,
        tier: str | None = None,
        device: str | None = None,
    ) -> None:
        """One flushed per-document line: id, tier, pages, device, seconds, cache hit."""
        if self.progress_sink is None:
            return
        actual_device = device or converter_device(tier, self.device)
        with contextlib.suppress(Exception):  # progress must never fail the doc
            self.progress_sink(
                f"[acquire] doc={item.document_id} tier={tier or '-'} "
                f"pages={pages if pages is not None else '-'} "
                f"device={actual_device} seconds={seconds:.1f} "
                f"cache_hit={item.cache_hit} status={outcome}"
            )

    def _record_plan(self, summary: RunSummary, item: AcquisitionItem) -> None:
        if item.cache_hit:
            summary.bump("cache_hits")
            summary.bump("parsed")
        else:
            summary.bump("to_convert")
            summary.bump("cache_misses")
        summary.outcomes.append(
            {
                **item.as_dict(),
                "outcome": "cache_hit" if item.cache_hit else "would_convert",
            }
        )

    def _acquire_one(
        self,
        item: AcquisitionItem,
        summary: RunSummary,
        *,
        data_for: Any = None,
    ) -> dict[str, Any] | None:
        """Convert (or cache-hit) one snapshot; append exactly one outcome row.

        ``data_for(sha256)`` returns prefetched snapshot bytes (or None — the
        caller then reads live); it is consulted only on the convert path.
        Returns the conversion outcome, ``REFUSED`` for a recorded per-document
        refusal, or ``None`` when the document failed/abstained.
        """
        if item.cache_hit:
            # Lookup happens before conversion; a verified hit reconstructs
            # the parse and invokes no converter at all. The plan reported a
            # hit in one of the tier caches, consulted in the same order.
            first_miss: dict[str, Any] | None = None
            for cache in (self.parse_cache, self.t2_parse_cache, self.t0_parse_cache):
                if cache is None:
                    continue
                started = time.perf_counter()
                doc, provenance = cache.lookup(item.sha256, self.policy)
                if doc is not None:
                    hit_info = provenance.as_dict()
                    summary.bump("cache_hits")
                    device = converter_device(cache.tier, self.device)
                    quarantine = self._record_quarantine(summary, doc)
                    page_loss = self._record_image_only_pages(summary, doc)
                    metrics_emit(
                        "acquire",
                        "cache_hit",
                        device=device,
                        documents=1,
                        pages=hit_info.get("pages"),
                        duration_ms=int((time.perf_counter() - started) * 1000),
                        cache_hit=True,
                        ocr_engine=str(getattr(cache, "tier", "") or ""),
                        status="ok",
                    )
                    hit_outcome: dict[str, Any] = {
                        **item.as_dict(),
                        "outcome": "cache_hit",
                        "pages": hit_info.get("pages"),
                        "key_digest": hit_info.get("key_digest"),
                        "tier": cache.tier,
                        "device": device,
                    }
                    if quarantine is not None:
                        hit_outcome["quarantine"] = quarantine
                    if page_loss is not None:
                        hit_outcome["image_only_pages"] = page_loss["pages"]
                    summary.outcomes.append(hit_outcome)
                    # A cached parse settles a prior acquisition failure too.
                    clear_failure(self.documents, subject_id=int(item.document_id), stage="acquire")
                    return {
                        "pages": hit_info.get("pages") or 0,
                        "tier": cache.tier,
                        "device": device,
                        "verified_cache_hit": True,
                    }
                if first_miss is None:
                    first_miss = provenance.as_dict()
            # The rows said hit but the payloads failed verification
            # (corrupt/truncated/moved): reconvert, record the reason. The
            # miss itself is accounted once by the run loop (this document
            # was not a verified hit); converted is bumped by _convert.
            return self._convert(
                item,
                summary,
                force_reason=(first_miss or {}).get("reason"),
                data=self._prefetched(data_for, item.sha256),
            )
        return self._convert(item, summary, data=self._prefetched(data_for, item.sha256))

    @staticmethod
    def _prefetched(data_for: Any, sha256: str) -> bytes | None:
        """Prefetched bytes for a snapshot, or None (read live in _convert)."""
        if data_for is None:
            return None
        try:
            return data_for(sha256)
        except Exception as exc:
            # A prefetch is an optimisation: read live instead, but say so.
            logger.warning("prefetch read failed for snapshot %s: %s", sha256[:12], exc)
            return None

    def _convert(
        self,
        item: AcquisitionItem,
        summary: RunSummary,
        *,
        force_reason: str | None = None,
        data: bytes | None = None,
    ) -> dict[str, Any] | None:
        try:
            # ``data`` arrives prefetched (double-buffered runner): the bytes
            # were read off-thread while the previous cycle's extraction ran.
            # None ⇒ read live, exactly as before this seam existed.
            data = data if data is not None else self.store.get(item.sha256)
        except SnapshotNotFound as exc:
            summary.bump("abstained")
            summary.outcomes.append(
                {
                    **item.as_dict(),
                    "outcome": "abstained",
                    "reason": SNAPSHOT_MISSING,
                    "detail": str(exc),
                }
            )
            return None
        except Exception as exc:  # store trouble: ledgered like any failure, never a crash
            reason = guard_conversion_error(exc)
            self._record_generic_failure(item, summary, reason=reason, detail=str(exc))
            return None
        document = self.documents.get(item.document_id)
        started = time.perf_counter()
        try:
            doc, provenance = acquire_document(
                data,
                content_type=item.content_type,
                policy=self.policy,
                cache=self.parse_cache,
                t2_cache=self.t2_parse_cache,
                t0_cache=self.t0_parse_cache,
                snapshot_sha256=item.sha256,
                t0=self.t0,
                t1=self.t1,
            )
        except AcquisitionFailed as exc:
            reason = str(getattr(exc, "reason", None) or guard_conversion_error(exc))
            refusal = document_refusal_code(reason)
            if refusal is not None:
                # Per-document refusal (budget/oversize): the document keeps its
                # failure/retry record but the stage is NOT failed - the host is
                # fine and the run continues with the next document. Nothing was
                # cached and no partial claims are published (D18).
                self._mark_needs_review(document, reason)
                summary.bump("refused")
                summary.bump(f"refused:{refusal}")
                metrics_emit(
                    "acquire",
                    "convert",
                    device=_current_device(),
                    documents=1,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    status=f"refused:{refusal}",
                )
                summary.outcomes.append(
                    {
                        **item.as_dict(),
                        "outcome": "refused",
                        "reason": reason,
                        "detail": str(exc),
                    }
                )
                return REFUSED
            # Device/host failure: park the document with the stable reason and
            # fail the run summary (runbook §6 contract). Nothing was cached.
            self._mark_needs_review(document, reason)
            summary.bump("failed")
            metrics_emit(
                "acquire",
                "convert",
                device=_current_device(),
                documents=1,
                duration_ms=int((time.perf_counter() - started) * 1000),
                status=f"acquisition_failed:{reason}",
            )
            summary.fail(
                "acquire",
                reason,
                snapshot_id=item.snapshot_id,
                document_id=item.document_id,
                url=item.url,
                detail=str(exc),
            )
            summary.outcomes.append(
                {
                    **item.as_dict(),
                    "outcome": "acquisition_failed",
                    "reason": reason,
                    "detail": str(exc),
                }
            )
            return None
        except Exception as exc:
            # Any other conversion failure writes nothing and continues with
            # the next document; the reason is recorded, never guessed away.
            # CR-13/ARCH-19: a generic failure enters the same bounded retry
            # ledger as AcquisitionFailed (park at the bound) instead of an
            # abstention that re-selects the poison document every run.
            reason = guard_conversion_error(exc)
            self._record_generic_failure(
                item,
                summary,
                reason=reason,
                detail=str(exc)[:500],
                started=started,
                document=document,
            )
            return None
        info = provenance.as_dict()
        pages = int((getattr(provenance, "info", None) or {}).get("pages") or 0)
        tier = getattr(doc, "tier", None)
        device = converter_device(tier, self.device)
        # Pages a guard quarantined while the document was kept (a per-page
        # decode limit, not a document verdict): counted with the share so the
        # loss is visible in the summary and the run's quality stats, and
        # carried on the outcome for the logs manager.
        quarantine = self._record_quarantine(summary, doc)
        # Producer-side page loss (image-only pages stamped by the tier
        # dispatcher): counted so a mixed document's missing pages are visible
        # in the summary, and carried on the outcome below.
        page_loss = self._record_image_only_pages(summary, doc)
        # Pre-OCR legacy-font probe metrics: every verdict is counted, and a
        # document parked before conversion reports the pages the conversion
        # would have burned (the probe's whole purpose).
        probe_info = getattr(doc, "legacy_font_probe", None)
        if probe_info:
            summary.bump(f"legacy_font_probe:{probe_info.get('verdict')}")
            if probe_info.get("verdict") == "legacy_font_only":
                summary.bump("legacy_font_probe_pages_saved", pages)
            sample = probe_info.get("sample") or {}
            if sample:
                sample_pages = len(sample.get("pages") or [])
                summary.bump(f"legacy_font_sample:{sample.get('verdict')}")
                summary.bump("legacy_font_sample_pages", sample_pages)
                if sample.get("verdict") == "undecodable":
                    # Net of the pages the sample spent: the full conversion
                    # did not run, the sample did.
                    summary.bump("legacy_font_sample_pages_saved", max(pages - sample_pages, 0))
                downgrade = sample.get("downgrade") or probe_info.get("downgrade")
                if downgrade:
                    # Probe-veto downgrade: a Unicode text layer plus a clean
                    # decoded sample accepted the native text (T0) and
                    # skipped the full-document OCR. Counted by its short
                    # code, with the net pages the full OCR saved.
                    summary.bump(f"legacy_font_downgrade:{downgrade}")
                    summary.bump("legacy_font_downgrade_pages_saved", max(pages - sample_pages, 0))
        refused = bool(getattr(doc, "is_refused", False))
        if document is not None and not refused:
            # Acquisition succeeded (live conversion or cache hit): settle the
            # failure ledger so the next problem starts from a fresh budget. A
            # refused parse is never a success and never clears the ledger.
            clear_failure(self.documents, subject_id=int(document.id), stage="acquire")
        not_cached: dict[str, Any] | None = None
        if info.get("mode") == "cache":
            # A document that converted on a previous run of this same stage.
            summary.bump("cache_hits")
        else:
            summary.bump("converted")
            if info.get("stored"):
                summary.bump("cache_stores")
            else:
                summary.bump("cache_store_skipped")
                # Not-caching is a QUALITY SIGNAL FAILURE, never a benign skip:
                # preserve the exact reason (tier, needs_review, ocr_anomaly,
                # fallback_from, is_empty, tier_uncached, store_refusal,
                # engine_unpinned) instead of discarding it. The logs manager
                # aggregates these into the run's quality stats.
                not_cached = _not_cached_record(doc, info, cached_tiers=self._cached_tiers())
                summary.bump(f"not_cached:{not_cached['reason']}")
        if refused:
            # A T3/human-queue parse (needs_review, OCR anomaly or empty text)
            # is a verdict, not a host condition: the cache refuses it and no
            # retry can turn it into evidence. Park it exactly once with the
            # specific review reason (never a bare "needs_review") and leave
            # the retry ledger untouched -- a human review clears it.
            reasons = doc.review_reasons()
            detail = doc.review_notes()
            park_reason = review_park_reason(reasons)
            parked = (
                park_document(self.documents, document, reason=park_reason)
                if document is not None
                else False
            )
            if document is not None and not parked:
                # A human decision outranks the automatic park (never
                # overwritten), but the refusal must still be bounded: the
                # ledger keeps the queue from re-converting it forever.
                record_failure(
                    self.documents,
                    subject_id=int(document.id),
                    stage="acquire",
                    reason=park_reason,
                    policy=self.retry_policy,
                )
            summary.bump("needs_review")
            for reason in reasons:
                summary.bump(f"needs_review_reason:{reason}")
            metrics_emit(
                "acquire",
                "convert",
                device=device,
                documents=1,
                pages=pages,
                duration_ms=int((time.perf_counter() - started) * 1000),
                ocr_engine=f"{getattr(doc, 'tool', '') or ''}/{tier or ''}",
                status=f"needs_review:{counter_code(reasons[0])}",
            )
            outcome: dict[str, Any] = {
                **item.as_dict(),
                "outcome": "needs_review",
                "pages": pages,
                "tier": tier,
                "device": device,
                "reason": reasons[0],
                "reasons": reasons,
                "detail": detail,
                "parked": parked,
                "park_reason": park_reason if parked else None,
                "review": doc.as_review_item(),
                "stored": False,
            }
            if not_cached is not None:
                outcome["not_cached"] = not_cached
            if quarantine is not None:
                outcome["quarantine"] = quarantine
            if page_loss is not None:
                outcome["image_only_pages"] = page_loss["pages"]
            summary.outcomes.append(outcome)
            return {
                "pages": pages,
                "tier": tier,
                "device": device,
                "needs_review": True,
                "verified_cache_hit": info.get("mode") == "cache",
            }
        metrics_emit(
            "acquire",
            "convert",
            device=device,
            documents=1,
            pages=pages,
            duration_ms=int((time.perf_counter() - started) * 1000),
            cache_hit=info.get("mode") == "cache",
            ocr_engine=f"{getattr(doc, 'tool', '') or ''}/{tier or ''}",
            status="cache_hit" if info.get("mode") == "cache" else "ok",
        )
        outcome = {
            **item.as_dict(),
            "outcome": "cache_hit" if info.get("mode") == "cache" else "converted",
            "pages": pages,
            "tier": tier,
            "device": device,
            "reason": force_reason or info.get("reason"),
            "stored": bool(info.get("stored")) or info.get("mode") == "cache",
        }
        if not_cached is not None:
            outcome["not_cached"] = not_cached
        if quarantine is not None:
            outcome["quarantine"] = quarantine
        if page_loss is not None:
            outcome["image_only_pages"] = page_loss["pages"]
        summary.outcomes.append(outcome)
        return {
            "pages": pages,
            "tier": tier,
            "device": device,
            "verified_cache_hit": info.get("mode") == "cache",
        }

    @staticmethod
    def _record_image_only_pages(summary: RunSummary, doc: Any) -> dict[str, Any] | None:
        """Count producer-side page loss for one document; return its record.

        Runs for live conversions and cache hits alike (the stamp round-trips
        through the parse cache), mirroring ``_record_quarantine``: a mixed
        document's image-only pages are visible in the run summary and on the
        outcome, never a silent absence.
        """
        pages = tuple(int(page) for page in (getattr(doc, "image_only_pages", ()) or ()))
        if not pages:
            return None
        summary.bump("documents_with_image_only_pages")
        summary.bump("image_only_pages", len(pages))
        return {"pages": list(pages), "count": len(pages)}

    @staticmethod
    def _record_quarantine(summary: RunSummary, doc: Any) -> dict[str, Any] | None:
        """Count quarantined pages for one document; return the structured record.

        Runs for live conversions and cache hits alike: a replayed parse
        carries the quarantine record in its payload, so a later run cannot
        look like a complete document.
        """
        record = page_quarantine_record(doc)
        if record is None:
            return None
        summary.bump("documents_with_quarantined_pages")
        summary.bump("pages_quarantined", int(record["count"]))
        for guard, count in record["by_guard"].items():
            summary.bump(f"quarantined_guard:{guard}", int(count))
        return record

    def _target(self, snapshot: Any, document: Any) -> tuple[Any | None, str | None]:
        if document is None:
            return None, "missing_document"
        return target_for_document(document, snapshot.id)

    def _record_generic_failure(
        self,
        item: AcquisitionItem,
        summary: RunSummary,
        *,
        reason: str,
        detail: str,
        started: float | None = None,
        document: Any = None,
    ) -> None:
        """Ledger one generic (non-``AcquisitionFailed``) conversion failure.

        Same bounded retry + park-at-bound path as the typed failure
        (``_mark_needs_review`` -> ``record_and_maybe_park``), counted as
        ``failed`` so the run reconciliation
        (selected = parsed+refused+needs_review+failed+deferred+abstained)
        keeps exactly one outcome per document. A poison document therefore
        parks after the policy bound instead of abstaining forever (CR-13).
        """
        if document is None:
            document = self.documents.get(item.document_id)
        self._mark_needs_review(document, reason)
        summary.bump("failed")
        metrics_emit(
            "acquire",
            "convert",
            device=_current_device(),
            documents=1,
            duration_ms=int((time.perf_counter() - started) * 1000) if started else 0,
            status=f"failed:{reason}",
        )
        summary.outcomes.append(
            {**item.as_dict(), "outcome": "failed", "reason": reason, "detail": detail}
        )

    def _mark_needs_review(self, document: Any, reason: str) -> None:
        """Record a retryable acquisition failure; park only at the last attempt.

        A starved GPU or a page-budget abort is a host condition, not a verdict.
        The failure goes into the bounded retry ledger (migration 0015) with
        exponential backoff and the document keeps its plan, so the next run can
        retry it. On the final attempt it is parked ``needs_review`` with the
        stable reason -- unless a human already decided it, whose decision is
        never overwritten.
        """
        record_and_maybe_park(
            self.documents,
            document,
            stage="acquire",
            reason=reason,
            park_reason=reason,
            policy=self.retry_policy,
        )


def _not_cached_record(
    doc: Any, info: dict[str, Any], *, cached_tiers: frozenset[str] = frozenset(CACHED_TIERS)
) -> dict[str, Any]:
    """Structured not-cached reason for one converted-but-uncached document.

    Not-caching is a quality-signal failure, never a benign skip: the exact
    reason is preserved (tier, ``needs_review``, ``ocr_anomaly``,
    ``fallback_from``, ``is_empty``, ``tier_uncached``, ``store_refusal``,
    ``engine_unpinned``) so the logs manager can aggregate + query it.
    ``cached_tiers`` is the set of tiers this run actually configured a cache
    for: a parse whose tier has none is ``tier_uncached`` with its tier
    attached, never ``not_pdf``.
    """
    tier = getattr(doc, "tier", None)
    fallback_from = getattr(doc, "fallback_from", None)
    needs_review = bool(getattr(doc, "needs_review", False))
    ocr_anomaly = bool(getattr(doc, "ocr_anomaly", False))
    is_empty = bool(getattr(doc, "is_empty", False))
    store_refusal = info.get("store_refusal")
    tier_uncached = (tier not in cached_tiers) or fallback_from is not None
    engine_unpinned = store_refusal == "t2_engine_fingerprint_unavailable"

    if engine_unpinned:
        reason = "engine_unpinned"
    elif store_refusal:
        reason = "store_refusal"
    elif needs_review:
        reason = "needs_review"
    elif ocr_anomaly:
        reason = "ocr_anomaly"
    elif is_empty:
        reason = "is_empty"
    elif fallback_from is not None:
        reason = "fallback_from"
    elif tier not in cached_tiers:
        reason = "tier_uncached"
    else:
        reason = "tier"

    return {
        "reason": reason,
        "tier": tier,
        "needs_review": needs_review,
        "ocr_anomaly": ocr_anomaly,
        "fallback_from": fallback_from,
        "is_empty": is_empty,
        "tier_uncached": tier_uncached,
        "store_refusal": store_refusal,
        "engine_unpinned": engine_unpinned,
        # The specific T3 cause (artifacts unavailable, Indic fallback, legacy
        # font, sparse scan, ...) and its measured detail: a bare
        # "needs_review" is not actionable in the human queue.
        "review_reason": getattr(doc, "review_reason", None),
        "review_detail": getattr(doc, "review_detail", None),
        "anomaly_reasons": list(getattr(doc, "anomaly_reasons", ()) or ()),
    }


def page_quarantine_record(doc: Any) -> dict[str, Any] | None:
    """Structured record of pages a guard quarantined in a kept document.

    A quarantined page hit a per-page decode limit; the document itself was
    kept (and is cacheable). The record carries the page numbers, the measured
    count and share, and the guard that tripped each page, so the logs manager
    can aggregate it into the run's quality stats. ``None`` when no page was
    quarantined.
    """
    pages = tuple(getattr(doc, "anomalous_pages", ()) or ())
    if not pages:
        return None
    quarantined = {int(page) for page in pages}
    page_numbers = set(quarantined)
    page_numbers |= {page.page_no for page in (getattr(doc, "pages", ()) or ())}
    page_numbers |= {span.page for span in (getattr(doc, "page_map", ()) or ())}
    total = len(page_numbers)
    by_guard: dict[str, int] = {}
    for trip in getattr(doc, "guard_trips", ()) or ():
        if getattr(trip, "page_no", None) in quarantined:
            by_guard[trip.guard] = by_guard.get(trip.guard, 0) + 1
    return {
        "pages": sorted(int(page) for page in pages),
        "count": len(pages),
        "total_pages": total,
        "share": round(len(pages) / total, 4) if total else None,
        "by_guard": dict(sorted(by_guard.items())),
    }


def _set_device_env(device: str | None):
    """Pin ``FMD_DOCLING_DEVICE`` for the duration of the run; restore after."""
    if device is None:
        return lambda: None
    previous = os.environ.get(DEVICE_ENV)

    def restore() -> None:
        if previous is None:
            os.environ.pop(DEVICE_ENV, None)
        else:
            os.environ[DEVICE_ENV] = previous

    os.environ[DEVICE_ENV] = device
    return restore


def _current_device() -> str | None:
    return os.environ.get(DEVICE_ENV)


__all__ = [
    "ACQUISITION_FAILED_PREFIX",
    "AcquisitionItem",
    "AcquisitionStage",
    "DEVICE_ENV",
    "SNAPSHOT_MISSING",
]
