"""Planning stages over stored documents (brief §9, §10).

Two stages live here:

* :class:`PlanStage` — the extract-time bridge. It resolves the Phase A
  deferrals crawl wrote (``plan_state='planned'``, ``plan_reason='defer_for_text'``)
  with a bounded sample of the already-stored bytes.
* :class:`PlanningPass` — the standalone planning pass behind ``fmd plan``. It
  plans every document that *should* be extractable but is not: documents that
  arrived through snapshot recovery, backfills or re-crawls and were never
  planned (``plan_state IS NULL``), deferrals still awaiting text, and — with
  ``--force`` — decided documents whose plan predates the current planner
  version. Without it, a harvest run after a recovery reports dozens of
  ``unplanned`` snapshots and produces zero claims, because extraction only
  reads planned documents (:func:`fmd.db.repositories.SnapshotsRepo.list_extractable`).

Both stages share the same rules:

* **One planning brain.** Neither stage classifies anything itself; both call
  :class:`fmd.plan.DocumentPlanner` — the same functions crawl calls — with the
  fixed precedence registry-declared family > Phase B text evidence > Phase A
  URL evidence.
* **No model call, no T0-only refusal.** The standalone pass reads the stored
  snapshot's born-digital text layer (T0) only and routes a textless document to
  ``awaiting_text``; it never abstains on it. Phase B goes through the real
  acquisition dispatcher (T0 → T1 → T2/T3 as configured, GPU) so a scanned
  document is OCR'd instead of being refused for having no text layer.
* **Convert only a plausible target.** Before Phase B pays for a conversion it
  asks the planner whether a cheap signal already names a target family
  (registry declaration, stored reference, URL, filename shape, born-digital T0
  text, MLT vocabulary in it). No signal means ``no_plausible_family``: the
  document keeps its deferred plan and stays in the corpus, and the bounded
  retry ledger parks it for review after the configured attempts.
* **Never plan from nothing.** An evidence document with no snapshot and no
  stored reference hints is reported as ``awaiting_text``
  (``plan_state='planned'``, ``plan_reason='defer_for_text'``) — never linked
  from its URL alone. Non-evidence roles stay ``not_applicable``.
* **Human decisions are sacrosanct.** Reasons written by review actions are
  never replanned, at any planner version.
* **Resumable and idempotent.** Candidates are decided oldest-first; a
  decision identical to the stored row is not written again.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable
from typing import Any

from fmd.domains import best_entity_match, document_host
from fmd.orchestrate.retry import (
    FAMILY_UNDETECTED_EXHAUSTED,
    FAMILY_UNDETECTED_TEXT,
    RETRY_BACKOFF,
    RETRY_EXHAUSTED,
    RETRY_TERMINAL,
    RetryPolicy,
    attempt_fingerprint,
    clear_failure,
    fingerprint_of,
    is_admission_refusal,
    is_terminal_http_status,
    is_terminal_plan_reason,
    park_document,
    reason_code,
    reason_with_fingerprint,
    reason_with_settlement,
    record_failure,
    retry_gate,
    settle_at_bound,
    settle_exhausted,
    settle_terminal,
    settlement_is_stale,
)
from fmd.plan import DocumentPlan, duplicate_alias_for, persist_plan
from fmd.plan.gates import ProgrammeEvidence
from fmd.plan.planner import DEFER_CODE
from fmd.plan.roles import ROLE_EVIDENCE, is_extractable_role
from fmd.plan.versioning import (
    is_current_version,
    is_replannable_reason,
    planner_version,
    stamp_reason,
)

logger = logging.getLogger(__name__)

#: Retry reason recorded when the planning pass could not read a snapshot.
PLAN_ACQUIRE_FAILED = "plan_acquire_failed"

#: Plan reason for a deferred document whose cheap signals (source declaration,
#: stored reference, URL, born-digital T0 text) name no plausible family. The
#: document is never converted on this reason and never marked
#: ``not_applicable``: it keeps its deferred plan (and stays in the corpus)
#: until the bounded retry budget parks it for review.
NO_PLAUSIBLE_FAMILY = "no_plausible_family"

#: Retry reason for a Phase B conversion that raised before planning.
PHASE_B_ACQUIRE_FAILED = "phase_b_acquire_failed"

#: Retry reason for a converted document no plan could be made extractable for.
PHASE_B_UNRESOLVED = "phase_b_unresolved"

#: Park reason when an exhausted retry row carries no last reason (a row
#: written by an older schema). Never a silent skip: the document is parked.
RETRY_EXHAUSTED_REASON = "retry_exhausted"

#: Entity-resolution failures are attempts, not terminal content verdicts. The
#: entity universe (new aliases, merges, institution rows) can change between
#: runs, so they consume the bounded retry ledger and park at its limit instead
#: of clearing the row and letting ``--retry-abstained`` read the same bytes
#: forever. ``entity_ambiguous`` is already ``needs_review``; ``entity_unresolved``
#: is a plain abstention that the bound turns into a parked review row.
ENTITY_ATTEMPT_REASONS = frozenset({"entity_ambiguous", "entity_unresolved"})


def _is_entity_attempt(reason: str | None) -> bool:
    """True when ``reason`` is an entity-resolution outcome (version stamp ignored)."""
    return (reason or "").strip().split("|", 1)[0] in ENTITY_ATTEMPT_REASONS


#: Bound on per-document evidence kept in the run metadata: enough to act on,
#: never the whole corpus (the DB rows carry the durable decision).
_MAX_FAILURE_EVIDENCE = 50


def _pages(doc: Any) -> int:
    pages = getattr(doc, "page_map", None) or getattr(doc, "pages", None) or ()
    return max(1, len(pages))


def _sample_chars(planner: Any, text_sample_chars: int) -> int | None:
    """The text window one planning read keeps, or ``None`` for all of it.

    The planner owns the policy (``PhaseThresholds.text_window_chars``: the
    cover sample, or no window at all when the relevance gate reads everything),
    so the stages ask it rather than duplicating the config. A minimal planner
    without thresholds keeps the caller's window.
    """
    window = getattr(getattr(planner, "thresholds", None), "text_window_chars", None)
    if window is None:
        return int(text_sample_chars)
    window = int(window)
    if window <= 0:
        return None
    return max(int(text_sample_chars), window)


def bound_family_undetected(
    documents: Any,
    document: Any,
    plan: DocumentPlan,
    *,
    version: str,
    retry_policy: RetryPolicy,
    dry_run: bool = False,
) -> DocumentPlan:
    """Settle a readable no-family document after its bounded attempts.

    ``family_undetected_text`` is an attempt, not a verdict: the text may be
    replaced or the planner may be versioned. But re-reading the *same* text
    digest with the *same* planner version cannot produce a different answer, so
    after ``retry.family_undetected_max_attempts`` such attempts the reason
    becomes the terminal ``family_undetected_exhausted``. A changed digest (new
    text) or a new planner version starts a fresh bounded series; a settled row
    (only reachable through ``--force``) is re-opened the same way. No family is
    invented by this bound.

    Shared by the planning pass and the extract-time :class:`PlanStage`: both
    read the same bytes with the same planner, so both must reach the same
    terminal answer instead of one of them leaving the document in limbo.
    """
    if plan.abstain_reason != FAMILY_UNDETECTED_TEXT:
        return plan
    reader = getattr(documents, "get_retry", None)
    record = reader(int(document.id), stage="plan") if callable(reader) else None
    fingerprint = attempt_fingerprint(str(plan.signals.get("text_sha256") or "") or None, version)
    if record is not None and (
        bool(getattr(record, "terminal", False))
        or fingerprint_of(getattr(record, "last_reason", None)) != fingerprint
    ):
        # The stored attempts describe other bytes (or a settled verdict):
        # they are not this series' budget.
        if not dry_run:
            clear_failure(documents, subject_id=int(document.id), stage="plan")
        record = None
    spent = int(getattr(record, "attempts", 0) or 0) if record is not None else 0
    if spent + 1 >= int(retry_policy.family_undetected_max_attempts):
        return plan.model_copy(update={"abstain_reason": FAMILY_UNDETECTED_EXHAUSTED})
    return plan


def bump_entity_hint(summary: Any, plan: DocumentPlan | None) -> None:
    """Count the entity hint (and its acceptance) in the run summary.

    The planner records the hint's provenance in ``plan.signals``; the counter
    is ``plan.entity_hint.<source>`` so a run shows how often the institution
    graph - not the document text - supplied the entity, plus
    ``plan.entity_hint.<source>.accepted`` when the hint decided the entity
    (reference provenance, or ER agreeing with it). A summary without counters
    is a no-op, never an error.
    """
    if plan is None:
        return
    source = plan.signals.get("entity_hint_source")
    if not source:
        return
    summary.bump(f"plan.entity_hint.{source}")
    if plan.signals.get("entity_hint_accepted"):
        summary.bump(f"plan.entity_hint.{source}.accepted")


def bump_programme_gate(summary: Any, plan: DocumentPlan | None) -> None:
    """Count the programme gate's outcome when it was advisory.

    A fresh institution has no programme row yet and extraction is their only
    producer, so the gate allows the document and records
    ``programme_gate=advisory_fresh`` (with the reason) on the plan. The run
    summary counters ``plan.programme_gate.<outcome>`` and
    ``plan.programme_gate.reason.<reason>`` make that bootstrap path visible
    instead of an unrecorded silent pass. A summary without counters is a
    no-op, never an error.
    """
    if plan is None:
        return
    gate = plan.signals.get("programme_gate")
    if not gate:
        return
    summary.bump(f"plan.programme_gate.{gate}")
    reason = plan.signals.get("programme_gate_reason")
    if reason:
        summary.bump(f"plan.programme_gate.reason.{reason}")


def seat_matrix_predicates(sources: Iterable[Any]) -> tuple[str, ...]:
    """Seat-matrix predicates declared by the institution source (registry data)."""
    from fmd.ingest.targeting import TargetWeights

    for source in sources:
        if getattr(source, "adapter", None) != "institution_site":
            continue
        return tuple(TargetWeights.from_source(source).programme_predicates)
    return ()


def programme_evidence_provider(
    *,
    programmes: Any | None,
    claims: Any | None,
    entities: Any | None,
    seat_matrix_predicates: Iterable[str] = (),
) -> Callable[[int], ProgrammeEvidence | None] | None:
    """DB-backed institution programme evidence for the planner gate.

    Returns ``None`` when the repositories cannot answer (pure/offline runs),
    so the gate stays inert instead of guessing. The signals are exactly the
    ones targeting already trusts: a live supported seat-matrix claim and the
    MLT vocabulary in the institution's or a materialised programme's name.
    Per-institution lookups are cached for the run.
    """
    if programmes is None or claims is None:
        return None
    predicates = tuple(str(value) for value in seat_matrix_predicates if value)
    claim_ids = getattr(claims, "entity_ids_for_predicates", None)
    seat_matrix = (
        {int(value) for value in claim_ids(predicates)}
        if predicates and callable(claim_ids)
        else set()
    )
    names_for = getattr(programmes, "names_for_institution", None)
    cache: dict[int, ProgrammeEvidence | None] = {}

    def evidence_for(entity_id: int) -> ProgrammeEvidence | None:
        key = int(entity_id)
        if key in cache:
            return cache[key]
        entity = None
        if entities is not None and hasattr(entities, "get"):
            entity = entities.get(key)
            if entity is None:
                # An entity id with no row is unknown, not "no programme": never
                # turn a dangling reference into an abstention.
                cache[key] = None
                return None
        value = ProgrammeEvidence(
            institution_name=getattr(entity, "canonical_name", None),
            programme_names=tuple(names_for(key)) if callable(names_for) else (),
            seat_matrix=key in seat_matrix,
        )
        cache[key] = value
        return value

    return evidence_for


def _cheap_text(
    data: bytes,
    *,
    content_type: str | None = None,
    policy: Any | None = None,
) -> Any:
    """Read only the born-digital text layer (T0) for a Phase B sample.

    Planning must not pay for OCR. A scanned document with no text layer simply
    abstains here; extraction can still escalate it later if the URL was
    confident enough to plan without text. This is the cost guard made explicit.
    """
    from fmd.acquire.tiers import t0_extract

    if (content_type or "").lower().find("pdf") >= 0 or data.lstrip()[:5] == b"%PDF-":
        return t0_extract(data, policy=policy)
    from fmd.extract.pdf import extract_document

    return extract_document(data, content_type=content_type, policy=policy)


class PlanStage:
    """Resolve Phase A deferrals with the real acquisition path.

    The sample is bought through the same tier dispatcher (and parse caches) as
    ``fmd acquire``: a scanned document is OCR'd (T0 → T1 → T2, GPU) instead
    of being refused for lacking a born-digital text layer. ``acquire`` stays an
    injectable seam for tests; the default is :meth:`_acquire_document`.

    Conversion is gated twice: a document is only converted when a cheap signal
    names a plausible target family (registry declaration, stored reference,
    URL, filename shape, born-digital T0 text, or MLT programme vocabulary in
    it) **and** its entity is resolvable from reference provenance (an explicit
    link or a unique institution-domain mapping) or from the born-digital text
    ER reads for free. Otherwise it is skipped with ``no_plausible_family`` /
    the entity reason and keeps its deferred plan. Failed attempts are bounded
    by ``retry_state`` and parked for review at
    ``config/pipeline.yaml:retry.max_attempts``.
    """

    def __init__(
        self,
        *,
        planner: Any,
        documents: Any,
        snapshots: Any,
        store: Any,
        sources: Iterable[Any] | None = None,
        acquire: Callable[..., Any] | None = None,
        policy: Any | None = None,
        text_sample_chars: int = 4000,
        parse_cache: Any | None = None,
        t2_parse_cache: Any | None = None,
        t0_parse_cache: Any | None = None,
        t0: Any = None,
        t1: Any = None,
        t2: Any = None,
        allow_convert: bool = True,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self.planner = planner
        self.documents = documents
        self.snapshots = snapshots
        self.store = store
        self.sources_by_id = {str(getattr(source, "id", "")): source for source in sources or ()}
        self.policy = policy
        self.text_sample_chars = int(text_sample_chars)
        self.sample_chars = _sample_chars(planner, text_sample_chars)
        # Resume-scan page size (not a cap — ARCH-21): ``pending(limit=None)``
        # doubles reads until a short page, so deferred rows behind
        # already-extracted snapshots are all reached.
        self.scan_limit = 500
        # Tier dispatch and its caches: a Phase B read is the acquire path, so
        # an OCR'd page is cached exactly like an acquire-stage page and a
        # re-run replays it instead of paying for the OCR twice.
        self.parse_cache = parse_cache
        self.t2_parse_cache = t2_parse_cache
        self.t0_parse_cache = t0_parse_cache
        self.t0 = t0
        self.t1 = t1
        self.t2 = t2
        # ``--from-cache`` / ``--no-acquire``: a miss is recorded, never
        # converted. Conversion is the default; there is no silent downgrade.
        self.allow_convert = bool(allow_convert)
        # Bounded retry ledger (migration 0015), shared with the planning pass:
        # a deferred document that keeps failing Phase B is parked instead of
        # being re-planned forever.
        self.retry_policy = retry_policy or RetryPolicy.load()
        self.acquire = acquire or self._acquire_document
        # sha256 -> (sample, pages, acquisition facts). An interrupted run must
        # not re-buy text.
        self._cache: dict[str, tuple[str, int, dict[str, Any]]] = {}
        # sha256 -> (T0 text, read error): the cheap plausibility probe, shared
        # by every snapshot of the same bytes and never a conversion.
        self._t0_cache: dict[str, tuple[str, str | None]] = {}
        self._done: set[int] = set()

    def _acquire_document(
        self,
        data: bytes,
        *,
        content_type: str | None = None,
        policy: Any | None = None,
        snapshot_sha256: str | None = None,
    ) -> Any:
        """Full tier dispatch for one deferred document (the acquire path).

        Returns ``None`` only in cache-only mode when no cached parse exists:
        the document stays deferred for a later conversion run.
        """
        from fmd.acquire.parse_cache import acquire_document

        doc, _provenance = acquire_document(
            data,
            content_type=content_type,
            policy=policy,
            cache=self.parse_cache,
            t2_cache=self.t2_parse_cache,
            t0_cache=self.t0_parse_cache,
            snapshot_sha256=snapshot_sha256,
            t0=self.t0,
            t1=self.t1,
            t2=self.t2,
            allow_convert=self.allow_convert,
        )
        return doc

    # ------------------------------------------------------------------- selection
    def _is_deferred(self, document: Any) -> bool:
        return (
            (getattr(document, "role", None) or ROLE_EVIDENCE) == ROLE_EVIDENCE
            and getattr(document, "plan_state", None) == "planned"
            and getattr(document, "plan_reason", None) == DEFER_CODE
        )

    def pending(self, limit: int | None = None) -> list[tuple[Any, Any]]:
        """Snapshots whose document still waits for text, in stable order.

        ``limit=None`` drains the queue (page-doubling reads until a short
        page; the page size is not a cap, ARCH-21); an explicit limit bounds
        the read.
        """
        fetch = getattr(self.snapshots, "list_without_extraction", None)
        if fetch is None:  # a minimal fake: no queue support, nothing to resume
            return []
        if limit is not None:
            rows = list(fetch(None, int(limit)))
        else:
            rows = []
            seen_ids: set[Any] = set()
            page = self.scan_limit
            while True:
                fetched = list(fetch(None, page))
                for row in fetched:
                    key = getattr(row, "id", None)
                    if key is None or key not in seen_ids:
                        seen_ids.add(key)
                        rows.append(row)
                if len(fetched) < page:
                    break
                page *= 2
        pending: list[tuple[Any, Any]] = []
        seen_documents: set[int] = set()
        for snapshot in rows:
            document_id = getattr(snapshot, "document_id", None)
            if document_id in seen_documents or document_id in self._done:
                continue
            document = self.documents.get(document_id)
            if document is None or not self._is_deferred(document):
                continue
            if is_terminal_http_status(getattr(document, "http_status", None)):
                # 404/410: the URL is gone. A stored snapshot cannot make the
                # fetch succeed again; the planning pass records it rejected.
                continue
            seen_documents.add(document_id)
            pending.append((document, snapshot))
            if limit is not None and len(pending) >= limit:
                break
        return pending

    # ------------------------------------------------------------------------ run
    def run(self, *, summary: Any, limit: int | None = None) -> int:
        """Resolve deferred plans; return how many documents were re-planned.

        A document is converted only when a cheap signal makes a target family
        plausible (source declaration, stored reference, URL, or born-digital
        T0 text) and its entity is resolvable from reference provenance or from
        the free born-digital text. Otherwise it is skipped with
        ``no_plausible_family`` / the entity reason and the checked signals are
        recorded; it keeps its deferred plan and stays in the corpus. Every
        failed attempt goes through the bounded retry ledger, so a document
        that keeps failing is parked ``needs_review`` at the configured limit
        instead of being re-planned forever.
        """
        # Per-run dedupe: a second snapshot of the same document is never
        # processed twice in one run, but a later run on the same stage must
        # see the queue again (the retry bound counts attempts across runs).
        self._done.clear()
        pending = self.pending(limit=limit)
        metrics: dict[str, Any] = {
            "deferred": len(pending),
            "acquired": 0,
            "plausible": 0,
            "skipped_not_plausible": {},
            "skipped_unresolved_entity": {},
            "skipped": [],
            "parked": 0,
            "parked_reasons": {},
            "pages_converted_only_when_plausible": 0,
            "resolved_family": 0,
            "resolved_entity": 0,
            # Family resolved but entity did not: the stage's blocking reason,
            # so a run with resolved_family>0 and resolved_entity=0 cannot read
            # as progress.
            "family_without_entity": 0,
            "blocking_reasons": {},
            "abstained": 0,
            "acquire_failed": 0,
            "pages_acquired": 0,
            "pages_extractable": 0,
            "pages_partial": 0,
            "pages_wasted": 0,
            "no_text": 0,
            "text_unmatched": 0,
            "no_parse_cache": 0,
            "waste_reasons": {},
            "partial_reasons": {},
            "failures": [],
            "family_counts": {},
            "abstain_reasons": {},
        }
        if pending:
            summary.bump("plan.deferred", len(pending))

        for document, snapshot in pending:
            sha = str(getattr(snapshot, "sha256", ""))
            document_id = int(getattr(document, "id", 0) or 0)
            source = self.sources_by_id.get(str(getattr(document, "source_id", "") or ""))
            cached = self._cache.get(sha)
            if cached is None:
                try:
                    data = self.store.get(sha)
                except Exception as exc:  # missing bytes: retry later
                    self._acquire_failed(summary, metrics, document, sha, exc)
                    continue
                plausible, signals = self._plausible(document, snapshot, data, sha)
                if not plausible:
                    reason = NO_PLAUSIBLE_FAMILY
                    counts = metrics["skipped_not_plausible"]
                    counts[reason] = counts.get(reason, 0) + 1
                    self._record_skip(metrics, document, signals)
                    if "text_probe_error" in signals:
                        # The text could not even be read: a host condition,
                        # bounded by the ledger like any failed attempt.
                        self._settle_failure(
                            document, reason=reason, park_reason=reason, metrics=metrics
                        )
                    else:
                        # A resolved verdict: every cheap signal was read and
                        # none names a target. Retrying the same bytes cannot
                        # change it, so the document is parked once.
                        self._settle_terminal(document, reason=reason, metrics=metrics, park=True)
                    self._done.add(document_id)
                    continue
                entity_reason, entity_signals = self._entity_precheck(
                    document, sha, data, content_type=getattr(snapshot, "content_type", None)
                )
                signals.update(entity_signals)
                if entity_reason is not None:
                    # The free text is in hand and the entity still cannot be
                    # resolved: a conversion could resolve the family but never
                    # the entity, and extraction needs both. Skip it, keep the
                    # deferred plan, and let the bounded ledger park it.
                    counts = metrics["skipped_unresolved_entity"]
                    counts[entity_reason] = counts.get(entity_reason, 0) + 1
                    self._record_skip(metrics, document, signals, reason=entity_reason)
                    self._settle_failure(
                        document, reason=entity_reason, park_reason=entity_reason, metrics=metrics
                    )
                    self._done.add(document_id)
                    continue
                metrics["plausible"] += 1
                try:
                    doc = self.acquire(
                        data,
                        content_type=getattr(snapshot, "content_type", None),
                        policy=self.policy,
                        snapshot_sha256=sha,
                    )
                except Exception as exc:  # unimplemented tier: retry later
                    self._acquire_failed(summary, metrics, document, sha, exc)
                    continue
                if doc is None:
                    # Cache-only mode with no stored parse: nothing was read,
                    # so nothing is decided. The row stays deferred.
                    metrics["no_parse_cache"] += 1
                    continue
                sample = str(getattr(doc, "text", "") or "")[: self.sample_chars]
                pages = _pages(doc)
                self._cache[sha] = (
                    sample,
                    pages,
                    {
                        "tier": getattr(doc, "tier", None),
                        "needs_review": bool(getattr(doc, "needs_review", False)),
                        "review_reason": getattr(doc, "review_reason", None),
                        "is_empty": bool(getattr(doc, "is_empty", False)),
                        "fallback_from": getattr(doc, "fallback_from", None),
                    },
                )
                cached = self._cache[sha]
                metrics["acquired"] += 1
                metrics["pages_acquired"] += pages
                if self.allow_convert:
                    # Every converted page passed the plausibility gate above:
                    # there is no ungated conversion path left. (Cache-only
                    # replays are not conversions.)
                    metrics["pages_converted_only_when_plausible"] += pages

            sample, pages, acquisition = cached
            plan = self.planner.plan(
                document,
                source=source,
                family_hint=getattr(document, "extraction_family", None),
                entity_id_hint=getattr(document, "entity_id", None),
                text_sample=sample,
                anchor_text=None,
                role=getattr(document, "role", None) or ROLE_EVIDENCE,
                phase="b",
            )
            # Same bounded answer as the planning pass: a readable document
            # whose text named no family is settled terminal after its bounded
            # attempts instead of holding a backoff slot forever.
            plan = bound_family_undetected(
                self.documents,
                document,
                plan,
                version=planner_version(getattr(self.planner, "plan_config", None)),
                retry_policy=self.retry_policy,
            )
            updated = persist_plan(self.documents, document, plan)
            resolved = updated if updated is not None else document
            # Keep the loop's view current: a second snapshot of the same
            # document must see the decision, not the stale row.
            self._done.add(document_id)
            self._record(plan, metrics)
            summary.bump(f"plan.{plan.state}")
            bump_entity_hint(summary, plan)
            bump_programme_gate(summary, plan)
            if plan.family:
                summary.bump("plan.phase_b.resolved_family")
                summary.bump(f"plan.family.{plan.family}")
            if plan.entity_id is not None:
                summary.bump("plan.phase_b.resolved_entity")
            if not plan.extractable:
                summary.bump("plan.phase_b.still_abstained")
                if plan.abstain_reason:
                    summary.bump(f"plan.reason.{plan.abstain_reason}")
            self._count_pages(
                metrics,
                plan,
                sample=sample,
                pages=pages,
                document=document,
                acquisition=acquisition,
            )
            if plan.extractable or plan.not_applicable:
                # A terminal good decision settles the retry ledger.
                self._settle_success(resolved)
            else:
                reason = plan.abstain_reason or plan.defer_reason or PHASE_B_UNRESOLVED
                if is_terminal_plan_reason(reason, state=plan.persisted_state) and not (
                    _is_entity_attempt(reason)
                ):
                    # Content verdict (refusal, ambiguity, parked): the plan row
                    # is the decision; a backoff row would only hide it.
                    self._settle_terminal(resolved, reason=reason, metrics=metrics)
                else:
                    # Missing text / unresolved hints / entity ambiguity: an
                    # attempt that may succeed once acquisition or the entity
                    # universe changes. The ledger parks it at its bound, so a
                    # needs_review row cannot be re-read forever.
                    self._settle_failure(
                        resolved, reason=reason, park_reason=reason, metrics=metrics
                    )

        summary.bump("plan.phase_b.pages_acquired", metrics["pages_acquired"])
        summary.bump(
            "plan.phase_b.pages_converted_only_when_plausible",
            metrics["pages_converted_only_when_plausible"],
        )
        summary.bump("plan.phase_b.pages_extractable", metrics["pages_extractable"])
        summary.bump("plan.phase_b.pages_partial", metrics["pages_partial"])
        summary.bump("plan.phase_b.pages_wasted", metrics["pages_wasted"])
        summary.bump("plan.phase_b.no_text", metrics["no_text"])
        summary.bump("plan.phase_b.text_unmatched", metrics["text_unmatched"])
        summary.bump("plan.phase_b.no_parse_cache", metrics["no_parse_cache"])
        summary.bump("plan.phase_b.plausible", metrics["plausible"])
        # A family resolved without an entity is a blocking outcome, counted by
        # reason: resolved_family alone must never look like an extraction win.
        summary.bump("plan.phase_b.family_without_entity", metrics["family_without_entity"])
        for reason, count in metrics["blocking_reasons"].items():
            summary.bump(f"plan.phase_b.blocked.{reason}", count)
        skipped = sum(metrics["skipped_not_plausible"].values())
        summary.bump("plan.phase_b.skipped_not_plausible", skipped)
        for reason, count in metrics["skipped_not_plausible"].items():
            summary.bump(f"plan.phase_b.skipped_not_plausible.{reason}", count)
        skipped_entity = sum(metrics["skipped_unresolved_entity"].values())
        summary.bump("plan.phase_b.skipped_unresolved_entity", skipped_entity)
        for reason, count in metrics["skipped_unresolved_entity"].items():
            summary.bump(f"plan.phase_b.skipped_unresolved_entity.{reason}", count)
        summary.bump("plan.phase_b.parked", metrics["parked"])
        for reason, count in metrics["parked_reasons"].items():
            summary.bump(f"plan.phase_b.parked.{reason}", count)
        for reason, pages in metrics["waste_reasons"].items():
            summary.bump(f"plan.phase_b.wasted.{reason}", pages)
        for reason, pages in metrics["partial_reasons"].items():
            summary.bump(f"plan.phase_b.partial.{reason}", pages)
        if metrics["deferred"] or metrics["acquired"] or metrics["parked"]:
            summary.metadata["phase_b"] = metrics
        return metrics["deferred"]

    # ---------------------------------------------------- plausibility gate
    def _acquire_failed(
        self,
        summary: Any,
        metrics: dict[str, Any],
        document: Any,
        sha: str,
        exc: BaseException,
    ) -> None:
        """Count one unreadable/unconvertible snapshot and schedule its retry."""
        metrics["acquire_failed"] += 1
        logger.warning("phase B could not acquire snapshot %s: %s", sha[:12], exc)
        summary.bump("plan.phase_b.acquire_failed")
        self._settle_failure(
            document,
            reason=PHASE_B_ACQUIRE_FAILED,
            park_reason=PHASE_B_ACQUIRE_FAILED,
            metrics=metrics,
        )

    def _plausible(
        self, document: Any, snapshot: Any, data: bytes, sha: str
    ) -> tuple[bool, dict[str, Any]]:
        """Does a cheap signal name a target family before conversion?

        The reference signals (source declaration, stored family hint, URL,
        filename shape) are free; the born-digital T0 text is only read when
        they are silent, so a document with a declared family never pays for
        the probe. A T0 read that cannot produce text is recorded as an error
        signal, never treated as a family: the gate does not invent evidence.
        """
        source = self.sources_by_id.get(str(getattr(document, "source_id", "") or ""))
        content_type = getattr(snapshot, "content_type", None)
        hint = getattr(document, "extraction_family", None)
        if not self.allow_convert:
            # Cache-only mode never converts: the gate has nothing to save,
            # and it must not hide a cached parse behind a text signal it is
            # not allowed to read. The cache lookup itself decides.
            return True, {"gate": "cache_only"}
        verdict = self.planner.plausible_family(
            document,
            source=source,
            family_hint=hint,
            text_sample=None,
            content_type=content_type,
        )
        signals = dict(verdict.signals)
        if verdict.plausible:
            signals["plausible"] = verdict.signal
            return True, signals
        text, error = self._probe_text(sha, data, content_type=content_type)
        if error is not None:
            signals["text_probe_error"] = error
            return False, signals
        if not text.strip():
            signals["text_probe"] = "no_text"
            return False, signals
        text_verdict = self.planner.plausible_family(
            document,
            source=source,
            family_hint=hint,
            text_sample=text,
            content_type=content_type,
        )
        signals.update(text_verdict.signals)
        if text_verdict.plausible:
            signals["plausible"] = text_verdict.signal
            return True, signals
        return False, signals

    def _entity_precheck(
        self, document: Any, sha: str, data: bytes, *, content_type: str | None
    ) -> tuple[str | None, dict[str, Any]]:
        """Entity verdict before any page is converted: ``(skip_reason, signals)``.

        ``skip_reason`` is ``None`` when the conversion may proceed.

        Reference provenance settles it without text: an explicit link on the
        document (authoritative) and a host that ``institution_domains`` maps
        to exactly one institution (the same identity crawl stamps on
        discovered refs).

        Otherwise the born-digital text is already free (the family gate may
        have read it), so ER gets one chance on it: if it sees institution
        mentions but cannot pin one entity (``entity_ambiguous`` /
        ``entity_unresolved``), converting more pages cannot settle it and the
        caller skips the conversion with ER's reason. No institution named at
        all (``entity_undetected``) still converts - the family/relevance
        decision has value and the entity question keeps its own reason. When
        no free text exists (a scan, or a text layer that cannot be read) there
        is no evidence to judge, and the conversion proceeds as before.
        """
        linked = getattr(document, "entity_id", None)
        if linked is not None:
            entity_id = int(linked)
            return None, {"entity_before_text": "linked", "entity_before_text_id": entity_id}
        hint = self.planner.institution_entity(document)
        if hint is not None:
            entity_id = int(hint)
            return None, {
                "entity_before_text": "institution_domains",
                "entity_before_text_id": entity_id,
            }
        text, error = self._probe_text(sha, data, content_type=content_type)
        if error is not None:
            return None, {"entity_before_text": "probe_error", "entity_probe_error": error}
        if not text.strip():
            return None, {"entity_before_text": "no_text"}
        # The same mention window the planner reads after conversion: the
        # configured text window, or the whole text when there is none. A
        # narrower window here would skip documents whose institution is
        # named past it.
        window_chars = getattr(getattr(self.planner, "thresholds", None), "text_window_chars", None)
        window = text[:window_chars] if window_chars else text
        entity_id, reason = self.planner.entity_verdict(document, text_sample=window)
        if entity_id is not None:
            return None, {"entity_before_text": "text", "entity_before_text_id": int(entity_id)}
        if reason in ENTITY_ATTEMPT_REASONS:
            # Institution mentions exist but cannot be pinned to one entity:
            # more converted pages will not disambiguate them.
            return reason, {
                "entity_before_text": "unresolved",
                "entity_reason": reason,
                "entity_text_chars": len(text),
            }
        # No institution was named at all (``entity_undetected``): the family /
        # relevance decision on the real text still has value, and the entity
        # question stays open with its own recorded reason.
        return None, {
            "entity_before_text": "undetected",
            "entity_reason": reason or "entity_undetected",
        }

    def _probe_text(
        self, sha: str, data: bytes, *, content_type: str | None
    ) -> tuple[str, str | None]:
        """Born-digital T0 text for the gate, cached per sha; never raises.

        T0 is the text layer only: no OCR, no model, no tier escalation. When
        it cannot be read the error is returned as a signal and the document is
        converted only if the registry/URL evidence was plausible on its own.
        """
        cached = self._t0_cache.get(sha)
        if cached is None:
            try:
                doc = _cheap_text(data, content_type=content_type, policy=self.policy)
            except Exception as exc:  # unreadable bytes / tier unavailable
                cached = ("", f"{type(exc).__name__}: {exc}"[:200])
            else:
                cached = (str(getattr(doc, "text", "") or ""), None)
            self._t0_cache[sha] = cached
        return cached

    @staticmethod
    def _record_skip(
        metrics: dict[str, Any],
        document: Any,
        signals: dict[str, Any],
        *,
        reason: str = NO_PLAUSIBLE_FAMILY,
    ) -> None:
        skipped = metrics["skipped"]
        if len(skipped) >= _MAX_FAILURE_EVIDENCE:
            return
        skipped.append(
            {
                "document_id": getattr(document, "id", None),
                "url": getattr(document, "url", None),
                "reason": reason,
                "signals": signals,
            }
        )

    def _settle_success(self, document: Any) -> None:
        """A decision settled the document: clear its planning retry row."""
        clear_failure(self.documents, subject_id=int(document.id), stage="plan")

    def _settle_terminal(
        self,
        document: Any,
        *,
        reason: str,
        metrics: dict[str, Any],
        park: bool = False,
    ) -> None:
        """A terminal content verdict: record it and settle its ledger row.

        The persisted ``plan_state`` / ``plan_reason`` is the durable decision;
        ``retry_state`` keeps a ``terminal`` row so the queue can tell "settled"
        apart from "never retried" instead of re-arming the same bytes. ``park``
        moves the document to the human queue for a verdict that has no decided
        state yet (``no_plausible_family`` keeps its deferred plan otherwise, so
        the queue would select the same bytes again).
        """
        parked = settle_terminal(
            self.documents,
            document,
            reason=reason_with_settlement(
                reason,
                planner_version=planner_version(getattr(self.planner, "plan_config", None)),
                entity_hint=getattr(document, "entity_id", None),
            ),
            park_reason=reason if park else None,
        )
        if parked:
            metrics["parked"] += 1
            reasons = metrics["parked_reasons"]
            reasons[reason] = reasons.get(reason, 0) + 1

    def _settle_failure(
        self,
        document: Any,
        *,
        reason: str,
        park_reason: str,
        metrics: dict[str, Any],
    ) -> None:
        """Record one failed Phase B attempt; settle and park at the limit.

        ``retry_state`` (migration 0015) is the durable attempt counter. Until
        the budget is spent the document keeps its plan and is retried on a
        later run; on the last attempt the shared :func:`settle_at_bound`
        writes the terminal settlement and parks ``needs_review`` with the
        stable reason -- unless a human already decided it.
        """
        record = record_failure(
            self.documents,
            subject_id=int(document.id),
            stage="plan",
            reason=reason,
            policy=self.retry_policy,
        )
        if record is None:
            # A repository without the retry ledger: park exactly like the
            # pre-retry code, never drop the failure silently.
            parked = park_document(self.documents, document, reason=park_reason)
        else:
            parked = settle_at_bound(
                self.documents,
                document,
                record,
                reason=park_reason,
                planner_version=planner_version(getattr(self.planner, "plan_config", None)),
                park_reason=park_reason,
            ).parked
        if parked:
            metrics["parked"] += 1
            reasons = metrics["parked_reasons"]
            reasons[park_reason] = reasons.get(park_reason, 0) + 1

    @staticmethod
    def _count_pages(
        metrics: dict[str, Any],
        plan: DocumentPlan,
        *,
        sample: str,
        pages: int,
        document: Any,
        acquisition: dict[str, Any] | None = None,
    ) -> None:
        """Account for acquired pages by what the text actually bought.

        * extractable (family + entity linked) -> ``pages_extractable``;
        * no readable text -> ``no_text`` and the pages are waste, whatever
          family the URL alone suggested: nothing was read, so nothing was
          partially used;
        * text read but nothing matched -> ``text_unmatched`` + waste;
        * text read and a family (or entity) resolved -> ``pages_partial``
          progress, with the remaining reason recorded per document.

        Every non-extractable document lands in the bounded ``failures``
        evidence with its page count, exact reason and acquisition facts
        (tier, review reason) so a page is never dropped without a reason.
        """
        facts = dict(acquisition or {})
        reason = plan.abstain_reason or plan.defer_reason or "unknown"
        text_chars = len(sample.strip())
        if text_chars == 0 and facts.get("review_reason"):
            # Nothing was readable: the acquisition's own reason is the
            # page-level truth (e.g. OCR unavailable for a sparse scan).
            reason = str(facts["review_reason"])
        if plan.extractable:
            metrics["pages_extractable"] += pages
            return
        if text_chars == 0:
            metrics["no_text"] += 1
            metrics["pages_wasted"] += pages
            reasons = metrics["waste_reasons"]
            reasons[reason] = reasons.get(reason, 0) + pages
        elif plan.family is None and plan.entity_id is None:
            metrics["text_unmatched"] += 1
            metrics["pages_wasted"] += pages
            reasons = metrics["waste_reasons"]
            reasons[reason] = reasons.get(reason, 0) + pages
        else:
            metrics["pages_partial"] += pages
            reasons = metrics["partial_reasons"]
            reasons[reason] = reasons.get(reason, 0) + pages
        failures = metrics["failures"]
        if len(failures) < _MAX_FAILURE_EVIDENCE:
            entry = {
                "document_id": getattr(document, "id", None),
                "url": getattr(document, "url", None),
                "pages": pages,
                "text_chars": text_chars,
                "reason": reason,
                # Per-page disposition: every acquired page carries the reason
                # it was not turned into an extraction.
                "page_reasons": {reason: pages},
                **{key: facts[key] for key in ("tier", "review_reason") if facts.get(key)},
                **{key: True for key in ("needs_review", "is_empty") if facts.get(key)},
            }
            if text_chars:
                entry["head"] = " ".join(sample.split())[:160]
            failures.append(entry)

    @staticmethod
    def _record(plan: DocumentPlan, metrics: dict[str, Any]) -> None:
        if plan.family:
            counts = metrics["family_counts"]
            counts[plan.family] = counts.get(plan.family, 0) + 1
            metrics["resolved_family"] += 1
        if plan.entity_id is not None:
            metrics["resolved_entity"] += 1
        elif plan.family:
            # A family without an entity is not progress: name the blocking
            # reason so the run shows 26/26 resolved families and 0 entities as
            # a stall, not a success.
            metrics["family_without_entity"] += 1
            blocking = plan.abstain_reason or plan.defer_reason or "unknown"
            reasons = metrics["blocking_reasons"]
            reasons[blocking] = reasons.get(blocking, 0) + 1
        if not plan.extractable:
            metrics["abstained"] += 1
            reason = plan.abstain_reason or plan.defer_reason or "unknown"
            reasons = metrics["abstain_reasons"]
            reasons[reason] = reasons.get(reason, 0) + 1


#: The planner version a pass stamps when its caller supplies none. Production
#: runs get ``config/plan.yaml → version`` via :func:`build_planning_pass`; the
#: fallback keeps direct constructions (tests, scripts) internally consistent.
PLANNER_VERSION = planner_version(None)


class PlanningPass:
    """Plan documents that should be extractable but are not (the 84-unplanned fix).

    A harvest run after snapshot recovery reported
    ``{"unplanned": 84, "claims": 0}``: the recovery drain fetched and stored
    snapshots but was built without a planner, so every recovered document kept
    ``plan_state IS NULL`` and extraction never selected it. This pass is the
    durable answer: it walks the unplanned queue, decides each document with the
    same :class:`fmd.plan.DocumentPlanner` crawl uses, and persists the plan.

    Per document (oldest first, resumable via ``--limit``):

    * a non-evidence role (inventory / navigation) is ``not_applicable``;
    * evidence with a stored snapshot is read at T0 only (born-digital text, no
      OCR, no model) and planned at Phase B — registry family first, then the
      document's own text, with Phase A URL evidence as the weaker fallback;
    * evidence with no snapshot, or a snapshot with no T0 text layer (a scan),
      is always ``awaiting_text`` — persisted as ``planned`` / ``defer_for_text``
      so acquisition can OCR it; a textless document is never abstained here.
      Only when both reference hints (discovery family / inventory entity)
      already exist is it decided at Phase A, exactly as crawl would;
    * a document whose T0 read fails is counted ``acquisition_failed`` and left
      untouched for the next run;
    * with ``--force`` the queue widens to decided documents that are stale at
      the current planner version (an unstamped or older-versioned plan reason).
      Decisions written by human review are never replanned.
    * with ``--retry-abstained N`` up to N ``abstained`` / ``needs_review``
      rows with a planner-shaped reason are re-decided even at the current
      planner version: an abstention is a verdict on the inputs, and the inputs
      (readable text, entity universe) can change between runs. Human-review
      decisions stay untouched, and a row settled by a terminal content verdict
      is held back (``skipped_terminal``) unless the inputs it was settled on
      changed (entity hint appeared, planner version moved, or a new snapshot
      changed the text digest): then a ``needs_review`` row is re-opened
      exactly once (``plan.review_reopened``) and re-decided by the same
      planner rules — linked, settled with its terminal reason, or still
      parked with that reason counted (``plan.review_parked.<code>``). The
      settlement fingerprint records all three inputs, so unchanged inputs
      are never re-read. ``--force`` re-decides anything.

    Every candidate (default queue, ``--force`` and ``--retry-abstained`` alike)
    honours the ``retry_state`` ledger: a row whose backoff has not elapsed is
    counted ``skipped_backoff`` and never read, a settled (``terminal``) row is
    counted ``skipped_terminal``, and an exhausted row is parked
    ``needs_review`` with its last reason (``parked_exhausted``) instead of
    being retried forever. A non-terminal outcome (abstained, needs_review,
    awaiting text) records an attempt; ``linked`` / ``not_applicable`` clear the
    row and a terminal content verdict keeps it, marked settled.

    Counters land in the run summary and, through the ledger, in
    ``pipeline_runs``. ``pipeline_runs.stage`` is a closed set without a
    ``plan`` value (migrations are out of scope), so the row is recorded under
    ``stage='crawl'`` — where planning already lives — with all counters
    plan-shaped and ``metadata['stage_detail']='planning_pass'``.
    """

    #: Page size for candidate-scan reads when no explicit limit is given.
    #: A page is not a cap (ARCH-21): ``limit=None`` drains the candidate
    #: queue via doubling reads; an explicit ``--limit`` bounds the run.
    SCAN_PAGE = 500

    #: Documents one run may scan while backfilling the entity hint. The gap
    #: set shrinks as hints are written; hosts that stay ambiguous are re-read
    #: next run, so the bound delays them, never strands them.
    ENTITY_BACKFILL_SCAN_LIMIT = 20000

    #: Keyset page size of the backfill scan.
    ENTITY_BACKFILL_PAGE = 500

    #: Terminal ledger rows one run may scan while looking for stale
    #: settlements. Paged by document id, so fresh rows in front can never
    #: starve a stale row behind them; the bound is a runaway guard only.
    TERMINAL_REOPEN_SCAN_LIMIT = 20000

    def __init__(
        self,
        *,
        planner: Any,
        documents: Any,
        snapshots: Any,
        store: Any,
        sources: Iterable[Any] | None = None,
        acquire: Callable[..., Any] | None = None,
        policy: Any | None = None,
        text_sample_chars: int = 4000,
        version: str | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self.planner = planner
        self.documents = documents
        self.snapshots = snapshots
        self.store = store
        self.sources_by_id = {str(getattr(source, "id", "")): source for source in sources or ()}
        self.policy = policy
        self.text_sample_chars = int(text_sample_chars)
        self.sample_chars = _sample_chars(planner, text_sample_chars)
        self.version = version or PLANNER_VERSION
        #: Bounded retry for abstentions (``--retry-abstained``, migration 0015).
        self.retry_policy = retry_policy or RetryPolicy.load()
        if acquire is None:
            acquire = _cheap_text
        self.acquire = acquire
        # sha256 -> sample: one bounded read per snapshot per run.
        self._cache: dict[str, str] = {}

    # ------------------------------------------------------------------ candidates
    def _candidate_ids(self, *, force: bool, retry_abstained: int, limit: int | None) -> list[Any]:
        """Plan candidates: explicit limit bounds, ``None`` drains the queue."""
        fetch = getattr(self.documents, "list_plan_candidates", None)
        if fetch is None:  # a minimal repo without queue support: nothing to plan
            return []
        if limit is not None:
            candidates = list(fetch(limit=int(limit), force=force, planner_version=self.version))
        else:
            candidates = []
            seen_ids: set[Any] = set()
            page = self.SCAN_PAGE
            while True:
                fetched = list(fetch(limit=page, force=force, planner_version=self.version))
                for row in fetched:
                    key = getattr(row, "id", None)
                    if key is None or key not in seen_ids:
                        seen_ids.add(key)
                        candidates.append(row)
                if len(fetched) < page:
                    break
                page *= 2
        if retry_abstained:
            # The retry set is bounded on its own: a run must not spend the
            # whole extraction budget re-reading documents that keep abstaining.
            seen = {getattr(row, "id", None) for row in candidates}
            retries = fetch(
                limit=retry_abstained,
                retry_abstained=True,
                planner_version=self.version,
            )
            candidates.extend(row for row in retries if getattr(row, "id", None) not in seen)
        return candidates

    # ---------------------------------------------------- entity-hint backfill / reopen
    def _backfill_entity_hints(
        self, *, metrics: dict[str, Any], summary: Any, dry_run: bool = False
    ) -> int:
        """Write the institution-graph entity hint onto documents missing one.

        ``institution_domains`` maps a host to exactly one institution: that is
        reference provenance, the same identity crawl stamps on discovered
        refs (and the planner already trusts it). Persisting it on the document
        makes it durable input for every later pass instead of a per-read
        lookup, and it is what lets a settled verdict notice the hint arrived.

        Idempotent by construction: only ``entity_id IS NULL`` rows are filled
        (:meth:`DocumentsRepo.set_entity_hint`), so a plan, a human decision or
        an earlier backfill is never overwritten. An ambiguous or unknown host
        stays NULL - never a guess. Returns the number of documents filled and
        records it as ``plan.entity_backfilled``.
        """
        domains = getattr(self.planner, "institution_domains", None)
        hint_map = getattr(domains, "entity_hints", None)
        lister = getattr(self.documents, "list_missing_entity", None)
        setter = getattr(self.documents, "set_entity_hint", None)
        if not all(callable(hook) for hook in (hint_map, lister, setter)):
            # A minimal fake or a planner without the institution graph: the
            # hint is simply not available, nothing is invented.
            return 0
        by_host = hint_map()
        if not by_host:
            return 0
        filled = 0
        scanned = 0
        after_id = 0
        while scanned < self.ENTITY_BACKFILL_SCAN_LIMIT:
            rows = list(lister(after_id=after_id, limit=self.ENTITY_BACKFILL_PAGE))
            if not rows:
                break
            for document in rows:
                scanned += 1
                after_id = int(document.id)
                entity_id = best_entity_match(document_host(document), by_host)
                if entity_id is None:
                    continue
                if dry_run:
                    # A dry run reports what it would fill and writes nothing.
                    filled += 1
                elif setter(int(document.id), int(entity_id)):
                    filled += 1
        metrics["entity_backfilled"] = filled
        # Always recorded, even zero: a missing count is UNKNOWN, not "none
        # needed a hint", and the mechanism's coverage must be readable.
        summary.bump("plan.entity_backfilled", filled)
        return filled

    def _reopen_stale_terminals(
        self, *, metrics: dict[str, Any], summary: Any, dry_run: bool
    ) -> set[int]:
        """Re-arm terminal verdicts whose settlement inputs changed.

        A settled verdict is final for the inputs it was decided on. The entity
        hint can appear later (the backfill above), the planner version can
        move, and a re-acquired snapshot changes the latest snapshot digest:
        the settlement fingerprint recorded in ``retry_state.last_reason``
        is the identity of those inputs, so a mismatch means one re-decision is
        justified. Clearing the row returns the document to the retry queue;
        the next settlement records the new fingerprint, so the same verdict is
        never re-opened twice for the same inputs. Human decisions and dead
        URLs are excluded by the repository query, not here. This scan is the
        needs_review queue's consumer: without it a parked verdict whose
        inputs changed would sit in review until a person or ``--force``.

        An admission refusal (:func:`is_admission_refusal`) is a verdict about
        the text: a hint learned afterwards is not an input, so only a moved
        planner version re-opens it. The refusal counters make that visible:
        ``plan.terminal_settled.refusal`` rows kept their verdict and
        ``plan.terminal_reopened.refusal`` rows bought a re-read.

        Returns the re-opened document ids (empty in a dry run, which writes
        nothing and therefore cannot re-queue anything).
        """
        fetch = getattr(self.documents, "list_terminal_plan_retries", None)
        if not callable(fetch):
            return set()
        reopened: set[int] = set()
        reopened_refusals = 0
        settled_refusals = 0
        reopened_review = 0
        review_reasons: dict[str, int] = {}
        scanned = 0
        after_id = 0
        while scanned < self.TERMINAL_REOPEN_SCAN_LIMIT:
            rows = list(fetch(self.ENTITY_BACKFILL_PAGE, after_id=after_id))
            if not rows:
                break
            for document, reason in rows:
                scanned += 1
                after_id = int(document.id)
                terminal_refusal = is_admission_refusal(getattr(document, "plan_reason", None))
                if not settlement_is_stale(
                    reason,
                    planner_version=self.version,
                    entity_hint=getattr(document, "entity_id", None),
                    # A refusal is compared on the planner version alone; do
                    # not spend a snapshot lookup on an input it ignores.
                    text_digest=None if terminal_refusal else self._snapshot_digest(document),
                    terminal_refusal=terminal_refusal,
                ):
                    if terminal_refusal:
                        settled_refusals += 1
                    continue
                if terminal_refusal:
                    reopened_refusals += 1
                if getattr(document, "plan_state", None) == "needs_review":
                    # The review queue's autonomous consumer: a parked verdict
                    # whose recorded inputs (text digest, planner version or
                    # entity hint) changed is re-armed for exactly one
                    # re-decision under the same bounded ledger.
                    reopened_review += 1
                    code = (getattr(document, "plan_reason", None) or "").strip().split("|", 1)[
                        0
                    ] or "needs_review"
                    review_reasons[code] = review_reasons.get(code, 0) + 1
                reopened.add(int(document.id))
                if not dry_run:
                    clear_failure(self.documents, subject_id=int(document.id), stage="plan")
        metrics["terminal_reopened"] = len(reopened)
        metrics["terminal_reopened_refusal"] = reopened_refusals
        metrics["terminal_settled_refusal"] = settled_refusals
        metrics["review_reopened"] = reopened_review
        # Always recorded: zero is the answer "every settled verdict still
        # matches its inputs", not silence.
        summary.bump("plan.terminal_reopened", len(reopened))
        summary.bump("plan.terminal_reopened.refusal", reopened_refusals)
        summary.bump("plan.terminal_settled.refusal", settled_refusals)
        summary.bump("plan.review_reopened", reopened_review)
        for code, count in review_reasons.items():
            summary.bump(f"plan.review_reopened.{code}", count)
        return reopened if not dry_run else set()

    def _snapshot_digest(self, document: Any) -> str | None:
        """The latest snapshot's stored sha256 for a document, or ``None``.

        This is the text-input identity a settlement fingerprint records: a
        re-acquired snapshot changes it without any byte being read, so the
        reopen scan can tell "same inputs" from "new text" from the row
        alone. ``None`` (no snapshot, no repository support) means no text
        baseline is known, never a digest of empty text.
        """
        fetch_latest = getattr(self.snapshots, "latest_for_document", None)
        if not callable(fetch_latest):
            return None
        snapshot = fetch_latest(int(document.id))
        digest = str(getattr(snapshot, "sha256", "") or "") if snapshot is not None else ""
        return digest or None

    def _plan_snapshot_digest(self, document: Any, plan: DocumentPlan | None) -> str | None:
        """The snapshot digest the plan in hand was decided from, if known."""
        if plan is not None:
            digest = str(plan.signals.get("snapshot_sha256") or "")
            if digest:
                return digest
        return self._snapshot_digest(document)

    # ------------------------------------------------------------------------ text
    def _sample_text(self, snapshot: Any) -> str:
        sha = str(getattr(snapshot, "sha256", ""))
        cached = self._cache.get(sha)
        if cached is None:
            data = self.store.get(sha)
            doc = self.acquire(
                data,
                content_type=getattr(snapshot, "content_type", None),
                policy=self.policy,
            )
            cached = str(getattr(doc, "text", "") or "")[: self.sample_chars]
            self._cache[sha] = cached
        return cached

    # --------------------------------------------------------------------- outcome
    def _decide(self, document: Any) -> tuple[DocumentPlan | None, str | None]:
        """One document's decision, or the reason no planner call was made.

        Returns ``(plan, None)`` normally; ``(None, 'awaiting_text')`` when the
        document must wait for text (never planned from nothing); ``(None,
        None)`` after an acquisition failure (counter only, row untouched).
        """
        role = getattr(document, "role", None) or ROLE_EVIDENCE
        source = self.sources_by_id.get(str(getattr(document, "source_id", "") or ""))
        if not is_extractable_role(role):
            return (
                self.planner.plan(
                    document,
                    source=source,
                    role=role,
                    phase="a",
                ),
                None,
            )

        # Byte-identical alias: the canonical document owns these bytes. Decide
        # it before reading a snapshot, so an alias is never acquired for text.
        alias = duplicate_alias_for(self.documents, int(document.id), DocumentPlan(role=role))
        if alias is not None:
            return alias, None

        snapshot = None
        fetch_latest = getattr(self.snapshots, "latest_for_document", None)
        if fetch_latest is not None:
            snapshot = fetch_latest(int(document.id))
        text: str | None = None
        if snapshot is not None:
            try:
                text = self._sample_text(snapshot)
            except Exception as exc:  # missing bytes / unimplemented tier: retry later
                logger.warning(
                    "planning pass could not read snapshot for document %s: %s",
                    getattr(document, "id", None),
                    exc,
                )
                return None, None

        family_hint = getattr(document, "extraction_family", None)
        entity_hint = getattr(document, "entity_id", None)
        if text is None or not text.strip():
            # No stored bytes, or bytes with no born-digital text layer (a
            # scan). This pass reads T0 only: it cannot OCR, so it must never
            # turn "no text yet" into a terminal abstention. Only a document
            # that can already be planned without text (both reference hints)
            # is decided here; everything else keeps awaiting acquisition.
            if family_hint is not None and entity_hint is not None:
                plan = self.planner.plan(
                    document,
                    source=source,
                    family_hint=family_hint,
                    entity_id_hint=entity_hint,
                    text_sample=None,
                    role=role,
                    phase="a",
                )
                if snapshot is not None:
                    plan.signals["snapshot_sha256"] = str(getattr(snapshot, "sha256", "") or "")
                return plan, None
            return None, "awaiting_text"
        plan = self.planner.plan(
            document,
            source=source,
            family_hint=family_hint,
            entity_id_hint=entity_hint,
            text_sample=text,
            role=role,
            phase="b",
        )
        # Identity of the input this decision was made from. The bounded-retry
        # bound reads it: the same digest at the same planner version cannot
        # produce a different answer by being read again.
        plan.signals["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if snapshot is not None:
            # The bytes this decision was read from, by their stored digest:
            # the identity a later settlement fingerprint is compared against
            # without re-reading the snapshot (see _snapshot_digest).
            plan.signals["snapshot_sha256"] = str(getattr(snapshot, "sha256", "") or "")
        return plan, None

    def _persist(self, document: Any, plan: DocumentPlan | None, *, dry_run: bool) -> str:
        """Write the decision when it differs from the stored row.

        A deferred plan always keeps the exact ``defer_for_text`` code (the
        phase-B resolvers match on it); every other decision carries the
        planner-version stamp. Returns ``"written"`` or ``"unchanged"``.
        """
        role = getattr(document, "role", None) or ROLE_EVIDENCE
        if plan is None:
            # awaiting_text: plan_state must stay inside migration 0003's set,
            # so the wait is persisted exactly like a Phase A deferral. Stored
            # reference hints (family / entity) are preserved untouched.
            target = {
                "family": getattr(document, "extraction_family", None),
                "entity": getattr(document, "entity_id", None),
                "state": "planned",
                "confidence": getattr(document, "plan_confidence", None),
                "reason": DEFER_CODE,
                "role": role,
            }
        else:
            # The plan may re-classify the role (a menu page read as text is
            # navigation): its role is the decision, the stored row is history.
            role = plan.role or role
            reason = (
                DEFER_CODE if plan.deferred else stamp_reason(plan.persisted_reason, self.version)
            )
            target = {
                "family": plan.family,
                "entity": plan.entity_id,
                "state": plan.persisted_state,
                "confidence": plan.confidence,
                "reason": reason,
                "role": role,
            }
        stored = {
            "family": getattr(document, "extraction_family", None),
            "entity": getattr(document, "entity_id", None),
            "state": getattr(document, "plan_state", None),
            "confidence": getattr(document, "plan_confidence", None),
            "reason": getattr(document, "plan_reason", None),
            "role": getattr(document, "role", None),
        }
        if stored == target:
            return "unchanged"
        if dry_run:
            return "written"
        # One explicit UPDATE through the same seam persist_plan uses
        # (``documents.set_plan``); the reason carries the planner stamp.
        self.documents.set_plan(
            int(document.id),
            source_id=getattr(document, "source_id", None),
            extraction_family=target["family"],
            entity_id=target["entity"],
            plan_state=target["state"],
            plan_confidence=target["confidence"],
            plan_reason=target["reason"],
            role=role,
        )
        return "written"

    # ------------------------------------------------------------------------ run
    def run(
        self,
        *,
        summary: Any,
        limit: int | None = None,
        force: bool = False,
        retry_abstained: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Decide the unplanned queue; return the run's counter dict.

        ``retry_abstained=N`` additionally re-decides up to N abstained /
        needs_review rows whose reason is planner-shaped. Unlike ``force`` it
        does not care about the planner-version stamp: the inputs (readable
        text, entity universe) may have changed under an unchanged planner.
        A row whose scheduled retry is backing off or exhausted is skipped, and
        human-review prose is never retried, at any bound.
        """
        retry = int(retry_abstained or 0)
        if retry < 0:
            raise ValueError(f"retry_abstained must be non-negative, got {retry_abstained!r}")
        # limit=None drains the candidate queue (ARCH-21); explicit bounds it.
        scan = None if limit is None else max(1, int(limit))
        metrics: dict[str, Any] = {
            "candidates": 0,
            "planned": 0,
            "linked": 0,
            "needs_review": 0,
            "still_abstained": 0,
            "skipped_not_applicable": 0,
            "awaiting_text": 0,
            "acquisition_failed": 0,
            "skipped_current": 0,
            "skipped_backoff": 0,
            "skipped_terminal": 0,
            "parked_exhausted": 0,
            "exhausted_settled": 0,
            "settled_terminal": 0,
            "rejected_http": 0,
            "entity_backfilled": 0,
            "terminal_reopened": 0,
            "terminal_reopened_refusal": 0,
            "terminal_settled_refusal": 0,
            "unchanged": 0,
            "review_cleared": 0,
            "review_parked": 0,
            "review_settled": 0,
            "review_reopened": 0,
            "reasons": {},
        }
        # Reference provenance first: the hint is durable input for the
        # decisions below (and the only way a settled verdict can learn it).
        self._backfill_entity_hints(metrics=metrics, summary=summary, dry_run=dry_run)
        # A retry asks "did the inputs change?": a settled verdict re-opens when
        # its recorded settlement fingerprint no longer matches. --force already
        # bypasses the terminal gate, so it needs no re-open.
        reopened = (
            self._reopen_stale_terminals(metrics=metrics, summary=summary, dry_run=dry_run)
            if retry and not force
            else set()
        )
        if not dry_run:
            # Dead URLs are not candidates: settle them first so their rows and
            # retry attempts are cleaned even when no queue selects them again.
            settler = getattr(self.documents, "settle_terminal_http", None)
            if callable(settler):
                settled = settler() or {}
                rejected = int(settled.get("rejected", 0))
                cleared = int(settled.get("retries_cleared", 0))
                if rejected or cleared:
                    summary.bump("plan.rejected_http", rejected)
                    summary.bump("plan.rejected_http.retries_cleared", cleared)
        candidates = self._candidate_ids(force=force, retry_abstained=retry, limit=scan)
        if reopened:
            # Re-opened rows may not be in any queue (a terminal not_applicable
            # is not an abstention); they were just re-armed, so they are
            # appended explicitly. Dedupe keeps a row selected by both paths
            # from being read twice.
            known = {getattr(row, "id", None) for row in candidates}
            getter = getattr(self.documents, "get", None)
            for document_id in sorted(reopened):
                if document_id in known or not callable(getter):
                    continue
                row = getter(document_id)
                if row is not None:
                    candidates.append(row)
        metrics["candidates"] = len(candidates)
        summary.bump("plan.candidates", len(candidates))
        if retry:
            # Settled verdicts are excluded from the retry queue in SQL; surface
            # them as their own counter so the hold is visible (and a regression
            # to re-deciding them would show as this count dropping to zero).
            counter = getattr(self.documents, "count_plan_retry_terminal", None)
            held = int(counter() or 0) if callable(counter) else 0
            if held:
                metrics["skipped_terminal"] += held
                summary.bump("plan.skipped_terminal", held)

        for document in candidates:
            if is_terminal_http_status(getattr(document, "http_status", None)):
                self._reject_terminal_http(document, metrics=metrics, summary=summary)
                continue
            decided = getattr(document, "plan_state", None) not in (None, "planned")
            # The review queue's consumer contract: a needs_review row that is
            # re-decided must either leave review (a link or a terminal answer)
            # or stay parked with its reason. Both outcomes are counted, so the
            # queue can never grow silently.
            was_review = getattr(document, "plan_state", None) == "needs_review"
            if (
                (force or retry)
                and decided
                and not is_replannable_reason(getattr(document, "plan_reason", None))
            ):
                # A decision this pass does not recognise (human-review prose)
                # is never replanned, whatever --force or --retry-abstained says.
                metrics["skipped_current"] += 1
                summary.bump("plan.skipped_current")
                continue
            if (
                force
                and decided
                and is_current_version(getattr(document, "plan_reason", None), self.version)
            ):
                # Already decided at this planner version: stale versions only.
                metrics["skipped_current"] += 1
                summary.bump("plan.skipped_current")
                continue

            # The retry ledger is the durable attempt counter, honoured here for
            # every candidate mode (default queue, --force and --retry-abstained):
            # a row in backoff is not read again, an exhausted row is parked.
            retry_record = self._retry_record(document)
            verdict = retry_gate(retry_record)
            if verdict == RETRY_TERMINAL:
                # A settled content verdict: the retry queue already excludes
                # it, and the default queue must not re-read it either. Only an
                # explicit --force re-decides it (falls through the gate).
                if not force:
                    metrics["skipped_terminal"] += 1
                    summary.bump("plan.skipped_terminal")
                    continue
            elif verdict == RETRY_EXHAUSTED:
                reason = (
                    reason_code(getattr(retry_record, "last_reason", None))
                    or RETRY_EXHAUSTED_REASON
                )
                if reason == FAMILY_UNDETECTED_TEXT:
                    # The bound spent on the same unreadable family evidence:
                    # the terminal answer is the exhausted code, not the
                    # attempt code that would keep it in the backlog.
                    reason = FAMILY_UNDETECTED_EXHAUSTED
                stored = self._stored(document)
                if dry_run:
                    metrics["parked_exhausted"] += 1
                    summary.bump("plan.parked_exhausted")
                    summary.bump(f"plan.parked_exhausted.{reason}")
                else:
                    # The one bound mechanism: settle the spent row terminal
                    # (with the inputs it was decided on) and park it, so a
                    # changed input can re-open it instead of it holding a
                    # queue slot forever.
                    outcome = settle_at_bound(
                        self.documents,
                        stored,
                        retry_record,
                        reason=reason,
                        planner_version=self.version,
                        text_digest=self._snapshot_digest(stored),
                        park_reason=reason,
                    )
                    if outcome.parked:
                        metrics["parked_exhausted"] += 1
                        summary.bump("plan.parked_exhausted")
                        summary.bump(f"plan.parked_exhausted.{reason}")
                continue
            elif verdict == RETRY_BACKOFF:
                metrics["skipped_backoff"] += 1
                summary.bump("plan.skipped_backoff")
                continue

            plan, marker = self._decide(document)
            if plan is None and marker is None:
                # Same per-document isolation as the extract-time stage: one
                # unreadable snapshot is counted and warned, never a failed run.
                # It is also scheduled (bounded) instead of retried every run.
                if not dry_run:
                    retry_record = record_failure(
                        self.documents,
                        subject_id=int(document.id),
                        stage="plan",
                        reason=PLAN_ACQUIRE_FAILED,
                        policy=self.retry_policy,
                    )
                    self._park_if_exhausted(
                        document,
                        retry_record,
                        reason=PLAN_ACQUIRE_FAILED,
                        metrics=metrics,
                        summary=summary,
                    )
                metrics["acquisition_failed"] += 1
                summary.bump("acquisition_failed")
                continue

            state = plan.state if plan is not None else "awaiting_text"
            if plan is not None:
                # Same bytes at the same planner version have already answered:
                # settle instead of buying another backoff slot forever.
                plan = bound_family_undetected(
                    self.documents,
                    document,
                    plan,
                    version=self.version,
                    retry_policy=self.retry_policy,
                    dry_run=dry_run,
                )
            if plan is not None and plan.state == "defer_for_text":
                state = "awaiting_text"
            outcome = self._persist(document, plan, dry_run=dry_run)
            if state == "awaiting_text":
                metrics["awaiting_text"] += 1
                summary.bump("awaiting_text")
            elif state == "linked":
                # `planned` is the extractable decision: the count the stage's
                # real-work gate and ledger judge. Every other outcome has its
                # own counter below; counting abstentions as planned hid a
                # planning pass that decided 5 documents and made none
                # extractable while acquire selected nothing.
                metrics["planned"] += 1
                summary.bump("planned")
                metrics["linked"] += 1
                summary.bump("linked")
            elif state == "needs_review":
                metrics["needs_review"] += 1
                summary.bump("needs_review")
            elif state == "not_applicable":
                metrics["skipped_not_applicable"] += 1
                summary.bump("skipped_not_applicable")
            else:
                metrics["still_abstained"] += 1
                summary.bump("still_abstained")
            reason = getattr(plan, "abstain_reason", None) if plan is not None else None
            if was_review:
                # Three review outcomes, each also counted by its short reason
                # code: cleared (left review for a link or an awaiting-text
                # deferral), settled (left review with a terminal answer,
                # counted again under review_settled) and still-parked (the
                # deciding reason stays on the row). An ambiguous verdict
                # parks here; it never becomes a terminal refusal.
                code = reason or ("linked" if state == "linked" else state)
                if state == "needs_review":
                    metrics["review_parked"] += 1
                    summary.bump("plan.review_parked")
                    summary.bump(f"plan.review_parked.{code}")
                else:
                    metrics["review_cleared"] += 1
                    summary.bump("plan.review_cleared")
                    summary.bump(f"plan.review_cleared.{code}")
                    if state in ("abstained", "not_applicable"):
                        metrics["review_settled"] += 1
                        summary.bump("plan.review_settled")
                        summary.bump(f"plan.review_settled.{code}")
            bump_entity_hint(summary, plan)
            bump_programme_gate(summary, plan)
            if reason:
                # One breakdown for both buckets: an ambiguous entity lands in
                # needs_review, an undetected family in still_abstained, but the
                # reason taxonomy is the same stable code set.
                metrics["reasons"][reason] = metrics["reasons"].get(reason, 0) + 1
                summary.bump(f"plan.reason.{reason}")
            if not dry_run:
                # A good decision (linked / not_applicable) or a terminal
                # content verdict settles the ledger: the plan row is the
                # answer, so no backoff slot is bought for the same bytes.
                # Only an attempt that a host condition could change
                # (abstained on unreadable text, awaiting text, unresolved
                # hints, acquisition failure) gets a bounded retry row.
                attempt_reason = (
                    reason
                    or (getattr(plan, "defer_reason", None) if plan is not None else DEFER_CODE)
                    or state
                )
                if state in ("linked", "not_applicable"):
                    clear_failure(self.documents, subject_id=int(document.id), stage="plan")
                elif is_terminal_plan_reason(attempt_reason, state=state) and not (
                    _is_entity_attempt(attempt_reason)
                ):
                    # Record the inputs this verdict depended on with it: a
                    # later entity hint, planner version or new snapshot must
                    # be able to tell that the answer is stale without
                    # re-reading the bytes.
                    settle_terminal(
                        self.documents,
                        document,
                        reason=reason_with_settlement(
                            attempt_reason,
                            planner_version=self.version,
                            entity_hint=(
                                getattr(plan, "entity_id", None)
                                if plan is not None
                                else getattr(document, "entity_id", None)
                            ),
                            text_digest=self._plan_snapshot_digest(document, plan),
                        ),
                    )
                    metrics["settled_terminal"] += 1
                    summary.bump("plan.settled_terminal")
                    summary.bump(f"plan.settled_terminal.{attempt_reason.split('|', 1)[0]}")
                else:
                    # Entity ambiguity consumes the same bounded ledger as any
                    # other unresolved hint: needs_review stays the visible state,
                    # but the exhausted row stops --retry-abstained from reading
                    # the same bytes forever.
                    retry_record = record_failure(
                        self.documents,
                        subject_id=int(document.id),
                        stage="plan",
                        reason=self._retry_attempt_reason(attempt_reason, plan),
                        policy=self.retry_policy,
                    )
                    self._park_if_exhausted(
                        document,
                        retry_record,
                        reason=attempt_reason,
                        metrics=metrics,
                        summary=summary,
                    )
            if outcome == "unchanged":
                metrics["unchanged"] += 1
                summary.bump("unchanged")

        summary.metadata["stage_detail"] = "planning_pass"
        summary.metadata["planner_version"] = self.version
        summary.metadata["force"] = force
        summary.metadata["retry_abstained"] = retry
        summary.metadata["reasons"] = dict(sorted(metrics["reasons"].items()))
        if not dry_run:
            # Legacy repair, after the queue: rows that spent their bound
            # before settlement existed (or were only parked) are settled on
            # this pass. One bounded page, idempotent - a settled row no
            # longer matches, so the next pass returns 0.
            # Page until a short page (settle takes a page size, not a cap).
            settled_total = 0
            settle_page = scan if scan is not None else 500
            while True:
                settled_page = settle_exhausted(
                    self.documents,
                    stages=("plan",),
                    planner_version=self.version,
                    limit=settle_page,
                )
                settled_total += settled_page
                if scan is not None or settled_page < settle_page:
                    break
            metrics["exhausted_settled"] = settled_total
            if metrics["exhausted_settled"]:
                summary.bump("plan.exhausted_settled", metrics["exhausted_settled"])
        # Per-cycle outcome counts: what the pass moved out of the backlog and
        # what it parked. `newly_settled` maps to the terminal settlements
        # above; a document that left review for a link is `review_cleared` and
        # `newly_linked` at once.
        summary.metadata["plan_outcomes"] = {
            "newly_linked": metrics["linked"],
            "newly_settled": metrics["settled_terminal"],
            "review_cleared": metrics["review_cleared"],
            "review_parked": metrics["review_parked"],
            "review_settled": metrics["review_settled"],
            "review_reopened": metrics["review_reopened"],
        }
        return metrics

    # ------------------------------------------------------------ retry ledger
    def _retry_record(self, document: Any) -> Any | None:
        """The document's planning retry row (``retry_state``), if any."""
        reader = getattr(self.documents, "get_retry", None)
        if not callable(reader):
            return None
        return reader(int(document.id), stage="plan")

    def _retry_attempt_reason(self, reason: str, plan: DocumentPlan | None) -> str:
        """The reason written to the ledger: the code plus its input fingerprint.

        ``family_undetected_text`` is fingerprinted by its sampled-text digest:
        it is the one abstention whose bound is keyed on "same text digest,
        same planner version". A still-parked ``needs_review`` attempt is
        fingerprinted by the snapshot digest it was read from, so the ledger
        row records the deciding inputs (bytes, planner version) alongside
        the reason; the bound settlement then carries the same digest in its
        settlement fingerprint.
        """
        if plan is None:
            return reason
        if reason == FAMILY_UNDETECTED_TEXT:
            return reason_with_fingerprint(
                reason,
                text_digest=str(plan.signals.get("text_sha256") or "") or None,
                planner_version=self.version,
            )
        if plan.state == "needs_review":
            return reason_with_fingerprint(
                reason,
                text_digest=str(plan.signals.get("snapshot_sha256") or "") or None,
                planner_version=self.version,
            )
        return reason

    def _stored(self, document: Any) -> Any:
        """The row as stored now (a candidate is a snapshot from before the write)."""
        getter = getattr(self.documents, "get", None)
        if not callable(getter):
            return document
        return getter(int(document.id)) or document

    def _park_if_exhausted(
        self,
        document: Any,
        record: Any | None,
        *,
        reason: str,
        metrics: dict[str, Any],
        summary: Any,
    ) -> None:
        """Settle and park the document once its bounded retry budget is spent.

        The shared :func:`settle_at_bound` is the one mechanism: the row is
        marked terminal with the settlement fingerprint (so a changed input can
        re-open it) and the document is parked. A spent row that stays
        non-terminal is limbo: no queue reads it and no re-open scan sees it.
        """
        stored = self._stored(document)
        outcome = settle_at_bound(
            self.documents,
            stored,
            record,
            reason=reason,
            planner_version=self.version,
            text_digest=self._snapshot_digest(stored),
            park_reason=reason,
        )
        if outcome.parked:
            metrics["parked_exhausted"] += 1
            summary.bump("plan.parked_exhausted")
            summary.bump(f"plan.parked_exhausted.{reason}")

    def _reject_terminal_http(
        self, document: Any, *, metrics: dict[str, Any], summary: Any
    ) -> None:
        """Record a 404/410 document as rejected: never planned, never retried.

        The URL is gone, so the row keeps that verdict
        (``plan_state='not_applicable'``, ``plan_reason='http_<status>'``) unless
        a human already decided it, and its retry rows are settled (kept
        terminal, never re-armed). Idempotent: a settled document is not
        rewritten.
        """
        status = int(getattr(document, "http_status", 0) or 0)
        reason = f"http_{status}"
        checker = getattr(self.documents, "has_human_review", None)
        human = bool(checker(int(document.id))) if callable(checker) else False
        setter = getattr(self.documents, "set_plan", None)
        if not human and callable(setter):
            setter(
                int(document.id),
                extraction_family=getattr(document, "extraction_family", None),
                entity_id=getattr(document, "entity_id", None),
                plan_state="not_applicable",
                plan_reason=reason,
                role=getattr(document, "role", None),
            )
        settle_terminal(self.documents, document, stages=("plan", "acquire"))
        metrics["rejected_http"] += 1
        summary.bump("plan.rejected_http")
        summary.bump(f"plan.rejected_http.{reason}")


def build_planning_pass(
    registry: Any,
    database: Any,
    *,
    store: Any | None = None,
    planner: Any | None = None,
    ledger: Any | None = None,
    sources: Iterable[Any] | None = None,
) -> tuple[PlanningPass, Any]:
    """Wire the production planning pass from a registry and a database.

    Mirrors :class:`fmd.orchestrate.Orchestrator`'s crawl wiring: registry
    sources drive ``declared_family``, the ER candidate universe comes from the
    entities/aliases repositories, and the snapshot store serves T0 reads.
    Returns ``(pass, ledger)`` so the caller owns run recording.
    """
    from fmd.db.repositories import (
        AliasesRepo,
        ClaimsRepo,
        DocumentsRepo,
        EntitiesRepo,
        InstitutionDomainsRepo,
        ProgrammesRepo,
        SnapshotsRepo,
    )
    from fmd.plan import DocumentPlanner
    from fmd.store import SnapshotStore

    if store is None:
        from fmd.paths import resolve_snapshot_dir

        store = SnapshotStore(resolve_snapshot_dir())
    entities = EntitiesRepo(database) if database is not None else None
    aliases = AliasesRepo(database) if database is not None else None
    selected = list(sources) if sources is not None else list(registry.enabled_sources())
    if planner is None:
        evidence = programme_evidence_provider(
            programmes=ProgrammesRepo(database) if database is not None else None,
            claims=ClaimsRepo(database) if database is not None else None,
            entities=entities,
            seat_matrix_predicates=seat_matrix_predicates(selected),
        )
        planner = DocumentPlanner(
            entities=entities,
            aliases=aliases,
            institution_domains=InstitutionDomainsRepo(database) if database is not None else None,
            er_config=getattr(registry, "er", None),
            plan_config=getattr(registry, "plan", None),
            programme_evidence=evidence,
        )
    version = planner_version(getattr(registry, "plan", None))
    phase_b = getattr(registry.plan, "phase_b", None)
    stage = PlanningPass(
        planner=planner,
        documents=DocumentsRepo(database),
        snapshots=SnapshotsRepo(database),
        store=store,
        sources=selected,
        text_sample_chars=getattr(phase_b, "text_sample_chars", 4000),
        version=version,
    )
    return stage, ledger


def run_planning_pass(
    registry: Any,
    database: Any,
    *,
    limit: int | None = None,
    force: bool = False,
    retry_abstained: int | None = None,
    dry_run: bool = False,
    run_id: str | None = None,
    store: Any | None = None,
    planner: Any | None = None,
    ledger: Any | None = None,
) -> Any:
    """One ``fmd plan`` run end to end: decide, record, return the summary.

    ``pipeline_runs.stage`` is a closed set (crawl/extract/score/worker/ingest)
    and this workstream must not migrate, so the run is recorded under
    ``stage='crawl'`` — planning is the crawl stage's responsibility, and its
    counters are already ``plan.*``-shaped there. The summary keeps
    ``metadata['stage_detail']='planning_pass'`` and a ``plan-`` prefixed run id
    so the ledger row is identifiable in SQL.
    """
    import uuid

    from fmd.orchestrate.ledger import RunSummary, utcnow

    stage, ledger = build_planning_pass(
        registry, database, store=store, planner=planner, ledger=ledger
    )
    summary = RunSummary(
        run_id=run_id or f"plan-{uuid.uuid4().hex}",
        stage="crawl",
        started_at=utcnow(),
        dry_run=dry_run,
    )
    stage.run(
        summary=summary,
        limit=limit,
        force=force,
        retry_abstained=retry_abstained,
        dry_run=dry_run,
    )
    summary.finish()
    if ledger is None:
        from fmd.orchestrate.ledger import SqlLedger

        ledger = SqlLedger(database) if database is not None else None
    if ledger is not None:
        # A dry run is recorded with status='dry_run' (SqlLedger) the same way
        # crawl records its dry runs: knowing it happened is observability.
        try:
            ledger.record(summary)
        except Exception as exc:  # observability must not fail a successful run
            logger.warning("could not persist planning run %s: %s", summary.run_id, exc)
    return summary


__all__ = ["PlanStage", "PlanningPass", "build_planning_pass", "run_planning_pass"]
