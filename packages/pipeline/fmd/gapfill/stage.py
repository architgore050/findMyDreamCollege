"""The gap-fill stage: bounded UNKNOWN-field closure through the normal paths.

For each gap (bounded by ``--limit`` and ``max_gaps_per_run``) the agent runs a
strict step budget. Its only durable outputs are:

* a targeted re-extraction request (question + page/section hint) consumed by
  the extract stage, so any claim still goes through extract -> validate ->
  claim with a verbatim span;
* a candidate URL appended to the crawl frontier, so a new source goes through
  crawl -> acquire -> extract like any other lead.

Never a value. If the model/search backend is unavailable the stage either
fails visibly (``on_unavailable: fail``, the default) or records a skip reason
per gap (``skip``); it never silently degrades to another backend.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from fmd.gapfill.agent import GapFillAgent
from fmd.gapfill.artifacts import GapArtifactWriter
from fmd.gapfill.config import GapfillConfig
from fmd.gapfill.types import Gap, GapfillUnavailable, GapResult, ReextractionRequest
from fmd.llm.serving import ServerPhase, error_chain, serving


class GapContextSource(Protocol):
    """Gap collection + the parsed-context lookups the agent needs."""

    def list_gaps(self, limit: int, config: GapfillConfig) -> list[Gap]:  # pragma: no cover
        ...

    def context_for(self, gap: Gap) -> tuple[str, str | None]:  # pragma: no cover
        """(parsed document text, page/section hint) for an extraction we hold."""

    def held_urls(self, gap: Gap) -> frozenset[str]:  # pragma: no cover
        """URLs of documents already in the store for this institution."""


class ReextractionRecord(Protocol):
    """What a sink returns: the row's identity and whether it is now pending."""

    id: int
    status: str
    attempts: int
    queued_now: bool


class ReextractionSink(Protocol):
    def create(
        self, request: ReextractionRequest, *, max_attempts: int
    ) -> ReextractionRecord:  # pragma: no cover - protocol
        ...


class FrontierSink(Protocol):
    def enqueue(self, url: str, *, priority: int = 0) -> str:  # pragma: no cover - protocol
        ...


class GapCooldownSink(Protocol):
    """Durable record that a gap's planning stalled with no output."""

    def record_stall(self, gap: Gap, *, reason: str) -> None:  # pragma: no cover - protocol
        ...


class GapfillStageError(RuntimeError):
    """The stage is misconfigured (a required sink is missing)."""


@dataclass
class GapfillSummary:
    stage: str = "gapfill"
    dry_run: bool = False
    gaps_seen: int = 0
    gaps_processed: int = 0
    reextract_requests: int = 0
    #: Re-extractions the sink did NOT queue (row pending already, or its
    #: bounded attempts are spent). Reported separately, never as a request.
    reextract_not_queued: int = 0
    #: Of those, rows the sink settled terminally as failed this run (e.g.
    #: ``field_exhausted`` after ``max_attempts_per_field``). A failed request
    #: is an outcome, not pending work, and is counted so it is visible.
    reextract_failed: int = 0
    #: Failed-this-run requests whose attempts remain under the bound: the
    #: gap is retryable next cycle (CR-67 agent level), counted separately
    #: from terminal failures so a transient failure never reads as spent.
    reextract_retryable: int = 0
    #: Failed requests by the sink's own failure reason (``field_exhausted``,
    #: ``missing_parse_cache``, ...): a bare total cannot say why a field is
    #: terminal.
    reextract_failures_by_reason: dict[str, int] = field(default_factory=dict)
    #: Searches that returned zero results. They are explicit outcomes (the
    #: planner gets them as hard negatives and the agent reformulates), counted
    #: here so an empty search is never invisible in the summary.
    empty_searches: int = 0
    frontier_appended: int = 0
    #: Stalled gaps parked by the cooldown ledger (no durable output): they
    #: are not re-planned until the backoff elapses (or ever, once spent).
    stalled_cooled: int = 0
    #: Gaps collected because their cooldown elapsed (due requeue): counted
    #: distinctly from normal gaps so an expiry retry is never invisible.
    cooldown_due_requeued: int = 0
    stopped: int = 0
    skipped_unavailable: int = 0
    steps: int = 0
    queries: int = 0
    fetches: int = 0
    observations: int = 0
    stops: dict[str, int] = field(default_factory=dict)
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    failed: bool = False

    def bump(self, key: str, count: int = 1) -> None:
        setattr(self, key, int(getattr(self, key)) + count)

    def stop(self, reason: str) -> None:
        self.stopped += 1
        self.stops[reason] = self.stops.get(reason, 0) + 1

    def fail(self, code: str, reason: str, **detail: Any) -> None:
        self.failed = True
        self.failures.append({"code": code, "reason": reason, **detail})

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "dry_run": self.dry_run,
            "failed": self.failed,
            "counts": {
                "gaps_seen": self.gaps_seen,
                "gaps_processed": self.gaps_processed,
                "reextract_requests": self.reextract_requests,
                "reextract_not_queued": self.reextract_not_queued,
                "reextract_failed": self.reextract_failed,
                "reextract_retryable": self.reextract_retryable,
                "empty_searches": self.empty_searches,
                "frontier_appended": self.frontier_appended,
                "stalled_cooled": self.stalled_cooled,
                "cooldown_due_requeued": self.cooldown_due_requeued,
                "stopped": self.stopped,
                "skipped_unavailable": self.skipped_unavailable,
                "steps": self.steps,
                "queries": self.queries,
                "fetches": self.fetches,
                "observations": self.observations,
            },
            "stops": dict(sorted(self.stops.items())),
            "reextract_failures_by_reason": dict(sorted(self.reextract_failures_by_reason.items())),
            "outcomes": list(self.outcomes),
            "failures": list(self.failures),
        }

    def as_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True)


class GapfillStage:
    def __init__(
        self,
        *,
        gaps: GapContextSource,
        agent: GapFillAgent,
        config: GapfillConfig,
        artifacts: GapArtifactWriter,
        requests: ReextractionSink | None = None,
        frontier: FrontierSink | None = None,
        cooldowns: GapCooldownSink | None = None,
        search_endpoint: dict[str, str] | None = None,
        server_phase: ServerPhase | None = None,
        request_census: Callable[[], dict[str, int]] | None = None,
        cooldown_census: Callable[[], dict[str, int]] | None = None,
    ) -> None:
        self.gaps = gaps
        self.agent = agent
        self.config = config
        self.artifacts = artifacts
        self.requests = requests
        self.frontier = frontier
        self.cooldowns = cooldowns
        self.search_endpoint = search_endpoint
        self.server_phase = server_phase
        self.request_census = request_census
        self.cooldown_census = cooldown_census

    def run(self, *, limit: int | None = None, dry_run: bool = False) -> GapfillSummary:
        summary = GapfillSummary(dry_run=dry_run)
        cap = self.config.budgets.max_gaps_per_run
        effective = cap if limit is None else max(0, min(int(limit), cap))
        gaps = self.gaps.list_gaps(effective, self.config)
        summary.gaps_seen = len(gaps)
        summary.cooldown_due_requeued = sum(
            1 for gap in gaps if getattr(gap, "cooldown_due", False)
        )
        if dry_run:
            for gap in gaps:
                summary.outcomes.append(
                    {
                        "gap_id": gap.gap_id,
                        "field": gap.field,
                        "status": "planned",
                        "cooldown_due": bool(getattr(gap, "cooldown_due", False)),
                    }
                )
            self._write_summary(summary)
            return summary
        if not gaps:
            # No gap work: the model is never needed and the server is never
            # touched (a started server costs a full model load).
            self._write_summary(summary)
            return summary
        with serving(
            self.server_phase,
            on_error=lambda kind, exc: summary.fail(f"gapfill.{kind}", error_chain(exc)),
        ) as serving_ok:
            if serving_ok:
                self._run_gaps(gaps, summary)
        self._write_summary(summary)
        return summary

    def _run_gaps(self, gaps: list[Gap], summary: GapfillSummary) -> None:
        for gap in gaps:
            context_text, hint = self.gaps.context_for(gap)
            try:
                result = self.agent.run(
                    gap,
                    context_text=context_text,
                    context_hint=hint,
                    held_urls=self.gaps.held_urls(gap),
                )
            except GapfillUnavailable as exc:
                result = GapResult(gap=gap, status="stopped", reason=f"unavailable:{exc}")
                self.artifacts.write_gap(result)
                if self.config.policy.on_unavailable == "fail":
                    summary.fail("gapfill.unavailable", str(exc), gap_id=gap.gap_id)
                    summary.stop(result.reason)
                    summary.outcomes.append(self._outcome(result))
                    break
                summary.bump("skipped_unavailable")
                summary.stop(result.reason)
                summary.outcomes.append(self._outcome(result))
                continue
            try:
                self._apply(result)
                self._cool_down_if_stalled(gap, result, summary)
            except Exception as exc:
                summary.fail(
                    "gapfill.side_effect", str(exc), gap_id=gap.gap_id, status=result.status
                )
                self.artifacts.write_gap(result)
                summary.outcomes.append(self._outcome(result))
                break
            path = self.artifacts.write_gap(result)
            # Effective work only: a refused request or a stop with no side
            # effect is an outcome, not an item out.
            if result.progressed:
                summary.gaps_processed += 1
            summary.steps += result.steps_used
            summary.queries += sum(
                1 for step in result.steps if step.action == "search" and step.consumed
            )
            summary.empty_searches += sum(
                1
                for step in result.steps
                if step.action == "search" and step.consumed and step.reason == "no_results"
            )
            summary.fetches += sum(
                1 for step in result.steps if step.action == "fetch" and step.consumed
            )
            summary.observations += sum(1 for step in result.steps if not step.consumed)
            if result.reextract is not None:
                if result.reextract_queued:
                    summary.reextract_requests += 1
                else:
                    summary.reextract_not_queued += 1
                    if result.request_status == "failed":
                        if result.request_retryable:
                            summary.reextract_retryable += 1
                        else:
                            summary.reextract_failed += 1
                        reason = result.request_failure_reason or "failed"
                        summary.reextract_failures_by_reason[reason] = (
                            summary.reextract_failures_by_reason.get(reason, 0) + 1
                        )
            if result.frontier_refs or result.frontier_urls:
                summary.frontier_appended += len(result.frontier_refs) or len(result.frontier_urls)
            if result.status == "stopped":
                summary.stop(result.reason)
            outcome = self._outcome(result)
            outcome["artifact"] = str(path)
            summary.outcomes.append(outcome)

    # ------------------------------------------------------------------ helpers
    def _cool_down_if_stalled(self, gap: Gap, result: GapResult, summary: GapfillSummary) -> None:
        """Park a stalled gap so the next cycle does not re-plan it.

        Only a stall with no durable output is parked: a stall that appended a
        frontier URL (or queued a request) did real work, and suppressing its
        follow-up would hide the lead the next cycle is supposed to chase.
        """
        if self.cooldowns is None:
            return
        if result.status != "stopped" or result.reason != "planner_stalled":
            return
        self.cooldowns.record_stall(gap, reason=result.reason)
        summary.stalled_cooled += 1

    def _write_summary(self, summary: GapfillSummary) -> None:
        """Persist the run's CUMULATIVE summary, merged across cycles.

        A drain repeats the chain in one run dir, so every cycle writes the same
        file. Overwriting it left only the last cycle readable (drained13aa: all
        zeros after the gap that did work). Counters and stop reasons are
        summed, outcomes/failures appended, and the request-queue census is the
        latest snapshot (a state, not a delta). Policy/budgets/endpoint are the
        latest cycle's values: they are run constants, recorded for audit. The
        merge is scoped to the run dir, which is one pipeline invocation.
        """
        payload = {
            **summary.as_dict(),
            "runner": "gapfill",
            "search_endpoint": self.search_endpoint,
            "policy": self.config.policy.model_dump(),
            "budgets": self.config.budgets.model_dump(),
            "request_queue": self.request_census() if self.request_census is not None else None,
            "cooldown_queue": (
                self.cooldown_census() if self.cooldown_census is not None else None
            ),
        }
        payload["cycles"] = 1
        payload["cycle_counts"] = [payload["counts"]]
        existing = self.artifacts.read_summary()
        if existing is not None and not existing.get("dry_run"):
            if summary.dry_run:
                # A dry run executes nothing: its plan must not replace the
                # run's real cumulative work (it is still returned to the caller).
                return
            payload = _merge_cycle_summaries(existing, payload)
        self.artifacts.write_summary(payload)

    def _apply(self, result: GapResult) -> None:
        if result.reextract is not None:
            if self.requests is None:
                raise GapfillStageError("a re-extraction request needs a requests sink")
            record = self.requests.create(
                result.reextract,
                max_attempts=self.config.budgets.max_attempts_per_field,
            )
            result.request_id = int(record.id)
            result.reextract_queued = bool(record.queued_now)
            result.request_status = str(record.status)
            result.request_attempts = int(record.attempts)
            failure_reason = getattr(record, "failure_reason", None)
            result.request_failure_reason = (
                str(failure_reason) if failure_reason is not None else None
            )
            # Retryable at the agent level (CR-67): a failed row under the
            # attempt bound is next cycle's work, not a terminal outcome.
            # Terminal stays exactly attempts >= bound (the sink's own
            # settle), so this derives from the record the sink returned.
            result.request_retryable = bool(record.status == "failed" and self._under_bound(record))
        if result.frontier_urls:
            if self.frontier is None:
                raise GapfillStageError("a candidate URL needs a frontier sink")
            for url in result.frontier_urls:
                result.frontier_refs.append(
                    self.frontier.enqueue(url, priority=self.config.policy.frontier_priority)
                )

    def _under_bound(self, record: ReextractionRecord) -> bool:
        """Attempts remain under this stage's per-field bound."""
        return int(record.attempts) < int(self.config.budgets.max_attempts_per_field)

    @staticmethod
    def _outcome(result: GapResult) -> dict[str, Any]:
        return {
            "gap_id": result.gap.gap_id,
            "field": result.gap.field,
            "family": result.gap.family,
            "status": result.status,
            "reason": result.reason,
            "steps": result.steps_used,
            "seconds": round(result.seconds_used, 1),
            "request_id": result.request_id,
            "reextract_queued": result.reextract_queued,
            "request_status": result.request_status,
            "request_attempts": result.request_attempts,
            "request_failure_reason": result.request_failure_reason,
            "request_retryable": bool(result.request_retryable),
            "cooldown_due": bool(getattr(result.gap, "cooldown_due", False)),
            "frontier_refs": list(result.frontier_refs),
        }


def _sum_counters(existing: Any, current: Any) -> dict[str, Any]:
    """Add two counter maps key by key; nested maps (by-reason) merge too."""
    merged: dict[str, Any] = {}
    for source in (existing or {}, current or {}):
        for key, value in source.items():
            key = str(key)
            if isinstance(value, dict):
                merged[key] = _sum_counters(merged.get(key), value)
            else:
                merged[key] = int(merged.get(key, 0)) + int(value)
    return dict(sorted(merged.items()))


def _merge_cycle_summaries(existing: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Accumulate one cycle's gap-fill summary onto the run's earlier cycles.

    Only additive work is merged. The queue census, policy, budgets and search
    endpoint are states of the latest cycle, so the current payload keeps them.
    """
    merged = dict(current)
    merged["counts"] = _sum_counters(existing.get("counts"), current.get("counts"))
    merged["stops"] = _sum_counters(existing.get("stops"), current.get("stops"))
    merged["reextract_failures_by_reason"] = _sum_counters(
        existing.get("reextract_failures_by_reason"),
        current.get("reextract_failures_by_reason"),
    )
    merged["outcomes"] = [*(existing.get("outcomes") or []), *(current.get("outcomes") or [])]
    merged["failures"] = [*(existing.get("failures") or []), *(current.get("failures") or [])]
    merged["failed"] = bool(existing.get("failed")) or bool(current.get("failed"))
    prior_cycles = existing.get("cycle_counts")
    if not isinstance(prior_cycles, list):
        # A summary from before the merge existed held one cycle's counts.
        prior_cycles = [existing.get("counts") or {}]
    merged["cycle_counts"] = [*prior_cycles, current.get("counts") or {}]
    merged["cycles"] = len(merged["cycle_counts"])
    return merged


__all__ = [
    "FrontierSink",
    "GapCooldownSink",
    "GapContextSource",
    "GapfillStage",
    "GapfillStageError",
    "GapfillSummary",
    "ReextractionSink",
    "ServerPhase",
    "error_chain",
]
