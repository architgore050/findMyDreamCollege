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

import contextlib
import json
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol

from fmd.gapfill.agent import GapFillAgent
from fmd.gapfill.artifacts import GapArtifactWriter
from fmd.gapfill.config import GapfillConfig
from fmd.gapfill.types import Gap, GapfillUnavailable, GapResult, ReextractionRequest

#: Factory for the text-model server phase around the gap loop. The stage
#: enters it only when a gap exists; production supplies
#: ``ResourcePhaseManager.serve_phase`` (the same serve_local.sh lifecycle the
#: other GPU stages drive). Tests inject a fake context manager.
ServerPhase = Callable[[], AbstractContextManager[Any]]


def error_chain(exc: BaseException) -> str:
    """``Type: message`` for an exception and its causes, innermost last.

    A failure reason is the only durable text a run keeps: the bare message
    often hides what actually failed (a server start whose cause is a missing
    GGUF), so the explicit ``__cause__``/``__context__`` chain is included.
    """
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).strip()
        parts.append(f"{type(current).__name__}: {text}" if text else type(current).__name__)
        current = current.__cause__ or current.__context__
    return " <- ".join(parts)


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
    frontier_appended: int = 0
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
                "frontier_appended": self.frontier_appended,
                "stopped": self.stopped,
                "skipped_unavailable": self.skipped_unavailable,
                "steps": self.steps,
                "queries": self.queries,
                "fetches": self.fetches,
                "observations": self.observations,
            },
            "stops": dict(sorted(self.stops.items())),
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
        search_endpoint: dict[str, str] | None = None,
        server_phase: ServerPhase | None = None,
    ) -> None:
        self.gaps = gaps
        self.agent = agent
        self.config = config
        self.artifacts = artifacts
        self.requests = requests
        self.frontier = frontier
        self.search_endpoint = search_endpoint
        self.server_phase = server_phase

    def run(self, *, limit: int | None = None, dry_run: bool = False) -> GapfillSummary:
        summary = GapfillSummary(dry_run=dry_run)
        cap = self.config.budgets.max_gaps_per_run
        effective = cap if limit is None else max(0, min(int(limit), cap))
        gaps = self.gaps.list_gaps(effective, self.config)
        summary.gaps_seen = len(gaps)
        if dry_run:
            for gap in gaps:
                summary.outcomes.append(
                    {"gap_id": gap.gap_id, "field": gap.field, "status": "planned"}
                )
            self._write_summary(summary)
            return summary
        if not gaps:
            # No gap work: the model is never needed and the server is never
            # touched (a started server costs a full model load).
            self._write_summary(summary)
            return summary
        with self._serving(summary) as serving:
            if serving:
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
                        summary.reextract_failed += 1
            if result.frontier_refs or result.frontier_urls:
                summary.frontier_appended += len(result.frontier_refs) or len(result.frontier_urls)
            if result.status == "stopped":
                summary.stop(result.reason)
            outcome = self._outcome(result)
            outcome["artifact"] = str(path)
            summary.outcomes.append(outcome)

    # ------------------------------------------------------------------ helpers
    @contextlib.contextmanager
    def _serving(self, summary: GapfillSummary) -> Iterator[bool]:
        """Own the text-model server around the gap loop, when one is wired.

        Yields ``True`` when the loop may run. A server that cannot start is a
        failed stage carrying the real error chain - the loop never runs
        against a model that is not serving (invariant 11: no degraded path).
        The server is stopped on every exit path; a stop failure is recorded,
        never allowed to mask a body error.
        """
        if self.server_phase is None:
            yield True
            return
        phase = self.server_phase()
        try:
            phase.__enter__()
        except Exception as exc:
            summary.fail("gapfill.server", error_chain(exc))
            yield False
            return
        try:
            yield True
        finally:
            try:
                phase.__exit__(None, None, None)
            except Exception as exc:
                summary.fail("gapfill.server_stop", error_chain(exc))

    def _write_summary(self, summary: GapfillSummary) -> None:
        """Persist the run summary with the exact policy/budgets it ran under."""
        self.artifacts.write_summary(
            {
                **summary.as_dict(),
                "runner": "gapfill",
                "search_endpoint": self.search_endpoint,
                "policy": self.config.policy.model_dump(),
                "budgets": self.config.budgets.model_dump(),
            }
        )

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
        if result.frontier_urls:
            if self.frontier is None:
                raise GapfillStageError("a candidate URL needs a frontier sink")
            for url in result.frontier_urls:
                result.frontier_refs.append(
                    self.frontier.enqueue(url, priority=self.config.policy.frontier_priority)
                )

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
            "frontier_refs": list(result.frontier_refs),
        }


__all__ = [
    "FrontierSink",
    "GapContextSource",
    "GapfillStage",
    "GapfillStageError",
    "GapfillSummary",
    "ReextractionSink",
    "ServerPhase",
    "error_chain",
]
