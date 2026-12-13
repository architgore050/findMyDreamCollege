"""The bounded gap-fill agent loop.

One gap, at most ``max_steps`` planner decisions and at most
``max_seconds_per_gap`` seconds of wall time (whichever binds first). The
planner may search, fetch a URL, name a candidate document, or stop. A
candidate that names a document we already hold becomes a targeted
re-extraction request; any other candidate is a frontier append. The loop
never produces a claim value - see :mod:`fmd.gapfill.types`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol
from urllib.parse import urlsplit

from fmd.fetch.politeness import registrable_domain
from fmd.fetch.types import FetchResult
from fmd.gapfill.config import GapfillConfig
from fmd.gapfill.text import text_from_fetch_result
from fmd.gapfill.types import (
    AgentDecision,
    Gap,
    GapResult,
    GapState,
    ReextractionRequest,
    StepRecord,
    Visit,
    slice_text,
)


class GapPlanner(Protocol):
    def plan(self, state: GapState) -> AgentDecision:  # pragma: no cover - protocol
        ...


class SearchBackend(Protocol):
    def search(self, query: str) -> list[str]:  # pragma: no cover - protocol
        ...


class PageFetcher(Protocol):
    def fetch(self, url: str) -> FetchResult:  # pragma: no cover - protocol
        ...


class GapFillAgent:
    """Runs one gap through a strict step budget."""

    def __init__(
        self,
        *,
        planner: GapPlanner,
        searcher: SearchBackend,
        fetcher: PageFetcher,
        config: GapfillConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.planner = planner
        self.searcher = searcher
        self.fetcher = fetcher
        self.config = config
        self._clock = clock

    def run(
        self,
        gap: Gap,
        *,
        context_text: str = "",
        context_hint: str | None = None,
        held_urls: frozenset[str] = frozenset(),
    ) -> GapResult:
        budgets = self.config.budgets
        started = self._clock()
        state = GapState(
            gap=gap,
            context_text=context_text,
            context_hint=context_hint,
            held_urls=held_urls,
            max_steps=budgets.max_steps_per_gap,
            max_queries=budgets.max_queries_per_gap,
            max_fetches=budgets.max_fetches_per_gap,
            max_text_chars=budgets.max_text_chars,
            max_seconds=budgets.max_seconds_per_gap,
        )
        candidates: list[str] = []
        for step in range(1, budgets.max_steps_per_gap + 1):
            state.elapsed_s = self._clock() - started
            if state.elapsed_s >= budgets.max_seconds_per_gap:
                # Steps bound decisions; this bounds slow work (a fetch with
                # retries, a stalled backend). Checked before the planner call
                # so an exhausted gap never spends another model call.
                return self._finish(
                    gap,
                    state,
                    "time_budget_exhausted",
                    candidates,
                    seconds_used=state.elapsed_s,
                )
            decision = self.planner.plan(state)
            record = StepRecord(step=step, action=decision.action, decision=decision.as_dict())
            state.steps.append(record)
            if decision.action == "search":
                stop = self._search(state, record, decision)
            elif decision.action == "fetch":
                stop = self._fetch(state, record, decision)
            elif decision.action == "candidate":
                outcome = self._candidate(state, record, decision, candidates)
                if outcome is not None:
                    outcome.seconds_used = self._clock() - started
                    return outcome
                continue
            else:
                return self._finish(
                    gap,
                    state,
                    decision.reason or "planner_stopped",
                    candidates,
                    seconds_used=self._clock() - started,
                )
            if stop is not None:
                return self._finish(
                    gap, state, stop, candidates, seconds_used=self._clock() - started
                )
        return self._finish(
            gap,
            state,
            "step_budget_exhausted",
            candidates,
            seconds_used=self._clock() - started,
        )

    # ------------------------------------------------------------------ actions
    def _search(self, state: GapState, record: StepRecord, decision: AgentDecision) -> str | None:
        if state.queries_used >= state.max_queries:
            return "query_budget_exhausted"
        query = (decision.query or "").strip()
        if not query:
            return "empty_query"
        state.queries.append(query)
        record.query = query
        results = [url for url in self.searcher.search(query) if _is_http_url(url)]
        record.results = results
        state.search_results.extend(url for url in results if url not in state.search_results)
        return None

    def _fetch(self, state: GapState, record: StepRecord, decision: AgentDecision) -> str | None:
        if state.fetches_used >= state.max_fetches:
            return "fetch_budget_exhausted"
        url = (decision.url or "").strip()
        if not _is_http_url(url):
            return "invalid_url"
        if not self._allowed_url(state.gap, url):
            return "out_of_domain"
        result = self.fetcher.fetch(url)
        text, note = text_from_fetch_result(result)
        final_url = result.final_url or url
        state.visits.append(
            Visit(
                step=record.step,
                url=url,
                final_url=final_url,
                status=result.status,
                tier=result.fetcher_tier,
                text_chars=len(text),
                error=result.error or note,
            )
        )
        state.last_url = final_url
        state.last_text = slice_text(
            text, [state.gap.field, state.gap.predicate or ""], state.max_text_chars
        )
        state.last_status = result.status
        record.url = final_url
        record.status = result.status
        record.tier = result.fetcher_tier
        record.text_chars = len(text)
        record.text_slice = state.last_text
        if result.error:
            record.reason = result.error
        elif note:
            record.reason = note
        # A transport/robots failure is a recorded step, not a run failure: the
        # planner sees the status and may try another URL or stop.
        return None

    def _candidate(
        self,
        state: GapState,
        record: StepRecord,
        decision: AgentDecision,
        candidates: list[str],
    ) -> GapResult | None:
        gap = state.gap
        url = (decision.url or state.last_url or "").strip()
        if not _is_http_url(url):
            return self._finish(gap, state, "candidate_without_url", candidates)
        if not self._allowed_url(gap, url):
            return self._finish(gap, state, "out_of_domain", candidates)
        hint = (decision.hint or state.context_hint or "").strip() or None
        question = (decision.question or "").strip() or _default_question(gap)
        if url in state.held_urls:
            # The answer is in a document already held: a targeted
            # re-extraction, still through extract -> validate -> claim.
            return GapResult(
                gap=gap,
                status="reextract_requested",
                reason="answer_in_held_document",
                steps=list(state.steps),
                frontier_urls=list(candidates),
                reextract=ReextractionRequest(
                    gap_id=gap.gap_id,
                    snapshot_id=gap.snapshot_id,
                    extraction_id=gap.extraction_id,
                    document_id=gap.document_id,
                    entity_id=gap.entity_id,
                    family=gap.family,
                    field=gap.field,
                    predicate=gap.predicate,
                    question=question,
                    hint=hint,
                ),
            )
        if len(candidates) >= self.config.budgets.max_frontier_appends_per_gap:
            return self._finish(gap, state, "frontier_budget_exhausted", candidates)
        record.url = url
        candidates.append(url)
        return None

    def _finish(
        self,
        gap: Gap,
        state: GapState,
        reason: str,
        candidates: list[str],
        *,
        seconds_used: float = 0.0,
    ) -> GapResult:
        if candidates:
            return GapResult(
                gap=gap,
                status="frontier_appended",
                reason=reason,
                steps=list(state.steps),
                frontier_urls=list(candidates),
                seconds_used=seconds_used,
            )
        return GapResult(
            gap=gap,
            status="stopped",
            reason=reason,
            steps=list(state.steps),
            seconds_used=seconds_used,
        )

    # ------------------------------------------------------------------ policy
    def _allowed_url(self, gap: Gap, url: str) -> bool:
        if not self.config.policy.same_registrable_domain:
            return True
        site = _site_domain(gap)
        return not site or registrable_domain(url) == site


def _site_domain(gap: Gap) -> str:
    if gap.url:
        return registrable_domain(gap.url)
    if gap.domain:
        return registrable_domain(f"https://{gap.domain}")
    return ""


def _is_http_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in {"http", "https"} and bool(parts.hostname)


def _default_question(gap: Gap) -> str:
    who = gap.entity_name or "the institution"
    return f"Does this document state the {gap.field} for {who}?"


__all__ = ["GapFillAgent", "GapPlanner", "PageFetcher", "SearchBackend"]
