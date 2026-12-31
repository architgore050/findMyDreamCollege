"""The bounded gap-fill agent loop.

One gap, at most ``max_steps`` *effective* planner decisions and at most
``max_seconds_per_gap`` seconds of wall time (whichever binds first). The
planner may search, fetch a URL, name a candidate document, ask for a focused
re-extraction or stop. A candidate that names a document we already hold
becomes a targeted re-extraction request; any other candidate is a frontier
append. A repeated query/URL is recorded as a cheap observation and never
burns the step budget. The loop never produces a claim value - see
:mod:`fmd.gapfill.types`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol
from urllib.parse import urlsplit

from fmd.extract.schemas import UnknownFamily, schema_for
from fmd.fetch.politeness import registrable_domain
from fmd.fetch.types import FetchResult
from fmd.gapfill.config import GapfillConfig
from fmd.gapfill.targeting import anchor_query, has_field_shape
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
        programme: str | None = None,
        predicates: object | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.planner = planner
        self.searcher = searcher
        self.fetcher = fetcher
        self.config = config
        self.programme = programme
        self.predicates = predicates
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
        rule = self._rule_for(gap)
        field_label = _field_label(gap.field, rule)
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
            max_observations=budgets.max_observations_per_gap,
            programme=self.programme,
            field_label=field_label,
            field_description=getattr(rule, "description", None),
            query_anchor=anchor_query(
                programme=self.programme,
                field=field_label,
                institution=gap.entity_name or gap.domain,
            ),
            max_seconds=budgets.max_seconds_per_gap,
            allowed_domain=(
                _site_domain(gap) if self.config.policy.same_registrable_domain else ""
            ),
        )
        held = self._held_document_reextract(state)
        if held is not None:
            return held
        candidates: list[str] = []
        duplicate_streak = 0
        while (
            state.steps_used < budgets.max_steps_per_gap
            and state.observations_used < state.max_observations
        ):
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
            off_domain_before = len(state.off_domain_urls)
            rejected = self._rejected_reason(state, decision, candidates)
            record = StepRecord(
                step=state.steps_used + 1,
                action=decision.action,
                decision=decision.as_dict(),
                consumed=rejected is None,
            )
            if rejected is not None:
                # A cheap observation: recorded for the planner and the
                # incident, but it does not consume a step. A planner that
                # ignores the hard negative is stopped instead of being given
                # the whole observation budget to repeat one decision.
                duplicate_streak += 1
                state.duplicate_streak = duplicate_streak
                record.reason = rejected
                state.steps.append(record)
                reformulated = (
                    self._reformulate_query(state)
                    if rejected == "duplicate_query"
                    and _normalise_text(decision.query or "")
                    in {_normalise_text(query) for query in state.empty_queries}
                    else None
                )
                if reformulated is not None:
                    # The repeated query already returned nothing: re-sending
                    # it cannot change the answer. The agent issues the next
                    # anchored variant itself (each variant once), so an empty
                    # search never ends the gap with the planner looping on the
                    # same query.
                    follow = AgentDecision(
                        action="search",
                        query=reformulated,
                        reason="reformulated_after_empty_results",
                    )
                    follow_record = StepRecord(
                        step=state.steps_used + 1,
                        action="search",
                        decision=follow.as_dict(),
                    )
                    state.steps.append(follow_record)
                    stop = self._search(state, follow_record, follow)
                    if stop is not None:
                        return self._finish(
                            gap, state, stop, candidates, seconds_used=self._clock() - started
                        )
                    duplicate_streak = 0
                    state.duplicate_streak = 0
                    continue
                if len(state.off_domain_urls) == off_domain_before:
                    # The rejection added nothing the planner can act on, so
                    # another round would see the same state and repeat the
                    # same decision (the live run did it three times per gap).
                    # Only a newly recorded hard negative earns one more call.
                    return self._finish(
                        gap,
                        state,
                        "planner_stalled",
                        candidates,
                        seconds_used=self._clock() - started,
                    )
                if duplicate_streak >= budgets.max_consecutive_duplicates_per_gap:
                    return self._finish(
                        gap,
                        state,
                        "planner_stalled",
                        candidates,
                        seconds_used=self._clock() - started,
                    )
                continue
            duplicate_streak = 0
            state.duplicate_streak = 0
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
            elif decision.action == "reextract":
                outcome = self._reextract(state, record, decision, candidates)
                outcome.seconds_used = self._clock() - started
                return outcome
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
        reason = (
            "step_budget_exhausted"
            if state.steps_used >= budgets.max_steps_per_gap
            else "observation_budget_exhausted"
        )
        return self._finish(gap, state, reason, candidates, seconds_used=self._clock() - started)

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
        if not results:
            # A zero-result search is an explicit outcome, not an invisible
            # step: the artifact says why the step produced nothing and the
            # planner gets it as a hard negative (never a query to repeat).
            record.reason = "no_results"
            if query not in state.empty_queries:
                state.empty_queries.append(query)
        return None

    def _fetch(self, state: GapState, record: StepRecord, decision: AgentDecision) -> str | None:
        if state.fetches_used >= state.max_fetches:
            return "fetch_budget_exhausted"
        url = (decision.url or "").strip()
        if not _is_http_url(url):
            return "invalid_url"
        result = self.fetcher.fetch(url)
        text, note = text_from_fetch_result(result)
        final_url = result.final_url or url
        if note and _is_unreadable_note(note):
            # The bytes exist but cannot be read (unsupported content type).
            # Retrying the same URL cannot change that: forbid it explicitly.
            for fetched in {url, final_url}:
                state.unreadable_urls[_normalise_url(fetched)] = note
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
        hint = (decision.hint or state.context_hint or "").strip() or None
        question = (decision.question or "").strip() or _default_question(gap)
        held = {_normalise_url(item) for item in state.held_urls}
        if _normalise_url(url) in held and self._is_origin_document(state, url):
            # The answer is in the document the gap came from: a targeted
            # re-extraction, still through extract -> validate -> claim.
            if self.config.budgets.max_reextract_requests_per_gap <= 0:
                return self._finish(gap, state, "reextract_budget_exhausted", candidates)
            if self._terminal_reason(gap):
                return self._finish(gap, state, "terminal_reason_no_reextract", candidates)
            record.url = url
            record.reason = "answer_in_held_document"
            return GapResult(
                gap=gap,
                status="reextract_requested",
                reason="answer_in_held_document",
                steps=list(state.steps),
                frontier_urls=list(candidates),
                reextract=self._request(state, question=question, hint=hint),
            )
        if len(candidates) >= self.config.budgets.max_frontier_appends_per_gap:
            return self._finish(gap, state, "frontier_budget_exhausted", candidates)
        if _normalise_url(url) in held:
            # A held URL that is not this gap's document: a re-extraction
            # request would target the wrong snapshot. Queue it so its own
            # snapshot goes through extract.
            record.reason = "held_document_not_origin"
        record.url = url
        candidates.append(url)
        state.appended_urls.append(url)
        return None

    def _reextract(
        self,
        state: GapState,
        record: StepRecord,
        decision: AgentDecision,
        candidates: list[str],
    ) -> GapResult:
        gap = state.gap
        if self.config.budgets.max_reextract_requests_per_gap <= 0:
            return self._finish(gap, state, "reextract_budget_exhausted", candidates)
        last_url = (state.last_url or "").strip()
        if last_url and state.last_text.strip() and not self._is_origin_document(state, last_url):
            # The planner read a newly fetched page, so the evidence is there,
            # not in the held origin document. A re-extraction would target an
            # unrelated snapshot (the live NAAC gap re-read meeting minutes):
            # queue the fetched page instead and let its own snapshot extract.
            if len(candidates) >= self.config.budgets.max_frontier_appends_per_gap:
                return self._finish(gap, state, "frontier_budget_exhausted", candidates)
            record.reason = "reextract_retargeted_to_fetched_page"
            record.url = last_url
            candidates.append(last_url)
            state.appended_urls.append(last_url)
            return self._finish(gap, state, "frontier_appended_from_fetched_page", candidates)
        if self._terminal_reason(gap):
            # The held document was already settled for this field; only its
            # re-extraction is refused (the search path above stays open).
            return self._finish(gap, state, "terminal_reason_no_reextract", candidates)
        question = (decision.question or "").strip() or _default_question(gap)
        hint = (decision.hint or state.context_hint or "").strip() or None
        reason = (decision.reason or "").strip() or "planner_requested_reextract"
        record.reason = reason
        return GapResult(
            gap=gap,
            status="reextract_requested",
            reason=reason,
            steps=list(state.steps),
            frontier_urls=list(candidates),
            reextract=self._request(state, question=question, hint=hint),
        )

    def _held_document_reextract(self, state: GapState) -> GapResult | None:
        """Prefer a focused re-extraction when the held document can answer.

        The held document is the one the gap came from, so its family must be
        able to carry the field (the family schema declares the predicate) and
        the field must appear in its text with a value shape near the keyword
        (``has_field_shape``). Both are deterministic checks on data we
        already have; no model call, no web step.
        """
        gap = state.gap
        if self.config.budgets.max_reextract_requests_per_gap <= 0:
            return None
        if self._terminal_reason(gap):
            # The extractor already settled this field on this document
            # (deliberately skipped or declared absent): re-reading it would
            # only replay the same abstention. The search path stays open.
            return None
        if not state.context_text.strip():
            return None
        if not _family_can_carry(gap):
            return None
        # Positive field-shape only (CR-67): a bare keyword mention with no
        # value near it must take the search path, never consume the
        # re-extraction budget.
        if not has_field_shape(state.context_text, gap.field, gap.predicate):
            return None
        record = StepRecord(
            step=1,
            action="reextract",
            decision={"action": "reextract", "source": "held_document_precheck"},
            reason="answer_in_held_document",
        )
        state.steps.append(record)
        return GapResult(
            gap=gap,
            status="reextract_requested",
            reason="answer_in_held_document",
            steps=list(state.steps),
            reextract=self._request(
                state,
                question=_focused_question(gap, state.field_label),
                hint=(state.context_hint or "").strip() or None,
            ),
        )

    def _reformulate_query(self, state: GapState) -> str | None:
        """The next query after the planner repeated a zero-result one.

        Two anchored variants, each issued at most once: the QUERY ANCHOR
        itself, then the same anchor restricted to the institution's
        registrable domain (the domain policy already limits this gap to that
        site). Both are built from registry/entity data, never a generic word.
        A variant already in ``state.queries`` is skipped, so an identical
        query is never re-sent; ``None`` means the ladder is spent.
        """
        anchor = (state.query_anchor or "").strip()
        if not anchor:
            anchor = " ".join(
                part
                for part in (state.field_label, state.gap.entity_name or state.gap.domain)
                if part
            ).strip()
        if not anchor:
            return None
        variants = [anchor]
        domain = state.allowed_domain.strip()
        if domain:
            variants.append(f"{anchor} site:{domain}")
        tried = {_normalise_text(query) for query in state.queries}
        for variant in variants:
            if _normalise_text(variant) not in tried:
                return variant
        return None

    def _request(self, state: GapState, *, question: str, hint: str | None) -> ReextractionRequest:
        gap = state.gap
        return ReextractionRequest(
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
        )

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
    def _terminal_reason(self, gap: Gap) -> bool:
        """Has the extractor already settled this field for the held document?

        ``policy.skip_reason_codes`` (registry) are the abstain reasons that are
        not a source gap: ``not_requested`` (the document kind cannot carry the
        field) and ``not_in_source`` (the document was read and the value is not
        in it). Re-extracting the same document for such a field can only
        reproduce the same abstention, so no re-extraction path may request it -
        even when a stale request row exists. This does not end the gap: the
        family search path stays open, because the source may exist elsewhere.
        """
        return (
            gap.reason_code is not None and gap.reason_code in self.config.policy.skip_reason_codes
        )

    def _allowed_url(self, gap: Gap, url: str) -> bool:
        if not self.config.policy.same_registrable_domain:
            return True
        site = _site_domain(gap)
        return not site or registrable_domain(url) == site

    @staticmethod
    def _is_origin_document(state: GapState, url: str) -> bool:
        """Is ``url`` the document this gap came from?

        Only that document's snapshot is named by a re-extraction request. A
        different held document (or a newly fetched page) has its own
        snapshot, so queueing the URL is the only correct side effect.
        """
        origin = _normalise_url(state.gap.url or "")
        return bool(origin) and _normalise_url(url) == origin

    def _rule_for(self, gap: Gap) -> object | None:
        resolve = getattr(self.predicates, "resolve", None)
        if resolve is None or not gap.predicate:
            return None
        return resolve(gap.predicate)

    def _rejected_reason(
        self, state: GapState, decision: AgentDecision, candidates: list[str]
    ) -> str | None:
        """Why this decision cannot run (repeat or off-domain), or ``None``.

        Both kinds are cheap observations, never steps: a repeated decision
        advances nothing, and an off-domain URL cannot be fetched or queued.
        The live run ended a gap on the first off-domain proposal even though
        the search had returned ten results, so the domain policy is now a
        hard negative the planner can recover from, not a stop.
        """
        return self._duplicate_reason(state, decision, candidates) or self._off_domain_reason(
            state, decision
        )

    def _off_domain_reason(self, state: GapState, decision: AgentDecision) -> str | None:
        """Record an off-domain fetch/candidate as a hard negative.

        The URL is remembered with the one domain that is allowed, so the
        planner state can say "stay on <domain>" and the next planner call can
        choose an on-domain action instead of the gap being terminated.
        """
        if decision.action not in ("fetch", "candidate"):
            return None
        if decision.action == "candidate":
            url = (decision.url or state.last_url or "").strip()
        else:
            url = (decision.url or "").strip()
        if not url or not _is_http_url(url) or self._allowed_url(state.gap, url):
            return None
        state.off_domain_urls[_normalise_url(url)] = _site_domain(state.gap) or "the institution"
        return "out_of_domain"

    def _duplicate_reason(
        self, state: GapState, decision: AgentDecision, candidates: list[str]
    ) -> str | None:
        """Why this decision repeats work already done, or ``None``.

        Repeated queries/URLs are observations, never steps: the live run
        burned its whole budget re-appending one candidate URL.
        """
        if decision.action == "search":
            query = _normalise_text(decision.query or "")
            if query and query in {_normalise_text(item) for item in state.queries}:
                return "duplicate_query"
        elif decision.action == "fetch":
            url = _normalise_url(decision.url or "")
            if url and url in state.unreadable_urls:
                return f"forbidden_fetch: {state.unreadable_urls[url]}"
            visited = {_normalise_url(visit.url) for visit in state.visits}
            visited |= {_normalise_url(visit.final_url) for visit in state.visits}
            if url and url in visited:
                return "duplicate_fetch"
        elif decision.action == "candidate":
            url = _normalise_url(decision.url or state.last_url or "")
            if (
                url
                and url not in state.held_urls
                and url in {_normalise_url(item) for item in candidates}
            ):
                return "duplicate_candidate"
        elif decision.action == "reextract":
            # A re-extract after reading a new page is retargeted to that page;
            # naming the same page twice is a duplicate, not another step.
            last = _normalise_url(state.last_url or "")
            if (
                last
                and not self._is_origin_document(state, last)
                and last in {_normalise_url(item) for item in candidates}
            ):
                return "duplicate_candidate"
        return None


def _family_can_carry(gap: Gap) -> bool:
    """Does the document family's schema declare this field?"""
    try:
        schema = schema_for(gap.family)
    except UnknownFamily:
        return False
    if gap.predicate:
        return any(spec.predicate == gap.predicate for spec in schema.SPECS.values())
    return gap.field in schema.SPECS


def _field_label(field: str, rule: object | None) -> str:
    label = getattr(rule, "label", None)
    predicate = getattr(rule, "predicate", None)
    if label and label != predicate:
        return str(label)
    return field.replace("_", " ")


def _focused_question(gap: Gap, field_label: str | None) -> str:
    who = gap.entity_name or "the institution"
    what = field_label or gap.field.replace("_", " ")
    return (
        f"Does the held document state the {what} for {who}? "
        "Quote the exact sentence with its page or section."
    )


def _site_domain(gap: Gap) -> str:
    if gap.url:
        return registrable_domain(gap.url)
    if gap.domain:
        return registrable_domain(f"https://{gap.domain}")
    return ""


def _is_unreadable_note(note: str) -> bool:
    """Did the fetched bytes come back unreadable (not merely empty)?"""
    return note.startswith(
        ("unsupported_content_type", "pdf_text_unavailable", "unreadable_content")
    )


def _normalise_text(value: str) -> str:
    return " ".join(value.lower().split())


def _normalise_url(value: str) -> str:
    url = value.strip()
    if not url:
        return ""
    parts = urlsplit(url)
    return parts._replace(fragment="").geturl().rstrip("/")


def _is_http_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in {"http", "https"} and bool(parts.hostname)


def _default_question(gap: Gap) -> str:
    who = gap.entity_name or "the institution"
    return f"Does this document state the {gap.field} for {who}?"


__all__ = [
    "GapFillAgent",
    "GapPlanner",
    "PageFetcher",
    "SearchBackend",
]
