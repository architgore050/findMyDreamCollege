"""Bounded gap-fill agent loop (offline fakes; no network, no model, no DB)."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pytest

from fmd.fetch.types import FetchResult
from fmd.gapfill.agent import GapFillAgent
from fmd.gapfill.config import GapfillBudgets, GapfillConfig, GapfillPolicy
from fmd.gapfill.types import (
    AgentDecision,
    Gap,
    GapfillUnavailable,
    GapResult,
)


def _gap(**overrides: Any) -> Gap:
    values: dict[str, Any] = {
        "snapshot_id": 11,
        "extraction_id": 22,
        "document_id": 33,
        "entity_id": 44,
        "entity_name": "Example College of Allied Health",
        "url": "https://example.ac.in/naac.pdf",
        "domain": "example.ac.in",
        "document_kind": "naac_grade_sheet",
        "family": "accreditation",
        "field": "naac_grade",
        "predicate": "accreditation.naac_grade",
        "outcome": "abstained",
        "reason_code": "not_in_source",
        "reason_text": "the grade is not printed on this page",
        "window": 1,
        "char_start": 120,
        "char_end": 130,
    }
    values.update(overrides)
    return Gap(**values)


def _config(**budget: Any) -> GapfillConfig:
    return GapfillConfig(version="1", budgets=GapfillBudgets(**budget), policy=GapfillPolicy())


def _page(url: str, html: str, status: int = 200) -> FetchResult:
    return FetchResult(
        url=url,
        final_url=url,
        status=status,
        headers={"content-type": "text/html; charset=utf-8"},
        body=html.encode("utf-8"),
        fetcher_tier="httpx",
    )


class ScriptedPlanner:
    def __init__(self, decisions: list[Any]) -> None:
        self.decisions = list(decisions)
        self.states: list[dict[str, Any]] = []

    def plan(self, state):
        self.states.append(state.planner_view())
        if not self.decisions:
            raise AssertionError("planner called past the end of its script")
        item = self.decisions.pop(0)
        return item(state) if callable(item) else item


class FakeSearcher:
    def __init__(
        self, results: dict[str, list[str]] | None = None, error: Exception | None = None
    ) -> None:
        self.results = results or {}
        self.error = error
        self.queries: list[str] = []

    def search(self, query: str) -> list[str]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return list(self.results.get(query, []))


class FakeFetcher:
    def __init__(self, pages: dict[str, FetchResult] | None = None) -> None:
        self.pages = pages or {}
        self.urls: list[str] = []

    def fetch(self, url: str) -> FetchResult:
        self.urls.append(url)
        return self.pages.get(
            url, FetchResult(url=url, final_url=url, status=404, fetcher_tier="fake")
        )


def _agent(
    planner: ScriptedPlanner,
    *,
    searcher: FakeSearcher | None = None,
    fetcher: FakeFetcher | None = None,
    config: GapfillConfig | None = None,
    clock: Any = None,
) -> GapFillAgent:
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs["clock"] = clock
    return GapFillAgent(
        planner=planner,
        searcher=searcher or FakeSearcher(),
        fetcher=fetcher or FakeFetcher(),
        config=config or _config(),
        **kwargs,
    )


def _keys(payload: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            found.add(str(key))
            found |= _keys(value)
    elif isinstance(payload, list):
        for value in payload:
            found |= _keys(value)
    return found


# ------------------------------------------------------------------ outcomes


def test_gap_in_held_document_emits_reextract_request() -> None:
    held = "https://example.ac.in/naac.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(
                action="candidate",
                url=held,
                question="Which NAAC grade does the certificate table print?",
                hint="section 'Certificate', page 2",
            )
        ]
    )
    result = _agent(planner).run(
        _gap(), context_text="... certificate ... grade ...", held_urls=frozenset({held})
    )

    assert result.status == "reextract_requested"
    assert result.reason == "answer_in_held_document"
    assert result.frontier_urls == []
    request = result.reextract
    assert request is not None
    assert request.snapshot_id == 11
    assert request.field == "naac_grade"
    assert request.question.startswith("Which NAAC grade")
    assert request.hint == "section 'Certificate', page 2"
    # Invariant: a re-extraction request has no value channel at all.
    assert "value" not in _keys(request.as_dict())


def test_new_url_candidate_appends_to_frontier() -> None:
    new_url = "https://example.ac.in/naac-certificate.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=new_url),
            AgentDecision(action="candidate", url=new_url, hint="page 2"),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    fetcher = FakeFetcher(
        {new_url: _page(new_url, "<html><body>NAAC Grade A+ certificate</body></html>")}
    )
    result = _agent(planner, fetcher=fetcher).run(_gap())

    assert result.status == "frontier_appended"
    assert result.reason == "done"
    assert result.frontier_urls == [new_url]
    assert result.reextract is None
    assert fetcher.urls == [new_url]
    # The planner saw the fetched page text, bounded.
    assert "NAAC Grade A+" in planner.states[-1]["last_page_slice"]


def test_step_budget_stops_the_loop() -> None:
    planner = ScriptedPlanner(
        [AgentDecision(action="search", query=f"query {index}") for index in range(10)]
    )
    result = _agent(planner, config=_config(max_steps_per_gap=3)).run(_gap())

    assert result.status == "stopped"
    assert result.reason == "step_budget_exhausted"
    assert result.steps_used == 3
    assert [step.query for step in result.steps] == ["query 0", "query 1", "query 2"]


class FakeClock:
    """A manually advanced clock; the ticking planner moves it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TickingPlanner(ScriptedPlanner):
    """Consumes wall-clock time on every decision (a slow step)."""

    def __init__(self, clock: FakeClock, seconds: float, decisions: list[Any]) -> None:
        super().__init__(decisions)
        self.clock = clock
        self.seconds = seconds

    def plan(self, state):
        self.clock.now += self.seconds
        return super().plan(state)


def test_time_budget_stops_the_loop_before_the_step_budget() -> None:
    """A step count cannot bound slow work; the wall-clock budget does."""
    clock = FakeClock()
    planner = TickingPlanner(
        clock,
        120.0,
        [AgentDecision(action="search", query=f"query {index}") for index in range(10)],
    )
    result = _agent(
        planner,
        config=_config(max_steps_per_gap=40, max_seconds_per_gap=300),
        clock=clock,
    ).run(_gap())

    assert result.status == "stopped"
    assert result.reason == "time_budget_exhausted"
    # Checks at 0 s, 120 s, 240 s pass; 360 s stops before a fourth decision.
    assert result.steps_used == 3
    assert result.seconds_used == 360.0


def test_planner_view_carries_the_remaining_time() -> None:
    planner = ScriptedPlanner(
        [AgentDecision(action="search", query="q"), AgentDecision(action="stop", reason="done")]
    )
    result = _agent(
        planner,
        config=_config(max_steps_per_gap=4, max_seconds_per_gap=42),
        clock=lambda: 0.0,
    ).run(_gap())

    assert result.reason == "done"
    assert [state["seconds_left"] for state in planner.states] == [42.0, 42.0]


def test_query_budget_stops_before_the_step_budget() -> None:
    planner = ScriptedPlanner(
        [AgentDecision(action="search", query=f"query {index}") for index in range(10)]
    )
    result = _agent(planner, config=_config(max_steps_per_gap=8, max_queries_per_gap=2)).run(_gap())

    assert result.reason == "query_budget_exhausted"
    assert result.steps_used == 3  # two searches, then the refused third


def test_fetch_budget_stops_before_the_step_budget() -> None:
    urls = [f"https://example.ac.in/page-{index}.html" for index in range(10)]
    planner = ScriptedPlanner([AgentDecision(action="fetch", url=url) for url in urls])
    fetcher = FakeFetcher({url: _page(url, "<html><body>nothing</body></html>") for url in urls})
    result = _agent(
        planner, fetcher=fetcher, config=_config(max_steps_per_gap=8, max_fetches_per_gap=2)
    ).run(_gap())

    assert result.reason == "fetch_budget_exhausted"
    assert len(fetcher.urls) == 2


def test_planner_stop_is_recorded_with_its_reason() -> None:
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="page_blocked")])
    result = _agent(planner).run(_gap())

    assert result.status == "stopped"
    assert result.reason == "page_blocked"
    assert result.steps[0].action == "stop"


def test_out_of_domain_candidate_is_refused() -> None:
    planner = ScriptedPlanner(
        [AgentDecision(action="candidate", url="https://elsewhere.example.net/naac.pdf")]
    )
    result = _agent(planner).run(_gap())

    assert result.status == "stopped"
    assert result.reason == "out_of_domain"
    assert result.frontier_urls == []


def test_blocked_fetch_is_recorded_and_the_planner_sees_the_status() -> None:
    url = "https://example.ac.in/blocked"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=url),
            AgentDecision(action="stop", reason="page_blocked"),
        ]
    )
    fetcher = FakeFetcher({url: _page(url, "<html><body>denied</body></html>", status=403)})
    result = _agent(planner, fetcher=fetcher).run(_gap())

    assert result.reason == "page_blocked"
    step = result.steps[0]
    assert step.status == 403
    assert step.tier == "httpx"
    assert planner.states[-1]["last_status"] == 403


def test_search_results_are_offered_to_the_planner() -> None:
    found = "https://example.ac.in/found.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query="example college NAAC grade"),
            AgentDecision(action="candidate", url=found),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    searcher = FakeSearcher({"example college NAAC grade": [found, "not-a-url"]})
    result = _agent(planner, searcher=searcher).run(_gap())

    assert result.status == "frontier_appended"
    assert result.frontier_urls == [found]
    assert searcher.queries == ["example college NAAC grade"]
    assert planner.states[-1]["search_results"] == [found]


def test_unavailable_search_propagates_instead_of_becoming_an_empty_query() -> None:
    planner = ScriptedPlanner([AgentDecision(action="search", query="anything")])
    searcher = FakeSearcher(error=GapfillUnavailable("search unavailable: refused"))
    with pytest.raises(GapfillUnavailable):
        _agent(planner, searcher=searcher).run(_gap())


def test_page_slice_is_bounded_and_centred_on_the_field() -> None:
    url = "https://example.ac.in/long"
    body = "filler " * 5000 + "the NAAC grade is A+ " + "tail " * 5000
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=url),
            AgentDecision(action="candidate", url=url),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    fetcher = FakeFetcher({url: _page(url, f"<html><body>{body}</body></html>")})
    result = _agent(planner, fetcher=fetcher, config=_config(max_text_chars=400)).run(_gap())

    step = result.steps[0]
    assert 0 < len(step.text_slice) <= 400
    assert "NAAC grade is A+" in step.text_slice
    assert len(step.text_slice) < step.text_chars


def test_multiple_candidates_are_kept_and_bounded() -> None:
    urls = [f"https://example.ac.in/doc-{index}.pdf" for index in range(4)]
    planner = ScriptedPlanner([AgentDecision(action="candidate", url=url) for url in urls])
    result = _agent(
        planner,
        config=_config(max_steps_per_gap=8, max_frontier_appends_per_gap=2),
    ).run(_gap())

    assert result.status == "frontier_appended"
    assert result.frontier_urls == urls[:2]
    assert result.reason == "frontier_budget_exhausted"


def test_no_value_channel_on_the_result_type() -> None:
    names = {item.name for item in fields(GapResult)}
    assert "value" not in names
    assert {"frontier_urls", "reextract"} <= names
