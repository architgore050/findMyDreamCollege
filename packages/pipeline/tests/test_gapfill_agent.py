"""Bounded gap-fill agent loop (offline fakes; no network, no model, no DB)."""

from __future__ import annotations

import importlib.util
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from fmd.fetch.types import FetchResult
from fmd.gapfill.agent import GapFillAgent
from fmd.gapfill.config import GapfillBudgets, GapfillConfig, GapfillPolicy
from fmd.gapfill.targeting import anchor_query, has_field_shape
from fmd.gapfill.types import (
    AgentDecision,
    Gap,
    GapfillUnavailable,
    GapResult,
)

FIXTURES = Path(__file__).parent / "fixtures" / "extract"
PDF = FIXTURES / "placement_report.pdf"
HAS_PDFTEXT = importlib.util.find_spec("pdftext") is not None


def _body(url: str, body: bytes, content_type: str) -> FetchResult:
    return FetchResult(
        url=url,
        final_url=url,
        status=200,
        headers={"content-type": content_type},
        body=body,
        fetcher_tier="httpx",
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
    planner = ScriptedPlanner([])
    result = _agent(planner).run(
        _gap(),
        context_text="... certificate ... the NAAC grade is A+ ... ",
        context_hint="section 'Certificate', page 2",
        held_urls=frozenset({held}),
    )

    assert result.status == "reextract_requested"
    assert result.reason == "answer_in_held_document"
    assert result.frontier_urls == []
    # The deterministic pre-check never spends a planner step.
    assert planner.states == []
    assert result.steps[0].action == "reextract"
    request = result.reextract
    assert request is not None
    assert request.snapshot_id == 11
    assert request.field == "naac_grade"
    assert "naac grade" in request.question
    assert request.hint == "section 'Certificate', page 2"
    # Invariant: a re-extraction request has no value channel at all.
    assert "value" not in _keys(request.as_dict())


def test_candidate_on_held_url_from_planner_emits_reextract() -> None:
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
    result = _agent(planner).run(_gap(), held_urls=frozenset({held}))

    assert result.status == "reextract_requested"
    assert result.reason == "answer_in_held_document"
    request = result.reextract
    assert request is not None
    assert request.question.startswith("Which NAAC grade")
    assert request.hint == "section 'Certificate', page 2"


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


def test_out_of_domain_candidate_is_a_hard_negative_not_a_stop() -> None:
    """The gap keeps going after one off-domain proposal (live run #4)."""
    off_domain = "https://elsewhere.example.net/naac.pdf"
    on_domain = "https://example.ac.in/naac-grade.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="candidate", url=off_domain),
            AgentDecision(action="candidate", url=on_domain),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    result = _agent(planner).run(_gap())

    assert result.status == "frontier_appended"
    assert result.frontier_urls == [on_domain]
    rejected = result.steps[0]
    assert rejected.consumed is False
    assert rejected.reason == "out_of_domain"
    view = planner.states[-1]
    assert view["allowed_domain"] == "example.ac.in"
    assert any(
        f"{off_domain} is OFF-DOMAIN - stay on example.ac.in" in line
        for line in view["hard_negatives"]
    )


def test_out_of_domain_fetch_is_never_fetched_and_does_not_end_the_gap() -> None:
    off_domain = "https://elsewhere.example.net/naac.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=off_domain),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    fetcher = FakeFetcher()
    result = _agent(planner, fetcher=fetcher).run(_gap())

    assert fetcher.urls == []
    assert result.reason == "done"
    assert result.steps[0].consumed is False
    assert result.steps[0].reason == "out_of_domain"


def test_repeated_off_domain_proposals_stall_instead_of_burning_the_budget() -> None:
    planner = ScriptedPlanner(
        [
            AgentDecision(action="candidate", url=f"https://elsewhere.example.net/{index}.pdf")
            for index in range(6)
        ]
    )
    result = _agent(planner, config=_config(max_observations_per_gap=8)).run(_gap())

    assert result.status == "stopped"
    assert result.reason == "planner_stalled"
    rejected = [step for step in result.steps if not step.consumed]
    assert len(rejected) == 3  # the configured consecutive cap
    assert {step.reason for step in rejected} == {"out_of_domain"}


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


# ------------------------------------------------------- budget (dedupe first)


def test_duplicate_candidate_does_not_consume_a_step() -> None:
    first = "https://example.ac.in/doc-1.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="candidate", url=first),
            AgentDecision(action="candidate", url=first),
        ]
    )
    result = _agent(planner, config=_config(max_steps_per_gap=3)).run(_gap())

    assert result.frontier_urls == [first]
    assert result.steps_used == 1  # the append; the repeat is free
    duplicates = [step for step in result.steps if not step.consumed]
    assert len(duplicates) == 1
    assert duplicates[0].reason == "duplicate_candidate"


def test_duplicate_search_query_does_not_consume_a_step() -> None:
    query = "ADTU MLT duration"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query=query),
            AgentDecision(action="search", query="  adtu   mlt duration "),
        ]
    )
    searcher = FakeSearcher({query: ["https://example.ac.in/found.pdf"]})
    result = _agent(planner, searcher=searcher, config=_config(max_steps_per_gap=3)).run(_gap())

    assert searcher.queries == [query]
    assert result.steps_used == 1
    assert [step.reason for step in result.steps if not step.consumed] == ["duplicate_query"]


def test_duplicate_fetch_does_not_refetch_or_consume_a_step() -> None:
    url = "https://example.ac.in/page"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=url),
            AgentDecision(action="fetch", url=f"{url}#section"),
        ]
    )
    fetcher = FakeFetcher({url: _page(url, "<html><body>text</body></html>")})
    result = _agent(planner, fetcher=fetcher, config=_config(max_steps_per_gap=2)).run(_gap())

    assert fetcher.urls == [url]
    assert result.steps_used == 1
    assert [step.reason for step in result.steps if not step.consumed] == ["duplicate_fetch"]


def test_observation_budget_bounds_repeats() -> None:
    planner = ScriptedPlanner(
        [
            AgentDecision(action="candidate", url=f"https://elsewhere.example.net/{index}.pdf")
            for index in range(5)
        ]
    )
    result = _agent(planner, config=_config(max_steps_per_gap=4, max_observations_per_gap=2)).run(
        _gap()
    )

    assert result.status == "stopped"
    assert result.reason == "observation_budget_exhausted"
    assert result.steps_used == 0
    assert len([step for step in result.steps if not step.consumed]) == 2


def test_consecutive_duplicates_stall_the_planner_instead_of_burning_the_budget() -> None:
    """A planner that ignores the duplicate feedback is stopped explicitly."""
    url = "https://example.ac.in/page"
    planner = ScriptedPlanner([AgentDecision(action="fetch", url=url) for _ in range(6)])
    fetcher = FakeFetcher({url: _page(url, "<html><body>text</body></html>")})

    result = _agent(planner, fetcher=fetcher, config=_config(max_observations_per_gap=8)).run(
        _gap()
    )

    assert result.status == "stopped"
    assert result.reason == "planner_stalled"
    assert fetcher.urls == [url]  # the URL is fetched once, never again
    duplicates = [step for step in result.steps if not step.consumed]
    assert len(duplicates) == 1  # one repeat on unchanged state, then the gap ends
    assert {step.reason for step in duplicates} == {"duplicate_fetch"}
    assert len(planner.states) == 2  # no second planning round on unchanged state


def test_duplicate_decision_stops_without_a_second_planner_call() -> None:
    """A rejection that adds no new state is terminal: no further LLM call."""
    query = "ADTU MLT duration"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query=query),
            AgentDecision(action="search", query=query),
        ]
    )
    result = _agent(planner, searcher=FakeSearcher({query: ["https://example.ac.in/a.pdf"]})).run(
        _gap()
    )

    assert result.status == "stopped"
    assert result.reason == "planner_stalled"
    assert len(planner.states) == 2  # accepted call + one rejected call


def test_planner_state_carries_duplicates_as_hard_negatives() -> None:
    query = "Example College NAAC grade"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query=query),
            AgentDecision(action="search", query="  example college   naac grade "),
        ]
    )
    searcher = FakeSearcher({query: ["https://example.ac.in/naac.pdf"]})
    result = _agent(planner, searcher=searcher).run(_gap())

    assert result.reason == "planner_stalled"
    view = planner.states[-1]
    assert any(f'already searched "{query}"' in line for line in view["hard_negatives"])


def test_empty_search_is_an_explicit_outcome_and_the_next_query_differs() -> None:
    """One empty search must not end the gap: it is recorded and reformulated."""
    empty = "no such document query"
    anchor = anchor_query(
        programme=None, field="naac grade", institution="Example College of Allied Health"
    )
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query=empty),
            AgentDecision(action="search", query=empty),  # ignored repeat
            AgentDecision(action="stop", reason="done"),
        ]
    )
    searcher = FakeSearcher({anchor: ["https://example.ac.in/naac.pdf"]})
    result = _agent(planner, searcher=searcher).run(_gap())

    # The identical query is never sent twice; the anchored variant is.
    assert searcher.queries == [empty, anchor]
    assert result.reason == "done"
    first = result.steps[0]
    assert first.reason == "no_results" and first.results == []
    # The planner saw the zero result as an explicit hard negative.
    assert any(
        f'your search "{empty}" returned ZERO results' in line
        for line in planner.states[1]["hard_negatives"]
    )
    reformulated = result.steps[2]
    assert reformulated.consumed
    assert reformulated.query == anchor
    assert reformulated.decision["reason"] == "reformulated_after_empty_results"


def test_identical_query_is_never_re_sent() -> None:
    """The reformulation ladder is finite and every issued query is distinct."""
    empty = "no such document query"
    planner = ScriptedPlanner([AgentDecision(action="search", query=empty) for _ in range(8)])
    searcher = FakeSearcher()
    result = _agent(planner, searcher=searcher).run(_gap())

    assert searcher.queries[0] == empty
    assert len(searcher.queries) == len(set(searcher.queries))
    # anchor, then anchor + site:<domain>: the ladder is spent, so the gap
    # stops instead of looping on one query.
    assert len(searcher.queries) == 3
    assert result.status == "stopped"
    assert result.reason == "planner_stalled"


# ----------------------------------------------------------------------- PDFs


@pytest.mark.skipif(not HAS_PDFTEXT, reason="pdftext is not installed; run `uv sync --all-extras`")
def test_pdf_fetch_is_read_through_the_t0_text_layer() -> None:
    url = "https://example.ac.in/naac.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=url),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    fetcher = FakeFetcher({url: _body(url, PDF.read_bytes(), "application/pdf")})
    result = _agent(planner, fetcher=fetcher).run(_gap())

    step = result.steps[0]
    assert step.text_chars > 0
    assert step.reason is None
    assert planner.states[-1]["last_page_slice"]


def test_unreadable_pdf_is_forbidden_after_the_first_fetch() -> None:
    url = "https://example.ac.in/broken.pdf"
    planner = ScriptedPlanner([AgentDecision(action="fetch", url=url) for _ in range(6)])
    fetcher = FakeFetcher({url: _body(url, b"not a pdf", "application/pdf")})

    result = _agent(planner, fetcher=fetcher).run(_gap())

    assert result.reason == "planner_stalled"
    assert fetcher.urls == [url]  # forbidden means never fetched again
    repeats = [step for step in result.steps if not step.consumed]
    assert repeats and all((step.reason or "").startswith("forbidden_fetch:") for step in repeats)
    assert any("UNREADABLE" in line for line in planner.states[-1]["hard_negatives"])


# ---------------------------------------------------------------- reextraction


def test_planner_can_request_reextract() -> None:
    planner = ScriptedPlanner(
        [
            AgentDecision(
                action="reextract",
                question="Which page prints the duration?",
                hint="page 3",
                reason="held_document",
            )
        ]
    )
    result = _agent(planner).run(_gap())

    assert result.status == "reextract_requested"
    assert result.reason == "held_document"
    assert result.reextract is not None
    assert result.reextract.question == "Which page prints the duration?"
    assert result.reextract.hint == "page 3"


def test_candidate_on_other_held_document_queues_instead_of_reextracting() -> None:
    """Only the gap's own document may be re-extracted; another held URL is queued."""
    origin = "https://example.ac.in/naac.pdf"
    other = "https://example.ac.in/aishe.pdf"
    planner = ScriptedPlanner(
        [AgentDecision(action="candidate", url=other), AgentDecision(action="stop", reason="done")]
    )

    result = _agent(planner).run(_gap(url=origin), held_urls=frozenset({origin, other}))

    assert result.status == "frontier_appended"
    assert result.reason == "done"
    assert result.reextract is None
    assert result.frontier_urls == [other]
    assert result.steps[0].reason == "held_document_not_origin"


def test_reextract_after_fetching_another_page_is_retargeted_to_it() -> None:
    """The live NAAC gap re-read the origin minutes after fetching the NAAC page."""
    origin = "https://example.ac.in/naac.pdf"
    fetched = "https://example.ac.in/naac-2024"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=fetched),
            AgentDecision(action="reextract", question="Which grade is printed?"),
        ]
    )
    fetcher = FakeFetcher({fetched: _page(fetched, "<html>NAAC grade A+</html>")})

    result = _agent(planner, fetcher=fetcher).run(_gap(url=origin), held_urls=frozenset({origin}))

    assert result.status == "frontier_appended"
    assert result.reason == "frontier_appended_from_fetched_page"
    assert result.reextract is None
    assert result.frontier_urls == [fetched]


def test_reextract_after_refetching_the_origin_document_is_allowed() -> None:
    origin = "https://example.ac.in/naac.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=origin),
            AgentDecision(action="reextract", question="Which grade is printed?"),
        ]
    )
    fetcher = FakeFetcher({origin: _page(origin, "<html>NAAC grade A+</html>")})

    result = _agent(planner, fetcher=fetcher).run(_gap(url=origin), held_urls=frozenset({origin}))

    assert result.status == "reextract_requested"
    assert result.reextract is not None


def test_reextract_budget_zero_refuses_the_action() -> None:
    planner = ScriptedPlanner([AgentDecision(action="reextract", question="where?")])
    result = _agent(planner, config=_config(max_reextract_requests_per_gap=0)).run(_gap())

    assert result.status == "stopped"
    assert result.reason == "reextract_budget_exhausted"


def test_held_document_family_mismatch_does_not_reextract() -> None:
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="done")])
    gap = _gap(family="curriculum")  # naac_grade lives in the accreditation schema
    result = _agent(planner).run(
        gap, context_text="the NAAC grade is A+", held_urls=frozenset({gap.url})
    )

    assert result.status == "stopped"
    assert result.reextract is None
    assert planner.states  # the planner was consulted


def test_held_document_without_field_words_does_not_reextract() -> None:
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="done")])
    gap = _gap()
    result = _agent(planner).run(
        gap, context_text="unrelated page text", held_urls=frozenset({gap.url})
    )

    assert result.reextract is None
    assert planner.states


# ------------------------------------------------------- terminal abstain reasons


def _terminal_config() -> GapfillConfig:
    return GapfillConfig(
        version="1",
        budgets=GapfillBudgets(),
        policy=GapfillPolicy(skip_reason_codes=["not_requested", "not_in_source"]),
    )


def test_terminal_reason_is_refused_by_the_held_document_precheck() -> None:
    """A field the extractor settled is never re-read, even with a held doc."""
    gap = _gap(reason_code="not_in_source")
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="done")])
    result = _agent(planner, config=_terminal_config()).run(
        gap,
        context_text="... the NAAC grade is A+ ...",
        held_urls=frozenset({gap.url}),
    )

    assert result.reextract is None
    assert result.reason == "done"
    # The gap is not ended outright: the search path is still consulted.
    assert planner.states


@pytest.mark.parametrize(
    "decision",
    [
        AgentDecision(action="candidate", url="https://example.ac.in/naac.pdf"),
        AgentDecision(action="reextract", question="Which NAAC grade is printed?"),
    ],
)
def test_terminal_reason_refuses_every_planner_reextract_path(decision: AgentDecision) -> None:
    gap = _gap(reason_code="not_requested")
    planner = ScriptedPlanner([decision])
    result = _agent(planner, config=_terminal_config()).run(gap, held_urls=frozenset({gap.url}))

    assert result.reextract is None
    assert result.reason == "terminal_reason_no_reextract"
    assert result.steps[-1].consumed is True


def test_non_terminal_reason_still_reextracts_from_the_held_document() -> None:
    gap = _gap(reason_code="not_visible")
    planner = ScriptedPlanner([])
    result = _agent(planner, config=_terminal_config()).run(
        gap,
        context_text="... the NAAC grade is A+ ...",
        held_urls=frozenset({gap.url}),
    )

    assert result.status == "reextract_requested"
    assert result.reextract is not None


def test_terminal_reason_still_searches_the_web_for_the_field() -> None:
    """not_in_source is terminal for the held document, not for gap-fill."""
    found = "https://example.ac.in/naac-2024.pdf"
    gap = _gap(reason_code="not_in_source")
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query="Example College NAAC grade"),
            AgentDecision(action="candidate", url=found),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    searcher = FakeSearcher({"Example College NAAC grade": [found]})
    result = _agent(planner, searcher=searcher, config=_terminal_config()).run(gap)

    assert searcher.queries == ["Example College NAAC grade"]
    assert result.frontier_urls == [found]
    assert result.reextract is None


# -------------------------------------------------------------------- targeting


def test_query_anchor_is_programme_field_institution() -> None:
    assert (
        anchor_query(
            programme="B.Sc. Medical Laboratory Technology",
            field="duration months",
            institution="ADTU",
        )
        == "B.Sc. Medical Laboratory Technology duration months ADTU"
    )


def test_planner_view_carries_anchor_registry_description_and_family() -> None:
    class Rule:
        label = "Programme duration (months)"
        predicate = "curriculum.duration_months"
        description = "The programme's total duration printed in months."

    class Predicates:
        def resolve(self, predicate):
            return Rule()

    gap = _gap(
        entity_name="ADTU",
        field="duration_months",
        predicate="curriculum.duration_months",
        family="curriculum",
        document_kind="syllabus",
    )
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="done")])
    agent = GapFillAgent(
        planner=planner,
        searcher=FakeSearcher(),
        fetcher=FakeFetcher(),
        config=_config(),
        programme="B.Sc. Medical Laboratory Technology",
        predicates=Predicates(),
    )
    agent.run(gap, context_text="")

    view = planner.states[0]
    assert view["query_anchor"] == (
        "B.Sc. Medical Laboratory Technology Programme duration (months) ADTU"
    )
    assert view["field_description"] == Rule.description
    assert view["family"] == "curriculum"
    assert view["programme"] == "B.Sc. Medical Laboratory Technology"


def test_an_ambiguous_amount_gap_requests_a_focused_reextraction() -> None:
    """A rejected amount is not terminal: the held document earns a focused retry."""
    gap = _gap(
        family="fee_structure",
        field="tuition_amount",
        predicate="fee.tuition",
        outcome="ambiguous",
        reason_code=None,
        reason_text="quote matches more than one normalised occurrence",
        window=3,
    )
    planner = ScriptedPlanner([])

    result = _agent(planner).run(
        gap,
        context_text="Course Fee Rs. 35000/- is printed once per batch; the fee table repeats.",
        context_hint="window 3",
        held_urls=frozenset({"https://example.ac.in/naac.pdf"}),
    )

    assert result.status == "reextract_requested"
    assert result.reason == "answer_in_held_document"
    assert result.reextract is not None
    assert result.reextract.field == "tuition_amount"
    assert result.reextract.predicate == "fee.tuition"
    # The deterministic pre-check never spends a planner step.
    assert planner.states == []


def test_keyword_without_value_shape_takes_search_path_not_reextract() -> None:
    # CR-67: a bare keyword mention (heading/TOC) with no value near it must
    # not consume the re-extraction budget; the planner/search path runs.
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="done")])
    gap = _gap()
    result = _agent(planner).run(
        gap,
        context_text="Fee Structure NAAC grade Accreditation chapter list",
        held_urls=frozenset({gap.url}),
    )

    assert result.reextract is None
    assert result.status == "stopped"
    assert planner.states  # planner consulted (search path), budget unconsumed


def test_has_field_shape_rejects_table_of_contents_page_numbers() -> None:
    # W2-C fixback: a bare number near a keyword is not a value shape when it
    # is a TOC page number separated by dot leaders.
    assert has_field_shape("Contents: 1. Fee Structure .... 12", "fee_structure", None) is False
    # A bare number the keyword directly labels on the same line is a value.
    assert has_field_shape("Total Seats: 100", "total_seats", None) is True
    # Currency shapes stay strong regardless of the bare-number rule.
    assert has_field_shape("Fee: Rs 50,000", "fee", None) is True
