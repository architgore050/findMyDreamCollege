"""Gap-fill stage: bounded loop -> frontier/re-extraction, artifacts, policy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from test_gapfill_agent import (
    FakeFetcher,
    FakeSearcher,
    ScriptedPlanner,
    _config,
    _gap,
    _page,
)

from fmd.gapfill.agent import GapFillAgent
from fmd.gapfill.artifacts import GapArtifactWriter
from fmd.gapfill.config import GapfillConfig
from fmd.gapfill.stage import GapfillStage
from fmd.gapfill.types import AgentDecision, Gap, GapfillUnavailable
from fmd.orchestrate.gpu_phases import ServerControlError


class FakeGapContext:
    def __init__(
        self,
        gaps: list[Gap],
        *,
        contexts: dict[str, tuple[str, str | None]] | None = None,
        held: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self.gaps = gaps
        self.contexts = contexts or {}
        self.held = held or {}
        self.listed_with: int | None = None

    def list_gaps(self, limit, config):
        self.listed_with = limit
        return self.gaps[:limit]

    def context_for(self, gap):
        return self.contexts.get(gap.gap_id, ("context text", "page 1"))

    def held_urls(self, gap):
        return self.held.get(gap.gap_id, frozenset())


class FakeRequests:
    def __init__(
        self,
        *,
        queued_now: bool = True,
        status: str | None = None,
        failure_reason: str | None = None,
        attempts: int = 0,
    ) -> None:
        self.created = []
        self.queued_now = queued_now
        self.status = status or ("pending" if queued_now else "consumed")
        self.attempts = attempts
        self.failure_reason = (
            failure_reason
            if failure_reason is not None
            else ("field_exhausted" if self.status == "failed" else None)
        )

    def create(self, request, *, max_attempts: int = 1):
        from types import SimpleNamespace

        self.created.append(request)
        if self.queued_now:
            self.attempts += 1
        return SimpleNamespace(
            id=len(self.created),
            status=self.status,
            attempts=self.attempts,
            queued_now=self.queued_now,
            failure_reason=self.failure_reason,
        )


class FakeFrontier:
    def __init__(self) -> None:
        self.enqueued: list[tuple[str, int]] = []

    def enqueue(self, url: str, *, priority: int = 0) -> str:
        self.enqueued.append((url, priority))
        return url


class FakeCooldowns:
    """Records the stalled gaps the stage parks."""

    def __init__(self) -> None:
        self.stalls: list[tuple[str, str]] = []

    def record_stall(self, gap: Gap, *, reason: str) -> None:
        self.stalls.append((gap.gap_id, reason))


class FakeServerPhase:
    """Records the text-model lifecycle; can fail to start."""

    def __init__(self, events: list[str], *, error: Exception | None = None) -> None:
        self.events = events
        self.error = error

    def __enter__(self):
        self.events.append("server.start")
        if self.error is not None:
            raise self.error
        return self

    def __exit__(self, *_exc_info) -> bool:
        self.events.append("server.stop")
        return False


class EventPlanner(ScriptedPlanner):
    """A planner that records when the model is actually called."""

    def __init__(self, decisions, events: list[str]) -> None:
        super().__init__(decisions)
        self.events = events

    def plan(self, state):
        self.events.append("llm")
        return super().plan(state)


def _stage(
    tmp_path: Path,
    planner: ScriptedPlanner,
    gaps: FakeGapContext,
    *,
    searcher: FakeSearcher | None = None,
    fetcher: FakeFetcher | None = None,
    config: GapfillConfig | None = None,
    requests: FakeRequests | None = None,
    frontier: FakeFrontier | None = None,
    cooldowns: FakeCooldowns | None = None,
    search_endpoint: dict[str, str] | None = None,
    server_phase: Any | None = None,
    request_census: Any | None = None,
    cooldown_census: Any | None = None,
) -> tuple[GapfillStage, FakeRequests, FakeFrontier]:
    requests = requests if requests is not None else FakeRequests()
    frontier = frontier if frontier is not None else FakeFrontier()
    agent = GapFillAgent(
        planner=planner,
        searcher=searcher or FakeSearcher(),
        fetcher=fetcher or FakeFetcher(),
        config=config or _config(),
    )
    stage = GapfillStage(
        gaps=gaps,
        agent=agent,
        config=config or _config(),
        artifacts=GapArtifactWriter(tmp_path / "gapfill"),
        requests=requests,
        frontier=frontier,
        cooldowns=cooldowns,
        search_endpoint=search_endpoint,
        server_phase=server_phase,
        request_census=request_census,
        cooldown_census=cooldown_census,
    )
    return stage, requests, frontier


def test_stage_applies_outputs_and_writes_artifacts(tmp_path) -> None:
    gap = _gap()
    held = gap.url
    context = FakeGapContext([gap], held={gap.gap_id: frozenset({held})})
    planner = ScriptedPlanner(
        [AgentDecision(action="candidate", url=held, question="Where is the grade?", hint="p2")]
    )
    stage, requests, frontier = _stage(tmp_path, planner, context)

    summary = stage.run()

    assert summary.gaps_seen == 1
    assert summary.gaps_processed == 1
    assert summary.reextract_requests == 1
    assert summary.frontier_appended == 0
    assert not summary.failed
    assert len(requests.created) == 1
    assert requests.created[0].field == gap.field
    assert frontier.enqueued == []
    artifact = Path(summary.outcomes[0]["artifact"])
    assert artifact.is_file()
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["status"] == "reextract_requested"
    assert payload["request_id"] == 1
    assert payload["steps"][0]["decision"]["action"] == "candidate"
    summary_payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert summary_payload["counts"]["reextract_requests"] == 1


def test_consumed_reextract_is_reported_but_never_counted_as_queued(tmp_path) -> None:
    """A terminal row returned by the sink is not pending work.

    The live defect: a second gap-fill run over the same abstention got the
    already-consumed row back and still reported ``reextract_requests: 1``.
    The record is kept for traceability, the count is not.
    """
    gap = _gap()
    context = FakeGapContext([gap], held={gap.gap_id: frozenset({gap.url})})
    planner = ScriptedPlanner([AgentDecision(action="candidate", url=gap.url)])
    requests = FakeRequests(queued_now=False, status="consumed")
    stage, _, _ = _stage(tmp_path, planner, context, requests=requests)

    summary = stage.run()

    assert summary.reextract_requests == 0
    assert summary.reextract_not_queued == 1
    outcome = summary.outcomes[0]
    assert outcome["request_id"] == 1
    assert outcome["request_status"] == "consumed"
    assert outcome["reextract_queued"] is False
    # Nothing was queued: the gap is an outcome, not effective work.
    assert summary.gaps_processed == 0
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["reextract_requests"] == 0
    assert payload["counts"]["reextract_not_queued"] == 1


def test_exhausted_request_is_counted_as_failed_not_as_pending_work(tmp_path) -> None:
    """A row settled terminally by the sink is an outcome, not queued work."""
    gap = _gap()
    context = FakeGapContext([gap], held={gap.gap_id: frozenset({gap.url})})
    planner = ScriptedPlanner([AgentDecision(action="candidate", url=gap.url)])
    # attempts at the bound (max_attempts_per_field=2): terminally failed.
    requests = FakeRequests(queued_now=False, status="failed", attempts=2)
    stage, _, _ = _stage(tmp_path, planner, context, requests=requests)

    summary = stage.run()

    assert summary.reextract_requests == 0
    assert summary.reextract_not_queued == 1
    assert summary.reextract_failed == 1
    assert summary.reextract_retryable == 0
    # An exhausted request can never queue again: it is not effective work.
    assert summary.gaps_processed == 0
    outcome = summary.outcomes[0]
    assert outcome["request_status"] == "failed"
    assert summary.reextract_failures_by_reason == {"field_exhausted": 1}
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["reextract_failed"] == 1
    assert payload["reextract_failures_by_reason"] == {"field_exhausted": 1}
    assert payload["counts"]["gaps_processed"] == 0


def test_summary_accumulates_across_cycles(tmp_path) -> None:
    """A drain repeats the chain in one run dir: the summary must not reset."""
    gap = _gap()
    planner = ScriptedPlanner(
        [
            AgentDecision(action="stop", reason="first"),
            AgentDecision(action="stop", reason="second"),
        ]
    )
    stage, _, _ = _stage(tmp_path, planner, FakeGapContext([gap]))

    stage.run()
    stage.run()

    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["cycles"] == 2
    assert len(payload["cycle_counts"]) == 2
    assert payload["counts"]["gaps_seen"] == 2
    assert payload["counts"]["stopped"] == 2
    assert payload["stops"] == {"first": 1, "second": 1}
    assert [item["reason"] for item in payload["outcomes"]] == ["first", "second"]
    assert not payload["failed"]


def test_a_dry_run_never_replaces_the_accumulated_summary(tmp_path) -> None:
    """A dry run executes nothing: it must not erase the run's real work."""
    gap = _gap()
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="done")])
    stage, _, _ = _stage(tmp_path, planner, FakeGapContext([gap]))

    stage.run()
    before = (tmp_path / "gapfill" / "summary.json").read_text()
    stage.run(dry_run=True)

    assert (tmp_path / "gapfill" / "summary.json").read_text() == before


def test_request_queue_census_is_recorded_in_the_summary(tmp_path) -> None:
    stage, _, _ = _stage(
        tmp_path,
        ScriptedPlanner([]),
        FakeGapContext([]),
        request_census=lambda: {"failed:field_exhausted": 98, "pending": 1},
    )

    stage.run()

    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["request_queue"] == {"failed:field_exhausted": 98, "pending": 1}


def test_due_cooldown_gap_is_counted_distinctly_and_cumulatively(tmp_path) -> None:
    """A due requeue shows in the cumulative counts, its outcome, and the census."""
    due = _gap(field="due_field", cooldown_due=True)
    normal = _gap(field="normal_field", snapshot_id=99, extraction_id=100)
    planner = ScriptedPlanner(
        [
            AgentDecision(action="stop", reason="first"),
            AgentDecision(action="stop", reason="second"),
            AgentDecision(action="stop", reason="third"),
            AgentDecision(action="stop", reason="fourth"),
        ]
    )
    stage, _, _ = _stage(
        tmp_path,
        planner,
        FakeGapContext([due, normal]),
        cooldown_census=lambda: {"due": 1, "cooling": 2, "exhausted": 3},
    )

    summary = stage.run()

    assert summary.cooldown_due_requeued == 1
    assert summary.gaps_seen == 2
    assert [item["cooldown_due"] for item in summary.outcomes] == [True, False]
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["cooldown_due_requeued"] == 1
    assert payload["cooldown_queue"] == {"due": 1, "cooling": 2, "exhausted": 3}

    # Cumulative across cycles in one run dir: the second cycle adds again.
    stage.run()
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["cooldown_due_requeued"] == 2
    assert payload["cycle_counts"][0]["cooldown_due_requeued"] == 1
    assert payload["cycle_counts"][1]["cooldown_due_requeued"] == 1


def test_normal_gap_is_not_a_due_requeue(tmp_path) -> None:
    gap = _gap()
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="done")])
    stage, _, _ = _stage(tmp_path, planner, FakeGapContext([gap]))

    summary = stage.run()

    assert summary.cooldown_due_requeued == 0
    assert summary.outcomes[0]["cooldown_due"] is False
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["cooldown_due_requeued"] == 0


def test_empty_search_is_counted_in_the_summary(tmp_path) -> None:
    gap = _gap()
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query="nothing here"),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    stage, _, _ = _stage(tmp_path, planner, FakeGapContext([gap]))

    summary = stage.run()

    assert summary.empty_searches == 1
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["empty_searches"] == 1


def test_pending_request_is_not_counted_as_effective_work(tmp_path) -> None:
    """A request already pending is reported but is not new queued work."""
    gap = _gap()
    context = FakeGapContext([gap], held={gap.gap_id: frozenset({gap.url})})
    planner = ScriptedPlanner([AgentDecision(action="candidate", url=gap.url)])
    requests = FakeRequests(queued_now=False, status="pending")
    stage, _, _ = _stage(tmp_path, planner, context, requests=requests)

    summary = stage.run()

    assert summary.reextract_requests == 0
    assert summary.reextract_not_queued == 1
    assert summary.reextract_failed == 0
    assert summary.gaps_processed == 0


def test_stop_without_a_side_effect_is_not_effective_work(tmp_path) -> None:
    gap = _gap()
    planner = ScriptedPlanner([AgentDecision(action="stop", reason="nothing_found")])
    stage, requests, frontier = _stage(tmp_path, planner, FakeGapContext([gap]))

    summary = stage.run()

    assert summary.stops == {"nothing_found": 1}
    assert summary.gaps_processed == 0
    assert requests.created == [] and frontier.enqueued == []


def test_stalled_gap_without_output_is_parked_by_the_cooldown_ledger(tmp_path) -> None:
    """A stall that produced nothing must not be re-planned every cycle.

    The drained-run defect: the same 15 gaps stalled on every cycle and spent
    69% of the run's LLM calls. Parking the pair is the durable record that
    stops it; the summary counts it so the waste is visible.
    """
    gap = _gap()
    planner = ScriptedPlanner(
        [
            AgentDecision(action="candidate", url=f"https://elsewhere.example.net/{index}.pdf")
            for index in range(6)
        ]
    )
    cooldowns = FakeCooldowns()
    stage, requests, frontier = _stage(
        tmp_path, planner, FakeGapContext([gap]), cooldowns=cooldowns
    )

    summary = stage.run()

    assert summary.stops == {"planner_stalled": 1}
    assert summary.stalled_cooled == 1
    assert cooldowns.stalls == [(gap.gap_id, "planner_stalled")]
    assert requests.created == [] and frontier.enqueued == []
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["stalled_cooled"] == 1


def test_stall_with_durable_output_is_not_parked(tmp_path) -> None:
    """A stall that appended a frontier URL did real work: its lead must stay chaseable."""
    gap = _gap()
    url = "https://example.ac.in/naac-certificate.pdf"
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=url),
            AgentDecision(action="candidate", url=url),
            AgentDecision(action="fetch", url=url),
        ]
    )
    fetcher = FakeFetcher({url: _page(url, "<html><body>NAAC grade A+</body></html>")})
    cooldowns = FakeCooldowns()
    stage, _, frontier = _stage(
        tmp_path, planner, FakeGapContext([gap]), fetcher=fetcher, cooldowns=cooldowns
    )

    summary = stage.run()

    # The planner stalled, but a frontier URL was queued: real durable work.
    assert summary.outcomes[0]["status"] == "frontier_appended"
    assert summary.outcomes[0]["reason"] == "planner_stalled"
    assert frontier.enqueued == [(url, 10)]
    assert summary.stalled_cooled == 0
    assert cooldowns.stalls == []


def test_new_url_is_queued_on_frontier_with_registry_priority(tmp_path) -> None:
    gap = _gap()
    new_url = "https://example.ac.in/naac-certificate.pdf"
    context = FakeGapContext([gap])
    planner = ScriptedPlanner(
        [
            AgentDecision(action="fetch", url=new_url),
            AgentDecision(action="candidate", url=new_url),
            AgentDecision(action="stop", reason="done"),
        ]
    )
    fetcher = FakeFetcher({new_url: _page(new_url, "<html><body>NAAC grade A+</body></html>")})
    stage, requests, frontier = _stage(tmp_path, planner, context, fetcher=fetcher)

    summary = stage.run()

    assert requests.created == []
    assert frontier.enqueued == [(new_url, 10)]
    assert summary.frontier_appended == 1
    assert summary.gaps_processed == 1
    assert summary.outcomes[0]["frontier_refs"] == [new_url]


def test_no_gaps_is_an_empty_success(tmp_path) -> None:
    planner = ScriptedPlanner([])
    stage, requests, frontier = _stage(tmp_path, planner, FakeGapContext([]))

    summary = stage.run()

    assert summary.gaps_seen == 0
    assert summary.gaps_processed == 0
    assert not summary.failed
    assert requests.created == [] and frontier.enqueued == []
    assert planner.states == []


def test_limit_can_only_lower_the_registry_cap(tmp_path) -> None:
    gaps = [_gap(field=f"field_{index}") for index in range(5)]
    context = FakeGapContext(gaps)
    stage, _, _ = _stage(
        tmp_path,
        ScriptedPlanner([]),
        context,
        config=_config(max_gaps_per_run=2),
    )

    stage.run(limit=99, dry_run=True)
    assert context.listed_with == 2

    stage.run(limit=1, dry_run=True)
    assert context.listed_with == 1


def test_unavailable_fail_policy_marks_the_run_failed_and_stops(tmp_path) -> None:
    gaps = [_gap(field="a"), _gap(field="b")]
    context = FakeGapContext(gaps)
    planner = ScriptedPlanner(
        [AgentDecision(action="search", query="one"), AgentDecision(action="search", query="two")]
    )
    searcher = FakeSearcher(error=GapfillUnavailable("search unavailable"))
    stage, _, _ = _stage(tmp_path, planner, context, searcher=searcher)

    summary = stage.run()

    assert summary.failed
    assert summary.failures[0]["reason"] == "search unavailable"
    assert summary.gaps_processed == 0
    assert summary.stops == {"unavailable:search unavailable": 1}
    assert len(summary.outcomes) == 1


def test_unavailable_skip_policy_records_and_continues(tmp_path) -> None:
    first, second = _gap(field="a"), _gap(field="b")
    held = second.url
    context = FakeGapContext([first, second], held={second.gap_id: frozenset({held})})
    planner = ScriptedPlanner(
        [
            AgentDecision(action="search", query="one"),
            AgentDecision(action="candidate", url=held),
        ]
    )
    searcher = _FailOnce(FakeSearcher())
    config = _config()
    config = config.model_copy(
        update={"policy": config.policy.model_copy(update={"on_unavailable": "skip"})}
    )
    stage, requests, _ = _stage(tmp_path, planner, context, searcher=searcher, config=config)

    summary = stage.run()

    assert not summary.failed
    assert summary.skipped_unavailable == 1
    assert summary.gaps_processed == 1
    assert len(requests.created) == 1


class _FailOnce(FakeSearcher):
    def __init__(self, inner: FakeSearcher) -> None:
        super().__init__()
        self.inner = inner
        self.calls = 0

    def search(self, query: str) -> list[str]:
        self.calls += 1
        if self.calls == 1:
            raise GapfillUnavailable("search unavailable")
        return self.inner.search(query)


def test_dry_run_executes_nothing(tmp_path) -> None:
    gaps = [_gap(field="a"), _gap(field="b")]
    context = FakeGapContext(gaps)
    planner = ScriptedPlanner([])
    stage, requests, frontier = _stage(tmp_path, planner, context)

    summary = stage.run(dry_run=True)

    assert summary.dry_run
    assert summary.gaps_seen == 2
    assert [item["status"] for item in summary.outcomes] == ["planned", "planned"]
    assert planner.states == []
    assert requests.created == [] and frontier.enqueued == []
    assert (tmp_path / "gapfill" / "summary.json").is_file()


def test_search_endpoint_is_recorded_in_the_summary(tmp_path) -> None:
    stage, _, _ = _stage(
        tmp_path,
        ScriptedPlanner([]),
        FakeGapContext([]),
        search_endpoint={"base_url": "http://127.0.0.1:8888", "source": "compose"},
    )

    stage.run()

    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["search_endpoint"] == {
        "base_url": "http://127.0.0.1:8888",
        "source": "compose",
    }


def test_missing_side_effect_sink_is_a_visible_failure(tmp_path) -> None:
    gap = _gap()
    context = FakeGapContext([gap], held={gap.gap_id: frozenset({gap.url})})
    planner = ScriptedPlanner([AgentDecision(action="candidate", url=gap.url)])
    agent = GapFillAgent(
        planner=planner, searcher=FakeSearcher(), fetcher=FakeFetcher(), config=_config()
    )
    stage = GapfillStage(
        gaps=context,
        agent=agent,
        config=_config(),
        artifacts=GapArtifactWriter(tmp_path / "gapfill"),
        requests=None,
        frontier=None,
    )

    summary = stage.run()

    assert summary.failed
    assert summary.failures[0]["code"] == "gapfill.side_effect"


def test_gaps_start_the_model_server_before_the_first_llm_call_and_stop_after(
    tmp_path,
) -> None:
    """The stage owns the server: serving before any planner call, stopped after."""
    events: list[str] = []
    planner = EventPlanner([AgentDecision(action="stop", reason="done")], events)
    stage, _, _ = _stage(
        tmp_path,
        planner,
        FakeGapContext([_gap()]),
        server_phase=lambda: FakeServerPhase(events),
    )

    summary = stage.run()

    assert events == ["server.start", "llm", "server.stop"]
    assert not summary.failed
    assert summary.stops == {"done": 1}


def test_no_gaps_never_start_the_model_server(tmp_path) -> None:
    """No gap work: the model is never needed and the server is never touched."""
    events: list[str] = []
    stage, _, _ = _stage(
        tmp_path,
        ScriptedPlanner([]),
        FakeGapContext([]),
        server_phase=lambda: FakeServerPhase(events),
    )

    summary = stage.run()

    assert events == []
    assert not summary.failed


def test_dry_run_never_starts_the_model_server(tmp_path) -> None:
    events: list[str] = []
    stage, _, _ = _stage(
        tmp_path,
        ScriptedPlanner([]),
        FakeGapContext([_gap()]),
        server_phase=lambda: FakeServerPhase(events),
    )

    summary = stage.run(dry_run=True)

    assert summary.gaps_seen == 1
    assert events == []


def test_server_start_failure_is_recorded_and_the_loop_never_runs(tmp_path) -> None:
    """A server that cannot start fails the stage with its real error chain."""
    events: list[str] = []
    planner = EventPlanner([], events)  # any planner call would fail the script
    error = ServerControlError("server script start exited 1: no GGUF weights")
    stage, _, _ = _stage(
        tmp_path,
        planner,
        FakeGapContext([_gap()]),
        server_phase=lambda: FakeServerPhase(events, error=error),
    )

    summary = stage.run()

    assert summary.failed
    failure = summary.failures[0]
    assert failure["code"] == "gapfill.server"
    assert "ServerControlError" in failure["reason"]
    assert "no GGUF weights" in failure["reason"]
    assert events == ["server.start"]
    assert planner.states == []  # no LLM call without a serving model
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["failed"] is True
    assert payload["failures"][0]["code"] == "gapfill.server"


def test_planner_unavailability_is_recorded_and_the_server_is_stopped(tmp_path) -> None:
    """A stage error keeps its reason and the server is still torn down."""
    events: list[str] = []
    planner = EventPlanner([AgentDecision(action="search", query="naac")], events)
    searcher = FakeSearcher(error=GapfillUnavailable("planner unavailable: connection refused"))
    stage, _, _ = _stage(
        tmp_path,
        planner,
        FakeGapContext([_gap()]),
        searcher=searcher,
        server_phase=lambda: FakeServerPhase(events),
    )

    summary = stage.run()

    assert summary.failed
    assert summary.failures[0]["code"] == "gapfill.unavailable"
    assert "connection refused" in summary.failures[0]["reason"]
    assert events == ["server.start", "llm", "server.stop"]


def test_failed_under_bound_is_retryable_not_terminal(tmp_path) -> None:
    """CR-67 agent level: a failed request with attempts left is counted
    retryable, never as a terminal failure (PG settle is W2-B's seam)."""
    gap = _gap()
    context = FakeGapContext([gap], held={gap.gap_id: frozenset({gap.url})})
    planner = ScriptedPlanner([AgentDecision(action="candidate", url=gap.url)])
    requests = FakeRequests(queued_now=False, status="failed", attempts=1)
    stage, _, _ = _stage(tmp_path, planner, context, requests=requests)

    summary = stage.run()

    assert summary.reextract_retryable == 1
    assert summary.reextract_failed == 0
    outcome = summary.outcomes[0]
    assert outcome["request_status"] == "failed"
    assert outcome["request_retryable"] is True
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["reextract_retryable"] == 1
