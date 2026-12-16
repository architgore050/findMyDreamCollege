"""Gap-fill stage: bounded loop -> frontier/re-extraction, artifacts, policy."""

from __future__ import annotations

import json
from pathlib import Path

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
    def __init__(self, *, queued_now: bool = True, status: str | None = None) -> None:
        self.created = []
        self.queued_now = queued_now
        self.status = status or ("pending" if queued_now else "consumed")
        self.attempts = 0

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
        )


class FakeFrontier:
    def __init__(self) -> None:
        self.enqueued: list[tuple[str, int]] = []

    def enqueue(self, url: str, *, priority: int = 0) -> str:
        self.enqueued.append((url, priority))
        return url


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
    search_endpoint: dict[str, str] | None = None,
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
        search_endpoint=search_endpoint,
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
    requests = FakeRequests(queued_now=False, status="failed")
    stage, _, _ = _stage(tmp_path, planner, context, requests=requests)

    summary = stage.run()

    assert summary.reextract_requests == 0
    assert summary.reextract_not_queued == 1
    assert summary.reextract_failed == 1
    # An exhausted request can never queue again: it is not effective work.
    assert summary.gaps_processed == 0
    outcome = summary.outcomes[0]
    assert outcome["request_status"] == "failed"
    payload = json.loads((tmp_path / "gapfill" / "summary.json").read_text())
    assert payload["counts"]["reextract_failed"] == 1
    assert payload["counts"]["gaps_processed"] == 0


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
