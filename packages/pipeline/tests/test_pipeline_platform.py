"""Offline tests for the pipeline orchestration + observability platform.

No real subprocess stage, GPU, model server, crawl or network is started. The
subprocess boundary is a deterministic fake runner; resource probes are
injected; the live view writes into an in-memory stream. The golden NDJSON
fixture asserts exact numbers computed from recorded events.
"""

from __future__ import annotations

import io
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from fmd.cli import main
from fmd.orchestrate.pipeline import (
    MANIFEST_FILENAME,
    RunResult,
    build_plan,
    classify_failure,
    format_plan,
    format_real_work_failures,
    parse_stage_limits,
    real_work_gate_failures,
    run_pipeline,
)
from fmd.orchestrate.pipeline_config import (
    PipelineConfigError,
    build_child_env,
    load_pipeline_config,
)
from fmd.orchestrate.pipeline_events import read_events
from fmd.orchestrate.pipeline_gates import (
    aggregate_stage_records,
    check_cross_stage_requirements,
    check_stage_record,
    run_gates,
)
from fmd.orchestrate.pipeline_insights import (
    PipelineInsightsError,
    analyse_run,
    render_insights,
    resolve_run_dir,
)
from fmd.orchestrate.pipeline_live import LiveView
from fmd.orchestrate.pipeline_progress import ProgressAccumulator, parse_progress_line
from fmd.orchestrate.pipeline_runner import ProcessResult

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_RUN = Path(__file__).resolve().parent / "fixtures" / "pipeline_run"
FIXTURE_ZERO_WORK = Path(__file__).resolve().parent / "fixtures" / "pipeline_run_zero_work"
FIXTURE_NETWORK = Path(__file__).resolve().parent / "fixtures" / "pipeline_run_network"
FIXTURE_ACQUIRE_OK = Path(__file__).resolve().parent / "fixtures" / "pipeline_run_acquire_ok"
FIXTURE_ACQUIRE_ZERO = Path(__file__).resolve().parent / "fixtures" / "pipeline_run_acquire_zero"
SECRET = "sk-should-never-reach-a-child"


def _summary(stage: str, counts: dict[str, int], *, ok: bool = True) -> str:
    # A real crawl summary always records `attempted` (the crawl real-work gate
    # bounds it); keep the fake faithful instead of omitting the counter.
    if stage == "crawl":
        counts = {"attempted": counts.get("attempted", counts.get("planned", 0)), **counts}
    return json.dumps(
        {
            "run_id": "fake",
            "stage": stage,
            "ok": ok,
            "counts": counts,
            "failures": [] if ok else [{"stage": stage, "reason": "child_nonzero"}],
        },
        sort_keys=True,
        separators=(",", ":"),
    )


class FakeRunner:
    """Deterministic subprocess stand-in: scripted lines, return code, timeout."""

    def __init__(
        self,
        script: dict[str, list[tuple[str, str]]] | None = None,
        *,
        failures: dict[str, tuple[int, str]] | None = None,
        timeout_stage: str | None = None,
    ) -> None:
        self.script = script or {}
        self.failures = failures or {}
        self.timeout_stage = timeout_stage
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _stage(argv: list[str]) -> str:
        tokens = [str(a) for a in argv]
        return tokens[tokens.index("fmd.cli") + 1] if "fmd.cli" in tokens else "?"

    def execute(
        self,
        *,
        argv: list[str],
        env: dict[str, str],
        cwd: Path,
        stdout_path: Path,
        stderr_path: Path,
        on_line: Any,
        timeout_s: float,
        kill_grace_s: float,
        pid_holder: dict[str, int | None] | None = None,
    ) -> ProcessResult:
        stage = self._stage(list(argv))
        self.calls.append(
            {
                "stage": stage,
                "argv": list(argv),
                "env": dict(env),
                "cwd": cwd,
                "timeout_s": timeout_s,
                "kill_grace_s": kill_grace_s,
            }
        )
        if pid_holder is not None:
            pid_holder["pid"] = 4242
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        for stream, line in self.script.get(stage, []):
            target = stdout_path if stream == "stdout" else stderr_path
            with target.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            on_line(stream, line)
        if stage == self.timeout_stage:
            return ProcessResult(returncode=-15, timed_out=True, signal=15)
        if stage in self.failures:
            code, tail = self.failures[stage]
            with stderr_path.open("a", encoding="utf-8") as handle:
                handle.write(tail + "\n")
            on_line("stderr", tail)
            return ProcessResult(returncode=code)
        return ProcessResult(returncode=0)


class SequencedRunner(FakeRunner):
    """A FakeRunner whose stage script advances one entry per executed stage.

    The drain loop runs the same chain repeatedly; this lets a test make the
    first cycle empty and a later one productive (or every cycle empty).
    """

    def __init__(self, scripts: list[dict[str, list[tuple[str, str]]]]) -> None:
        super().__init__({})
        self._scripts = scripts

    def execute(self, **kwargs: Any) -> ProcessResult:
        self.script = self._scripts[min(len(self.calls), len(self._scripts) - 1)]
        return super().execute(**kwargs)


class FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _config(config_dir: Path):
    return load_pipeline_config(config_dir)


def _plan(config_dir: Path, *, chain: str | None = None, stage: str | None = None, **kwargs: Any):
    return build_plan(
        _config(config_dir),
        stage=stage,
        chain=chain,
        run_id="test-run",
        log_dir=kwargs.pop("log_dir", None),
        parent_env={"PATH": "/usr/bin", "OPENAI_API_KEY": SECRET, "DATABASE_URL": "db"},
        **kwargs,
    )


# ---------------------------------------------------------------- chain / limits


def test_chain_order_named_chain_and_stage_limit_override(config_dir: Path):
    plan = _plan(config_dir, chain="score,crawl,score", limit=10, stage_limits={"crawl": 7})
    assert [s.id for s in plan.stages] == ["score", "crawl", "score"]
    assert [s.limit for s in plan.stages] == [10, 7, 10]
    assert list(plan.stages[1].argv[-2:]) == ["--limit", "7"]
    assert list(plan.stages[0].argv[-2:]) == ["--limit", "10"]
    assert list(plan.stages[2].argv[-2:]) == ["--limit", "10"]

    named = _plan(config_dir, chain="e2e", limit=5)
    assert [s.id for s in named.stages] == [
        "crawl",
        "ingest",
        "plan",
        "acquire",
        "extract",
        "gapfill",
        "verify",
        "programmes",
        "score",
    ]
    limits = {s.id: s.limit for s in named.stages}
    assert limits["programmes"] is None  # whole-table stage: never truncated
    assert all(limits[s.id] == 5 for s in named.stages if s.id != "programmes")

    one = _plan(config_dir, stage="crawl", limit=140)
    assert [s.id for s in one.stages] == ["crawl"]
    assert list(one.stages[0].argv[-2:]) == ["--limit", "140"]

    # stages without --limit never get a dangling flag
    golden = _plan(config_dir, chain="golden").stages[0]
    assert "--limit" not in golden.argv
    assert f"{REPO_ROOT}/data/golden" not in golden.argv  # registry uses its own repo root

    # An EXPLICIT stage limit on a stage that cannot honour it is an error,
    # never silently dropped.
    with pytest.raises(PipelineConfigError, match="does not support --limit"):
        _plan(config_dir, chain="e2e", limit=5, stage_limits={"programmes": 5})


def test_dry_run_prints_exact_plan_and_executes_nothing(config_dir: Path, capsys, monkeypatch):
    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--dry-run",
            "--chain",
            "e2e",
            "--limit",
            "5",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "DRY RUN" in out
    assert "work_dir:" in out
    assert "fmd.cli crawl --limit 5" in out
    assert "fmd.cli score --limit 5" in out
    assert "env policy:" in out and "OPENAI_API_KEY" in out
    assert SECRET not in out

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    plan = _plan(config_dir, chain="e2e", limit=5)
    assert "--dry-run" in format_plan(plan) or "DRY RUN" in format_plan(plan)
    assert not (plan.log_dir / MANIFEST_FILENAME).exists()


def test_stage_limit_parsing_rejects_bad_input():
    assert parse_stage_limits(["crawl=7", "score=3"]) == {"crawl": 7, "score": 3}
    with pytest.raises(PipelineConfigError, match="STAGE=N"):
        parse_stage_limits(["crawl"])
    with pytest.raises(PipelineConfigError, match="POSITIVE_INT"):
        parse_stage_limits(["crawl=0"])


# ------------------------------------------------------------ env / sanitization


def test_child_env_in_plan_is_sanitized(config_dir: Path):
    plan = _plan(config_dir, chain="e2e", limit=5)
    assert "OPENAI_API_KEY" not in plan.child_env
    assert plan.child_env["PATH"] == "/usr/bin"
    assert plan.child_env["DATABASE_URL"] == "db"
    assert "OPENAI_API_KEY" in plan.env_summary["sanitize_names"]
    assert SECRET not in json.dumps(plan.as_dict())


def test_env_policy_also_sanitizes_pattern_matches(config_dir: Path):
    config = _config(config_dir)
    child, summary = build_child_env(
        {"MY_SERVICE_KEY": SECRET, "SOME_TOKEN": SECRET, "PATH": "/usr/bin"}, config
    )
    assert "MY_SERVICE_KEY" not in child
    assert "SOME_TOKEN" not in child
    assert "MY_SERVICE_KEY" in summary["removed_from_child"]


# ---------------------------------------------------------------- progress parse


def test_progress_parser_reads_crawl_ref_counts():
    """Crawl ref lines are cumulative real counts, not per-ref guesses."""
    first = json.dumps(
        {
            "counts": {"enqueued": 1, "effective": 0, "planned": 1},
            "event": "planned",
            "source": "crawl_ref",
            "stage": "crawl",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    parsed = parse_progress_line(first)
    assert parsed is not None and parsed.source == "crawl_ref"
    assert parsed.counts == {"enqueued": 1, "effective": 0, "planned": 1}
    assert len(parsed.raw) <= 240

    acc = ProgressAccumulator("planned")
    acc.observe(first)
    second = json.dumps(
        {
            "counts": {
                "enqueued": 2,
                "effective": 2,
                "fetched": 2,
                "planned": 2,
                "stored": 2,
            },
            "event": "drained",
            "source": "crawl_ref",
            "stage": "crawl",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    last = acc.observe(second)
    assert last is not None and last.counts["stored"] == 2
    assert acc.items_out() == 2
    # A final summary line still wins over streamed ref counts.
    final = acc.observe(json.dumps({"counts": {"planned": 9}}, sort_keys=True))
    assert final is not None and final.counts["planned"] == 9


def test_progress_parser_reads_adapter_progress_counts():
    """Adapter lines are cumulative integer counters folded as real progress."""
    line = json.dumps(
        {
            "counts": {
                "adapter.domains": 1,
                "adapter.failures": 0,
                "adapter.pages": 4,
                "adapter.refs": 7,
            },
            "event": "adapter",
            "source": "adapter_progress",
            "stage": "crawl",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    parsed = parse_progress_line(line)
    assert parsed is not None and parsed.source == "adapter_progress"
    assert parsed.counts == {
        "adapter.domains": 1,
        "adapter.failures": 0,
        "adapter.pages": 4,
        "adapter.refs": 7,
    }
    assert len(parsed.raw) <= 240
    # No planned count yet: items_done falls back to the largest real counter.
    assert parsed.as_event_fields(elapsed_s=2.0, count_key="planned")["items_done"] == 7

    acc = ProgressAccumulator("planned")
    first = acc.observe(line)
    assert first is not None and first.source == "adapter_progress"
    later = json.dumps(
        {
            "counts": {
                "adapter.domains": 2,
                "adapter.failures": 1,
                "adapter.pages": 6,
                "adapter.refs": 9,
            },
            "event": "adapter",
            "source": "adapter_progress",
            "stage": "crawl",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    last = acc.observe(later)
    assert last is not None and last.counts["adapter.pages"] == 6
    assert last.counts["adapter.refs"] == 9  # cumulative replace, never summed
    assert last.as_event_fields(elapsed_s=2.0, count_key="planned")["items_done"] == 9

    # The crawl ledger and the final summary still win for items-out.
    crawl = acc.observe(
        json.dumps(
            {
                "counts": {"planned": 3, "fetched": 3},
                "event": "drained",
                "source": "crawl_ref",
                "stage": "crawl",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    assert crawl is not None
    assert crawl.as_event_fields(elapsed_s=2.0, count_key="planned")["items_done"] == 3
    final = acc.observe(json.dumps({"counts": {"planned": 9}}, sort_keys=True))
    assert final is not None and final.counts["planned"] == 9
    assert acc.items_out() == 9


def test_progress_parser_reads_real_counts_only():
    parsed = parse_progress_line(_summary("crawl", {"planned": 12}))
    assert parsed is not None and parsed.source == "json_counts"
    assert parsed.counts == {"attempted": 12, "planned": 12}
    zero_work_line = json.dumps(
        {
            "counts": {"planned": 10, "already_done": 10},
            "effective": 0,
            "zero_effective_work": True,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    zero_work = parse_progress_line(zero_work_line)
    assert zero_work is not None and zero_work.counts["effective"] == 0
    assert parse_progress_line("[acquire] doc=abc pages=3") is not None
    assert parse_progress_line("still running...") is None
    acc = ProgressAccumulator("planned")
    acc.observe(_summary("crawl", {"planned": 5}))
    acc.observe("[acquire] doc=abc pages=3")
    last = acc.observe(_summary("crawl", {"planned": 9}))
    assert last is not None and last.counts["planned"] == 9
    assert acc.items_out() == 9


def test_started_acquire_line_is_activity_not_output():
    started = parse_progress_line(
        "[acquire] doc=1147 pages=182 device=cpu seconds=0.0 cache_hit=False status=started"
    )
    assert started is not None and started.source == "acquire_started"
    assert started.counts == {}
    done = parse_progress_line(
        "[acquire] doc=1147 pages=182 device=cpu seconds=798.4 "
        "cache_hit=False status=converted_or_cached"
    )
    assert done is not None and done.counts == {"documents": 1}

    acc = ProgressAccumulator("parsed")
    first = acc.observe(
        "[acquire] doc=1147 pages=182 device=cpu seconds=0.0 cache_hit=False status=started"
    )
    assert first is not None and first.counts == {}
    assert acc.counts == {}  # a started doc is not a completed output
    assert acc.items_out() is None
    acc.observe(
        "[acquire] doc=1147 pages=182 device=cpu seconds=798.4 "
        "cache_hit=False status=converted_or_cached"
    )
    assert acc.counts["documents"] == 1


def test_in_flight_started_line_suppresses_false_idle_gap():
    from fmd.orchestrate.pipeline_insights import _idle_gaps

    stages = [{"stage": "acquire", "duration_s": 800.0}]
    in_flight = [
        {
            "event": "stage.progress",
            "stage": "acquire",
            "elapsed_s": 3.0,
            "raw": "[acquire] doc=1 status=started",
        },
        {
            "event": "stage.progress",
            "stage": "acquire",
            "elapsed_s": 798.0,
            "raw": "[acquire] doc=1 status=converted_or_cached",
        },
    ]
    assert _idle_gaps(stages, events=in_flight, threshold_s=60.0) == []

    idle = [
        {
            "event": "stage.progress",
            "stage": "acquire",
            "elapsed_s": 3.0,
            "raw": "[acquire] doc=1 status=converted_or_cached",
        },
        {
            "event": "stage.progress",
            "stage": "acquire",
            "elapsed_s": 798.0,
            "raw": "[acquire] doc=2 status=converted_or_cached",
        },
    ]
    gaps = _idle_gaps(stages, events=idle, threshold_s=60.0)
    assert gaps and gaps[0]["gap_s"] == 795.0


# ------------------------------------------------------------- orchestration run


def test_run_success_events_manifest_and_no_secrets(config_dir: Path, tmp_path: Path):
    runner = FakeRunner(
        {
            "crawl": [
                ("stdout", _summary("crawl", {"planned": 3})),
                ("stdout", _summary("crawl", {"planned": 9})),
            ]
        }
    )
    plan = _plan(config_dir, chain="crawl", limit=9, log_dir=tmp_path / "run")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(
            lambda: {"gpu_util_pct": 50.0, "vram_used_mib": 100.0},
            lambda _: {"cpu_percent": 10.0},
        ),
    )
    assert result.exit_code == 0 and result.status == "ok"
    assert len(runner.calls) == 1
    assert list(runner.calls[0]["argv"][-2:]) == ["--limit", "9"]
    assert runner.calls[0]["cwd"] == plan.work_dir
    assert runner.calls[0]["cwd"] == plan.repo_dir / "packages" / "pipeline"
    assert SECRET not in runner.calls[0]["env"]

    events = read_events(result.log_dir)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run.start" and kinds[-1] == "run.end"
    assert "stage.start" in kinds and "stage.progress" in kinds and "stage.end" in kinds
    assert "resource.sample" in kinds
    assert "stage.failed" not in kinds
    ends = [e for e in events if e["event"] == "stage.end"]
    assert ends[0]["items_out"] == 9 and ends[0]["returncode"] == 0
    assert ends[0]["counts"]["planned"] == 9
    # A zero-duration fake child has no honest rate; a positive one does.
    if ends[0]["duration_s"] > 0:
        assert ends[0]["throughput_per_s"] == round(9 / ends[0]["duration_s"], 3)
    else:
        assert ends[0]["throughput_per_s"] is None

    manifest = json.loads((result.log_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["status"] == "ok" and manifest["exit_code"] == 0
    assert manifest["plan"]["git_sha"] == manifest["plan"]["git_sha"]
    assert manifest["plan"]["config_sha256"] == plan.config_sha256
    assert manifest["plan"]["env"]["allowlist"]
    assert SECRET not in (result.log_dir / MANIFEST_FILENAME).read_text(encoding="utf-8")
    assert SECRET not in (result.log_dir / "events.ndjson").read_text(encoding="utf-8")
    assert (result.log_dir / "raw" / plan.run_id / "01-crawl.stdout.log").is_file()


def test_each_cycle_keeps_its_own_raw_logs_and_quality_report(config_dir: Path, tmp_path: Path):
    """A drain repeats the chain in one log dir: no cycle overwrites another's logs."""
    log_dir = tmp_path / "run"
    config = _config(config_dir)
    for run_id, parsed in (("cycle-1", 3), ("cycle-2", 7)):
        runner = FakeRunner(
            {
                "acquire": [
                    (
                        "stdout",
                        _summary(
                            "acquire", {"parsed": parsed, "pages": parsed, "selected": parsed}
                        ),
                    )
                ]
            }
        )
        plan = build_plan(
            config,
            chain="acquire",
            limit=parsed,
            log_dir=log_dir,
            run_id=run_id,
            parent_env={"PATH": "/usr/bin"},
        )
        result = run_pipeline(
            config,
            plan,
            runner=runner,
            resource_probes=(
                lambda: {"gpu_util_pct": 50.0, "vram_used_mib": 100.0},
                lambda _: {"cpu_percent": 10.0},
            ),
        )
        assert result.exit_code == 0

    for run_id in ("cycle-1", "cycle-2"):
        assert (log_dir / "raw" / run_id / "01-acquire.stdout.log").is_file()

    latest = json.loads((log_dir / "logs" / "quality-stats.json").read_text(encoding="utf-8"))
    first = json.loads((log_dir / "logs" / "cycle-1" / "quality-stats.json").read_text())
    second = json.loads((log_dir / "logs" / "cycle-2" / "quality-stats.json").read_text())
    assert latest["run_id"] == "cycle-2"
    assert (first["run_id"], second["run_id"]) == ("cycle-1", "cycle-2")
    assert first["pages"]["pages"] == 3
    assert second["pages"]["pages"] == 7


def test_ingest_stage_runs_in_the_chain_and_records_its_items_out(config_dir: Path, tmp_path: Path):
    """The e2e chain really executes ingest; its count_key is the ledger count."""
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 1}))],
            "ingest": [
                (
                    "stdout",
                    _summary(
                        "ingest",
                        {
                            "inventory_considered": 3,
                            "inventory_documents": 3,
                            "entities_created": 2,
                        },
                    ),
                )
            ],
        }
    )
    plan = _plan(config_dir, chain="crawl,ingest", limit=5, log_dir=tmp_path / "ingest-run")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    assert result.exit_code == 0 and result.status == "ok"
    assert [call["stage"] for call in runner.calls] == ["crawl", "ingest"]
    argv = runner.calls[1]["argv"]
    assert argv[argv.index("fmd.cli") + 1] == "ingest"
    ends = [e for e in read_events(result.log_dir) if e["event"] == "stage.end"]
    ingest_end = next(e for e in ends if e["stage"] == "ingest")
    assert ingest_end["items_out"] == 3


def test_programmes_stage_runs_in_the_chain_and_records_its_items_out(
    config_dir: Path, tmp_path: Path
):
    """Materialisation executes before score and reports its own items-out.

    ``score`` selects rows from ``programmes``, so a chain that skipped
    materialisation was green-but-empty by construction: score had nothing to
    read and still exited 0.
    """
    runner = FakeRunner(
        {
            "programmes": [
                (
                    "stdout",
                    _summary("programmes", {"claims": 3, "created": 2, "programmes": 2}),
                )
            ],
            "score": [
                ("stdout", _summary("score", {"selected": 2, "programmes": 2, "written": 2}))
            ],
        }
    )
    plan = _plan(config_dir, chain="programmes,score", limit=5, log_dir=tmp_path / "programmes-run")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    assert result.exit_code == 0 and result.status == "ok"
    assert [call["stage"] for call in runner.calls] == ["programmes", "score"]
    argv = runner.calls[0]["argv"]
    assert argv[argv.index("fmd.cli") + 1 : argv.index("fmd.cli") + 3] == [
        "programmes",
        "materialise",
    ]
    ends = [e for e in read_events(result.log_dir) if e["event"] == "stage.end"]
    programmes_end = next(e for e in ends if e["stage"] == "programmes")
    assert programmes_end["items_out"] == 2
    assert programmes_end["counts"]["programmes"] == 2


def test_crawl_ref_progress_lines_emit_multiple_stage_progress_events(
    config_dir: Path, tmp_path: Path
):
    def line(counts: dict[str, int], event: str) -> str:
        return json.dumps(
            {"counts": counts, "event": event, "source": "crawl_ref", "stage": "crawl"},
            sort_keys=True,
            separators=(",", ":"),
        )

    runner = FakeRunner(
        {
            "crawl": [
                ("stdout", line({"enqueued": 1, "effective": 0, "planned": 1}, "planned")),
                ("stdout", line({"enqueued": 2, "effective": 0, "planned": 2}, "planned")),
                (
                    "stdout",
                    line(
                        {
                            "enqueued": 2,
                            "effective": 2,
                            "fetched": 2,
                            "planned": 2,
                            "stored": 2,
                        },
                        "drained",
                    ),
                ),
                ("stdout", _summary("crawl", {"planned": 2, "stored": 2})),
            ]
        }
    )
    plan = _plan(config_dir, chain="crawl", limit=2, log_dir=tmp_path / "progress")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    events = read_events(result.log_dir)
    progress = [event for event in events if event["event"] == "stage.progress"]
    assert len(progress) > 1
    assert progress[0]["source"] == "crawl_ref"
    assert progress[-1]["source"] == "json_counts"
    end = next(event for event in events if event["event"] == "stage.end")
    assert end["counts"]["planned"] == 2 and end["counts"]["stored"] == 2


def test_failure_is_fail_fast_and_honest(config_dir: Path, tmp_path: Path):
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 4}))],
            "acquire": [("stdout", _summary("acquire", {"parsed": 2}))],
        },
        failures={"acquire": (2, "CUDA out of memory")},
    )
    plan = _plan(config_dir, chain="crawl,acquire,score", limit=4, log_dir=tmp_path / "fail")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )
    assert result.exit_code == 2 and result.status == "failed"
    assert [call["stage"] for call in runner.calls] == ["crawl", "acquire"]
    assert "vram_oom" in result.failure_reason
    events = read_events(result.log_dir)
    failed = [e for e in events if e["event"] == "stage.failed"]
    assert failed and failed[0]["reason"] == "vram_oom"
    assert failed[0]["counts"]["parsed"] == 2
    assert [e for e in events if e["event"] == "stage.end"][0]["counts"]["planned"] == 4
    run_end = next(e for e in events if e["event"] == "run.end")
    assert run_end["failure_reason"] == result.failure_reason
    assert classify_failure(ProcessResult(2), "CUDA out of memory") == "vram_oom"


def test_classify_failure_prefers_the_recorded_vram_reason() -> None:
    """The child's recorded reason outvotes a validation-shaped tail.

    The tail is only the last 2000 chars: "unresolved_span" there must never
    label a VRAM abort as a validation failure when the summary says
    cuda_unavailable_vram.
    """
    tail = "unresolved_span: quote not found in window 3"
    assert (
        classify_failure(ProcessResult(2), tail, "acquisition_failed:cuda_unavailable_vram")
        == "vram_oom"
    )
    assert classify_failure(ProcessResult(2), tail, "docling_cuda_oom") == "vram_oom"
    # A non-VRAM recorded reason leaves the tail taxonomy in charge.
    assert classify_failure(ProcessResult(2), tail, "schema_validation") == "validation"
    # No recorded reason (the child died before writing a summary): tail only.
    assert classify_failure(ProcessResult(2), "CUDA out of memory") == "vram_oom"


def test_failure_taxonomy_uses_the_child_summary_reason(config_dir: Path, tmp_path: Path):
    """End to end: a VRAM abort recorded in the summary is classified vram_oom
    even when the stderr tail looks like a validation error."""
    summary = json.dumps(
        {
            "run_id": "fake",
            "stage": "extract",
            "ok": False,
            "counts": {"extracted": 0, "acquisition_failed": 1},
            "failures": [
                {"stage": "extract", "reason": "acquisition_failed:cuda_unavailable_vram"}
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    runner = FakeRunner(
        {"extract": [("stdout", summary)]},
        failures={"extract": (2, "unresolved_span: quote not found in window")},
    )
    plan = _plan(config_dir, chain="extract", limit=1, log_dir=tmp_path / "vram")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )
    assert result.exit_code == 2 and result.status == "failed"
    assert "vram_oom" in result.failure_reason
    failed = [e for e in read_events(result.log_dir) if e["event"] == "stage.failed"]
    assert failed and failed[0]["reason"] == "vram_oom"
    # The child's own recorded reason is the event detail's cause, not just the
    # coarse taxonomy: an operator reading the event sees why, not only "vram".
    assert failed[0]["recorded_reason"] == "acquisition_failed:cuda_unavailable_vram"
    assert "acquisition_failed:cuda_unavailable_vram" in failed[0]["detail"]


def test_zero_work_crawl_does_not_block_the_chain(config_dir: Path, tmp_path: Path):
    """A drained crawl (rc 0, zero effective work) still runs the later stages."""
    runner = FakeRunner(
        {
            "crawl": [
                (
                    "stdout",
                    _summary(
                        "crawl",
                        {"already_done": 5, "effective": 0, "no_due": 5, "planned": 5},
                    ),
                )
            ],
            "acquire": [("stdout", _summary("acquire", {"parsed": 3, "selected": 3}))],
        }
    )
    plan = _plan(config_dir, chain="crawl,acquire", limit=5, log_dir=tmp_path / "drained")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    assert result.exit_code == 0 and result.status == "ok"
    assert [call["stage"] for call in runner.calls] == ["crawl", "acquire"]
    ends = [e for e in read_events(result.log_dir) if e["event"] == "stage.end"]
    assert [e["stage"] for e in ends] == ["crawl", "acquire"]
    assert ends[0]["counts"]["effective"] == 0 and ends[0]["returncode"] == 0


def test_network_aborted_crawl_still_stops_the_chain(config_dir: Path, tmp_path: Path):
    """A hard crawl failure (network outage) is never weakened to a warning."""
    runner = FakeRunner(
        {"crawl": [("stdout", _summary("crawl", {"planned": 5}, ok=False))]},
        failures={"crawl": (1, "connection refused: network unavailable")},
    )
    plan = _plan(config_dir, chain="crawl,acquire", limit=5, log_dir=tmp_path / "network")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    assert result.exit_code == 1 and result.status == "failed"
    assert [call["stage"] for call in runner.calls] == ["crawl"]
    assert result.failure_reason.startswith("network")
    run_end = next(e for e in read_events(result.log_dir) if e["event"] == "run.end")
    assert run_end["status"] == "failed" and run_end["exit_code"] == 1


def test_pipeline_run_fails_when_a_real_work_gate_is_not_met(config_dir: Path, tmp_path: Path):
    """A green chain that evaluated nothing is a failed run, never a silent success."""
    runner = FakeRunner({})  # score exits 0 but prints no summary at all
    plan = _plan(config_dir, chain="score", limit=5, log_dir=tmp_path / "gate-zero")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    assert result.exit_code == 1 and result.status == "failed"
    assert "real_work gate failed" in result.failure_reason
    assert "stage 'score'" in result.failure_reason
    # The omitted items-out key is a measured zero, never UNKNOWN.
    assert "done=0 < min_count=1 (programmes=0" in result.failure_reason
    # The offered count has no default: a run that never recorded it is
    # UNKNOWN, and UNKNOWN is a value that fails.
    assert "selected=UNKNOWN (offered)" in result.failure_reason

    manifest = json.loads((result.log_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["status"] == "failed" and manifest["exit_code"] == 1
    assert manifest["failure_reason"] == result.failure_reason
    events = read_events(result.log_dir)
    run_end = next(event for event in events if event["event"] == "run.end")
    assert run_end["status"] == "failed"
    assert run_end["failure_reason"] == result.failure_reason
    gate = next(event for event in events if event["event"] == "run.gate_failed")
    assert gate["results"][0]["stage"] == "score"
    assert gate["results"][0]["ok"] is False


def test_pipeline_run_succeeds_when_every_real_work_gate_is_met(config_dir: Path, tmp_path: Path):
    runner = FakeRunner(
        {
            "acquire": [("stdout", _summary("acquire", {"parsed": 2, "selected": 2}))],
            "score": [
                ("stdout", _summary("score", {"selected": 3, "programmes": 3, "written": 3}))
            ],
        }
    )
    plan = _plan(config_dir, chain="acquire,score", limit=5, log_dir=tmp_path / "gate-ok")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    assert result.exit_code == 0 and result.status == "ok"
    assert result.failure_reason is None
    events = read_events(result.log_dir)
    assert not [event for event in events if event["event"] == "run.gate_failed"]


def test_pipeline_run_allows_an_empty_stage_whose_min_count_is_zero(
    config_dir: Path, tmp_path: Path
):
    """The registry's min_count 0 is the only license for an empty stage."""
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 0}))],
            "gapfill": [("stdout", _summary("gapfill", {"gaps_processed": 0}))],
        }
    )
    plan = _plan(config_dir, chain="crawl,gapfill", limit=5, log_dir=tmp_path / "gate-empty")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )

    assert result.exit_code == 0 and result.status == "ok"
    ends = [event for event in read_events(result.log_dir) if event["event"] == "stage.end"]
    by_stage = {event["stage"]: event["counts"] for event in ends}
    assert by_stage["crawl"]["planned"] == 0
    assert by_stage["gapfill"]["gaps_processed"] == 0


def test_timeout_terms_and_kills_with_honest_reason(config_dir: Path, tmp_path: Path):
    runner = FakeRunner(timeout_stage="crawl")
    plan = _plan(config_dir, chain="crawl", limit=5, log_dir=tmp_path / "timeout")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )
    # The stage timeout is scaled by the queue size, not the flat registry cap.
    crawl = _config(config_dir).stage("crawl")
    assert runner.calls[0]["timeout_s"] == crawl.timeout_for(5)
    assert runner.calls[0]["timeout_s"] > crawl.timeout_s
    assert result.exit_code == 124 and result.status == "failed"
    assert "timeout" in result.failure_reason and "TERM then KILL" in result.failure_reason
    events = read_events(result.log_dir)
    failed = [e for e in events if e["event"] == "stage.failed"]
    assert failed[0]["reason"] == "timeout"
    assert failed[0]["signal"] == 15


# ------------------------------------------------- real-work gate aggregation


def _stage_record(stage: str, counts: dict[str, int], *, ok: bool = True) -> dict[str, Any]:
    return {
        "stage": stage,
        "counts": counts,
        "ok": ok,
        "reason": None if ok else "child_nonzero",
    }


def test_aggregate_real_work_gate_passes_when_one_cycle_did_the_work(config_dir: Path):
    """An empty mid-drain cycle must not discard the cycle that produced data."""
    config = _config(config_dir)
    cycles = [
        [_stage_record("score", {"selected": 0, "programmes": 0, "written": 0})],
        [_stage_record("score", {"selected": 3, "programmes": 3, "written": 3})],
    ]
    assert real_work_gate_failures(config, ["score"], cycles) == []


def test_aggregate_real_work_gate_fails_when_every_cycle_was_offered_work_and_did_nothing(
    config_dir: Path,
):
    """Offered programmes in every cycle and none evaluated is still a failure."""
    config = _config(config_dir)
    cycles = [
        [_stage_record("score", {"selected": 2, "programmes": 0, "written": 0})],
        [_stage_record("score", {"selected": 2, "programmes": 0, "written": 0})],
    ]
    failures = real_work_gate_failures(config, ["score"], cycles)
    assert len(failures) == 1 and failures[0].stage == "score"
    # The message names the aggregate count, never just the last cycle.
    assert "aggregate of 2 runs" in failures[0].detail
    assert "done=0 < selected=4" in failures[0].detail
    message = format_real_work_failures(failures)
    assert message.startswith("real_work gate failed: stage 'score':")
    assert "selected=4" in message


def test_aggregate_real_work_gate_keeps_the_limit_per_run(config_dir: Path):
    """`limit` bounds one run: a legitimate multi-cycle total never trips it."""
    config = _config(config_dir)
    cycles = [
        [_stage_record("crawl", {"attempted": 140, "effective": 5})],
        [_stage_record("crawl", {"attempted": 140, "effective": 5})],
    ]
    assert real_work_gate_failures(config, ["crawl"], cycles) == []
    over = [
        [_stage_record("crawl", {"attempted": 140, "effective": 5})],
        [_stage_record("crawl", {"attempted": 141, "effective": 5})],
    ]
    failures = real_work_gate_failures(config, ["crawl"], over)
    assert len(failures) == 1
    assert "attempted=141 > limit=140 in run 2" in failures[0].detail


def test_aggregate_real_work_gate_keeps_a_missing_count_unknown(config_dir: Path):
    """A run that never recorded the count is UNKNOWN, never a silent zero."""
    config = _config(config_dir)
    cycles = [
        [_stage_record("score", {"programmes": 2, "written": 2})],
        [{"stage": "score", "counts": {}, "ok": True, "reason": None}],
    ]
    failures = real_work_gate_failures(config, ["score"], cycles)
    assert len(failures) == 1
    assert "programmes=UNKNOWN" in failures[0].detail


def test_aggregate_real_work_gate_passes_a_crawl_only_drain(config_dir: Path):
    """The drained13t regression: a drain that only crawled is not a failure.

    Every cycle offered acquire nothing and the extract queue was empty;
    parsed/extracted stay 0 while crawl did real work, and the aggregate gate
    must pass instead of demanding work the data does not have.
    """
    config = _config(config_dir)
    cycles = [
        [
            _stage_record("crawl", {"attempted": 50, "effective": 100}),
            _stage_record("acquire", {"parsed": 0, "selected": 0}),
            _stage_record("extract", {"extracted": 0, "queued": 0}),
        ]
        for _ in range(3)
    ]
    assert real_work_gate_failures(config, ["crawl", "acquire", "extract"], cycles) == []


def test_aggregate_real_work_gate_passes_the_drained13z_chain(config_dir: Path):
    """Crawl did the work; every downstream stage was offered nothing.

    The drained13z regression: the invocation's ingest gate failed on
    inventory_documents=0 although the inventory queue was drained (every
    document already ingested, a dedupe alias or not applicable). With
    offered-key semantics the aggregate passes: ingest considered documents
    with recorded outcomes, acquire/extract were offered nothing, and score
    selected nothing.
    """
    config = _config(config_dir)
    cycles = [
        [
            _stage_record("crawl", {"attempted": 50, "effective": 100}),
            _stage_record(
                "ingest",
                {
                    "inventory_considered": 1006,
                    "inventory_documents": 0,
                    "skipped_already_ingested": 898,
                    "skipped_dedupe_alias": 98,
                    "inventory_not_applicable": 10,
                },
            ),
            _stage_record("acquire", {"parsed": 0, "selected": 0}),
            _stage_record("extract", {"extracted": 0, "queued": 0}),
            _stage_record("gapfill", {"gaps_processed": 0, "gaps_seen": 0}),
            _stage_record("verify", {"verified": 0, "considered": 0}),
            _stage_record("programmes", {"claims": 0, "programmes": 0}),
            _stage_record("score", {"selected": 0, "programmes": 0}),
        ]
        for _ in range(3)
    ]
    stages = [
        "crawl",
        "ingest",
        "acquire",
        "extract",
        "gapfill",
        "verify",
        "programmes",
        "score",
    ]
    assert real_work_gate_failures(config, stages, cycles) == []


def test_aggregate_gate_fails_empty_shortlist_despite_materialised_programmes(config_dir: Path):
    """e2e-small-final: programmes created=7 but score selected=0/written=0.

    The score gate's offered_key=selected=0 waives min_count as a drained
    table, so on its own the chain reports status=ok with nothing to recommend.
    The registry cross_stage requirement must fail the aggregate gate with an
    explicit empty-shortlist reason, without forcing tentative scores on
    out-of-scope programmes.
    """
    config = _config(config_dir)
    spec = config.gates["score"].real_cross_stage
    assert spec is not None
    assert (spec.depends_on, spec.outcome_key, spec.min_outcome) == ("programmes", "written", 1)

    cycles = [
        [
            _stage_record(
                "programmes", {"claims": 1313, "created": 7, "written": 7, "programmes": 7}
            ),
            _stage_record(
                "score",
                {
                    "selected": 0,
                    "programmes": 0,
                    "written": 0,
                    "out_of_scope": 0,
                    "needs_review": 0,
                    "failed": 0,
                },
            ),
        ]
    ]
    failures = real_work_gate_failures(config, ["programmes", "score"], cycles)
    assert [failure.stage for failure in failures] == ["score"]
    assert failures[0].check == "cross_stage"
    assert "empty shortlist despite programmes.materialised>0" in failures[0].detail
    assert "created=7" in failures[0].detail
    assert "score.written=0 < min_outcome=1" in failures[0].detail
    assert "stage 'score': empty shortlist" in format_real_work_failures(failures)


def test_aggregate_gate_passes_materialised_programmes_with_written_shortlist(config_dir: Path):
    """Materialised programmes with a non-empty shortlist stay green."""
    config = _config(config_dir)
    cycles = [
        [
            _stage_record(
                "programmes", {"claims": 1313, "created": 7, "written": 7, "programmes": 7}
            ),
            _stage_record(
                "score",
                {
                    "selected": 7,
                    "programmes": 7,
                    "written": 7,
                    "out_of_scope": 0,
                    "needs_review": 0,
                    "failed": 0,
                },
            ),
        ]
    ]
    assert real_work_gate_failures(config, ["programmes", "score"], cycles) == []


def test_aggregate_gate_fails_when_every_materialised_programme_was_scoped_out(config_dir: Path):
    """Documented W9 exclusions are honest, but an empty shortlist is not green."""
    config = _config(config_dir)
    cycles = [
        [
            _stage_record(
                "programmes", {"claims": 1313, "created": 7, "written": 7, "programmes": 7}
            ),
            _stage_record(
                "score",
                {
                    "selected": 7,
                    "programmes": 0,
                    "written": 0,
                    "out_of_scope": 7,
                    "needs_review": 0,
                    "failed": 0,
                },
            ),
        ]
    ]
    failures = real_work_gate_failures(config, ["programmes", "score"], cycles)
    assert [failure.stage for failure in failures] == ["score"]
    assert "empty shortlist despite programmes.materialised>0" in failures[0].detail


def test_aggregate_gate_keeps_drain_honesty_when_programmes_materialised_nothing(config_dir: Path):
    """created=0 / written=0 leaves the drained/no-op semantics unchanged.

    With no materialised programmes the cross-stage check does not fire and
    score's own drained rule still passes; a real-work run that was offered
    claims yet materialised nothing still fails programmes' min_count=1.
    """
    config = _config(config_dir)
    drained = [
        [
            _stage_record("programmes", {"claims": 0, "created": 0, "written": 0, "programmes": 0}),
            _stage_record("score", {"selected": 0, "programmes": 0, "written": 0}),
        ]
    ]
    records = aggregate_stage_records(drained)
    assert check_cross_stage_requirements(config, ["programmes", "score"], records) == []
    score_result = check_stage_record(config, "score", records["score"])
    assert score_result.ok and "nothing offered (selected=0)" in score_result.detail
    assert real_work_gate_failures(config, ["score"], [[drained[0][1]]]) == []

    offered_claims = [
        [
            _stage_record("programmes", {"claims": 3, "created": 0, "written": 0, "programmes": 0}),
            _stage_record("score", {"selected": 0, "programmes": 0, "written": 0}),
        ]
    ]
    failures = real_work_gate_failures(config, ["programmes", "score"], offered_claims)
    assert [failure.stage for failure in failures] == ["programmes"]
    assert "programmes=0 < min_count=1" in failures[0].detail


def test_cross_stage_gate_keeps_unknown_counts_unknown(config_dir: Path):
    """UNKNOWN on either side of the cross-stage check fails, never read as 0."""
    config = _config(config_dir)
    unknown_upstream = [
        [
            _stage_record("programmes", {"created": None, "written": 0}),
            _stage_record("score", {"selected": 0, "programmes": 0, "written": 0}),
        ]
    ]
    failures = real_work_gate_failures(config, ["programmes", "score"], unknown_upstream)
    assert any("programmes.created=UNKNOWN (materialised)" in f.detail for f in failures)

    unknown_outcome = [
        [
            _stage_record("programmes", {"claims": 3, "created": 7, "written": 7, "programmes": 7}),
            _stage_record("score", {"selected": 7, "programmes": 0, "written": None}),
        ]
    ]
    failures = real_work_gate_failures(config, ["programmes", "score"], unknown_outcome)
    cross_stage = [f for f in failures if f.check == "cross_stage"]
    assert len(cross_stage) == 1 and "score.written=UNKNOWN (cross_stage)" in cross_stage[0].detail


def test_aggregate_real_work_gate_fails_when_offered_work_did_nothing(config_dir: Path):
    """A non-empty queue that produced nothing still fails, cycle after cycle."""
    config = _config(config_dir)
    cycles = [
        [
            _stage_record("acquire", {"parsed": 0, "selected": 2}),
            _stage_record("extract", {"extracted": 0, "queued": 1}),
        ]
    ]
    failures = real_work_gate_failures(config, ["acquire", "extract"], cycles)
    assert [failure.stage for failure in failures] == ["acquire", "extract"]
    assert "done=0 < selected=2" in failures[0].detail
    assert "done=0 < queued=1" in failures[1].detail


def test_aggregate_real_work_gate_accepts_parked_and_refused_outcomes(config_dir: Path):
    """Every selected document with a recorded outcome is accounted for.

    The drained13y regression: six cycles selected 23 snapshots, parsed 13 and
    parked 10 T3 legacy-font documents. The gate counted only `parsed` and
    failed the invocation although no selected document was lost.
    """
    config = _config(config_dir)
    cycles = [
        [
            _stage_record(
                "acquire",
                {
                    "selected": 4,
                    "parsed": 2,
                    "converted": 4,
                    "needs_review": 1,
                    "needs_review_reason:legacy_font_undecodable": 1,
                    "refused": 1,
                },
            )
        ]
        for _ in range(6)
    ]
    assert real_work_gate_failures(config, ["acquire"], cycles) == []


def test_aggregate_real_work_gate_fails_a_selected_document_with_no_outcome(config_dir: Path):
    """Selected work with no recorded outcome is a silent loss and fails."""
    config = _config(config_dir)
    cycles = [[_stage_record("acquire", {"selected": 2, "parsed": 1})]]
    failures = real_work_gate_failures(config, ["acquire"], cycles)
    assert len(failures) == 1
    assert "done=1 < selected=2" in failures[0].detail
    assert "needs_review=0" in failures[0].detail


def test_aggregate_real_work_gate_keeps_an_unknown_done_count_unknown(config_dir: Path):
    """A done key recorded as UNKNOWN fails; it is never read as zero."""
    config = _config(config_dir)
    cycles = [[_stage_record("acquire", {"selected": 1, "parsed": 0, "needs_review": None})]]
    failures = real_work_gate_failures(config, ["acquire"], cycles)
    assert len(failures) == 1
    assert "needs_review=UNKNOWN (done)" in failures[0].detail


def test_verify_gate_allows_an_empty_stage_because_verification_is_inline(config_dir: Path):
    """verify drains leftovers; extract already verifies, so empty is normal."""
    config = _config(config_dir)
    assert config.gates["verify"].real_min_count == 0
    empty_verify = _stage_record("verify", {"considered": 0, "verified": 0})
    assert check_stage_record(config, "verify", empty_verify).ok
    # The neighbouring score gate keeps its positive minimum.
    assert config.gates["score"].real_min_count == 1
    assert not check_stage_record(
        config, "score", _stage_record("score", {"selected": 2, "programmes": 0, "written": 0})
    ).ok


# ------------------------------------------------- planned-limit gate plumbing


def test_verify_gate_planned_limit_replaces_registry_fallback(config_dir: Path):
    """Verify-phase2 Fix 2: verified=227 was judged against registry 140 even
    though the stage was planned with --limit 1000. The planned limit is the
    bound; without one the registry fallback still applies — and the subset
    counters stay coherent (verified <= considered <= planned)."""
    config = _config(config_dir)
    counts = {"considered": 829, "verified": 227, "verification_rejected": 196, "unverified": 406}
    assert counts["verified"] <= counts["considered"] <= 1000

    planned = check_stage_record(config, "verify", _stage_record("verify", counts), limit=1000)
    assert planned.ok, planned.detail

    fallback = check_stage_record(config, "verify", _stage_record("verify", counts))
    assert not fallback.ok
    assert "verified=227 > limit=140" in fallback.detail
    assert "limit_source=registry-fallback" in fallback.detail
    assert "unbounded" not in fallback.detail

    over_planned = check_stage_record(config, "verify", _stage_record("verify", counts), limit=100)
    assert not over_planned.ok
    assert "verified=227 > limit=100" in over_planned.detail
    assert "limit_source=planned" in over_planned.detail


def test_score_gate_planned_limit_replaces_registry_fallback(config_dir: Path):
    """Score has the identical defect (registry 140 vs planned/default 500):
    the plumbing is generic, so the score path uses it too."""
    config = _config(config_dir)
    counts = {
        "selected": 300,
        "programmes": 227,
        "out_of_scope": 73,
        "needs_review": 0,
        "failed": 0,
        "written": 227,
    }
    assert counts["programmes"] <= counts["selected"] <= 500

    planned = check_stage_record(config, "score", _stage_record("score", counts), limit=500)
    assert planned.ok, planned.detail

    fallback = check_stage_record(config, "score", _stage_record("score", counts))
    assert not fallback.ok
    assert "programmes=227 > limit=140" in fallback.detail
    assert "limit_source=registry-fallback" in fallback.detail


def test_single_pipeline_run_gate_uses_the_planned_limit(config_dir: Path, tmp_path: Path):
    """run_pipeline passes plan.stages' resolved limits into the gate."""
    runner = FakeRunner(
        {
            "verify": [
                (
                    "stdout",
                    _summary(
                        "verify",
                        {
                            "considered": 829,
                            "verified": 227,
                            "verification_rejected": 196,
                            "unverified": 406,
                        },
                    ),
                )
            ]
        }
    )
    plan = _plan(config_dir, chain="verify", limit=1000, log_dir=tmp_path / "planned-limit-ok")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
    )
    assert result.exit_code == 0 and result.status == "ok", result.failure_reason

    # The same counts with NO planned limit still fail vs the registry 140.
    runner2 = FakeRunner(
        {
            "verify": [
                (
                    "stdout",
                    _summary(
                        "verify",
                        {
                            "considered": 829,
                            "verified": 227,
                            "verification_rejected": 196,
                            "unverified": 406,
                        },
                    ),
                )
            ]
        }
    )
    plan2 = _plan(config_dir, chain="verify", log_dir=tmp_path / "planned-limit-fallback")
    assert plan2.stages[0].limit is None
    result2 = run_pipeline(
        _config(config_dir),
        plan2,
        runner=runner2,
        resource_probes=(lambda: None, lambda _: None),
    )
    assert result2.exit_code == 1 and result2.status == "failed"
    assert "limit_source=registry-fallback" in (result2.failure_reason or "")


def _write_verify_events_run(tmp_path: Path, *, planned_limit: int | None) -> Path:
    run_dir = tmp_path / "recorded-verify"
    run_dir.mkdir(parents=True, exist_ok=True)
    stage_start = {
        "event": "stage.start",
        "run_id": "recorded-run",
        "ts": "2026-12-01T00:00:00+00:00",
        "stage": "verify",
        "index": 1,
        "categories": ["llm"],
        "count_key": "verified",
        "items_in": None,
        "started_at": "2026-12-01T00:00:00+00:00",
    }
    if planned_limit is not None:
        stage_start["limit"] = planned_limit
    events = [
        {
            "event": "run.start",
            "run_id": "recorded-run",
            "ts": "2026-12-01T00:00:00+00:00",
            "chain": ["verify"],
            "limit": planned_limit,
            "stage_limits": {},
            "started_at": "2026-12-01T00:00:00+00:00",
            "dry_run": False,
        },
        stage_start,
        {
            "event": "stage.end",
            "run_id": "recorded-run",
            "ts": "2026-12-01T00:01:00+00:00",
            "stage": "verify",
            "index": 1,
            "counts": {
                "considered": 829,
                "verified": 227,
                "verification_rejected": 196,
                "unverified": 406,
            },
            "duration_s": 60.0,
            "items_out": 227,
            "returncode": 0,
        },
        {
            "event": "run.end",
            "run_id": "recorded-run",
            "ts": "2026-12-01T00:01:00+00:00",
            "status": "ok",
            "exit_code": 0,
            "duration_s": 60.0,
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )
    return run_dir


def test_standalone_real_work_gate_uses_recorded_stage_start_limit(
    config_dir: Path, tmp_path: Path
):
    """The standalone gates path reads the planned limit off stage.start."""
    from fmd.orchestrate.pipeline_gates import check_real_work

    config = _config(config_dir)
    planned_dir = _write_verify_events_run(tmp_path, planned_limit=1000)
    results = check_real_work(config, ["verify"], events_path=planned_dir)
    assert results[0].ok, results[0].detail

    fallback_dir = _write_verify_events_run(tmp_path / "second", planned_limit=None)
    results = check_real_work(config, ["verify"], events_path=fallback_dir)
    assert not results[0].ok
    assert "limit_source=registry-fallback" in results[0].detail


def test_score_gate_accepts_an_idempotent_all_skipped_run(config_dir: Path):
    """The drained13s regression: re-evaluating scored programmes is real work.

    Six drain cycles each evaluated 2 programmes and skipped both as already
    scored with the same (claims_hash, scorer_version, weights_version). That is
    a correct no-op for the database, not an empty run: the aggregate gate must
    pass. A run where nothing was evaluated is still a failure.
    """
    config = _config(config_dir)
    all_skipped = [
        [_stage_record("score", {"selected": 2, "programmes": 2, "skipped": 2, "written": 0})]
        for _ in range(6)
    ]
    assert real_work_gate_failures(config, ["score"], all_skipped) == []

    nothing_evaluated = [
        [_stage_record("score", {"selected": 2, "programmes": 0, "skipped": 0, "written": 0})]
        for _ in range(6)
    ]
    failures = real_work_gate_failures(config, ["score"], nothing_evaluated)
    assert len(failures) == 1
    assert "done=0 < selected=12" in failures[0].detail


@pytest.mark.parametrize(
    ("counts", "ok", "expected", "detail"),
    [
        # Idempotent rerun: every programme evaluated, none appended.
        ({"selected": 2, "programmes": 2, "skipped": 2, "written": 0}, True, True, "programmes=2"),
        # Nothing evaluated: the green exit is not work.
        ({"selected": 2, "programmes": 0, "skipped": 0, "written": 0}, True, False, "zero work"),
        # New rows written.
        ({"selected": 1, "programmes": 1, "skipped": 0, "written": 1}, True, True, "programmes=1"),
        # An error is never excused by evaluated programmes.
        (
            {"selected": 2, "programmes": 2, "skipped": 2, "written": 0},
            False,
            False,
            "stage failed",
        ),
    ],
)
def test_score_gate_judges_evaluated_programmes(
    config_dir: Path,
    counts: dict[str, int],
    ok: bool,
    expected: bool,
    detail: str,
):
    result = check_stage_record(_config(config_dir), "score", _stage_record("score", counts, ok=ok))
    assert result.ok is expected
    assert detail in result.detail


def test_pipeline_run_defers_real_work_gates_when_asked(config_dir: Path, tmp_path: Path):
    """A drain cycle never fails on its own gates; the CLI judges the aggregate."""
    runner = FakeRunner({})  # score exits 0 but prints no summary at all
    plan = _plan(config_dir, chain="score", limit=5, log_dir=tmp_path / "gate-deferred")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, lambda _: None),
        enforce_gates=False,
    )
    assert result.exit_code == 0 and result.status == "ok"
    assert result.failure_reason is None
    events = read_events(result.log_dir)
    assert not [event for event in events if event["event"] == "run.gate_failed"]


# --------------------------------------------------------------- chain teardown


def _write_stop_script(tmp_path: Path, *, exit_code: int = 0) -> Path:
    """A fake `serve_local.sh stop` that records it ran and exits as told."""
    marker = tmp_path / "server-stopped"
    script = tmp_path / "serve_local.sh"
    script.write_text(
        f'#!/usr/bin/env bash\ntouch "{marker}"\nexit {exit_code}\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return marker


def _plan_with_server_script(config_dir: Path, script: str, **kwargs: Any):
    """A plan whose server teardown points at an explicit stop script."""
    config = _config(config_dir)
    config = replace(config, server_control={**config.server_control, "script": script})
    return build_plan(
        config,
        chain=kwargs.pop("chain", "crawl,extract,score"),
        run_id="teardown-run",
        log_dir=kwargs.pop("log_dir"),
        parent_env={"PATH": "/usr/bin", "DATABASE_URL": "db"},
        **kwargs,
    )


def test_e2e_plan_keeps_server_for_llm_stages_and_stops_it_at_the_end(config_dir: Path):
    """extract keeps the server for gapfill/verify; the chain stops it once."""
    plan = _plan(config_dir, chain="e2e", limit=5)
    extract = next(s for s in plan.stages if s.id == "extract")
    assert "--keep-server" in extract.argv
    assert plan.stop_server is True
    assert plan.server_script == "scripts/serve_local.sh"


def test_extract_only_plan_drops_keep_server(config_dir: Path):
    """Chain-aware keep-server: with no following server-managed (LLM)
    stage in the plan, extract stops the server itself instead of paying
    a run-end slot restore nothing will use. A following gapfill keeps
    the token; a following db-only stage does not."""
    only = _plan(config_dir, chain="extract", limit=5)
    extract = next(s for s in only.stages if s.id == "extract")
    assert "--keep-server" not in extract.argv

    followed_db = _plan(config_dir, chain="extract,score", limit=5)
    extract = next(s for s in followed_db.stages if s.id == "extract")
    assert "--keep-server" not in extract.argv

    followed_llm = _plan(config_dir, chain="extract,gapfill", limit=5)
    extract = next(s for s in followed_llm.stages if s.id == "extract")
    assert "--keep-server" in extract.argv


def test_keep_after_chain_true_plan_does_not_stop_server(config_dir: Path):
    """An explicit keep_after_chain is the only way to leave the server up."""
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    text = text.replace("  keep_after_chain: false", "  keep_after_chain: true", 1)
    path.write_text(text, encoding="utf-8")
    plan = _plan(config_dir, chain="e2e", limit=5)
    extract = next(s for s in plan.stages if s.id == "extract")
    assert "--keep-server" in extract.argv
    assert plan.stop_server is False


def test_chain_teardown_stops_server_and_records_event(config_dir: Path, tmp_path: Path):
    marker = _write_stop_script(tmp_path)
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 1}))],
            "extract": [("stdout", _summary("extract", {"extracted": 1, "queued": 1}))],
            "score": [
                ("stdout", _summary("score", {"selected": 1, "programmes": 1, "written": 1}))
            ],
        }
    )
    plan = _plan_with_server_script(
        config_dir, str(tmp_path / "serve_local.sh"), log_dir=tmp_path / "run"
    )
    result = run_pipeline(
        _config(config_dir), plan, runner=runner, resource_probes=(lambda: None, lambda _: None)
    )
    assert result.exit_code == 0 and result.status == "ok"
    assert marker.is_file()  # the stop script actually ran
    events = read_events(result.log_dir)
    stops = [e for e in events if e["event"] == "server.stop"]
    assert stops and stops[0]["status"] == "ok"
    # server.stop precedes run.end (cleanup recorded before the verdict).
    kinds = [e["event"] for e in events]
    assert kinds.index("server.stop") < kinds.index("run.end")
    manifest = json.loads((result.log_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["server_teardown"]["status"] == "ok"


def test_chain_teardown_failure_fails_the_run(config_dir: Path, tmp_path: Path):
    """ARCH-22: a failing stop script is recorded AND fails the run — a
    green verdict must never hide a server still holding the GPU."""
    _write_stop_script(tmp_path, exit_code=7)
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 1}))],
            "extract": [("stdout", _summary("extract", {"extracted": 1, "queued": 1}))],
            "score": [
                ("stdout", _summary("score", {"selected": 1, "programmes": 1, "written": 1}))
            ],
        }
    )
    plan = _plan_with_server_script(
        config_dir, str(tmp_path / "serve_local.sh"), log_dir=tmp_path / "run"
    )
    result = run_pipeline(
        _config(config_dir), plan, runner=runner, resource_probes=(lambda: None, lambda _: None)
    )
    assert result.exit_code != 0 and result.status == "failed"
    assert result.failure_reason is not None and "server_teardown_failed" in result.failure_reason
    events = read_events(result.log_dir)
    stops = [e for e in events if e["event"] == "server.stop"]
    assert stops and stops[0]["status"] == "error"
    manifest = json.loads((result.log_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["exit_code"] != 0


def test_chain_teardown_missing_stop_script_fails_the_run(config_dir: Path, tmp_path: Path):
    """W2-C fixback: a server-managed chain whose stop script does not exist
    must not record a benign ``skipped`` and go green with the server up."""
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 1}))],
            "extract": [("stdout", _summary("extract", {"extracted": 1, "queued": 1}))],
            "score": [
                ("stdout", _summary("score", {"selected": 1, "programmes": 1, "written": 1}))
            ],
        }
    )
    plan = _plan_with_server_script(
        config_dir, str(tmp_path / "missing-serve_local.sh"), log_dir=tmp_path / "run"
    )
    assert plan.stop_server is True
    result = run_pipeline(
        _config(config_dir), plan, runner=runner, resource_probes=(lambda: None, lambda _: None)
    )
    assert result.exit_code != 0 and result.status == "failed"
    assert result.failure_reason is not None and "server_teardown_failed" in result.failure_reason
    events = read_events(result.log_dir)
    stops = [e for e in events if e["event"] == "server.stop"]
    assert stops and stops[0]["status"] == "error"
    assert stops[0]["reason"] == "script_missing"
    manifest = json.loads((result.log_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["server_teardown"]["status"] == "error"


def test_chain_teardown_unexecutable_stop_script_fails_the_run(config_dir: Path, tmp_path: Path):
    """An existing but non-executable stop script is a teardown error too."""
    script = tmp_path / "serve_local.sh"
    script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    script.chmod(0o644)
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 1}))],
            "extract": [("stdout", _summary("extract", {"extracted": 1, "queued": 1}))],
            "score": [
                ("stdout", _summary("score", {"selected": 1, "programmes": 1, "written": 1}))
            ],
        }
    )
    plan = _plan_with_server_script(config_dir, str(script), log_dir=tmp_path / "run")
    result = run_pipeline(
        _config(config_dir), plan, runner=runner, resource_probes=(lambda: None, lambda _: None)
    )
    assert result.exit_code != 0 and result.status == "failed"
    events = read_events(result.log_dir)
    stops = [e for e in events if e["event"] == "server.stop"]
    assert stops and stops[0]["status"] == "error"
    assert stops[0]["reason"] == "script_not_executable"


def test_chain_teardown_skipped_when_not_server_managed(config_dir: Path, tmp_path: Path):
    """A chain with no server-managed stage never calls the stop script."""
    marker = _write_stop_script(tmp_path)
    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"planned": 1}))],
            "score": [
                ("stdout", _summary("score", {"selected": 1, "programmes": 1, "written": 1}))
            ],
        }
    )
    plan = _plan_with_server_script(
        config_dir, str(tmp_path / "serve_local.sh"), chain="crawl,score", log_dir=tmp_path / "run"
    )
    assert plan.stop_server is False
    result = run_pipeline(
        _config(config_dir), plan, runner=runner, resource_probes=(lambda: None, lambda _: None)
    )
    assert result.exit_code == 0
    assert not marker.is_file()
    events = read_events(result.log_dir)
    stops = [e for e in events if e["event"] == "server.stop"]
    assert stops and stops[0]["status"] == "skipped"


# ------------------------------------------------------------------ drain loop


class _Closable:
    """The preflight database handle, stubbed: the drain loop is under test."""

    def close(self) -> None:
        pass


def _passing_stage_results(config: Any, plan: Any) -> list[dict[str, Any]]:
    """One stage record per planned stage that meets every registry gate."""
    results: list[dict[str, Any]] = []
    for stage in plan.stages:
        gate = config.gates[stage.id]
        key = gate.real_count_key
        counts = {key: max(gate.real_min_count, 1)} if key else {}
        if gate.real_offered_key:
            # Offered work is the done count: nothing was left over.
            counts[gate.real_offered_key] = max(counts.get(key, 0), 1)
        if gate.real_done_keys and gate.real_offered_key:
            # Every offered item needs a recorded outcome: top up the first
            # done key (extract's count_key is `queued`, its done key is
            # `extracted`, so the raw counts above account for none of it).
            offered = int(counts[gate.real_offered_key])
            done = sum(int(counts.get(done_key, 0)) for done_key in gate.real_done_keys)
            if done < offered:
                first = gate.real_done_keys[0]
                counts[first] = int(counts.get(first, 0)) + (offered - done)
        results.append(
            {
                "stage": stage.id,
                "counts": counts,
                "ok": True,
                "reason": None,
            }
        )
    return results


def _prepare_drain_cli(
    monkeypatch: pytest.MonkeyPatch,
    config_dir: Path,
    runner: FakeRunner,
    pending: Any,
    run_ids: list[str],
) -> None:
    """Real ``run_pipeline`` + drain loop, fake subprocess boundary and queues."""
    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    monkeypatch.setattr("fmd.cli.ensure_schema_current", lambda *a, **k: None)
    monkeypatch.setattr("fmd.cli._database", lambda _: _Closable())
    monkeypatch.setattr("fmd.orchestrate.pipeline.SubprocessRunner", lambda: runner)
    monkeypatch.setattr("fmd.orchestrate.pipeline.query_gpu_telemetry", lambda: None)
    monkeypatch.setattr("fmd.orchestrate.pipeline.query_process_usage", lambda pid=None: None)
    monkeypatch.setattr("fmd.orchestrate.pipeline._store_quality_stats", lambda *a, **k: None)
    monkeypatch.setattr("fmd.cli._drain_probe", lambda *a, **k: next(pending))
    ids = iter(run_ids)
    monkeypatch.setattr("fmd.orchestrate.pipeline._new_run_id", lambda: next(ids))


def test_cli_drain_empty_mid_cycle_continues_and_aggregate_passes(
    config_dir: Path, capsys, monkeypatch
):
    """The drained12 regression: an empty cycle must not abort the drain.

    The first cycle records no score work but the queue is not drained, so the
    loop continues; the second cycle does the work and the aggregate passes.
    """
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    # SequencedRunner advances one script per executed stage call, so the
    # crawl+score chain needs four entries. Crawl is in the chain because a
    # score-only chain advances no probed queue: stage-scoped pending would
    # (correctly) never continue it on frontier work.
    runner = SequencedRunner(
        [
            {"crawl": [("stdout", _summary("crawl", {"planned": 1, "attempted": 1}))]},
            {
                "score": [
                    ("stdout", _summary("score", {"selected": 0, "programmes": 0, "written": 0}))
                ]
            },
            {"crawl": [("stdout", _summary("crawl", {"planned": 1, "attempted": 1}))]},
            {
                "score": [
                    ("stdout", _summary("score", {"selected": 3, "programmes": 3, "written": 3}))
                ]
            },
        ]
    )
    _prepare_drain_cli(
        monkeypatch,
        config_dir,
        runner,
        iter(
            [
                DrainProbe(PendingWork(frontier=True), 0),
                DrainProbe(PendingWork(frontier=True), 0),
                DrainProbe(PendingWork(), 0),
            ]
        ),
        ["cycle-1", "cycle-2"],
    )
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "crawl,score",
            "--until-drained",
            "--max-cycles",
            "10",
            "--no-live",
        ]
    )
    assert code == 0
    assert len(runner.calls) == 4  # the empty cycle did not abort the loop
    assert "real_work gate failed" not in capsys.readouterr().err


def test_cli_drain_all_offered_cycles_without_work_fail_on_the_aggregate(
    config_dir: Path, capsys, monkeypatch, tmp_path: Path
):
    """Cycles that were offered programmes and evaluated none still fail."""
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    # Per-call scripts for the crawl+score chain (crawl advances the frontier
    # queue this drain watches; a score-only chain would not continue at all).
    runner = SequencedRunner(
        [
            {"crawl": [("stdout", _summary("crawl", {"planned": 2, "attempted": 2}))]},
            {
                "score": [
                    ("stdout", _summary("score", {"selected": 2, "programmes": 0, "written": 0}))
                ]
            },
            {"crawl": [("stdout", _summary("crawl", {"planned": 2, "attempted": 2}))]},
            {
                "score": [
                    ("stdout", _summary("score", {"selected": 2, "programmes": 0, "written": 0}))
                ]
            },
        ]
    )
    _prepare_drain_cli(
        monkeypatch,
        config_dir,
        runner,
        iter(
            [
                DrainProbe(PendingWork(frontier=True), 0),
                DrainProbe(PendingWork(frontier=True), 0),
                DrainProbe(PendingWork(frontier=True), 0),
            ]
        ),
        ["cycle-1", "cycle-2"],
    )
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "crawl,score",
            "--max-cycles",
            "2",
            "--no-live",
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "real_work gate failed" in err
    assert "aggregate of 2 runs" in err
    assert "done=0 < selected=4" in err
    manifest = json.loads(
        (tmp_path / "reports" / "pipeline-runs" / "cycle-2" / MANIFEST_FILENAME).read_text(
            encoding="utf-8"
        )
    )
    assert manifest["real_work_gate"]["ok"] is False
    assert manifest["real_work_gate"]["cycles"] == 2


def test_should_continue_cycle_single_shot_never_continues():
    from fmd.orchestrate.pipeline import PendingWork, should_continue_cycle

    ok = RunResult("r", Path("/tmp"), 0, "ok", None)
    assert (
        should_continue_cycle(
            1, ok, drain=False, max_cycles=None, pending=PendingWork(frontier=True)
        )
        is False
    )


_E2E_STAGE_IDS = [
    "crawl",
    "ingest",
    "plan",
    "acquire",
    "extract",
    "gapfill",
    "verify",
    "programmes",
    "score",
]


def test_should_continue_cycle_scopes_pending_to_the_chain():
    from fmd.orchestrate.pipeline import PendingWork, should_continue_cycle

    ok = RunResult("r", Path("/tmp"), 0, "ok", None)
    # Stage-scoped pending (fixback W2-C): an extract-only cycle consumes the
    # extractable queue and gap-fill requests, but it cannot advance the
    # frontier/institution/enumeration queues, so frontier pending must NOT
    # keep an extract-only drain spinning forever.
    for pending in (PendingWork(extractable=True), PendingWork(gapfill_requests=True)):
        assert (
            should_continue_cycle(
                1, ok, drain=True, max_cycles=None, pending=pending, stage_ids=["extract"]
            )
            is True
        )
    for pending in (
        PendingWork(frontier=True),
        PendingWork(institution_domains=True),
        PendingWork(enumeration=True),
    ):
        assert (
            should_continue_cycle(
                1, ok, drain=True, max_cycles=None, pending=pending, stage_ids=["extract"]
            )
            is False
        )
    # A crawl chain advances the crawl-side queues, not the extract queues.
    for pending in (
        PendingWork(frontier=True),
        PendingWork(institution_domains=True),
        PendingWork(enumeration=True),
    ):
        assert (
            should_continue_cycle(
                1, ok, drain=True, max_cycles=None, pending=pending, stage_ids=["crawl"]
            )
            is True
        )
    assert (
        should_continue_cycle(
            1,
            ok,
            drain=True,
            max_cycles=None,
            pending=PendingWork(extractable=True),
            stage_ids=["crawl"],
        )
        is False
    )
    # The e2e chain contains both consumers, so every queue continues it.
    for pending in (
        PendingWork(extractable=True),
        PendingWork(frontier=True),
        PendingWork(institution_domains=True),
        PendingWork(enumeration=True),
        PendingWork(gapfill_requests=True),
    ):
        assert (
            should_continue_cycle(
                1, ok, drain=True, max_cycles=None, pending=pending, stage_ids=_E2E_STAGE_IDS
            )
            is True
        )
    assert (
        should_continue_cycle(
            1, ok, drain=True, max_cycles=None, pending=PendingWork(), stage_ids=_E2E_STAGE_IDS
        )
        is False
    )


def test_cli_extract_only_drain_does_not_spin_on_frontier_pending(
    config_dir: Path, capsys, monkeypatch
):
    """Regression (W2-C fixback): an extract-only ``--until-drained`` loop with
    frontier work pending used to cycle forever, because the continuation
    probe counted queues an extract cycle cannot advance. Scoped pending
    stops after one cycle; the frontier is simply out of this chain's scope.
    """
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    runner = FakeRunner(
        {"extract": [("stdout", _summary("extract", {"extracted": 1, "queued": 1}))]}
    )
    _prepare_drain_cli(
        monkeypatch,
        config_dir,
        runner,
        iter(
            [
                DrainProbe(PendingWork(frontier=True), 0),
                DrainProbe(PendingWork(frontier=True), 0),
                DrainProbe(PendingWork(frontier=True), 0),
            ]
        ),
        ["cycle-1", "cycle-2", "cycle-3"],
    )
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "extract",
            "--until-drained",
            "--no-live",
        ]
    )
    assert code == 0
    assert len(runner.calls) == 1


def test_should_continue_cycle_stops_when_only_backoff_waits():
    """Rows parked behind a retry stamp are not pending: no busy-loop."""
    from fmd.orchestrate.pipeline import PendingWork, should_continue_cycle

    ok = RunResult("r", Path("/tmp"), 0, "ok", None)
    # probe_pending_work reports nothing claimable while every row is parked
    # (the frontier query filters on next_allowed_at), so the loop stops
    # instead of cycling until the cap while a cooldown runs out.
    assert should_continue_cycle(1, ok, drain=True, max_cycles=None, pending=PendingWork()) is False


def test_should_continue_cycle_respects_max_cycles_and_failure():
    from fmd.orchestrate.pipeline import PendingWork, should_continue_cycle

    ok = RunResult("r", Path("/tmp"), 0, "ok", None)
    failed = RunResult("r", Path("/tmp"), 1, "failed", "boom")
    pending = PendingWork(frontier=True)
    assert (
        should_continue_cycle(2, ok, drain=True, max_cycles=2, pending=pending, stage_ids=["crawl"])
        is False
    )
    assert (
        should_continue_cycle(1, ok, drain=True, max_cycles=2, pending=pending, stage_ids=["crawl"])
        is True
    )
    assert (
        should_continue_cycle(
            1, failed, drain=True, max_cycles=None, pending=pending, stage_ids=["crawl"]
        )
        is False
    )


def test_cli_until_drained_repeats_while_pending(config_dir: Path, capsys, monkeypatch):
    """`--until-drained` runs the chain again while any queue has work, then
    stops; the default single-shot is unchanged (covered elsewhere)."""
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    # The drain loop is faked below; the shared dev DB's schema is not an input.
    monkeypatch.setattr("fmd.cli.ensure_schema_current", lambda *a, **k: None)
    seen: list[str] = []

    def fake_run(config, plan, *, runner=None, tick=None, resource_probes=None, enforce_gates=True):
        seen.append(plan.run_id)
        return RunResult(
            plan.run_id, plan.log_dir, 0, "ok", None, _passing_stage_results(config, plan)
        )

    monkeypatch.setattr("fmd.orchestrate.pipeline.run_pipeline", fake_run)
    pending = iter(
        [
            DrainProbe(PendingWork(frontier=True), 0),
            DrainProbe(PendingWork(frontier=True), 0),
            DrainProbe(PendingWork(), 0),
        ]
    )
    monkeypatch.setattr("fmd.cli._drain_probe", lambda *a, **k: next(pending))
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "e2e",
            "--until-drained",
            "--max-cycles",
            "10",
            "--no-live",
        ]
    )
    assert code == 0
    assert len(seen) == 2  # one run while pending, one more, then drained
    assert seen[0] != seen[1]  # each cycle is its own recorded run


def test_cli_max_cycles_with_pending_work_is_reported(config_dir: Path, capsys, monkeypatch):
    """A cap stop that leaves work behind warns and records it in the manifest.

    The cap is an operator bound, not a stage failure: rc stays the last
    cycle's (0 here), but the stop is never silent.
    """
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    # The drain loop is faked below; the shared dev DB's schema is not an input.
    monkeypatch.setattr("fmd.cli.ensure_schema_current", lambda *a, **k: None)
    runs: list[Path] = []

    def fake_run(config, plan, *, runner=None, tick=None, resource_probes=None, enforce_gates=True):
        plan.log_dir.mkdir(parents=True, exist_ok=True)
        (plan.log_dir / MANIFEST_FILENAME).write_text(
            json.dumps({"schema_version": 1, "run_id": plan.run_id, "status": "ok"}),
            encoding="utf-8",
        )
        runs.append(plan.log_dir)
        return RunResult(
            plan.run_id, plan.log_dir, 0, "ok", None, _passing_stage_results(config, plan)
        )

    monkeypatch.setattr("fmd.orchestrate.pipeline.run_pipeline", fake_run)
    monkeypatch.setattr(
        "fmd.cli._drain_probe", lambda *a, **k: DrainProbe(PendingWork(gapfill_requests=True), 0)
    )
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "e2e",
            "--max-cycles",
            "1",
            "--no-live",
        ]
    )
    assert code == 0
    assert len(runs) == 1
    err = capsys.readouterr().err
    assert "stopped at max cycles (1) with pending work" in err
    assert "gapfill_requests=True" in err
    manifest = json.loads((runs[0] / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["drain"] == {
        "stopped": "max_cycles",
        "max_cycles": 1,
        "cycle": 1,
        "pending": {
            "extractable": False,
            "frontier": False,
            "institution_domains": False,
            "enumeration": False,
            "gapfill_requests": True,
        },
    }


def test_cli_max_cycles_without_pending_work_stays_silent(config_dir: Path, capsys, monkeypatch):
    """No pending work: the cap is a clean stop, no warning and no drain metadata."""
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    # The drain loop is faked below; the shared dev DB's schema is not an input.
    monkeypatch.setattr("fmd.cli.ensure_schema_current", lambda *a, **k: None)
    runs: list[Path] = []

    def fake_run(config, plan, *, runner=None, tick=None, resource_probes=None, enforce_gates=True):
        plan.log_dir.mkdir(parents=True, exist_ok=True)
        (plan.log_dir / MANIFEST_FILENAME).write_text(
            json.dumps({"schema_version": 1, "run_id": plan.run_id, "status": "ok"}),
            encoding="utf-8",
        )
        runs.append(plan.log_dir)
        return RunResult(
            plan.run_id, plan.log_dir, 0, "ok", None, _passing_stage_results(config, plan)
        )

    monkeypatch.setattr("fmd.orchestrate.pipeline.run_pipeline", fake_run)
    monkeypatch.setattr("fmd.cli._drain_probe", lambda *a, **k: DrainProbe(PendingWork(), 0))
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "e2e",
            "--max-cycles",
            "1",
            "--no-live",
        ]
    )
    assert code == 0
    assert len(runs) == 1
    err = capsys.readouterr().err
    assert "stopped at max cycles" not in err
    manifest = json.loads((runs[0] / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert "drain" not in manifest


def test_drain_crawl_budget_is_the_due_backlog():
    from fmd.orchestrate.pipeline import drain_crawl_budget

    assert drain_crawl_budget(25049) == 25049
    # An empty frontier still gets one attempt: planning may discover work.
    assert drain_crawl_budget(0) == 1


def test_cli_drain_derives_the_crawl_budget_from_the_frontier(config_dir: Path, monkeypatch):
    """--until-drained sizes crawl from the due backlog, not the global --limit.

    The drained13ad shape: --limit 50 against a 25k frontier consumed 50 refs a
    cycle while discovery enqueued thousands. The derived budget is the queue,
    and the stage timeout scales with it.
    """
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    runner = FakeRunner(
        {
            "crawl": [("stdout", _summary("crawl", {"attempted": 7, "planned": 7}))],
            "score": [
                ("stdout", _summary("score", {"selected": 3, "programmes": 3, "written": 3}))
            ],
        }
    )
    _prepare_drain_cli(
        monkeypatch,
        config_dir,
        runner,
        iter([DrainProbe(PendingWork(frontier=True), 7), DrainProbe(PendingWork(), 0)]),
        ["cycle-1"],
    )
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "crawl,score",
            "--until-drained",
            "--max-cycles",
            "10",
            "--limit",
            "5",
            "--no-live",
        ]
    )
    assert code == 0
    # Crawl consumes the frontier; the other stages keep the operator's --limit.
    assert runner.calls[0]["argv"][-2:] == ["--limit", "7"]
    assert runner.calls[1]["argv"][-2:] == ["--limit", "5"]
    # timeout = base + per-item * budget: the derived run is not killed on the
    # timeout sized for the starved one.
    assert runner.calls[0]["timeout_s"] > 2400


def test_cli_drain_explicit_stage_limit_overrides_the_derived_budget(config_dir: Path, monkeypatch):
    """--stage-limit crawl=N is the operator override; --limit is not."""
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    runner = FakeRunner({"crawl": [("stdout", _summary("crawl", {"attempted": 3, "planned": 3}))]})
    _prepare_drain_cli(
        monkeypatch,
        config_dir,
        runner,
        iter([DrainProbe(PendingWork(frontier=True), 7), DrainProbe(PendingWork(), 0)]),
        ["cycle-1"],
    )
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "crawl",
            "--until-drained",
            "--max-cycles",
            "10",
            "--limit",
            "5",
            "--stage-limit",
            "crawl=3",
            "--no-live",
        ]
    )
    assert code == 0
    assert runner.calls[0]["argv"][-2:] == ["--limit", "3"]


def test_cli_drain_gate_accepts_the_budget_the_crawl_was_given(config_dir: Path, monkeypatch):
    """A derived budget above the registry's small-run bound is still bounded.

    The registry bound (140) catches an unbounded crawl in a bounded run; a
    drain that planned 200 attempts is bounded by the queue-derived budget, so
    the aggregate real-work gate must judge it against that budget.
    """
    from fmd.orchestrate.pipeline import DrainProbe, PendingWork

    runner = FakeRunner(
        {"crawl": [("stdout", _summary("crawl", {"attempted": 200, "planned": 200}))]}
    )
    _prepare_drain_cli(
        monkeypatch,
        config_dir,
        runner,
        iter([DrainProbe(PendingWork(frontier=True), 200), DrainProbe(PendingWork(), 0)]),
        ["cycle-1"],
    )
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "crawl",
            "--until-drained",
            "--max-cycles",
            "10",
            "--no-live",
        ]
    )
    assert code == 0


# --------------------------------------------------------------------- live view


def test_live_renderer_snapshot_plain_and_tty():
    events_path = FIXTURE_RUN / "events.ndjson"
    stream = io.StringIO()
    view = LiveView(
        events_path,
        idle_threshold_s=60.0,
        stream=stream,
        ansi=False,
        now_fn=lambda: "2026-11-30T00:06:40+00:00",
        min_render_interval_s=0.0,
    )
    assert view.poll() is True
    assert view.poll() is False
    view.render(final=True)
    text = stream.getvalue()
    assert "pipeline live" in text
    assert "run=golden-run" in text
    assert "status=failed" in text
    assert "failures=1" in text
    assert "cpu=30.00%" in text and "gpu=90.00%" in text
    assert "[acquire] doc=doc-0004" in text
    assert "done: crawl" in text
    assert "done: acquire" in text and "FAILED:vram_oom" in text
    assert "still running" not in text

    tty = FakeTTY()
    ansi_view = LiveView(events_path, stream=tty, now_fn=lambda: "2026-11-30T00:06:40+00:00")
    assert ansi_view.ansi is True
    ansi_view.poll()
    ansi_view.render()
    assert tty.getvalue().startswith("\x1b[H\x1b[2J")


# ---------------------------------------------------------------------- insights


def test_insights_golden_fixture_exact_numbers():
    report = analyse_run(FIXTURE_RUN)
    assert report["run_id"] == "golden-run"
    assert report["status"] == "failed" and report["exit_code"] == 2
    assert report["duration_s"] == 400.0
    assert report["chain"] == ["crawl", "acquire", "crawl"]
    assert report["source"]["event_count"] == 11

    assert [s["stage"] for s in report["stages"]] == ["crawl", "acquire"]
    crawl, acquire = report["stages"]
    assert crawl["duration_s"] == 100.0 and crawl["exit_code"] == 0
    assert crawl["items_in"] is None and crawl["items_out"] == 60
    assert crawl["throughput_per_s"] == 0.6 and crawl["progress_events"] == 2
    assert crawl["counts"] == {"attempted": 60, "fetched": 30, "planned": 60}
    assert acquire["duration_s"] == 300.0 and acquire["exit_code"] == 2
    assert acquire["items_in"] == 60 and acquire["items_out"] is None
    assert acquire["throughput_per_s"] is None and acquire["reason"] == "vram_oom"

    assert report["bottleneck"] == {
        "stage": "acquire",
        "duration_s": 300.0,
        "share": 0.75,
        "throughput_per_s": None,
    }
    assert report["idle"] == {
        "gap_count": 2,
        "total_idle_s": 387.0,
        "max_gap_s": 298.0,
        "max_gap_stage": "acquire",
        "fraction_of_run": 0.968,
        "threshold_s": 60.0,
    }
    assert report["idle_gaps"] == [
        {"stage": "crawl", "from_s": 1.0, "to_s": 90.0, "gap_s": 89.0},
        {"stage": "acquire", "from_s": 2.0, "to_s": 300.0, "gap_s": 298.0},
    ]
    assert crawl["categories"] == ("network", "frontier")
    assert acquire["categories"] == ("gpu", "ocr")
    assert report["resources"] == {
        "sample_count": 2,
        "gpu_samples": 2,
        "cpu_samples": 2,
        "gpu_idle_fraction": 0.5,
        "cpu_idle_fraction": 0.0,
        "gpu_stages": ["acquire"],
        "gpu_unknown_category_samples": 0,
        "idle_util_threshold_pct": 5.0,
    }
    assert report["restarts"] == {"count": 1, "stages": ["crawl"]}
    assert report["failures"] == {
        "count": 1,
        "by_reason": {"vram_oom": 1},
        "stages": [{"stage": "acquire", "reason": "vram_oom", "index": 2}],
    }
    assert report["findings"] == {
        "failure": True,
        "idle": True,
        "timeout": False,
        "bottleneck": True,
        "zero_work": False,
    }
    assert len(report["recommendations"]) == 5
    assert report["recommendations"][0].startswith("P1: stage 'acquire' failed (vram_oom)")
    assert "idle gap(s)" in report["recommendations"][1]
    rendered = render_insights(report)
    assert "Bottleneck" in rendered and "Recommendations" in rendered
    assert markdown_check(report)


def test_insights_gpu_idle_is_scoped_to_gpu_stages():
    """A network stage's zero GPU counter is not a GPU-idle recommendation."""
    report = analyse_run(FIXTURE_NETWORK)
    resources = report["resources"]
    assert resources["sample_count"] == 2
    assert resources["gpu_samples"] == 0
    assert resources["gpu_idle_fraction"] is None
    assert resources["gpu_stages"] == []
    # The unknown-category sample is UNKNOWN, never counted as 0 % utilisation.
    assert resources["gpu_unknown_category_samples"] == 1
    assert not any("GPU idle" in text for text in report["recommendations"])


def test_insights_zero_work_finding_and_p1_recommendation():
    """A green crawl that fetched nothing is a finding, not progress."""
    report = analyse_run(FIXTURE_ZERO_WORK)
    assert report["status"] == "ok" and report["exit_code"] == 0
    assert report["findings"]["zero_work"] is True
    assert report["findings"]["failure"] is False
    p1 = [text for text in report["recommendations"] if text.startswith("P1:")]
    assert len(p1) == 1
    assert "zero effective work" in p1[0] and "'crawl'" in p1[0]


def test_insights_non_crawl_stage_with_items_out_is_not_zero_work():
    """acquire parsed=10/converted=6/selected=10 is real work, not a no-op."""
    report = analyse_run(FIXTURE_ACQUIRE_OK)
    assert report["findings"]["zero_work"] is False
    assert not any(text.startswith("P1: zero") for text in report["recommendations"])


def test_insights_non_crawl_zero_items_out_is_zero_work():
    """A non-crawl stage whose count_key items_out is 0 is a no-op finding."""
    report = analyse_run(FIXTURE_ACQUIRE_ZERO)
    assert report["findings"]["zero_work"] is True
    p1 = [text for text in report["recommendations"] if text.startswith("P1: zero")]
    assert len(p1) == 1
    # The crawl stage did real work; only acquire is the no-op.
    assert "'acquire'" in p1[0] and "count_key" in p1[0]
    assert "'crawl'" not in p1[0]


def test_insights_cli_fail_on_zero_work(config_dir: Path, capsys, monkeypatch):
    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "insights",
            "--run",
            str(FIXTURE_ZERO_WORK),
            "--json",
            "--fail-on",
            "zero-work",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["findings"]["zero_work"] is True
    assert code == 1


def markdown_check(report: dict[str, Any]) -> bool:
    text = render_insights(report, markdown=True)
    return "| stage | dur_s |" in text and "# Pipeline insights" in text


def test_insights_cli_json_and_fail_on(config_dir: Path, capsys, monkeypatch):
    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "insights",
            "--run",
            str(FIXTURE_RUN),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["idle"]["gap_count"] == 2

    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "insights",
            "--run",
            str(FIXTURE_RUN),
            "--fail-on",
            "failure",
        ]
    )
    assert code == 1
    assert "fail-on triggered: failure" in capsys.readouterr().err

    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "insights",
            "--run",
            str(FIXTURE_RUN),
            "--fail-on",
            "timeout",
        ]
    )
    assert code == 0


def test_insights_cli_fail_on_unmeasured_triggers_and_measured_false_does_not(
    config_dir: Path, capsys, monkeypatch
):
    # Tri-state --fail-on (ARCH-24): a bare events-only run never measured
    # `unknown` (quality finding is None) — that is a failure to measure, so
    # --fail-on unknown must exit 1. A measured False (timeout) must exit 0.
    monkeypatch.setattr("fmd.orchestrate.pipeline_config.resolve_config_dir", lambda _: config_dir)
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "insights",
            "--run",
            str(FIXTURE_RUN),
            "--json",
            "--fail-on",
            "unknown",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["quality"]["findings"]["unknown"] is None
    assert code == 1
    assert "fail-on triggered: unknown" in captured.err

    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "insights",
            "--run",
            str(FIXTURE_RUN),
            "--json",
            "--fail-on",
            "timeout",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["findings"]["timeout"] is False
    assert code == 0


def test_resolve_run_dir_by_id_and_missing(tmp_path: Path, monkeypatch):
    root = tmp_path / "reports" / "pipeline-runs"
    target = root / "my-run"
    target.mkdir(parents=True)
    (target / "events.ndjson").write_text("", encoding="utf-8")
    monkeypatch.setenv("FMD_PIPELINE_RUNS_DIR", str(root))
    assert resolve_run_dir("my-run") == target
    with pytest.raises(PipelineInsightsError, match="no run events"):
        resolve_run_dir("missing-run")


# --------------------------------------------------------------------- gates


def test_gate_matrix_covers_every_stage(config_dir: Path):
    config = _config(config_dir)
    assert set(config.gates) == set(config.stages)
    for stage_id, gate in config.gates.items():
        assert gate.pytest, f"{stage_id} has no pytest node ids"
        assert all("::" in node for node in gate.pytest)
        assert gate.real_count_key, f"{stage_id} has no real-work count key"
        assert gate.real_min_count >= 0
        assert gate.real_limit is None or gate.real_limit > 0
    assert config.gates["crawl"].dry_run_limit == 5
    for gate in config.gates.values():
        for node in gate.pytest:
            assert (REPO_ROOT / node.split("::", 1)[0]).is_file()


def test_gates_dry_run_executes_no_subprocess(config_dir: Path, capsys, monkeypatch):
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a subprocess or stage was executed by a dry-run gate")

    monkeypatch.setattr("fmd.orchestrate.pipeline_gates.subprocess.run", boom)
    monkeypatch.setattr("fmd.orchestrate.pipeline._git_info", lambda _: ("abc123", False))
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "gates",
            "--dry-run",
            "--chain",
            "e2e",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True and payload["total"] == 9
    assert all(result["check"] == "dry_run" for result in payload["results"])


def test_gates_real_work_reports_zero_effective_work_as_warning(config_dir: Path):
    """A drained crawl is a warning in the detail; it does not fail the gate."""
    config = _config(config_dir)
    zero = run_gates(config, ["crawl"], mode="real-work", events_path=FIXTURE_ZERO_WORK)
    assert zero.ok is True
    assert zero.results[0].check == "real_work"
    assert "attempted=10" in zero.results[0].detail
    assert "zero effective work" in zero.results[0].detail
    assert "warning" in zero.results[0].detail

    passed = run_gates(config, ["crawl"], mode="real-work", events_path=FIXTURE_RUN)
    assert passed.ok is True
    assert "attempted=60" in passed.results[0].detail
    assert "zero effective work" not in passed.results[0].detail


def test_gates_real_work_still_fails_a_failed_crawl(config_dir: Path, tmp_path: Path):
    """A hard crawl failure (network abort) is never softened by the zero-work rule."""
    events = [
        json.loads(line)
        for line in (FIXTURE_ZERO_WORK / "events.ndjson").read_text(encoding="utf-8").splitlines()
    ]
    end = next(event for event in events if event["event"] == "stage.end")
    end.update(event="stage.failed", reason="network", returncode=1)
    run_dir = tmp_path / "network-run"
    run_dir.mkdir()
    (run_dir / "events.ndjson").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )

    failed = run_gates(_config(config_dir), ["crawl"], mode="real-work", events_path=run_dir)
    assert failed.ok is False
    assert "stage failed: network" in failed.results[0].detail


def test_gates_real_work_fails_on_unknown_count(config_dir: Path, tmp_path: Path):
    """A missing count stays UNKNOWN and fails; it is never read as zero."""
    events = [
        json.loads(line)
        for line in (FIXTURE_ZERO_WORK / "events.ndjson").read_text(encoding="utf-8").splitlines()
    ]
    end = next(event for event in events if event["event"] == "stage.end")
    end["counts"].pop("attempted")
    run_dir = tmp_path / "unknown-run"
    run_dir.mkdir()
    (run_dir / "events.ndjson").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )

    failed = run_gates(_config(config_dir), ["crawl"], mode="real-work", events_path=run_dir)
    assert failed.ok is False
    assert "attempted=UNKNOWN" in failed.results[0].detail


def test_gates_real_work_accepts_non_crawl_stage_with_items_out(config_dir: Path):
    """acquire parsed=10 passes real-work even though it has no crawl counters."""
    config = _config(config_dir)
    passed = run_gates(config, ["acquire"], mode="real-work", events_path=FIXTURE_ACQUIRE_OK)
    assert passed.ok is True
    assert "parsed=10" in passed.results[0].detail


def test_gates_real_work_passes_a_drained_acquire(config_dir: Path):
    """selected=0 is a drained queue: parsed=0 is the honest outcome.

    The drained13t regression: a healthy crawl-only drain failed the aggregate
    gate with ``acquire: parsed=0 < 1`` although acquire was offered nothing.
    """
    config = _config(config_dir)
    drained = run_gates(config, ["acquire"], mode="real-work", events_path=FIXTURE_ACQUIRE_ZERO)
    assert drained.ok is True
    assert "nothing offered (selected=0)" in drained.results[0].detail


def test_gates_real_work_fails_on_offered_but_unparsed_acquire(config_dir: Path, tmp_path: Path):
    """acquire selected=2 parsed=0: work was offered and none of it parsed."""
    config = _config(config_dir)
    offered = _recorded_stage_run(
        tmp_path, "acquire", {"parsed": 0, "selected": 2}, name="acquire-offered"
    )
    failed = run_gates(config, ["acquire"], mode="real-work", events_path=offered)
    assert failed.ok is False
    assert "done=0 < selected=2" in failed.results[0].detail


def test_gates_real_work_passes_an_empty_extract_queue(config_dir: Path, tmp_path: Path):
    """extract queued=0 extracted=0: nothing was offered, the stage is drained."""
    config = _config(config_dir)
    drained = _recorded_stage_run(
        tmp_path, "extract", {"extracted": 0, "queued": 0}, name="extract-drained"
    )
    report = run_gates(config, ["extract"], mode="real-work", events_path=drained)
    assert report.ok is True
    assert "nothing offered (queued=0)" in report.results[0].detail


def test_gates_real_work_fails_on_a_nonempty_extract_queue_with_zero_extracted(
    config_dir: Path, tmp_path: Path
):
    """extract queued=2 extracted=0: the queue had work and none was extracted."""
    config = _config(config_dir)
    stuck = _recorded_stage_run(
        tmp_path, "extract", {"extracted": 0, "queued": 2}, name="extract-stuck"
    )
    failed = run_gates(config, ["extract"], mode="real-work", events_path=stuck)
    assert failed.ok is False
    assert "done=0 < queued=2" in failed.results[0].detail


def test_gates_real_work_accepts_a_refused_extract(config_dir: Path, tmp_path: Path):
    """A queued document refused with a recorded reason is not a silent loss."""
    config = _config(config_dir)
    refused = _recorded_stage_run(
        tmp_path,
        "extract",
        {"queued": 2, "extracted": 1, "refused": 1},
        name="extract-refused",
    )
    report = run_gates(config, ["extract"], mode="real-work", events_path=refused)
    assert report.ok is True


def test_gates_real_work_fails_an_extract_without_a_queue_count(config_dir: Path):
    """An unrecorded queue is UNKNOWN, never a silent zero: the gate fails."""
    config = _config(config_dir)
    unknown = _stage_record("extract", {"extracted": 0})
    result = check_stage_record(config, "extract", unknown)
    assert result.ok is False
    assert "queued=UNKNOWN" in result.detail


def test_extract_gate_bounds_queued_not_extracted(config_dir: Path):
    """phase-e2e-small-1: extracted=11 > limit=10 must not fail a 10-doc run.

    ``queued`` is the counter ``--limit`` bounds; ``extracted`` legitimately
    exceeds it because the focused gap-fill drain runs whole before the queue
    loop and its successes also bump ``extracted`` (10 queued + 1 focused).
    The upper bound therefore judges ``queued`` while min/offered/done logic
    is unchanged — and ``queued`` over the limit still fails.
    """
    config = _config(config_dir)
    assert config.gates["extract"].real_count_key == "queued"
    assert config.gates["extract"].real_offered_key == "queued"

    focused_extra = _stage_record("extract", {"queued": 10, "extracted": 11})
    passed = check_stage_record(config, "extract", focused_extra, limit=10)
    assert passed.ok, passed.detail

    over_queue = _stage_record("extract", {"queued": 11, "extracted": 11})
    failed = check_stage_record(config, "extract", over_queue, limit=10)
    assert failed.ok is False
    assert "queued=11 > limit=10" in failed.detail
    assert "limit_source=planned" in failed.detail


def test_plan_gate_has_no_upper_bound_because_the_retry_set_exceeds_limit(config_dir: Path):
    """``planned`` is not bounded by ``--limit``: the retry set rides on top.

    plan's argv selects ``--retry-abstained 200`` rows on top of the
    ``--limit`` primary scan (plus reopened rows), and no primary-scan-only
    counter is recorded, so there is no counter the planned limit bounds.
    The gate declares ``limit: null``; even an explicit planned limit must
    not invent a bound. min_count stays 0: an empty plan with candidates
    (every candidate terminal/parked/backed-off) and a zero-candidate plan
    both pass exactly as before.
    """
    config = _config(config_dir)
    assert config.gates["plan"].real_limit is None
    assert config.gates["plan"].real_min_count == 0
    assert config.gates["plan"].real_count_key == "planned"

    over_limit = _stage_record("plan", {"planned": 15, "plan.candidates": 15})
    assert check_stage_record(config, "plan", over_limit, limit=10).ok
    assert check_stage_record(config, "plan", over_limit).ok
    cycles = [[_stage_record("plan", {"planned": 15, "plan.candidates": 15})]]
    assert real_work_gate_failures(config, ["plan"], cycles, limits={"plan": 10}) == []

    empty_with_candidates = _stage_record("plan", {"planned": 0, "plan.candidates": 5})
    assert check_stage_record(config, "plan", empty_with_candidates, limit=10).ok
    assert check_stage_record(config, "plan", empty_with_candidates).ok

    zero_candidates = _stage_record("plan", {"planned": 0, "plan.candidates": 0})
    assert check_stage_record(config, "plan", zero_candidates, limit=10).ok
    assert check_stage_record(config, "plan", zero_candidates).ok


def test_ingest_gate_offered_may_exceed_the_planned_limit(config_dir: Path):
    """Regression: offered work above ``--limit`` is not an upper-bound hit.

    The limit bounds ``inventory_documents`` (documents created this run),
    never ``inventory_considered`` (offered): a run offered 1007 documents
    under a planned limit of 10 passes when every offered document has a
    recorded outcome and only 3 were created.
    """
    config = _config(config_dir)
    counts = {
        "inventory_considered": 1007,
        "inventory_documents": 3,
        "skipped_already_ingested": 900,
        "skipped_dedupe_alias": 100,
        "inventory_not_applicable": 4,
        "skipped": 0,
        "rejected": 0,
    }
    result = check_stage_record(config, "ingest", _stage_record("ingest", counts), limit=10)
    assert result.ok, result.detail


def _recorded_stage_run(root: Path, stage: str, counts: dict[str, int], *, name: str) -> Path:
    """A minimal recorded run: one stage.start/stage.end pair with real counts."""
    run_dir = root / name
    run_dir.mkdir()
    events = [
        {"event": "run.start", "run_id": name, "chain": [stage], "seq": 1},
        {"event": "stage.start", "stage": stage, "index": 1, "categories": ["db"], "seq": 2},
        {
            "event": "stage.end",
            "stage": stage,
            "index": 1,
            "counts": counts,
            "items_out": counts.get("programmes"),
            "returncode": 0,
            "seq": 3,
        },
        {"event": "run.end", "status": "ok", "exit_code": 0, "seq": 4},
    ]
    (run_dir / "events.ndjson").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )
    return run_dir


def test_gates_real_work_catches_an_empty_programme_materialisation(
    config_dir: Path, tmp_path: Path
):
    """programmes=0 is a measured zero: the stage ran and materialised no row."""
    config = _config(config_dir)

    empty = _recorded_stage_run(
        tmp_path, "programmes", {"claims": 4, "programmes": 0, "written": 0}, name="empty"
    )
    failed = run_gates(config, ["programmes"], mode="real-work", events_path=empty)
    assert failed.ok is False
    assert "zero work (programmes=0)" in failed.results[0].detail

    materialised = _recorded_stage_run(
        tmp_path, "programmes", {"claims": 4, "programmes": 2, "written": 2}, name="ok"
    )
    passed = run_gates(config, ["programmes"], mode="real-work", events_path=materialised)
    assert passed.ok is True
    assert "programmes=2" in passed.results[0].detail


def test_gates_real_work_allows_a_min_count_zero_stage_to_be_empty(
    config_dir: Path, tmp_path: Path
):
    """gapfill min_count=0: an empty run is legitimate, not a failed gate."""
    config = _config(config_dir)
    empty = _recorded_stage_run(tmp_path, "gapfill", {"gaps_processed": 0}, name="empty-gapfill")
    report = run_gates(config, ["gapfill"], mode="real-work", events_path=empty)
    assert report.ok is True
    assert "gaps_processed=0" in report.results[0].detail


def test_ingest_gate_passes_a_drained_inventory(config_dir: Path, tmp_path: Path):
    """The drained13z shape: 0 ingested because every document is settled.

    ``inventory_considered`` is the offered count and every visited document
    has a recorded outcome: already ingested, a dedupe alias or declared
    not-applicable. A drained inventory is terminal, not a failed gate.
    """
    config = _config(config_dir)
    drained = _recorded_stage_run(
        tmp_path,
        "ingest",
        {
            "inventory_considered": 6,
            "inventory_documents_scanned": 6,
            "inventory_documents": 0,
            "skipped_already_ingested": 4,
            "skipped_dedupe_alias": 1,
            "inventory_not_applicable": 1,
        },
        name="ingest-drained",
    )
    report = run_gates(config, ["ingest"], mode="real-work", events_path=drained)
    assert report.ok is True
    assert "done=6/inventory_considered=6" in report.results[0].detail


def test_ingest_gate_passes_an_empty_inventory_queue(config_dir: Path, tmp_path: Path):
    """No inventory document at all: a measured 0 offered waives min_count."""
    config = _config(config_dir)
    empty = _recorded_stage_run(
        tmp_path,
        "ingest",
        {"inventory_considered": 0, "inventory_documents": 0},
        name="ingest-empty",
    )
    report = run_gates(config, ["ingest"], mode="real-work", events_path=empty)
    assert report.ok is True
    assert "nothing offered (inventory_considered=0)" in report.results[0].detail


def test_ingest_gate_fails_a_visited_document_with_no_recorded_outcome(
    config_dir: Path, tmp_path: Path
):
    """Offered inventory work that recorded no outcome is a silent no-op."""
    config = _config(config_dir)
    noop = _recorded_stage_run(
        tmp_path,
        "ingest",
        {"inventory_considered": 5, "inventory_documents_scanned": 5, "inventory_documents": 0},
        name="ingest-noop",
    )
    failed = run_gates(config, ["ingest"], mode="real-work", events_path=noop)
    assert failed.ok is False
    assert "done=0 < inventory_considered=5" in failed.results[0].detail


def test_programmes_gate_allows_an_empty_corpus(config_dir: Path, tmp_path: Path):
    """No claim was offered: programmes=0 is the honest materialisation."""
    config = _config(config_dir)
    empty = _recorded_stage_run(
        tmp_path, "programmes", {"claims": 0, "programmes": 0, "written": 0}, name="no-claims"
    )
    report = run_gates(config, ["programmes"], mode="real-work", events_path=empty)
    assert report.ok is True
    assert "nothing offered (claims=0)" in report.results[0].detail


def test_score_gate_passes_a_drained_table(config_dir: Path, tmp_path: Path):
    """Nothing selected is a drained programmes table, not a failed score run."""
    config = _config(config_dir)
    drained = _recorded_stage_run(
        tmp_path, "score", {"selected": 0, "programmes": 0, "written": 0}, name="score-drained"
    )
    report = run_gates(config, ["score"], mode="real-work", events_path=drained)
    assert report.ok is True
    assert "nothing offered (selected=0)" in report.results[0].detail


def test_score_gate_passes_documented_exclusions(config_dir: Path, tmp_path: Path):
    """Selected rows excluded by scope or held for review are outcomes."""
    config = _config(config_dir)
    excluded = _recorded_stage_run(
        tmp_path,
        "score",
        {"selected": 3, "programmes": 0, "out_of_scope": 2, "needs_review": 1},
        name="score-excluded",
    )
    report = run_gates(config, ["score"], mode="real-work", events_path=excluded)
    assert report.ok is True


def test_score_gate_fails_a_selected_programme_with_no_outcome(config_dir: Path, tmp_path: Path):
    """A selected row that is neither scored, excluded, reviewed nor failed is lost."""
    config = _config(config_dir)
    lost = _recorded_stage_run(
        tmp_path, "score", {"selected": 2, "programmes": 0}, name="score-lost"
    )
    failed = run_gates(config, ["score"], mode="real-work", events_path=lost)
    assert failed.ok is False
    assert "done=0 < selected=2" in failed.results[0].detail


def test_acquire_gate_accounts_deferred_and_abstained_as_done(config_dir: Path, tmp_path: Path):
    """`deferred`/`abstained` are recorded acquire outcomes (done_keys):
    a selection fully deferred/abstained is accounted, not a false fail."""
    config = _config(config_dir)
    gate = config.gates["acquire"]
    assert "deferred" in gate.real_done_keys and "abstained" in gate.real_done_keys

    accounted = _recorded_stage_run(
        tmp_path,
        "acquire",
        {"selected": 2, "parsed": 0, "deferred": 1, "abstained": 1},
        name="acquire-deferred-abstained",
    )
    report = run_gates(config, ["acquire"], mode="real-work", events_path=accounted)
    assert report.ok is True

    lost = _recorded_stage_run(
        tmp_path,
        "acquire",
        {"selected": 2, "parsed": 0},
        name="acquire-lost",
    )
    failed = run_gates(config, ["acquire"], mode="real-work", events_path=lost)
    assert failed.ok is False
    assert "done=0 < selected=2" in failed.results[0].detail


def test_resource_sampler_follows_stage_child_pid(config_dir: Path, tmp_path: Path):
    """The CPU probe must read the child doing the work, not the parked parent."""
    seen: list[int | None] = []

    def proc(pid: int | None) -> dict[str, float]:
        seen.append(pid)
        return {"cpu_percent": 5.0}

    runner = FakeRunner({"crawl": [("stdout", _summary("crawl", {"planned": 1}))]})
    plan = _plan(config_dir, chain="crawl", limit=1, log_dir=tmp_path / "run")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, proc),
    )
    assert result.exit_code == 0
    assert 4242 in seen  # FakeRunner's child pid, captured in pid_holder


def test_stage_end_records_tree_peak_distinctly_from_pid_peak(config_dir: Path, tmp_path: Path):
    """Stage end carries the whole-tree peak (grandchild included), labelled."""

    def proc(_pid: int | None) -> dict[str, Any]:
        return {
            "cpu_percent": 5.0,
            "rss_mib": 408.0,
            "rss_tree_mib": 1400.0,
            "rss_tree_source": "descendant_rss",
        }

    runner = FakeRunner({"crawl": [("stdout", _summary("crawl", {"planned": 1}))]})
    plan = _plan(config_dir, chain="crawl", limit=1, log_dir=tmp_path / "run-tree")
    result = run_pipeline(
        _config(config_dir),
        plan,
        runner=runner,
        resource_probes=(lambda: None, proc),
    )

    assert result.exit_code == 0
    events = read_events(result.log_dir)
    samples = [e for e in events if e["event"] == "resource.sample"]
    assert samples and all(e["rss_tree_mib"] == 1400.0 for e in samples)
    end = next(e for e in events if e["event"] == "stage.end" and e["stage"] == "crawl")
    assert end["rss_tree_peak_mib"] == 1400.0
    assert end["rss_tree_peak_mib"] >= 408.0  # tree peak dominates the pid peak
    assert end["rss_tree_peak_source"] == "descendant_rss"

    stats = json.loads((result.log_dir / "logs" / "quality-stats.json").read_text())
    assert stats["rss_tree_peak_mib"] == 1400.0
    assert stats["rss_tree_peak_mib_by_stage"] == {"crawl": 1400.0}
    assert stats["rss_tree_peak_source_by_stage"] == {"crawl": "descendant_rss"}
    # The sampled peak is also frozen as the conversion-phase peak; with
    # injected probes no stage-end unit reading is attempted (UNKNOWN).
    assert end["rss_conversion_tree_peak_mib"] == 1400.0
    assert end["rss_unit_peak_mib"] is None
    assert stats["rss_conversion_tree_peak_mib_by_stage"] == {"crawl": 1400.0}


def test_stage_end_reads_unit_cgroup_peak_after_the_child_dies(
    config_dir: Path, tmp_path: Path, monkeypatch
):
    """Stage end reads the unit cgroup directly when the child pid is dead.

    The child-pid reading is UNKNOWN for a dead pid (the old stale/None
    path); the pipeline process's own unit cgroup still answers, and its
    ``memory.peak`` — including post-window work the stage started in the
    same unit — is recorded as the unit peak, apart from conversion.
    """
    import os

    import fmd.orchestrate.pipeline as pipeline_mod

    own_pid = os.getpid()
    seen: list[int | None] = []

    def fake_tree(pid: int | None = None):
        seen.append(pid)
        if pid == own_pid:
            return {
                "rss_tree_mib": 12800.0,
                "rss_tree_source": "cgroup_memory.peak",
                "rss_tree_cgroup": "/user.slice/fmd-run.scope",
            }
        return None  # the dead stage child (4242) is unmeasurable by pid

    monkeypatch.setattr(pipeline_mod, "query_tree_usage", fake_tree)
    runner = FakeRunner({"crawl": [("stdout", _summary("crawl", {"planned": 1}))]})
    plan = _plan(config_dir, chain="crawl", limit=1, log_dir=tmp_path / "run-unit")
    result = run_pipeline(_config(config_dir), plan, runner=runner)

    assert result.exit_code == 0
    assert own_pid in seen  # the unit reading used this process's cgroup
    events = read_events(result.log_dir)
    end = next(e for e in events if e["event"] == "stage.end" and e["stage"] == "crawl")
    assert end["rss_unit_peak_mib"] == 12800.0
    assert end["rss_unit_peak_source"] == "cgroup_memory.peak"
    assert end["rss_unit_cgroup"] == "/user.slice/fmd-run.scope"
    # No proc sample ever succeeded for the dead child: conversion stays
    # UNKNOWN, never the unit/post-window value misattributed to it.
    assert end["rss_conversion_tree_peak_mib"] is None

    stats = json.loads((result.log_dir / "logs" / "quality-stats.json").read_text())
    assert stats["rss_unit_peak_mib"] == 12800.0
    assert stats["rss_unit_peak_mib_by_stage"] == {"crawl": 12800.0}
    assert stats["rss_conversion_tree_peak_mib"] is None


def test_plan_restarts_the_server_only_when_an_llm_stage_follows_acquire(
    config_dir: Path,
):
    """The plan knows the following stages: chain acquire restarts the
    server (extract follows); a standalone acquire stage does not."""
    chain_plan = _plan(config_dir, chain="e2e", limit=1, log_dir=None)
    chain_acquire = next(s for s in chain_plan.stages if s.id == "acquire")
    assert "--restart-server" in chain_acquire.argv

    solo_plan = _plan(config_dir, stage="acquire", limit=1, log_dir=None)
    solo_acquire = next(s for s in solo_plan.stages if s.id == "acquire")
    assert "--restart-server" not in solo_acquire.argv

    # The CLI default matches the standalone plan: no flag, no restart.
    from fmd.cli import _build_parser

    parser = _build_parser()
    assert parser.parse_args(["acquire", "--phased"]).restart_server is False
    assert parser.parse_args(["acquire", "--phased", "--restart-server"]).restart_server is True


def test_script_wrapper_is_offline(tmp_path: Path):
    import subprocess

    script = REPO_ROOT / "scripts" / "pipeline_insights.py"
    completed = subprocess.run(
        [sys.executable, str(script), str(FIXTURE_RUN), "--json"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        cwd=str(tmp_path),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "packages" / "pipeline")},
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["bottleneck"]["stage"] == "acquire"


def test_insights_threshold_is_configurable():
    strict = analyse_run(FIXTURE_RUN, idle_threshold_s=500.0)
    assert strict["idle"]["gap_count"] == 0
    assert strict["findings"]["idle"] is False


def test_dry_run_pipeline_performs_zero_writes(config_dir: Path, tmp_path: Path):
    """ARCH-24: run_pipeline(dry_run=True) returns before any mkdir, manifest
    or event — the log directory must not exist afterwards."""
    plan = _plan(config_dir, chain="extract", limit=5, log_dir=tmp_path / "dry-run-dir")
    dry_plan = replace(plan, dry_run=True)

    result = run_pipeline(_config(config_dir), dry_plan)

    assert result.status == "dry_run" and result.exit_code == 0
    assert not (tmp_path / "dry-run-dir").exists()


def test_classify_failure_structured_reason_outvotes_stderr_tail():
    """CR-62: the child's recorded reason code is authoritative; a stderr
    tail full of validation words must not outvote a structured VRAM code,
    and vice versa."""
    assert (
        classify_failure(
            ProcessResult(1), "unresolved_span schema validation", "cuda_unavailable_vram"
        )
        == "vram_oom"
    )
    assert (
        classify_failure(ProcessResult(1), "CUDA out of memory", "provenance_span_unresolved")
        == "validation"
    )
    # No structured reason (child died before its summary): tail fallback.
    assert classify_failure(ProcessResult(1), "CUDA out of memory") == "vram_oom"


def test_cli_until_drained_non_extract_chain_requires_max_cycles(config_dir: Path, capsys) -> None:
    """CR-61: --until-drained on a multi-stage chain without --max-cycles is
    refused (rc=2) instead of spinning unboundedly; the extract queue alone
    drains finitely and stays exempt."""
    code = main(
        [
            "--config-dir",
            str(config_dir),
            "pipeline",
            "run",
            "--chain",
            "e2e",
            "--until-drained",
            "--no-live",
        ]
    )
    assert code == 2
    assert "--max-cycles" in capsys.readouterr().err
