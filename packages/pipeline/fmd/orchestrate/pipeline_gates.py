"""Gate matrix runner (doc 21, config/pipeline.yaml ``gates``).

Three checks, all registry-driven and all offline in their default form:

* ``dry-run`` — assert the exact plan for each stage (no stage is executed);
* ``pytest`` — run only the configured offline node ids;
* ``real-work`` — assert a bounded count in a recorded run's ``events.ndjson``
  via :func:`analyse_run`; a crawl with zero effective work (drained frontier)
  is reported as a warning, never a failure.

This module never starts a pipeline stage, a model server or a GPU job. A real
run is always an operator action; this runner only verifies what was recorded.
UNKNOWN counts fail rather than being read as zero.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fmd.orchestrate.pipeline import build_plan
from fmd.orchestrate.pipeline_config import PipelineConfig
from fmd.orchestrate.pipeline_insights import CRAWL_STAGE, EFFECTIVE_COUNT_KEYS, analyse_run
from fmd.paths import find_repo_root

DEFAULT_PYTEST_TIMEOUT_S = 300
_TAIL_CHARS = 2000

PlanFactory = Callable[..., Any]
PytestRunner = Callable[[Sequence[str]], tuple[int, str]]


@dataclass(frozen=True)
class GateResult:
    """One check for one stage; `detail` names the exact failing number."""

    stage: str
    check: str
    ok: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "check": self.check,
            "ok": self.ok,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GateReport:
    """All checks for a selection; one failure fails the whole report."""

    results: tuple[GateResult, ...]

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(result.ok for result in self.results)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "passed": sum(result.ok for result in self.results),
            "total": len(self.results),
            "results": [result.as_dict() for result in self.results],
        }


def _default_pytest_runner(node_ids: Sequence[str]) -> tuple[int, str]:
    """Run the configured node ids from the repository root (offline tests)."""
    repo_root = find_repo_root()
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *node_ids],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=DEFAULT_PYTEST_TIMEOUT_S,
        check=False,
    )
    return completed.returncode, (completed.stdout + completed.stderr)[-_TAIL_CHARS:]


def check_dry_run(
    config: PipelineConfig, stages: Sequence[str], *, plan_factory: PlanFactory = build_plan
) -> list[GateResult]:
    """Assert each stage's exact dry-run plan; execute no stage subprocess."""
    results: list[GateResult] = []
    for stage_id in stages:
        gate = config.gates.get(stage_id)
        if gate is None:
            results.append(GateResult(stage_id, "dry_run", False, "no gate in registry"))
            continue
        try:
            plan = plan_factory(config, stage=stage_id, limit=gate.dry_run_limit)
            planned = list(plan.stages)
            ok = (
                len(planned) == 1
                and planned[0].id == stage_id
                and planned[0].limit == gate.dry_run_limit
            )
            detail = (
                f"one stage={stage_id} limit={gate.dry_run_limit}"
                if ok
                else f"unexpected plan: {[getattr(s, 'id', None) for s in planned]}"
            )
        except Exception as exc:  # a bad gate is a failed gate, never a crash
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(GateResult(stage_id, "dry_run", ok, detail))
    return results


def check_pytest(
    config: PipelineConfig,
    stages: Sequence[str],
    *,
    runner: PytestRunner = _default_pytest_runner,
) -> list[GateResult]:
    """Run only the configured node ids; no network, model or GPU is needed."""
    results: list[GateResult] = []
    for stage_id in stages:
        gate = config.gates.get(stage_id)
        if gate is None:
            results.append(GateResult(stage_id, "pytest", False, "no gate in registry"))
            continue
        try:
            code, tail = runner(gate.pytest)
            ok = code == 0
            detail = (
                f"{len(gate.pytest)} node id(s) passed"
                if ok
                else f"pytest exit={code}: {tail.strip()[-400:]}"
            )
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(GateResult(stage_id, "pytest", ok, detail))
    return results


def check_stage_record(
    config: PipelineConfig, stage_id: str, record: Mapping[str, Any] | None
) -> GateResult:
    """One real-work check for one recorded stage occurrence.

    ``record`` is the stage's folded record (``stage``, ``counts``, ``ok``,
    ``reason``) from either a recorded run's events or a live run's stage
    results; ``None`` means the stage never ran. UNKNOWN counts fail rather
    than being read as zero. A crawl that produced zero effective work is a
    drained frontier: it is reported as a warning in the detail, never a
    failure. A non-crawl stage may be empty only when its registry
    ``min_count`` says so (0); with a positive minimum, zero work fails.
    """
    gate = config.gates.get(stage_id)
    if gate is None:
        return GateResult(stage_id, "real_work", False, "no gate in registry")
    if record is None:
        return GateResult(stage_id, "real_work", False, "stage absent from recorded run")
    counts = record.get("counts") or {}
    key = gate.real_count_key
    value = counts.get(key) if key else None
    problems: list[str] = []
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        problems.append(f"{key or 'count_key'}=UNKNOWN")
    else:
        if value < gate.real_min_count:
            problems.append(f"{key}={value} < min_count={gate.real_min_count}")
        if gate.real_limit is not None and value > gate.real_limit:
            problems.append(f"{key}={value} > limit={gate.real_limit} (unbounded run)")
    recorded_effective = counts.get("effective")
    if isinstance(recorded_effective, (int, float)) and not isinstance(recorded_effective, bool):
        effective: int | None = int(recorded_effective)
    else:
        effective_keys = [name for name in EFFECTIVE_COUNT_KEYS if name in counts]
        effective = sum(int(counts[name]) for name in effective_keys) if effective_keys else None
    notes: list[str] = []
    if stage_id == CRAWL_STAGE:
        # A drained frontier is a normal outcome: every ref was already
        # done or no URL was due. Zero effective work is an honest warning
        # in the detail, never a gate failure; a failed crawl is still
        # caught by the `ok` check below.
        if effective == 0:
            notes.append("zero effective work (already_done/no_due only) - warning")
    elif (
        gate.real_min_count > 0
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == 0
    ):
        # Non-crawl stages record no crawl counters, so `effective` is always
        # 0 for them; judge zero work on the stage's own count_key value. A
        # registry min_count of 0 declares the stage may legitimately be empty.
        problems.append(f"zero work ({key}={value})")
    if record.get("ok") is False:
        problems.append(f"stage failed: {record.get('reason') or 'child_nonzero'}")
    ok = not problems
    detail = (
        f"{key}={value} effective={effective if effective is not None else 'UNKNOWN'}"
        if ok
        else "; ".join(problems)
    )
    if ok and notes:
        detail = f"{detail}; {'; '.join(notes)}"
    return GateResult(stage_id, "real_work", ok, detail)


def check_real_work_records(
    config: PipelineConfig,
    stages: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
) -> list[GateResult]:
    """Real-work checks for ``stages`` against already-folded stage records."""
    return [check_stage_record(config, stage_id, records.get(stage_id)) for stage_id in stages]


def check_real_work(
    config: PipelineConfig, stages: Sequence[str], *, events_path: str | Path
) -> list[GateResult]:
    """Assert bounded work from a recorded run; UNKNOWN and failed stages fail."""
    report = analyse_run(events_path)
    records = {str(stage["stage"]): stage for stage in report["stages"]}
    return check_real_work_records(config, stages, records)


def run_gates(
    config: PipelineConfig,
    stages: Sequence[str],
    *,
    mode: str,
    events_path: str | Path | None = None,
    plan_factory: PlanFactory | None = None,
    pytest_runner: PytestRunner | None = None,
) -> GateReport:
    """Dispatch one gate mode over the selected stage ids."""
    ids = tuple(stages)
    if mode == "dry-run":
        results = check_dry_run(config, ids, plan_factory=plan_factory or build_plan)
    elif mode == "pytest":
        results = check_pytest(config, ids, runner=pytest_runner or _default_pytest_runner)
    elif mode == "real-work":
        if events_path is None:
            raise ValueError("real-work gates need --real-work RUN_DIR")
        results = check_real_work(config, ids, events_path=events_path)
    else:
        raise ValueError(f"unknown gate mode {mode!r}")
    return GateReport(tuple(results))


__all__ = [
    "GateReport",
    "GateResult",
    "check_dry_run",
    "check_pytest",
    "check_real_work",
    "check_real_work_records",
    "check_stage_record",
    "run_gates",
]
