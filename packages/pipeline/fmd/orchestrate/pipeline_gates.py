"""Gate matrix runner (doc 21, config/pipeline.yaml ``gates``).

Three checks, all registry-driven and all offline in their default form:

* ``dry-run`` — assert the exact plan for each stage (no stage is executed);
* ``pytest`` — run only the configured offline node ids;
* ``real-work`` — assert a bounded count in a recorded run's ``events.ndjson``
  via :func:`analyse_run`; a crawl with zero effective work (drained frontier)
  is reported as a warning, never a failure. Registry ``cross_stage``
  requirements additionally fail a chain whose upstream materialised work
  produced no downstream outcome.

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


def aggregate_stage_records(
    cycles: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Fold per-cycle stage records into one aggregate record per stage id.

    A drain invocation repeats the same chain, so a stage runs once per cycle.
    Counts are summed across cycles: the aggregate is the invocation's total
    real work, which is what a configured minimum describes. Each occurrence's
    own counts are kept under ``occurrences`` so the per-run upper bound is
    still judged per run (a legitimate total over many cycles may exceed it).
    ``ok`` is true only when every occurrence succeeded; the first recorded
    failure reason is preserved. An UNKNOWN count poisons the aggregate for
    that key: it is reported as UNKNOWN, never silently read as zero.
    """
    folded: dict[str, dict[str, Any]] = {}
    for cycle in cycles:
        for entry in cycle:
            stage_id = str(entry["stage"])
            record = folded.setdefault(
                stage_id,
                {
                    "stage": stage_id,
                    "counts": {},
                    "occurrences": [],
                    "ok": True,
                    "reason": None,
                },
            )
            counts = entry.get("counts") or {}
            for key, value in counts.items():
                if key in record["counts"] and record["counts"][key] is None:
                    continue  # already UNKNOWN: keep it poisoned
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    record["counts"][key] = record["counts"].get(key, 0) + value
                else:
                    record["counts"][key] = None
            record["occurrences"].append(dict(counts))
            if entry.get("ok") is False:
                record["ok"] = False
                record["reason"] = record["reason"] or entry.get("reason") or "child_nonzero"
    return folded


def _counter_total(counts: Mapping[str, Any], keys: Sequence[str]) -> tuple[int | None, list[str]]:
    """Sum registry counters; a recorded non-number is UNKNOWN, never zero.

    An absent key is a measured zero: these are event counters, bumped only
    when the event happens (unlike a stage's items-out counter, which is
    emitted even at zero). A key recorded as UNKNOWN (``None`` or any
    non-number) poisons the total, so it can never be silently read as zero.
    """
    total = 0
    unknown: list[str] = []
    for key in keys:
        if key not in counts:
            continue
        raw = counts[key]
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            total += int(raw)
        else:
            unknown.append(key)
    return (None if unknown else total), unknown


def _counter_breakdown(counts: Mapping[str, Any], keys: Sequence[str]) -> str:
    """``key=value`` for every counter, with UNKNOWN rendered explicitly."""
    parts: list[str] = []
    for key in keys:
        raw = counts.get(key, 0)
        rendered = raw if isinstance(raw, (int, float)) and not isinstance(raw, bool) else "UNKNOWN"
        parts.append(f"{key}={rendered}")
    return " ".join(parts)


def check_stage_record(
    config: PipelineConfig,
    stage_id: str,
    record: Mapping[str, Any] | None,
    *,
    limit: int | None = None,
) -> GateResult:
    """One real-work check for one recorded stage occurrence.

    ``record`` is the stage's folded record (``stage``, ``counts``, ``ok``,
    ``reason``) from either a recorded run's events or a live run's stage
    results; ``None`` means the stage never ran. An aggregate record from
    :func:`aggregate_stage_records` also carries ``occurrences``: the minimum
    is then judged on the summed counts, while the upper bound stays per
    occurrence because ``limit`` bounds one run, not a drain of many. UNKNOWN
    counts fail rather than being read as zero. A crawl that produced zero
    effective work is a drained frontier: it is reported as a warning in the
    detail, never a failure. A non-crawl stage may be empty only when its
    registry ``min_count`` says so (0), or when its registry ``offered_key``
    was recorded as a measured 0: nothing was offered, so the empty run is the
    honest outcome (a crawl-only drain is not a gate failure).

    ``limit`` overrides the registry's per-run upper bound when the caller
    knows the bound the stage was actually planned with (the CLI ``--limit`` /
    ``--stage-limit`` resolved value, or a drain's derived crawl budget).
    Without it the registry value applies as the fallback for genuinely
    unbounded runs. A gate that declares no registry limit (``limit: null``)
    is unbounded by declaration: the planned limit does not invent a bound
    for a counter the stage limit does not bound (plan ``planned`` exceeds
    ``--limit`` via its retry set). Failure details name the source
    (``limit_source=planned`` vs ``limit_source=registry-fallback``) so a
    registry-bound failure can never masquerade as an unbounded run.

    With registry ``done_keys``, every offered item must be accounted for by
    one of them (acquire: ``parsed + refused + needs_review + failed >=
    selected``): a documented refusal or park is an outcome, not a loss.
    ``min_count`` then applies to that done total, and only a selected item
    with no recorded outcome is a failure. UNKNOWN is still a value: an
    unrecorded offered or done count fails.
    """
    gate = config.gates.get(stage_id)
    if gate is None:
        return GateResult(stage_id, "real_work", False, "no gate in registry")
    if record is None:
        return GateResult(stage_id, "real_work", False, "stage absent from recorded run")
    # A gate with no registry limit is declared unbounded: the planned limit
    # must not invent an upper bound the registry deliberately omitted.
    if gate.real_limit is None:
        real_limit = None
    else:
        real_limit = limit if limit is not None else gate.real_limit
    limit_source = "planned" if limit is not None else "registry-fallback"
    counts = record.get("counts") or {}
    occurrences = record.get("occurrences")
    occurrence_count = len(occurrences) if isinstance(occurrences, (list, tuple)) else 0
    key = gate.real_count_key
    value = counts.get(key) if key else None
    # The offered count is the work the stage was handed (acquire: selected
    # snapshots; extract: the queue at cycle start). When it is a measured 0
    # the stage is drained: min_count is waived, but a failed stage still
    # fails. UNKNOWN is a value and fails like any other UNKNOWN count.
    offered_key = gate.real_offered_key
    done_keys = gate.real_done_keys
    offered: int | None = None
    problems: list[str] = []
    if offered_key is not None:
        raw_offered = counts.get(offered_key)
        if isinstance(raw_offered, (int, float)) and not isinstance(raw_offered, bool):
            offered = int(raw_offered)
        else:
            problems.append(f"{offered_key}=UNKNOWN (offered)")
    done: int | None = None
    if done_keys:
        done, unknown_done = _counter_total(counts, done_keys)
        problems.extend(f"{done_key}=UNKNOWN (done)" for done_key in unknown_done)
    value_is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not value_is_number:
        problems.append(f"{key or 'count_key'}=UNKNOWN")
    # The stage's real work: with done keys, any recorded outcome (parse,
    # refusal, park, failure) counts; otherwise its own items-out counter.
    work: int | None = (
        done if done_keys and done is not None else (int(value) if value_is_number else None)
    )
    if work is not None:
        if done_keys and offered and work < offered:
            # The offered-vs-done check is the specific diagnosis: one entry
            # per done key shows exactly where the selected items went.
            problems.append(
                f"done={work} < {offered_key}={offered} ({_counter_breakdown(counts, done_keys)})"
            )
        elif work < gate.real_min_count and offered != 0:
            suffix = f" ({_counter_breakdown(counts, done_keys)})" if done_keys else ""
            problems.append(
                f"{'done' if done_keys else key}={work} < min_count={gate.real_min_count}{suffix}"
            )
    if value_is_number:
        if occurrence_count:
            # A run that never recorded the gate's own count is UNKNOWN, never
            # a silent zero in the sum.
            missing = [
                index
                for index, occurrence in enumerate(occurrences, start=1)
                if key not in occurrence
            ]
            if missing:
                problems.append(
                    f"{key}=UNKNOWN in run(s) {', '.join(str(index) for index in missing)}"
                )
            missing_offered = (
                [
                    index
                    for index, occurrence in enumerate(occurrences, start=1)
                    if offered_key not in occurrence
                ]
                if offered_key is not None
                else []
            )
            if missing_offered:
                problems.append(
                    f"{offered_key}=UNKNOWN in run(s) "
                    f"{', '.join(str(index) for index in missing_offered)}"
                )
            if real_limit is not None:
                # `limit` bounds one run: judge every occurrence on its own
                # count, never the legitimate multi-cycle total.
                for index, occurrence in enumerate(occurrences, start=1):
                    occurrence_value = occurrence.get(key)
                    if (
                        isinstance(occurrence_value, (int, float))
                        and not isinstance(occurrence_value, bool)
                        and occurrence_value > real_limit
                    ):
                        problems.append(
                            f"{key}={occurrence_value} > limit={real_limit} "
                            f"in run {index} (limit_source={limit_source})"
                        )
        elif real_limit is not None and value > real_limit:
            problems.append(f"{key}={value} > limit={real_limit} (limit_source={limit_source})")
    recorded_effective = counts.get("effective")
    if isinstance(recorded_effective, (int, float)) and not isinstance(recorded_effective, bool):
        effective: int | None = int(recorded_effective)
    else:
        effective_keys = [name for name in EFFECTIVE_COUNT_KEYS if name in counts]
        effective = sum(int(counts[name]) for name in effective_keys) if effective_keys else None
    notes: list[str] = []
    if stage_id == CRAWL_STAGE:
        # A drained frontier is a normal outcome: every ref was already
        # done, no URL was due, or the outcomes preserved no usable evidence
        # (404/410 rejected, deduped, abstained). Zero effective work is an
        # honest warning in the detail, never a gate failure; a failed crawl
        # is still caught by the `ok` check below.
        if effective == 0:
            notes.append("zero effective work (no stored/not_modified pages) - warning")
    elif gate.real_min_count > 0 and offered != 0 and work is not None and work == 0:
        # Non-crawl stages record no crawl counters, so `effective` is always
        # 0 for them; judge zero work on the stage's own work measure. A
        # registry min_count of 0 declares the stage may legitimately be empty.
        problems.append(f"zero work ({'done' if done_keys else key}=0)")
    if offered == 0 and work == 0:
        # The stage was handed nothing: the empty run is the honest outcome,
        # not a failed gate. This is the drained-queue signal the aggregate
        # gate was missing (a crawl-only drain once failed on parsed=0).
        notes.append(f"nothing offered ({offered_key}=0) - stage drained")
    if record.get("ok") is False:
        problems.append(f"stage failed: {record.get('reason') or 'child_nonzero'}")
    ok = not problems
    label = f"aggregate of {occurrence_count} runs: " if occurrence_count > 1 else ""
    if ok:
        measured = f"{key}={value}"
        if done_keys:
            measured += f" done={done if done is not None else 'UNKNOWN'}"
            if offered is not None:
                measured += f"/{offered_key}={offered}"
        detail = f"{label}{measured} effective={effective if effective is not None else 'UNKNOWN'}"
    else:
        detail = label + "; ".join(problems)
    if ok and notes:
        detail = f"{detail}; {'; '.join(notes)}"
    return GateResult(stage_id, "real_work", ok, detail)


def check_cross_stage_requirements(
    config: PipelineConfig,
    stages: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
) -> list[GateResult]:
    """Failing cross-stage outcome checks declared in the registry.

    A stage may declare ``real_work.cross_stage``: when its upstream
    ``depends_on`` stage aggregated a positive ``materialised_keys`` count,
    this stage must record at least ``min_outcome`` in ``outcome_key``. This
    catches a green chain whose materialised work produced no published output
    (e.g. programmes materialised but score's shortlist is empty), without
    weakening the drained/no-op honesty for genuinely empty corpora. UNKNOWN
    counts on either side fail rather than being read as zero. An absent
    upstream record means the gate selection did not include it, so the check
    does not fire; the stage's own record is checked by :func:`check_stage_record`.
    """
    failures: list[GateResult] = []
    for stage_id in stages:
        gate = config.gates.get(stage_id)
        spec = gate.real_cross_stage if gate is not None else None
        if spec is None:
            continue
        upstream = records.get(spec.depends_on)
        record = records.get(stage_id)
        if upstream is None or record is None:
            continue
        upstream_counts = upstream.get("counts") or {}
        outcome_counts = record.get("counts") or {}
        materialised, unknown_upstream = _counter_total(upstream_counts, spec.materialised_keys)
        breakdown = _counter_breakdown(upstream_counts, spec.materialised_keys)
        problems = [f"{spec.depends_on}.{key}=UNKNOWN (materialised)" for key in unknown_upstream]
        triggered = bool(unknown_upstream) or bool(materialised and materialised > 0)
        if triggered:
            raw_outcome = outcome_counts.get(spec.outcome_key)
            if isinstance(raw_outcome, (int, float)) and not isinstance(raw_outcome, bool):
                outcome = int(raw_outcome)
                if outcome < spec.min_outcome:
                    problems.append(
                        f"empty {spec.outcome_label} despite {spec.depends_on}.materialised>0 "
                        f"({breakdown}); {stage_id}.{spec.outcome_key}={outcome} < "
                        f"min_outcome={spec.min_outcome}"
                    )
            else:
                problems.append(f"{stage_id}.{spec.outcome_key}=UNKNOWN (cross_stage)")
        if problems:
            failures.append(GateResult(stage_id, "cross_stage", False, "; ".join(problems)))
    return failures


def check_real_work_records(
    config: PipelineConfig,
    stages: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
    *,
    limits: Mapping[str, int] | None = None,
) -> list[GateResult]:
    """Real-work checks for ``stages`` against already-folded stage records.

    ``limits`` overrides the registry per-run upper bound for the named stages
    (the planned per-stage limit, or a drain's derived crawl budget), never
    the minimum or the done-keys rule. Stages absent from ``limits`` fall
    back to the registry bound. Cross-stage requirements declared in the
    registry are judged on the same folded records.
    """
    effective = limits or {}
    results = [
        check_stage_record(config, stage_id, records.get(stage_id), limit=effective.get(stage_id))
        for stage_id in stages
    ]
    results.extend(check_cross_stage_requirements(config, stages, records))
    return results


def check_real_work(
    config: PipelineConfig, stages: Sequence[str], *, events_path: str | Path
) -> list[GateResult]:
    """Assert bounded work from a recorded run; UNKNOWN and failed stages fail.

    The planned per-stage limit recorded on each ``stage.start`` event is
    passed through as the gate bound (verify-phase2 Fix 2): a recorded run
    planned with --limit 1000 must not be judged against the registry's
    small-run fallback of 140. Stages whose recorded start carried no limit
    keep the registry fallback, named in the failure detail.
    """
    report = analyse_run(events_path)
    records = {str(stage["stage"]): stage for stage in report["stages"]}
    limits = {
        stage_id: int(record["limit"])
        for stage_id, record in records.items()
        if isinstance(record.get("limit"), (int, float))
        and not isinstance(record.get("limit"), bool)
    }
    return check_real_work_records(config, stages, records, limits=limits or None)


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
    "aggregate_stage_records",
    "check_cross_stage_requirements",
    "check_dry_run",
    "check_pytest",
    "check_real_work",
    "check_real_work_records",
    "check_stage_record",
    "run_gates",
]
