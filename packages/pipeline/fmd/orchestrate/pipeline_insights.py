"""Actionable analysis of a recorded pipeline run (docs 21).

Every number in the report is computed from the recorded NDJSON events. There
are no LLM calls and no estimates: a value that never appeared in the log is
``null`` (UNKNOWN), never zero. Prose is templated from the computed numbers so
a recommendation can always be traced back to a figure in the same report.

The headline check is the idle gap: the old /tmp driver showed 30-second
heartbeats while the job sat idle for 43 minutes in ``uv sync``. We measure the
elapsed distance between consecutive real progress events (including stage
start and stage end) and surface any gap above the configured threshold.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fmd.orchestrate.pipeline_events import events_for_run, read_events

IDLE_UTIL_THRESHOLD_PCT = 5.0
BOTTLENECK_SHARE = 0.5
#: Crawl's effective-work keys (``RunSummary.effective`` for the crawl stage):
#: queue bookkeeping is not work.
EFFECTIVE_COUNT_KEYS = ("fetched", "stored", "deduped", "not_modified", "rejected")
#: The crawl stage has a real double-fetch case (every ref already done or no
#: URL due still yields ``planned > 0``), so its "did real work" signal stays
#: the effective-outcome count. Every other stage is judged on its own
#: ``count_key`` items-out (parsed / extracted / …): a crawl-only definition
#: would report a false zero for them because they record no crawl counters.
CRAWL_STAGE = "crawl"


class PipelineInsightsError(ValueError):
    """Raised when a run cannot be located or its events cannot be analysed."""


def resolve_run_dir(value: str | Path) -> Path:
    """Resolve a run directory, an events.ndjson file, or a run id.

    A run directory is accepted when it has an ``events.ndjson`` *or* a
    ``summary.json`` (a standalone ``fmd <phase>`` run): the latter is read by
    synthesising a minimal event stream, so a standalone phase run is a
    first-class insights target. A bare run id is looked up under
    ``$FMD_PIPELINE_RUNS_DIR`` or the repository's
    ``reports/pipeline-runs/<run_id>``. This is read-only; no run is ever
    started here.
    """
    candidate = Path(value).expanduser()
    if candidate.is_dir() and _is_run_dir(candidate):
        return candidate
    if candidate.is_file() and candidate.name == "events.ndjson":
        return candidate.parent
    if candidate.exists():
        raise PipelineInsightsError(
            f"{candidate} exists but has no events.ndjson or summary.json; "
            "pass a run directory or run id"
        )
    roots: list[Path] = []
    env = os.environ.get("FMD_PIPELINE_RUNS_DIR")
    if env:
        roots.append(Path(env).expanduser())
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / "config" / "countries.yaml").is_file():
            roots.append(parent / "reports" / "pipeline-runs")
            break
    for root in roots:
        target = root / str(value)
        if target.is_dir() and _is_run_dir(target):
            return target
    raise PipelineInsightsError(
        f"no run events found for {value!r}; pass a run directory, an events.ndjson "
        "path, or a run id under reports/pipeline-runs"
    )


def _is_run_dir(path: Path) -> bool:
    """A directory is a run dir when it has events.ndjson or a summary.json."""
    return (path / "events.ndjson").is_file() or (path / "summary.json").is_file()


def _load_events(run_dir: Path) -> list[dict[str, Any]]:
    """Read a run's events, synthesising them from summary.json when absent.

    A standalone ``fmd <phase>`` run writes only ``summary.json``; the logs
    manager normally synthesises ``events.ndjson`` at capture time, but an
    uncaptured run directory still renders by building the same minimal stream
    on the fly. A real ``events.ndjson`` is always preferred and never rewritten.
    """
    if (run_dir / "events.ndjson").is_file():
        return read_events(run_dir)
    from fmd.orchestrate.logs_manager import events_from_summary

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return events_from_summary(summary, run_dir=run_dir)


def _r(value: Any, digits: int = 3) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _stage_records(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold stage events into one record per stage occurrence (index keyed)."""
    records: dict[int, dict[str, Any]] = {}
    for event in events:
        kind = event.get("event")
        if kind == "stage.start":
            index = int(event.get("index", len(records) + 1))
            records[index] = {
                "stage": event.get("stage"),
                "index": index,
                "categories": tuple(str(c) for c in (event.get("categories") or ())),
                "started_at": event.get("started_at") or event.get("ts"),
                "duration_s": None,
                "exit_code": None,
                "items_in": event.get("items_in"),
                # The planned per-stage limit (verify-phase2 Fix 2): carried
                # on the record so the standalone real-work gate judges this
                # run against the bound it was planned with, not the
                # registry fallback. None (UNKNOWN) when unrecorded.
                "limit": (
                    int(event["limit"])
                    if isinstance(event.get("limit"), (int, float))
                    and not isinstance(event.get("limit"), bool)
                    else None
                ),
                "items_out": None,
                "throughput_per_s": None,
                "attempted_throughput_per_s": None,
                "progress_events": 0,
                "counts": {},
                "reason": None,
                "ok": None,
                "progress_elapsed_s": [],
            }
        elif kind == "stage.progress":
            record = records.get(int(event.get("index", 0)))
            if record is None:
                record = next(
                    (r for r in records.values() if r["stage"] == event.get("stage")), None
                )
            if record is not None:
                record["progress_events"] += 1
                elapsed = event.get("elapsed_s")
                if elapsed is not None:
                    record["progress_elapsed_s"].append(float(elapsed))
                if event.get("counts"):
                    record["counts"] = dict(event["counts"])
        elif kind in {"stage.end", "stage.failed"}:
            record = records.get(int(event.get("index", 0)))
            if record is None:
                record = next(
                    (r for r in records.values() if r["stage"] == event.get("stage")), None
                )
            if record is None:
                continue
            record["duration_s"] = _r(event.get("duration_s"))
            record["exit_code"] = event.get("returncode")
            record["items_out"] = event.get("items_out")
            # Consumers keep reading throughput_per_s; for crawl it now
            # carries the attempted-based figure, so prefer the explicit
            # attempted field when a recorded/accounted event provides it
            # (legacy events without it keep their recorded figure).
            attempted_rate = _r(event.get("attempted_throughput_per_s"))
            record["attempted_throughput_per_s"] = attempted_rate
            record["throughput_per_s"] = (
                attempted_rate if attempted_rate is not None else _r(event.get("throughput_per_s"))
            )
            if event.get("counts"):
                record["counts"] = dict(event["counts"])
            # ok derives from the returncode, never from the event kind
            # alone (ARCH-24): a legacy stage.end with returncode != 0 is a
            # failed stage, stage.failed is failed whatever it carries, and
            # a stage.end with no numeric returncode is UNKNOWN (None).
            returncode = event.get("returncode")
            if kind == "stage.failed":
                record["ok"] = False
            elif isinstance(returncode, (int, float)) and not isinstance(returncode, bool):
                record["ok"] = returncode == 0
            else:
                record["ok"] = None
            record["reason"] = (
                event.get("reason") if kind == "stage.failed" or record["ok"] is False else None
            )
            record["ended_at"] = event.get("ts")

    result: list[dict[str, Any]] = []
    for index in sorted(records):
        record = records[index]
        if record["duration_s"] is None and record["started_at"]:
            from datetime import datetime

            try:
                start = datetime.fromisoformat(str(record["started_at"]))
                end = datetime.fromisoformat(str(record.get("ended_at") or ""))
                record["duration_s"] = _r(max((end - start).total_seconds(), 0.0))
            except ValueError:
                pass
        if record["throughput_per_s"] is None:
            duration = record["duration_s"]
            if duration:
                counts = record.get("counts") or {}
                attempted = counts.get("attempted")
                if isinstance(attempted, (int, float)) and not isinstance(attempted, bool):
                    record["throughput_per_s"] = _r(float(attempted) / duration)
                    if record.get("attempted_throughput_per_s") is None:
                        record["attempted_throughput_per_s"] = record["throughput_per_s"]
                elif (
                    str(record.get("stage") or "") != CRAWL_STAGE
                    and record["items_out"] is not None
                ):
                    # Crawl without an attempted counter stays UNKNOWN here:
                    # items_out is planned (discovery), not fetches tried.
                    record["throughput_per_s"] = _r(record["items_out"] / duration)
        record.pop("progress_elapsed_s", None)
        result.append(record)
    return result


def _effective_count(counts: dict[str, Any]) -> int | None:
    """Real outcomes from a stage's counts; UNKNOWN when none were recorded."""
    if "effective" in counts:
        value = counts["effective"]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
        return None
    present = [key for key in EFFECTIVE_COUNT_KEYS if key in counts]
    if not present:
        return None
    return sum(int(counts[key]) for key in present)


def _stage_zero_work(stage: dict[str, Any]) -> bool:
    """True when a completed stage produced no real outcome (a green no-op).

    Crawl keeps the effective-work definition (``_effective_count`` == 0). Every
    other stage is judged on its own ``count_key`` items-out: ``items_out == 0``
    is zero work. A missing ``items_out`` is UNKNOWN, never zero, so it is never
    reported as a no-op.
    """
    if str(stage.get("stage") or "") == CRAWL_STAGE:
        return _effective_count(stage.get("counts") or {}) == 0
    items_out = stage.get("items_out")
    if isinstance(items_out, (int, float)) and not isinstance(items_out, bool):
        return int(items_out) == 0
    return False


def _zero_work_stages(stages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stages that completed with zero real outcomes (a green no-op run)."""
    return [stage for stage in stages if _stage_zero_work(stage)]


def _idle_gaps(
    stages: Iterable[dict[str, Any]], *, events: Iterable[dict[str, Any]], threshold_s: float
) -> list[dict[str, Any]]:
    """Gaps between real activity points, threshold inclusive-only above.

    A gap that begins at an in-flight ``status=started`` progress line is a
    document still being worked on, not an idle host, so it is not reported.
    """
    points_by_stage: dict[str, list[tuple[float, bool]]] = {}
    for event in events:
        if event.get("event") == "stage.progress" and event.get("elapsed_s") is not None:
            in_flight = "status=started" in str(event.get("raw") or "")
            points_by_stage.setdefault(str(event.get("stage")), []).append(
                (float(event["elapsed_s"]), in_flight)
            )
    gaps: list[dict[str, Any]] = []
    for stage in stages:
        points = [(0.0, False)]
        points.extend(sorted(points_by_stage.get(str(stage["stage"]), [])))
        duration = stage.get("duration_s")
        if duration is not None:
            points.append((float(duration), False))
        for (start, start_in_flight), (end, _end_in_flight) in zip(
            points, points[1:], strict=False
        ):
            gap = round(end - start, 3)
            if gap > threshold_s and not start_in_flight:
                gaps.append(
                    {
                        "stage": stage["stage"],
                        "from_s": round(start, 3),
                        "to_s": round(end, 3),
                        "gap_s": gap,
                    }
                )
    return gaps


def _resources(
    events: Iterable[dict[str, Any]], stages: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    """Bucket resource samples by stage category (doc 21 §6).

    GPU idleness is only meaningful on stages declared ``gpu`` in the registry.
    A network/DB stage that happens to expose a GPU counter must not create a
    false GPU-idle recommendation. Samples whose stage category was never
    recorded are UNKNOWN (counted separately), never silently treated as 0 %.
    """
    categories = {
        str(stage["stage"]): frozenset(str(c) for c in (stage.get("categories") or ()))
        for stage in stages
    }
    gpu_by_stage: dict[str, list[float]] = {}
    cpu: list[float] = []
    samples = 0
    unknown_gpu = 0
    for event in events:
        if event.get("event") != "resource.sample":
            continue
        samples += 1
        stage_name = str(event.get("stage") or "")
        value = event.get("gpu_util_pct")
        if value is not None:
            declared = categories.get(stage_name)
            if not declared:
                # Missing/empty category: UNKNOWN, never a measured 0 %.
                unknown_gpu += 1
            elif "gpu" in declared:
                gpu_by_stage.setdefault(stage_name, []).append(float(value))
        value = event.get("cpu_percent")
        if value is not None:
            cpu.append(float(value))

    gpu = [sample for values in gpu_by_stage.values() for sample in values]

    def idle_fraction(values: list[float]) -> float | None:
        if not values:
            return None
        return round(sum(1 for v in values if v < IDLE_UTIL_THRESHOLD_PCT) / len(values), 3)

    return {
        "sample_count": samples,
        "gpu_samples": len(gpu),
        "cpu_samples": len(cpu),
        "gpu_idle_fraction": idle_fraction(gpu),
        "cpu_idle_fraction": idle_fraction(cpu),
        "gpu_stages": sorted(gpu_by_stage),
        "gpu_unknown_category_samples": unknown_gpu,
        "idle_util_threshold_pct": IDLE_UTIL_THRESHOLD_PCT,
    }


def _recommendations(
    *,
    stages: list[dict[str, Any]],
    bottleneck: dict[str, Any] | None,
    gaps: list[dict[str, Any]],
    failures: dict[str, Any],
    resources: dict[str, Any],
    restarts: dict[str, Any],
    zero_work: list[dict[str, Any]],
) -> list[str]:
    out: list[str] = []
    if zero_work:
        crawl_names = [
            f"'{stage['stage']}'"
            for stage in zero_work
            if str(stage.get("stage") or "") == CRAWL_STAGE
        ]
        other = [stage for stage in zero_work if str(stage.get("stage") or "") != CRAWL_STAGE]
        if crawl_names:
            out.append(
                f"P1: zero effective work in {', '.join(crawl_names)} — every ref "
                "was already done or no URL was due; a green exit is not progress. "
                "Discover new sources before rerunning."
            )
        if other:
            names = ", ".join(f"'{stage['stage']}'" for stage in other)
            out.append(
                f"P1: zero work in {names} — the stage's own count_key items_out "
                "was 0; inspect the empty input rather than reading the green exit "
                "as progress."
            )
    if failures["count"]:
        first = failures["stages"][0]
        out.append(
            f"P1: stage '{first['stage']}' failed ({first['reason']}); fix the child "
            "exit before rerunning the chain — a failed stage never counts as success."
        )
    if gaps:
        worst = max(gaps, key=lambda g: g["gap_s"])
        out.append(
            f"P1: {len(gaps)} idle gap(s) over {sum(g['gap_s'] for g in gaps):.1f}s; "
            f"worst is {worst['gap_s']:.1f}s in stage '{worst['stage']}' "
            f"({worst['from_s']:.1f}s→{worst['to_s']:.1f}s) — inspect setup/uv sync "
            "and model readiness, not throughput."
        )
    if bottleneck and bottleneck["share"] and bottleneck["share"] >= BOTTLENECK_SHARE:
        rate = bottleneck["throughput_per_s"]
        rate_text = f"{rate} items/s" if rate is not None else "UNKNOWN items/s"
        out.append(
            f"P2: bottleneck is '{bottleneck['stage']}' at {bottleneck['duration_s']:.1f}s "
            f"({bottleneck['share']:.0%} of run, {rate_text}) — tune this stage first."
        )
    gpu_idle = resources["gpu_idle_fraction"]
    if gpu_idle is not None and gpu_idle >= 0.5 and resources["gpu_samples"]:
        out.append(
            f"P2: GPU idle in {gpu_idle:.0%} of {resources['gpu_samples']} samples "
            "— check CPU-bound preprocessing or server readiness around the GPU stage."
        )
    if restarts["count"]:
        out.append(
            f"P3: {restarts['count']} repeated stage occurrence(s) "
            f"({', '.join(restarts['stages'])}) — confirm these were intended retries."
        )
    if not out:
        out.append("OK: no idle gaps, child failures or dominant bottleneck detected.")
    return out


def analyse_run(path: str | Path, *, idle_threshold_s: float = 60.0) -> dict[str, Any]:
    """Compute the complete insights report for one run directory.

    The report combines the event-derived analysis (stages, idle, resources)
    with the logs manager's stored quality stats (not-cached reasons, T3,
    UNKNOWN, per-tier, VRAM peak, pages/s, phase-1 insights, incidents). The
    quality block is computed on demand when it was never stored, so an old run
    directory still renders the full picture.
    """
    if idle_threshold_s < 0:
        raise PipelineInsightsError("idle threshold must not be negative")
    run_dir = resolve_run_dir(path)
    events = _load_events(run_dir)
    if not events:
        raise PipelineInsightsError(f"no events in {run_dir}")

    # A log dir can hold several cycles (a drain repeats the chain). Report the
    # latest one and scope every event-derived number to it: run.end is the
    # last cycle's, so cycle 1's id must never label it.
    run_starts = [event for event in events if event.get("event") == "run.start"]
    run_start = run_starts[-1] if run_starts else {}
    run_id = run_start.get("run_id") or (events[0].get("run_id") if events else None)
    scoped = events_for_run(events, run_id)
    run_end = next((e for e in reversed(scoped) if e.get("event") == "run.end"), {})
    chain = [str(s) for s in (run_start.get("chain") or [])]
    restarts = {
        "count": len(chain) - len(set(chain)),
        "stages": sorted({s for s in chain if chain.count(s) > 1}),
    }

    stages = _stage_records(scoped)
    gaps = _idle_gaps(stages, events=scoped, threshold_s=idle_threshold_s)
    total_duration = _r(run_end.get("duration_s")) or sum(s["duration_s"] or 0.0 for s in stages)
    idle_total = _r(sum(g["gap_s"] for g in gaps))

    failed_stages = [
        {"stage": s["stage"], "reason": s["reason"], "index": s["index"]}
        for s in stages
        if s["ok"] is False
    ]
    by_reason: dict[str, int] = {}
    for entry in failed_stages:
        reason = str(entry["reason"] or "child_nonzero")
        by_reason[reason] = by_reason.get(reason, 0) + 1
    failures = {
        "count": len(failed_stages),
        "by_reason": dict(sorted(by_reason.items())),
        "stages": failed_stages,
    }

    bottleneck: dict[str, Any] | None = None
    with_duration = [s for s in stages if s["duration_s"] is not None]
    if with_duration and total_duration:
        worst = max(with_duration, key=lambda s: s["duration_s"] or 0.0)
        share = _r((worst["duration_s"] or 0.0) / total_duration)
        bottleneck = {
            "stage": worst["stage"],
            "duration_s": worst["duration_s"],
            "share": share,
            "throughput_per_s": worst["throughput_per_s"],
        }

    resources = _resources(scoped, stages)
    zero_work = _zero_work_stages(stages)
    recommendations = _recommendations(
        stages=stages,
        bottleneck=bottleneck,
        gaps=gaps,
        failures=failures,
        resources=resources,
        restarts=restarts,
        zero_work=zero_work,
    )

    findings = {
        "failure": failures["count"] > 0,
        "idle": bool(gaps),
        "timeout": "timeout" in by_reason,
        "bottleneck": bool(
            bottleneck and bottleneck["share"] and bottleneck["share"] >= BOTTLENECK_SHARE
        ),
        "zero_work": bool(zero_work),
    }

    quality = _quality_block(run_dir, run_id)

    return {
        "schema_version": 1,
        "run_id": run_id,
        "status": run_end.get("status", "unknown"),
        "exit_code": run_end.get("exit_code"),
        "started_at": run_start.get("started_at") or run_start.get("ts"),
        "ended_at": run_end.get("ts"),
        "duration_s": _r(run_end.get("duration_s")),
        "git_sha": run_start.get("git_sha"),
        "config_sha256": run_start.get("config_sha256"),
        "chain": chain,
        "idle_threshold_s": idle_threshold_s,
        "stages": stages,
        "bottleneck": bottleneck,
        "idle": {
            "gap_count": len(gaps),
            "total_idle_s": idle_total,
            "max_gap_s": _r(max((g["gap_s"] for g in gaps), default=None)),
            "max_gap_stage": max(gaps, key=lambda g: g["gap_s"])["stage"] if gaps else None,
            "fraction_of_run": _r(idle_total / total_duration) if total_duration else None,
            "threshold_s": idle_threshold_s,
        },
        "idle_gaps": gaps,
        "resources": resources,
        "restarts": restarts,
        "failures": failures,
        "quality": quality,
        "findings": findings,
        "recommendations": recommendations,
        "source": {
            "events_path": str(run_dir / "events.ndjson"),
            "events_synthesised": not (run_dir / "events.ndjson").is_file(),
            "event_count": len(scoped),
            "events_total": len(events),
        },
    }


def _quality_block(run_dir: Path, run_id: str | None = None) -> dict[str, Any]:
    """The logs-manager quality stats for a run (stored, else computed on demand).

    Reads this run's own stored report first (``logs/<run_id>/quality-stats.json``).
    The latest report at the logs root is accepted only when it is this run's:
    in a shared log dir it belongs to another cycle otherwise, and mixing it in
    would relabel one cycle's numbers with another's id. Never raises: a run
    without the durable stores the logs manager needs still renders the
    event-derived report. ``available`` is False only when even the on-demand
    computation failed, and the reason is recorded (never a silent zero).
    """
    from fmd.orchestrate.logs_manager import (
        LogsManagerError,
        compute_run_stats,
        load_run_stats,
    )

    stored = None
    try:
        stored = load_run_stats(run_dir, run_id)
        if stored is None:
            latest = load_run_stats(run_dir)
            if latest is not None and (run_id is None or latest.get("run_id") == run_id):
                stored = latest
    except LogsManagerError:
        stored = None
    if stored is not None:
        return {**stored, "available": True, "stored": True}
    try:
        computed = compute_run_stats(run_dir, run_id=run_id)
    except LogsManagerError as exc:
        return {"available": False, "stored": False, "reason": str(exc), "incidents": []}
    return {**computed, "available": True, "stored": False}


def render_insights(report: dict[str, Any], *, markdown: bool = False) -> str:
    """Render a report as clean plain text or Markdown. Numbers are unchanged."""
    h1 = "# " if markdown else ""
    h2 = "## " if markdown else ""
    lines = [
        f"{h1}Pipeline insights — run {report['run_id']}",
        f"status={report['status']} exit={report['exit_code']} "
        f"duration={report['duration_s']}s git={report['git_sha']}",
        "",
        f"{h2}Stages",
    ]
    if markdown:
        lines.append("| stage | dur_s | exit | items_out | items/s | progress | result |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for stage in report["stages"]:
            lines.append(
                f"| {stage['stage']} | {stage['duration_s']} | {stage['exit_code']} | "
                f"{stage['items_out']} | {stage['throughput_per_s']} | "
                f"{stage['progress_events']} | {stage['reason'] or 'ok'} |"
            )
    else:
        for stage in report["stages"]:
            lines.append(
                f"  {stage['stage']}: dur={stage['duration_s']}s exit={stage['exit_code']} "
                f"in={stage['items_in']} out={stage['items_out']} "
                f"rate={stage['throughput_per_s']}/s progress={stage['progress_events']} "
                f"result={stage['reason'] or 'ok'}"
            )
    bottleneck = report["bottleneck"]
    idle = report["idle"]
    resources = report["resources"]
    lines += [
        "",
        f"{h2}Bottleneck",
        (
            f"  {bottleneck['stage']}: {bottleneck['duration_s']}s "
            f"({bottleneck['share']:.0%} of run)"
            if bottleneck
            else "  UNKNOWN (no stage durations recorded)"
        ),
        "",
        f"{h2}Idle gaps (threshold {idle['threshold_s']}s)",
        f"  count={idle['gap_count']} total={idle['total_idle_s']}s "
        f"max={idle['max_gap_s']}s in {idle['max_gap_stage']} "
        f"fraction_of_run={idle['fraction_of_run']}",
        "",
        f"{h2}Resources",
        f"  samples={resources['sample_count']} gpu_idle={resources['gpu_idle_fraction']} "
        f"cpu_idle={resources['cpu_idle_fraction']}",
        "",
        f"{h2}Failures and restarts",
        f"  failures={report['failures']['count']} by_reason={report['failures']['by_reason']} "
        f"restarts={report['restarts']['count']} "
        f"zero_work={report['findings'].get('zero_work', False)}",
    ]
    lines += _render_quality(report.get("quality") or {}, h2)
    lines += [
        "",
        f"{h2}Recommendations",
    ]
    lines += [f"  {index}. {text}" for index, text in enumerate(report["recommendations"], 1)]
    return "\n".join(lines)


def _render_quality(quality: dict[str, Any], h2: str) -> list[str]:
    """Render the logs-manager quality block (not-cached, T3, UNKNOWN, tiers, VRAM)."""
    if not quality.get("available"):
        return [
            "",
            f"{h2}Quality stats",
            f"  UNAVAILABLE: {quality.get('reason') or 'not computed'}",
        ]
    not_cached = quality.get("not_cached") or {}
    t3 = quality.get("t3") or {}
    unknown = quality.get("unknown") or {}
    flags = quality.get("abstain_flags") or {}
    # QS v7 names the extract-stage section explicitly; pre-v7 stored
    # reports carry it only as ``rejected_claims``.
    rejections = quality.get("stage_rejected_claims") or quality.get("rejected_claims") or {}
    pages = quality.get("pages") or {}
    tiers = quality.get("tiers") or {}
    stored = "stored" if quality.get("stored") else "computed"
    lines = [
        "",
        f"{h2}Quality stats ({stored})",
        f"  not_cached={not_cached.get('count')} by_reason={not_cached.get('by_reason')}",
        f"  t3={t3.get('count')} by_reason={t3.get('by_reason')}",
        f"  unknown={unknown.get('count')} tiers={tiers}",
        f"  abstain_flags={flags.get('count')} by_reason={flags.get('by_reason')} "
        f"unflagged={flags.get('unflagged')}",
        f"  stage_rejected_claims={rejections.get('count')} "
        f"by_reason={rejections.get('by_reason')} by_field={rejections.get('by_field')}",
        f"  pages={pages.get('pages')} pages_per_s={pages.get('pages_per_s')} "
        f"vram_peak_mib={quality.get('vram_peak_mib')} "
        f"rss_peak_mib={quality.get('rss_peak_mib')} "
        f"rss_by_stage={quality.get('rss_peak_mib_by_stage')}",
    ]
    quarantine = quality.get("page_quarantine") or {}
    if quarantine.get("documents"):
        share = quarantine.get("share") or {}
        lines.append(
            f"  page_quarantine documents={quarantine.get('documents')} "
            f"pages={quarantine.get('pages')} by_guard={quarantine.get('by_guard')} "
            f"share_mean={share.get('mean')} share_max={share.get('max')}"
        )
    crawl = quality.get("crawl_insights") or []
    if crawl:
        lines.append(f"  crawl_insights={len(crawl)}")
        for insight in crawl:
            lines.append(f"    - {insight.get('kind')}: {insight}")
    context = quality.get("context_failures") or {}
    if context:
        token_source = context.get("token_source") or {}
        lines.append(
            f"  context_failures: documents={context.get('document_count')} "
            f"measured={token_source.get('measured')} "
            f"estimated={token_source.get('estimated')} "
            f"unknown={token_source.get('unknown')}"
        )
        for label, bucket in (context.get("buckets") or {}).items():
            if not bucket.get("documents"):
                continue
            lines.append(
                f"    {label}: docs={bucket.get('documents')} "
                f"with_extraction={bucket.get('documents_with_extraction')} "
                f"mean_unknown={bucket.get('mean_unknown')} "
                f"rejection_rate={bucket.get('rejection_rate')} "
                f"claims/doc={bucket.get('claims_per_doc')} "
                f"verified_rate={bucket.get('verified_rate')} "
                f"failures={bucket.get('failure_count')} "
                f"failures/1k_tok={bucket.get('failures_per_1k_tokens')}"
            )
    incidents = quality.get("incidents") or []
    lines.append(f"  incidents={len(incidents)}")
    return lines


__all__ = [
    "PipelineInsightsError",
    "analyse_run",
    "render_insights",
    "resolve_run_dir",
]
