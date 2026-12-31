"""Stage-chain orchestration with structured events, raw logs and a manifest.

This layer sits *above* the in-process stage orchestrators. It runs our own
CLI as a child process, one stage at a time, so a chain is exactly the sequence
a human would type. :func:`run_pipeline` is pure with respect to side effects
except for the run directory: the subprocess boundary is injectable, resource
probes are injected from :mod:`fmd.obs.metrics`, and nothing here calls a model.

Invariants enforced here:
  * child env is allowlisted and sanitized (no provider keys are forwarded);
  * fail-fast on any child failure — a failed child is never reported as ok;
  * a timeout TERMs then KILLs the whole process group and says so;
  * counts come only from parsed child output; absent counts stay UNKNOWN.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fmd.obs.metrics import (
    ResourceSampler,
    query_gpu_telemetry,
    query_process_usage,
    query_tree_usage,
    utcnow_iso,
)
from fmd.orchestrate.gpu_phases import is_resource_short_reason
from fmd.orchestrate.pipeline_config import (
    PipelineConfig,
    PipelineConfigError,
    StageSpec,
    build_child_env,
    render_argv,
)
from fmd.orchestrate.pipeline_events import EVENTS_FILENAME, EventLog
from fmd.orchestrate.pipeline_progress import ProgressAccumulator, parse_progress_line
from fmd.orchestrate.pipeline_runner import (
    ProcessResult,
    ProcessRunner,
    SubprocessRunner,
)

if TYPE_CHECKING:
    from fmd.orchestrate.pipeline_gates import GateResult

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"
TAIL_CHARS = 2000

GpuProbe = Callable[[], dict[str, float] | None]
ProcProbe = Callable[[int], dict[str, float] | None]

_OOM = re.compile(r"out of memory|\boom\b|vram|cuda error", re.IGNORECASE)
_VALIDATION = re.compile(r"validat|provenance|span|schema|assertion", re.IGNORECASE)
_NETWORK = re.compile(
    r"connection|dns|tls|ssl|proxy|timeout|timed out|http 4\d\d|429|403", re.IGNORECASE
)


@dataclass(frozen=True)
class PlannedStage:
    """One resolved stage in a run plan."""

    index: int
    id: str
    argv: tuple[str, ...]
    timeout_s: float
    categories: tuple[str, ...]
    count_key: str | None
    limit: int | None
    supports_limit: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "stage": self.id,
            "argv": list(self.argv),
            "timeout_s": self.timeout_s,
            "categories": list(self.categories),
            "count_key": self.count_key,
            "limit": self.limit,
            "supports_limit": self.supports_limit,
        }


@dataclass(frozen=True)
class RunPlan:
    """The complete, executable description of one run."""

    run_id: str
    stages: tuple[PlannedStage, ...]
    limit: int | None
    stage_limits: dict[str, int]
    log_dir: Path
    repo_dir: Path
    work_dir: Path
    child_env: dict[str, str]
    env_summary: dict[str, Any]
    config_sha256: str
    config_path: str
    git_sha: str
    git_dirty: bool | None
    started_at: str
    dry_run: bool
    cli_argv: tuple[str, ...]
    kill_grace_s: float
    #: Chain-level server teardown (set when a server-managed stage runs and
    #: server_control.keep_after_chain is false). ``server_script`` is the stop
    #: script; a teardown failure fails the run (ARCH-22).
    stop_server: bool
    server_script: str | None
    server_stop_timeout_s: float

    def as_dict(self) -> dict[str, Any]:
        """Plan for ``--dry-run`` and the manifest. Never contains env values."""
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "config_sha256": self.config_sha256,
            "config_path": self.config_path,
            "cli_argv": list(self.cli_argv),
            "dry_run": self.dry_run,
            "limit": self.limit,
            "stage_limits": dict(sorted(self.stage_limits.items())),
            "kill_grace_s": self.kill_grace_s,
            "stop_server": self.stop_server,
            "server_script": self.server_script,
            "server_stop_timeout_s": self.server_stop_timeout_s,
            "log_dir": str(self.log_dir),
            "repo_dir": str(self.repo_dir),
            "work_dir": str(self.work_dir),
            "env": self.env_summary,
            "stages": [stage.as_dict() for stage in self.stages],
        }


@dataclass
class RunResult:
    """Final outcome returned to the CLI."""

    run_id: str
    log_dir: Path
    exit_code: int
    status: str
    failure_reason: str | None
    stage_results: list[dict[str, Any]] = field(default_factory=list)


def parse_stage_limits(values: Sequence[str] | None) -> dict[str, int]:
    """Parse repeated ``--stage-limit stage=N`` values into a mapping."""
    parsed: dict[str, int] = {}
    for value in values or ():
        if "=" not in value:
            raise PipelineConfigError(f"--stage-limit must be STAGE=N, got {value!r}")
        stage, raw = value.split("=", 1)
        stage = stage.strip()
        try:
            number = int(raw)
        except ValueError as exc:
            raise PipelineConfigError(f"--stage-limit value must be an integer: {value!r}") from exc
        if not stage or number <= 0:
            raise PipelineConfigError(f"--stage-limit must be STAGE=POSITIVE_INT, got {value!r}")
        parsed[stage] = number
    return parsed


def _new_run_id() -> str:
    from uuid import uuid4

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid4().hex[:8]}"


def _git_info(repo_dir: Path) -> tuple[str, bool | None]:
    """Record the exact checkout a run used; failures stay UNKNOWN, never a lie."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", None
    return (
        sha.stdout.strip() if sha.returncode == 0 else "unknown",
        None if dirty.returncode != 0 else bool(dirty.stdout.strip()),
    )


def build_plan(
    config: PipelineConfig,
    *,
    stage: str | None = None,
    chain: str | None = None,
    limit: int | None = None,
    stage_limits: Mapping[str, int] | None = None,
    log_dir: str | Path | None = None,
    run_id: str | None = None,
    parent_env: Mapping[str, str] | None = None,
    cli_argv: Sequence[str] | None = None,
    started_at: str | None = None,
) -> RunPlan:
    """Resolve a stage or chain into a fully materialised, executable plan."""
    if stage and chain:
        raise PipelineConfigError("use either --stage or --chain, not both")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise PipelineConfigError(f"--limit must be a positive integer, got {limit!r}")
    stage_limits = dict(stage_limits or {})
    for stage_id in stage_limits:
        config.stage(stage_id)  # fail early on a typo

    ids = config.chain({"stage": stage, "chain": chain})
    repo_dir = config.source_path.parent.parent
    resolved_run_id = run_id or _new_run_id()
    resolved_log_dir = (
        Path(log_dir).expanduser().resolve()
        if log_dir is not None
        else repo_dir / str(config.defaults["log_root"]) / resolved_run_id
    )
    child_env, env_summary = build_child_env(
        parent_env if parent_env is not None else os.environ, config
    )
    git_sha, git_dirty = _git_info(repo_dir)

    planned: list[PlannedStage] = []
    specs: list[StageSpec] = []
    for index, stage_id in enumerate(ids, 1):
        spec = config.stage(stage_id)
        specs.append(spec)
        # A global --limit bounds the queue-consuming stages it can bound
        # (supports_limit). A whole-table stage (programmes materialisation)
        # must still run completely: truncating it would leave the score with
        # a partial table. An EXPLICIT --stage-limit is never dropped: it is
        # an error on a stage that cannot honour it (render_argv).
        effective_limit = stage_limits.get(stage_id)
        if effective_limit is None and limit is not None and spec.supports_limit:
            effective_limit = limit
        following = ids[index:]
        following_needs_server = any("llm" in config.stage(sid).categories for sid in following)
        # Chain-aware --keep-server (the mirror of acquire's
        # --restart-server below): the plan is the only place that knows
        # whether an LLM stage follows this stage. A server-managed stage
        # with nothing server-hungry after it (extract-only chain) drops
        # the token and stops the server itself — paying the batched
        # runner's run-end slot restore for geometry nothing will use is
        # pure waste. ``keep_after_chain`` (operator debugging) still
        # keeps it.
        keep_server = following_needs_server or bool(
            config.server_control.get("keep_after_chain", False)
        )
        argv = render_argv(
            spec,
            limit=effective_limit,
            run_dir=resolved_log_dir,
            repo_dir=repo_dir,
            keep_server=keep_server,
        )
        # The phased acquire window stops the text model server; it
        # restarts it only when an LLM stage follows acquire in THIS
        # plan (the plan is the only place that knows). A standalone
        # acquire stage leaves the server stopped instead of paying a
        # restart nothing will use.
        if stage_id == "acquire" and "--restart-server" not in argv and following_needs_server:
            argv = [*argv, "--restart-server"]
        planned.append(
            PlannedStage(
                index=index,
                id=stage_id,
                argv=tuple(argv),
                timeout_s=spec.timeout_for(effective_limit),
                categories=spec.categories,
                count_key=spec.count_key,
                limit=effective_limit,
                supports_limit=spec.supports_limit,
            )
        )

    # A server-managed stage is one whose argv template carries --keep-server
    # (extract --batched). The server must stay up for the LLM stages that
    # follow it, so the stage keeps it; the chain stops it once at the end
    # unless the operator asked to keep it after the chain.
    server_stages = [spec for spec in specs if "--keep-server" in spec.argv_template]
    keep_after_chain = bool(config.server_control.get("keep_after_chain", False))
    stop_server = bool(server_stages) and not keep_after_chain
    server_script = config.server_control.get("script") if server_stages else None
    server_stop_timeout_s = float(config.server_control.get("stop_timeout_s", 60))

    return RunPlan(
        run_id=resolved_run_id,
        stages=tuple(planned),
        limit=limit,
        stage_limits=stage_limits,
        log_dir=resolved_log_dir,
        repo_dir=repo_dir,
        work_dir=(repo_dir / str(config.defaults["work_dir"])).resolve(),
        child_env=child_env,
        env_summary=env_summary,
        config_sha256=config.sha256,
        config_path=str(config.source_path),
        git_sha=git_sha,
        git_dirty=git_dirty,
        started_at=started_at or utcnow_iso(),
        dry_run=False,
        cli_argv=tuple(cli_argv or ()),
        kill_grace_s=float(config.defaults["kill_grace_s"]),
        stop_server=stop_server,
        server_script=server_script,
        server_stop_timeout_s=server_stop_timeout_s,
    )


def format_plan(plan: RunPlan) -> str:
    """Human-readable exact plan for ``--dry-run`` (no subprocess is started)."""
    lines = [
        "DRY RUN — no subprocesses will be executed",
        f"run_id:       {plan.run_id}",
        f"git_sha:      {plan.git_sha} (dirty={plan.git_dirty})",
        f"config:       {plan.config_path} sha256={plan.config_sha256}",
        f"log_dir:      {plan.log_dir}",
        f"work_dir:     {plan.work_dir}",
        f"global limit: {plan.limit if plan.limit is not None else 'UNKNOWN'}",
        f"stage limits: {plan.stage_limits or '{}'}",
        f"kill grace:   {plan.kill_grace_s}s (TERM then KILL)",
        "server:       "
        + (
            f"stop after chain via {plan.server_script} (timeout {plan.server_stop_timeout_s:g}s)"
            if plan.stop_server
            else "kept running (server_control.keep_after_chain) or not server-managed"
        ),
        "env policy:   "
        f"{plan.env_summary['policy']}; inherit={plan.env_summary['inherit']}; "
        f"allowlist={plan.env_summary['allowlist']}",
        "env sanitize: "
        f"names={plan.env_summary['sanitize_names']}; "
        f"patterns={plan.env_summary['sanitize_patterns']}",
        f"env set:      {plan.env_summary['set_names']}",
        f"stages ({len(plan.stages)}):",
    ]
    for stage in plan.stages:
        lines.append(
            f"  {stage.index}/{len(plan.stages)} {stage.id} "
            f"timeout={stage.timeout_s:g}s limit={stage.limit} "
            f"categories={list(stage.categories)} count_key={stage.count_key}"
        )
        lines.append(f"    argv: {' '.join(stage.argv)}")
    return "\n".join(lines)


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json_dumps(payload), encoding="utf-8")
    tmp.replace(path)


def json_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"


def record_drain_stop(log_dir: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Merge the drain-stop verdict into a run's manifest (the run summary).

    ``--until-drained`` decides to stop *after* :func:`run_pipeline` has written
    the manifest, so a cap stop that left work behind is recorded afterwards
    under the ``drain`` key. Keeping this here gives the manifest format one
    owner (the CLI only supplies the payload). Read/modify/write: the existing
    manifest fields are preserved and the write is atomic like the original.
    """
    path = Path(log_dir) / MANIFEST_FILENAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["drain"] = payload
    _write_manifest(path, manifest)
    return manifest


def real_work_gate_failures(
    config: PipelineConfig,
    stages: Sequence[str],
    cycle_stage_results: Sequence[Sequence[dict[str, Any]]],
    *,
    limits: Mapping[str, int] | None = None,
) -> list[GateResult]:
    """Registry real-work gates that the whole invocation did not meet.

    A drain invocation repeats the chain, so the gates are judged on the
    aggregate of every cycle (``aggregate_stage_records``): a single empty
    cycle must never discard the cycles that did produce data, and the run
    still fails when the total misses a configured minimum. Uses the same
    per-stage check as ``fmd pipeline gates --real-work`` so a ``pipeline
    run`` and a standalone gate check can never disagree.

    ``limits`` overrides the registry's per-run upper bound for the named
    stages with the bound each stage was actually planned with: the resolved
    CLI ``--limit`` / ``--stage-limit`` value (and, for a drain's crawl, the
    attempt budget derived from the frontier). The registry's small-run
    bound is only the fallback for stages planned without a limit. Without
    that plumbing a stage planned at 1000 was judged against the registry
    140 on a subset counter (verify ``verified``), failing honest runs.
    """
    from fmd.orchestrate.pipeline_gates import aggregate_stage_records, check_real_work_records

    records = aggregate_stage_records(cycle_stage_results)
    return [
        result
        for result in check_real_work_records(config, stages, records, limits=limits)
        if not result.ok
    ]


def format_real_work_failures(failures: Sequence[GateResult]) -> str:
    """The one failure message shared by a single run and a drain invocation."""
    return "real_work gate failed: " + "; ".join(
        f"stage '{failure.stage}': {failure.detail}" for failure in failures
    )


def record_real_work_gate(log_dir: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Merge the invocation's aggregate real-work verdict into the last manifest.

    The drain loop decides the aggregate verdict after the last cycle's
    manifest was written, exactly like :func:`record_drain_stop`. The
    per-cycle ``status``/``exit_code`` stay what that cycle did; the
    ``real_work_gate`` section records the verdict for the whole invocation so
    the artifact never reads as green when the command failed.
    """
    path = Path(log_dir) / MANIFEST_FILENAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["real_work_gate"] = payload
    _write_manifest(path, manifest)
    return manifest


def _tail(path: Path, chars: int = TAIL_CHARS) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-chars:]


def _final_counts(
    accumulator: ProgressAccumulator, stdout_path: Path, stderr_path: Path
) -> dict[str, int]:
    """Last real counts seen, preferring a final summary over streamed updates."""
    counts = dict(accumulator.counts)
    for path in (stdout_path, stderr_path):
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            update = parse_progress_line(line)
            if update is not None and update.source == "json_counts":
                counts.update(update.counts)
                break
    return dict(sorted(counts.items()))


def _items_out(stage: PlannedStage, counts: dict[str, int]) -> int | None:
    if stage.count_key and stage.count_key in counts:
        return counts[stage.count_key]
    if stage.count_key is None and "documents" in counts:
        return counts["documents"]
    return None


def _stage_throughputs(
    stage_id: str, items_out: int | None, counts: dict[str, int], duration_s: float
) -> tuple[float | None, float | None]:
    """(throughput_per_s, attempted_throughput_per_s) for a stage-end event.

    ``attempted_throughput_per_s`` is ``counts["attempted"] / duration``
    when the stage recorded attempts. For crawl it *is* the headline
    throughput: crawl's ``count_key`` is ``planned`` (discovery), and
    planned/duration reported enqueued-not-attempted work as a fetch rate
    (phase-crawl-1: 30 attempted in 52m33s read against a 0.25 URL/s bar).
    ``throughput_per_s`` keeps its name for existing consumers
    (pipeline_insights, live display) but carries the attempted-based
    figure for crawl; with no ``attempted`` counter a crawl rate is
    UNKNOWN (``None``), never the planned-based figure relabelled. Other
    stages keep items-out/duration. A zero duration is UNKNOWN, not 0.
    """
    attempted = counts.get("attempted")
    attempted_rate: float | None = None
    if isinstance(attempted, (int, float)) and not isinstance(attempted, bool) and duration_s > 0:
        attempted_rate = round(float(attempted) / duration_s, 3)
    if stage_id == "crawl":
        return attempted_rate, attempted_rate
    rate: float | None = None
    if items_out is not None and duration_s > 0:
        rate = round(items_out / duration_s, 3)
    return rate, attempted_rate


def _recorded_failure_reason(stdout_path: Path, stderr_path: Path) -> str | None:
    """The child's own failure reason from its final JSON summary.

    The summary (``RunSummary.as_json``) carries the stable reasons the stage
    recorded (``acquisition_failed:cuda_unavailable_vram``, …). It is the
    authoritative cause; the stderr tail is only the last 2000 characters and
    may be truncated before the real error or dominated by unrelated text.
    """
    for path in (stdout_path, stderr_path):
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            stripped = line.strip()
            if not stripped.startswith("{"):
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            failures = payload.get("failures")
            if not isinstance(failures, list):
                continue
            reasons = [
                str(entry["reason"])
                for entry in failures
                if isinstance(entry, dict) and entry.get("reason")
            ]
            # The LAST summary is authoritative: an empty failures list means
            # no recorded reason, never "keep looking at an older line".
            return reasons[-1] if reasons else None
    return None


def classify_failure(result: ProcessResult, tail: str, recorded_reason: str | None = None) -> str:
    """Map a child failure onto the taxonomy consumed by insights.

    Structured-first (CR-62/ARCH-24): when the child's summary recorded a
    reason code, classification reads ONLY that code — stderr text can never
    outvote ``cuda_unavailable_vram`` with a stray "unresolved_span". The
    tail regexes survive solely as the fallback for children that died
    before writing any summary (spawn failure, hard kill).
    """
    if result.timed_out:
        return "timeout"
    if recorded_reason:
        # A *specific* structured code outvotes the tail entirely. A generic
        # recorded reason (the summary failed without naming a cause) falls
        # through to the tail regexes below rather than masking them.
        if is_resource_short_reason(recorded_reason) or _OOM.search(recorded_reason):
            return "vram_oom"
        if _VALIDATION.search(recorded_reason):
            return "validation"
        if _NETWORK.search(recorded_reason):
            return "network"
    text = f"{tail} {result.signal or ''}"
    if _OOM.search(text):
        return "vram_oom"
    if _VALIDATION.search(text):
        return "validation"
    if _NETWORK.search(text):
        return "network"
    return "child_nonzero"


#: Queues each stage can advance (consume or feed) in one cycle. This is the
#: single stage->queue mapping behind stage-scoped drain pending: an
#: ``extract`` cycle consumes ``extractable`` snapshots and gap-fill
#: re-extraction requests, so frontier/institution/enumeration pending must
#: never keep an extract-only ``--until-drained`` loop spinning. Stages that
#: advance no probed queue (verify/programmes/score/reports/gates) map to
#: nothing here.
STAGE_PENDING_QUEUES: Mapping[str, frozenset[str]] = {
    "crawl": frozenset({"frontier", "institution_domains", "enumeration"}),
    "ingest": frozenset({"institution_domains"}),
    "plan": frozenset({"extractable"}),
    "acquire": frozenset({"extractable"}),
    "extract": frozenset({"extractable", "gapfill_requests"}),
    "gapfill": frozenset({"frontier", "gapfill_requests"}),
}


def pending_queues_for_stages(stage_ids: Sequence[str] | None) -> frozenset[str]:
    """Union of probed queues the given resolved stage ids can advance."""
    queues: set[str] = set()
    for stage_id in stage_ids or ():
        queues.update(STAGE_PENDING_QUEUES.get(str(stage_id), frozenset()))
    return frozenset(queues)


@dataclass(frozen=True)
class PendingWork:
    """What the chain still has to drain, by queue.

    Every field means "work a cycle could actually do now", never a raw row
    count: the repo queries exclude rows parked in retry/backoff, so ``any``
    going False really means "nothing left to run" and the ``--until-drained``
    loop cannot busy-spin while waiting out a cooldown.

    ``frontier`` means due frontier rows exist that a cycle could claim now;
    rows parked in retry/rate-limit backoff are excluded by the repo query, so
    it cannot keep the loop spinning while a cooldown runs out.

    ``enumeration`` is the institution-site sweep's own cursor set: a partial
    BFS is pending work even before it has enqueued anything, so the loop
    cannot stop between two bounded crawl cycles. It is also the bucket for
    refs deferred by the frontier admission bound
    (``web_politeness.crawl.admission_max_queued``): work still behind a
    cursor is reported here, never as ``frontier`` - ``frontier`` counts only
    rows already admitted into ``crawl_frontier`` (due, or parked rows whose
    recheck elapsed), i.e. work a cycle could claim now.

    ``institution_domains`` counts the admissible backlog (pending and due
    queued): each crawl cycle promotes a bounded batch of pending domains and
    consumes a bounded batch of queued ones, so the flag tracks work that
    actually moves. A domain cooling down after a failed turn (``retry_after``
    in the future, migration 0028) is excluded: the cooldown cannot be waited
    out inside a run, so it must not keep the drain loop spinning. An operator
    bounds the loop with ``--max-cycles``; the remaining queues are then
    recorded in the manifest instead of being silently treated as drained.

    ``gapfill_requests`` is the re-extraction queue: a request targets a
    snapshot that was already extracted, so it is never ``extractable`` work
    and must be watched on its own. A request whose target snapshot is parked
    in extract retry/backoff is excluded (the drain could only refuse it), so
    it does not keep the loop alive while the cooldown runs out.
    """

    extractable: bool = False
    frontier: bool = False
    institution_domains: bool = False
    enumeration: bool = False
    gapfill_requests: bool = False

    def as_dict(self) -> dict[str, bool]:
        return {
            "extractable": self.extractable,
            "frontier": self.frontier,
            "institution_domains": self.institution_domains,
            "enumeration": self.enumeration,
            "gapfill_requests": self.gapfill_requests,
        }

    @property
    def any(self) -> bool:
        """True only for work another cycle could do now."""
        return any(
            (
                self.extractable,
                self.frontier,
                self.institution_domains,
                self.enumeration,
                self.gapfill_requests,
            )
        )

    def scoped(self, stage_ids: Sequence[str] | None) -> PendingWork:
        """Only the queues the given stages can advance (one definition).

        Used by both the drain probe and the continuation decision, so an
        extract-only loop stops on frontier pending it can never move.
        ``stage_ids=None`` means unscoped (every queue counts).
        """
        if stage_ids is None:
            return self
        queues = pending_queues_for_stages(stage_ids)
        return PendingWork(
            extractable=self.extractable and "extractable" in queues,
            frontier=self.frontier and "frontier" in queues,
            institution_domains=self.institution_domains and "institution_domains" in queues,
            enumeration=self.enumeration and "enumeration" in queues,
            gapfill_requests=self.gapfill_requests and "gapfill_requests" in queues,
        )

    def any_for(self, stage_ids: Sequence[str] | None) -> bool:
        """Whether any queue these stages can advance has pending work."""
        return self.scoped(stage_ids).any


def probe_pending_work(
    database: Any,
    *,
    tool_version: str | None = None,
    prompt_versions: Any = None,
    model: str | None = None,
    derivation_version: str | None = None,
    schema_versions: Any = None,
    stage_ids: Sequence[str] | None = None,
) -> PendingWork:
    """Read the queues ``--until-drained`` watches from one database.

    ``extractable`` is the extract queue (``SnapshotsRepo.list_extractable``,
    the same query the extract stage selects from), ``frontier`` the crawl
    frontier's claimable rows, ``institution_domains`` the institution-site
    queue, ``enumeration`` the durable per-domain sweep cursors and
    ``gapfill_requests`` the pending re-extraction queue. Watching only the
    extract queue was the bug: a cycle stopped with hundreds of institution
    domains and frontier URLs still waiting, and a pending gap-fill request
    never shows up there at all.

    The extractable probe uses the SAME resume-key predicate as the live
    extract/batched selection (CR-61): with no explicit overrides it reads
    the current prompt refs, derivation and schema versions from the same
    helpers the batched runner uses, so a prompt/model bump cannot leave
    the probe and the stage disagreeing about what remains. ``model`` is
    the one resume component the probe cannot know without a router; it
    stays ``None`` (superset — the drain may run one extra cycle whose
    stage then reports empty, never the reverse).

    ``frontier`` is the crawl frontier's claimable rows: due queued rows or
    parked rows whose recheck stamp elapsed, exactly what a cycle could claim.
    Refs deferred by the admission bound live only in enumeration cursors, so
    they surface under ``enumeration``, not here; the crawl budget basis
    (:func:`probe_drain`'s ``crawl_due``) likewise counts admitted rows only.

    ``stage_ids`` scopes the result to the queues those (resolved) stages can
    advance — the same scoping the drain loop's continuation decision uses,
    so probe and loop can never disagree (an extract-only probe reports no
    frontier pending even when the frontier is full).
    """
    from fmd.db.repositories import (
        CrawlEnumerationRepo,
        CrawlFrontierRepo,
        GapfillRequestsRepo,
        InstitutionDomainsRepo,
        SnapshotsRepo,
    )
    from fmd.extract.prompts import current_prompt_refs
    from fmd.extract.schemas import current_schema_versions
    from fmd.extract.validate import DERIVATION_VERSION
    from fmd.orchestrate.extract import DEFAULT_TOOL_VERSION

    version = tool_version if tool_version is not None else DEFAULT_TOOL_VERSION
    at = datetime.now(UTC)
    pending = PendingWork(
        extractable=bool(
            SnapshotsRepo(database).list_extractable(
                version,
                1,
                prompt_versions=prompt_versions
                if prompt_versions is not None
                else current_prompt_refs(),
                model=model,
                derivation_version=derivation_version
                if derivation_version is not None
                else DERIVATION_VERSION,
                schema_versions=schema_versions
                if schema_versions is not None
                else current_schema_versions(),
            )
        ),
        frontier=CrawlFrontierRepo(database).has_pending(at),
        institution_domains=InstitutionDomainsRepo(database).has_pending(),
        enumeration=CrawlEnumerationRepo(database).has_incomplete(),
        gapfill_requests=GapfillRequestsRepo(database).has_pending(),
    )
    return pending.scoped(stage_ids)


@dataclass(frozen=True)
class DrainProbe:
    """One read of the queues a drain watches, with the crawl backlog size.

    ``pending`` is the boolean queue state the stop decision watches.
    ``crawl_due`` is how many frontier rows a cycle could claim right now -
    the same due query the crawl drain selects from - and is the crawl attempt
    budget's basis (:func:`drain_crawl_budget`). The count stays off
    :class:`PendingWork` on purpose: a queue is pending or not, while the
    budget needs its own honest number.
    """

    pending: PendingWork
    crawl_due: int


def probe_drain(
    database: Any, *, tool_version: str | None = None, stage_ids: Sequence[str] | None = None
) -> DrainProbe:
    """Read every drain queue once, including the numeric crawl backlog.

    ``stage_ids`` (resolved chain stages) scopes ``pending`` exactly as
    :func:`probe_pending_work` does; ``crawl_due`` stays the raw due count
    because it sizes the crawl budget, not the continue/stop decision.
    """
    from fmd.db.repositories import CrawlFrontierRepo

    at = datetime.now(UTC)
    return DrainProbe(
        pending=probe_pending_work(database, tool_version=tool_version, stage_ids=stage_ids),
        crawl_due=sum(CrawlFrontierRepo(database).count_due_by_source(at).values()),
    )


def drain_crawl_budget(crawl_due: int) -> int:
    """The crawl attempt budget for one ``--until-drained`` cycle.

    The budget is the whole due frontier backlog, so a cycle consumes the
    queue instead of growing it: a fixed small budget leaves due rows behind
    while discovery keeps admitting new refs, and the
    frontier then grows faster than it drains (drained13ad: 2354-2605 refs
    enqueued per cycle against 50 attempted, +4016 rows in 2.5 h). Consuming
    everything due makes the queue work-conserving; the next cycle's budget
    covers whatever discovery added meanwhile. Politeness (robots, per-domain
    rate limits) still bounds how fast each domain is fetched - this is the
    number of rows attempted, not the per-domain rate. An explicit
    ``--stage-limit crawl=N`` remains the operator override.

    A floor of one keeps the stage able to attempt what planning discovers in
    an otherwise empty cycle; render_argv also requires a positive limit.
    Rows parked in retry/backoff are not counted (they are not claimable now);
    the cycle revives the ones whose recheck stamp elapsed, so they enter the
    next cycle's budget. Refs deferred by the admission bound are not counted
    either: they are not in the frontier yet, and enter a later cycle's budget
    only in the cycle whose planning admits them (the enumeration bucket
    keeps the drain loop alive until then).
    """
    return max(1, int(crawl_due))


def should_continue_cycle(
    cycle: int,
    result: RunResult,
    *,
    drain: bool,
    max_cycles: int | None,
    pending: PendingWork,
    stage_ids: Sequence[str] | None = None,
) -> bool:
    """Decide whether an ``--until-drained`` loop runs another cycle.

    A failed cycle stops the loop (fail fast). ``max_cycles`` is a hard cap.
    Single-shot (``drain=False``) never continues. Otherwise continue only
    while a queue the selected chain can advance still has pending work:
    pending is scoped to ``stage_ids`` via :data:`STAGE_PENDING_QUEUES` (the
    same definition the probe uses), so an extract-only loop stops on
    frontier pending instead of spinning. ``stage_ids=None`` keeps the
    legacy unscoped meaning for direct callers.
    """
    if result.exit_code != 0:
        return False
    if max_cycles is not None and cycle >= max_cycles:
        return False
    if not drain:
        return False
    return pending.any_for(stage_ids)


def _teardown_server(plan: RunPlan, events: EventLog) -> dict[str, Any]:
    """Chain teardown: stop the local model server. Never raises itself.

    Runs only when the plan asked for it (``stop_server``) and this is not a dry
    run. The outcome is always recorded as a ``server.stop`` event so an operator
    can see whether the machine was left clean. A teardown FAILURE fails the
    run (ARCH-22): a green verdict with a model server still holding the GPU
    is a lie the next stage inherits — the caller turns ``status="error"``
    into a non-zero exit after recording it.

    When the chain configured a local server (``stop_server`` is set, so a
    server was expected up), a missing or unexecutable stop script is that
    same failure — recorded ``error``, never a benign ``skipped``. Only a
    chain with no server to stop (or an explicit keep-after-chain) is a
    legitimate skip.
    """
    record: dict[str, Any] = {"script": plan.server_script, "status": "skipped", "reason": None}
    if plan.dry_run or not plan.stop_server:
        record["reason"] = "dry_run" if plan.dry_run else "not_requested"
        events.emit("server.stop", **record)
        return record
    try:
        from fmd.orchestrate.gpu_phases import resolve_script

        script = plan.server_script
        if not script:
            record["status"] = "error"
            record["reason"] = "no_server_script"
        else:
            resolved = resolve_script(script)
            if not resolved.is_file():
                record["status"] = "error"
                record["reason"] = "script_missing"
            elif not os.access(resolved, os.X_OK):
                record["status"] = "error"
                record["reason"] = "script_not_executable"
            else:
                completed = subprocess.run(
                    [str(resolved), "stop"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=plan.server_stop_timeout_s,
                )
                record["returncode"] = completed.returncode
                if completed.returncode == 0:
                    record["status"] = "ok"
                else:
                    record["status"] = "error"
                    record["reason"] = (completed.stderr or completed.stdout or "").strip()[:500]
    except Exception as exc:  # recorded, then failed by the caller (ARCH-22)
        record["status"] = "error"
        record["reason"] = f"{type(exc).__name__}: {exc}"
    events.emit("server.stop", **record)
    return record


def run_pipeline(
    config: PipelineConfig,
    plan: RunPlan,
    *,
    runner: ProcessRunner | None = None,
    tick: Callable[[], None] | None = None,
    resource_probes: tuple[GpuProbe, ProcProbe] | None = None,
    enforce_gates: bool = True,
) -> RunResult:
    """Execute a plan, recording every transition. No LLM calls happen here.

    ``enforce_gates`` is False only for a drain invocation: the CLI judges the
    registry real-work gates on the aggregate of all cycles at the end of the
    drain loop, so one empty cycle cannot abort the loop before later cycles
    do their work.

    A dry-run plan performs ZERO writes and zero teardown side effects
    (ARCH-24): it returns before any mkdir, manifest, event or raw log —
    the log directory does not even come into existence.
    """
    if plan.dry_run:
        return RunResult(plan.run_id, plan.log_dir, 0, "dry_run", None, [])
    plan.log_dir.mkdir(parents=True, exist_ok=True)
    # One raw dir per run: a drain repeats the chain in the same log dir, and
    # each cycle's stage logs must survive (and stay attributable to its run).
    raw_dir = plan.log_dir / "raw" / plan.run_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = plan.log_dir / MANIFEST_FILENAME
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": plan.run_id,
        "status": "running",
        "started_at": plan.started_at,
        "ended_at": None,
        "exit_code": None,
        "failure_reason": None,
        "events_file": EVENTS_FILENAME,
        "plan": plan.as_dict(),
        "stages": [],
        "server_teardown": None,
    }
    _write_manifest(manifest_path, manifest)
    events = EventLog(plan.log_dir / EVENTS_FILENAME, plan.run_id)
    started = time.monotonic()
    failure_reason: str | None = None
    exit_code = 0
    status = "ok"
    stage_results: list[dict[str, Any]] = []

    events.emit(
        "run.start",
        git_sha=plan.git_sha,
        git_dirty=plan.git_dirty,
        config_sha256=plan.config_sha256,
        cli_argv=list(plan.cli_argv),
        chain=[stage.id for stage in plan.stages],
        limit=plan.limit,
        stage_limits=dict(sorted(plan.stage_limits.items())),
        log_dir=str(plan.log_dir),
        env_allowlist=plan.env_summary["allowlist"],
        started_at=plan.started_at,
        dry_run=plan.dry_run,
    )

    try:
        actual_runner = runner or SubprocessRunner()
        interval = float(config.defaults["resource_interval_s"])
        previous_out: int | None = None

        for planned in plan.stages:
            stage_started = time.monotonic()
            stdout_path = raw_dir / f"{planned.index:02d}-{planned.id}.stdout.log"
            stderr_path = raw_dir / f"{planned.index:02d}-{planned.id}.stderr.log"
            events.emit(
                "stage.start",
                stage=planned.id,
                index=planned.index,
                total=len(plan.stages),
                argv=list(planned.argv),
                timeout_s=planned.timeout_s,
                categories=list(planned.categories),
                limit=planned.limit,
                count_key=planned.count_key,
                items_in=previous_out,
                started_at=utcnow_iso(),
            )
            accumulator = ProgressAccumulator(planned.count_key)
            pid_holder: dict[str, int | None] = {"pid": None}
            latest: dict[str, dict[str, float]] = {}
            # Whole-tree peak (cgroup peak or descendant RSS), tracked apart
            # from the stage pid's own RSS so a grandchild-heavy stage is
            # attributable at stage end instead of reading as its small pid.
            tree_peak: dict[str, Any] = {"value": None, "source": None, "cgroup": None}
            # Flipped once the stage child has exited: samples taken from then
            # on (the sampler's final sample on stop) measure the host AFTER
            # the stage — e.g. a model server the stage itself restarted —
            # never the stage's own conversion peak.
            sampling_state: dict[str, bool] = {"post_exit": False}

            def gpu_probe(_latest: dict[str, dict[str, float]] = latest) -> dict[str, float] | None:
                sample = resource_probes[0]() if resource_probes else query_gpu_telemetry()
                if sample:
                    _latest["gpu"] = sample
                return sample

            def proc_probe(
                pid: int | None = None,
                *,
                _holder: dict[str, int | None] = pid_holder,
                _latest: dict[str, dict[str, float]] = latest,
                _tree_peak: dict[str, Any] = tree_peak,
                _state: dict[str, bool] = sampling_state,
                _stage: str = planned.id,
                _started: float = stage_started,
            ) -> dict[str, float] | None:
                # A subprocess stage parks *this* process in ``wait`` while the
                # child burns CPU. Sample the child when ``pid_holder`` has it,
                # else fall back to the current process (query_process_usage
                # defaults to os.getpid()).
                effective_pid = pid if pid is not None else _holder.get("pid")
                sample = (
                    resource_probes[1](effective_pid)
                    if resource_probes
                    else query_process_usage(effective_pid)
                )
                if sample:
                    _latest["proc"] = sample
                    tree_value = sample.get("rss_tree_mib")
                    if (
                        not _state.get("post_exit")
                        and isinstance(tree_value, (int, float))
                        and not isinstance(tree_value, bool)
                        and (_tree_peak["value"] is None or float(tree_value) > _tree_peak["value"])
                    ):
                        _tree_peak["value"] = float(tree_value)
                        _tree_peak["source"] = sample.get("rss_tree_source")
                        _tree_peak["cgroup"] = sample.get("rss_tree_cgroup")
                fields: dict[str, Any] = {
                    "stage": _stage,
                    "elapsed_s": round(time.monotonic() - _started, 3),
                    # The stage child has exited: this sample is post-window
                    # evidence (restart peak), not conversion evidence.
                    "post_exit": bool(_state.get("post_exit")),
                }
                for key in ("gpu_util_pct", "vram_used_mib", "power_draw_w"):
                    fields[key] = _latest.get("gpu", {}).get(key)
                for key in ("cpu_percent", "rss_mib", "rss_tree_mib"):
                    fields[key] = _latest.get("proc", {}).get(key)
                fields["rss_tree_source"] = _latest.get("proc", {}).get("rss_tree_source")
                fields["rss_tree_cgroup"] = _latest.get("proc", {}).get("rss_tree_cgroup")
                observed = (
                    "gpu_util_pct",
                    "vram_used_mib",
                    "cpu_percent",
                    "rss_mib",
                    "rss_tree_mib",
                )
                if any(fields[key] is not None for key in observed):
                    events.emit("resource.sample", **fields)
                return sample

            sampler = ResourceSampler(
                interval_s=interval,
                pid=os.getpid(),
                probe_gpu=gpu_probe,
                probe_proc=proc_probe,
            )
            sampler.start()

            def on_line(
                stream: str,
                line: str,
                *,
                _acc: ProgressAccumulator = accumulator,
                _stage: str = planned.id,
                _started: float = stage_started,
                _count_key: str | None = planned.count_key,
            ) -> None:
                del stream  # both streams feed the same progress parser
                update = _acc.observe(line)
                if update is not None:
                    events.emit(
                        "stage.progress",
                        stage=_stage,
                        **update.as_event_fields(
                            elapsed_s=max(time.monotonic() - _started, 0.001),
                            count_key=_count_key,
                        ),
                    )
                    if tick is not None:
                        tick()

            spawn_error: str | None = None
            try:
                result = actual_runner.execute(
                    argv=list(planned.argv),
                    env=plan.child_env,
                    cwd=plan.work_dir,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                    on_line=on_line,
                    timeout_s=planned.timeout_s,
                    kill_grace_s=plan.kill_grace_s,
                    pid_holder=pid_holder,
                )
            except OSError as exc:
                result = ProcessResult(returncode=127)
                spawn_error = f"spawn failed: {exc}"
            finally:
                # The child has exited: the sampler's final sample on stop is
                # post-exit evidence, marked as such on the event.
                sampling_state["post_exit"] = True
                sampler.stop()

            # Conversion-phase tree peak: what the sampler saw while the stage
            # child ran. Frozen here, before any stage-end reading merges in.
            conversion_tree_peak = tree_peak["value"]
            # Final tree readings at stage end, read directly (the crawl
            # tree-RSS mechanism, reused — no second sampler):
            # * the child-pid reading keeps the historical overall peak
            #   honest when the child is still measurable;
            # * the unit reading uses THIS process's cgroup, which outlives
            #   the dead child pid: the unit ``memory.peak`` still answers
            #   after the child exits and includes post-window work (a
            #   restarted model server the stage started). It is recorded
            #   separately as the unit peak, never merged into the
            #   conversion peak. UNKNOWN (None) when unmeasurable.
            unit_peak: dict[str, Any] = {"value": None, "source": None, "cgroup": None}
            if not resource_probes:
                try:
                    final_tree = query_tree_usage(pid_holder.get("pid") or os.getpid())
                except Exception:  # telemetry must never fail the stage
                    final_tree = None
                if final_tree:
                    final_value = final_tree.get("rss_tree_mib")
                    if isinstance(final_value, (int, float)) and (
                        tree_peak["value"] is None or float(final_value) > tree_peak["value"]
                    ):
                        tree_peak["value"] = float(final_value)
                        tree_peak["source"] = final_tree.get("rss_tree_source")
                        tree_peak["cgroup"] = final_tree.get("rss_tree_cgroup")
                try:
                    unit_tree = query_tree_usage(os.getpid())
                except Exception:  # telemetry must never fail the stage
                    unit_tree = None
                if unit_tree:
                    unit_value = unit_tree.get("rss_tree_mib")
                    if isinstance(unit_value, (int, float)) and not isinstance(unit_value, bool):
                        unit_peak = {
                            "value": float(unit_value),
                            "source": unit_tree.get("rss_tree_source"),
                            "cgroup": unit_tree.get("rss_tree_cgroup"),
                        }

            duration = round(max(time.monotonic() - stage_started, 0.0), 3)
            counts = _final_counts(accumulator, stdout_path, stderr_path)
            if result.ok and planned.count_key and planned.count_key not in counts:
                # A successful stage that never recorded its declared items-out
                # key did zero of that work. Record the measured zero explicitly
                # so a gate reads 0, never UNKNOWN, from an omitted key.
                counts[planned.count_key] = 0
                counts = dict(sorted(counts.items()))
            items_out = _items_out(planned, counts)
            throughput_per_s, attempted_throughput_per_s = _stage_throughputs(
                planned.id, items_out, counts, duration
            )
            base = {
                "stage": planned.id,
                "index": planned.index,
                "duration_s": duration,
                "counts": counts,
                "items_in": previous_out,
                "items_out": items_out,
                "throughput_per_s": throughput_per_s,
                "attempted_throughput_per_s": attempted_throughput_per_s,
                "progress_events": accumulator.updates,
                "returncode": result.returncode,
                # Tree peak vs pid peak, labelled distinctly (None = UNKNOWN).
                "rss_tree_peak_mib": tree_peak["value"],
                "rss_tree_peak_source": tree_peak["source"],
                "rss_tree_cgroup": tree_peak["cgroup"],
                # Stage-cumulative tree peak sampled while the stage child
                # ran, held apart from the unit cgroup peak read at stage
                # end (which includes any post-window restart the stage
                # started). Despite the historical name this is NOT scoped
                # to conversion windows inside a batched stage: it is the
                # whole stage's in-window cumulative peak (see the logs
                # manager's field_semantics).
                "rss_conversion_tree_peak_mib": conversion_tree_peak,
                "rss_unit_peak_mib": unit_peak["value"],
                "rss_unit_peak_source": unit_peak["source"],
                "rss_unit_cgroup": unit_peak["cgroup"],
            }

            if result.timed_out:
                reason = "timeout"
                failure_reason = (
                    f"timeout at stage '{planned.id}' after {planned.timeout_s:g}s "
                    f"(TERM then KILL after {plan.kill_grace_s:g}s)"
                )
                events.emit(
                    "stage.failed",
                    **base,
                    reason=reason,
                    detail=failure_reason,
                    signal=result.signal,
                )
                stage_results.append({**base, "reason": reason, "ok": False})
                exit_code = 124
                break

            if not result.ok:
                tail = spawn_error or _tail(stderr_path)
                recorded_reason = _recorded_failure_reason(stdout_path, stderr_path)
                reason = classify_failure(result, tail, recorded_reason)
                failure_reason = f"{reason} at stage '{planned.id}' (exit {result.returncode})"
                # The child's own recorded reason is the authoritative cause
                # (the stderr tail may be empty or truncated before it): carry
                # it into the event detail, not only the coarse taxonomy.
                detail = (
                    f"{failure_reason}: {recorded_reason}" if recorded_reason else failure_reason
                )
                events.emit(
                    "stage.failed",
                    **base,
                    reason=reason,
                    detail=detail,
                    recorded_reason=recorded_reason,
                    tail=tail[:TAIL_CHARS],
                    signal=result.signal,
                )
                stage_results.append({**base, "reason": reason, "ok": False})
                exit_code = result.returncode if result.returncode != 0 else 1
                break

            events.emit("stage.end", **base)
            stage_results.append({**base, "reason": None, "ok": True})
            previous_out = items_out
            if tick is not None:
                tick()

        if exit_code == 0 and enforce_gates:
            # A chain that ran green but produced no real work is not a
            # success: enforce the registry's real-work gates on the stages
            # that actually ran, with the same checks the standalone `gates`
            # command uses.
            # The planned per-stage limits (resolved --limit/--stage-limit)
            # are the bounds these stages actually ran under — pass them to
            # the gate for EVERY stage, not just crawl (verify-phase2 Fix 2).
            planned_limits = {
                stage.id: stage.limit for stage in plan.stages if stage.limit is not None
            }
            gate_failures = real_work_gate_failures(
                config,
                [stage.id for stage in plan.stages],
                [stage_results],
                limits=planned_limits or None,
            )
            if gate_failures:
                exit_code = 1
                failure_reason = format_real_work_failures(gate_failures)
                events.emit(
                    "run.gate_failed",
                    mode="real-work",
                    detail=failure_reason,
                    results=[failure.as_dict() for failure in gate_failures],
                )

        status = "ok" if exit_code == 0 else "failed"
    except Exception as exc:  # still write an honest manifest before re-raising
        failure_reason = f"orchestrator_error: {exc}"
        status = "failed"
        exit_code = 1
        events.emit("stage.failed", stage=None, reason="orchestrator_error", detail=str(exc))
        raise
    finally:
        teardown = _teardown_server(plan, events)
        if teardown.get("status") == "error":
            # ARCH-22: a failed server stop fails the run — a green verdict
            # must never hide a model server left holding the GPU.
            if exit_code == 0:
                exit_code = 1
            status = "failed"
            failure_reason = (
                f"server_teardown_failed: {teardown.get('reason') or 'stop script failed'}"
            )
        # Compute + persist the logs-manager quality stats before run.end so the
        # run.end event stays the final record in events.ndjson (the quality
        # event, when emitted, precedes it).
        _store_quality_stats(plan, events)
        events.emit(
            "run.end",
            status=status,
            exit_code=exit_code,
            duration_s=round(max(time.monotonic() - started, 0.0), 3),
            failure_reason=failure_reason,
        )
        manifest.update(
            status=status,
            ended_at=utcnow_iso(),
            exit_code=exit_code,
            failure_reason=failure_reason,
            stages=stage_results,
            server_teardown=teardown,
        )
        _write_manifest(manifest_path, manifest)
        events.close()

    if tick is not None:
        tick()
    return RunResult(plan.run_id, plan.log_dir, exit_code, status, failure_reason, stage_results)


def _store_quality_stats(plan: RunPlan, events: EventLog) -> None:
    """Compute + persist one run's logs-manager quality stats (best-effort).

    Writes ``<run_dir>/logs/<run_id>/quality-stats.json`` (never overwritten by
    a later cycle) and the latest copy ``<run_dir>/logs/quality-stats.json`` +
    ``incidents/*.json`` and, when a database is reachable, one
    ``pipeline_run_quality`` row for this ``run_id``. Runs just before the
    ``run.end`` event so every durable store is complete and ``run.end`` stays the
    final record. Never raises: an observability failure must not mask the run
    verdict (invariant: cleanup and metrics are best-effort, the run result is not).
    """
    try:
        from fmd.orchestrate.logs_manager import store_run_stats

        database = None
        url = plan.child_env.get("DATABASE_URL")
        if url:
            try:
                from fmd.db import Database

                database = Database(url, min_size=1, max_size=2)
            except Exception as exc:  # DB mirror is optional; JSONL is durable
                events.emit(
                    "quality.stats",
                    status="db_unavailable",
                    reason=f"{type(exc).__name__}: {exc}",
                )
                database = None
        try:
            report = store_run_stats(plan.log_dir, run_id=plan.run_id, database=database)
            events.emit(
                "quality.stats",
                status="ok",
                run_id=report.get("run_id"),
                not_cached=(report.get("not_cached") or {}).get("count"),
                t3=(report.get("t3") or {}).get("count"),
                unknown=(report.get("unknown") or {}).get("count"),
                incidents=len(report.get("incidents") or []),
                db=database is not None,
            )
        finally:
            if database is not None:
                database.close()
    except Exception as exc:  # never mask the run result
        try:
            events.emit("quality.stats", status="error", reason=f"{type(exc).__name__}: {exc}")
        except Exception as emit_exc:  # the event log itself failed: record, never mask
            logger.warning("could not record quality.stats failure: %s", emit_exc)


__all__ = [
    "MANIFEST_FILENAME",
    "STAGE_PENDING_QUEUES",
    "DrainProbe",
    "PendingWork",
    "PlannedStage",
    "RunPlan",
    "RunResult",
    "build_plan",
    "classify_failure",
    "drain_crawl_budget",
    "format_plan",
    "format_real_work_failures",
    "parse_stage_limits",
    "pending_queues_for_stages",
    "probe_drain",
    "probe_pending_work",
    "real_work_gate_failures",
    "record_drain_stop",
    "record_real_work_gate",
    "run_pipeline",
    "should_continue_cycle",
]
