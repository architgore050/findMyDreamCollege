"""Registry loader for ``config/pipeline.yaml`` (docs 21).

Everything the subprocess orchestrator needs is data: stage ids, argv templates,
timeouts, item-count keys, chain names and the child environment policy. This
module never executes a subprocess and never reads an API key value — it only
copies names from the parent environment and removes secrets by name/pattern.

No applicant data and no user-specific defaults live here.
"""

from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from fmd.config import ConfigError, interpolate_env
from fmd.paths import resolve_config_dir

PLACEHOLDERS = ("python", "limit", "run_dir", "repo_dir")


class PipelineConfigError(ValueError):
    """Raised for a missing, malformed or internally inconsistent registry."""


@dataclass(frozen=True)
class StageSpec:
    """One stage of the pipeline as declared in the registry."""

    id: str
    argv_template: tuple[str, ...]
    supports_limit: bool
    timeout_s: float
    categories: tuple[str, ...]
    count_key: str | None = None
    #: Wall time charged per queued item on top of ``timeout_s``. One item is
    #: whatever the stage's ``--limit`` counts (documents for acquire/extract,
    #: refs for crawl, claims for verify), so a large queue is not killed
    #: mid-run by a timeout sized for a small one.
    timeout_per_item_s: float = 0.0
    #: Watchdog ceiling for runs planned WITHOUT a limit (queue size
    #: unknown at plan time). With an explicit limit the timeout is purely
    #: queue-scaled and this ceiling does not clamp it (CR-70): the old
    #: fixed 24h clamp killed legitimate >~46-item acquire runs at 1800s
    #: per item while the queue still had honest work left.
    timeout_max_s: float | None = None
    #: Whether a server-managed stage (argv carries ``--keep-server``) leaves
    #: the model server running. ``False`` (default) drops the token so the
    #: stage stops the server on exit and the chain teardown leaves the machine
    #: clean; ``True`` keeps it for operator/debugging runs.
    keep_server: bool = False

    def timeout_for(self, limit: int | None) -> float:
        """Effective timeout for a stage run bounded by ``limit`` items.

        Derivation (CR-70), stated next to the value: with an explicit
        limit the bound is queue-scaled — ``timeout_s +
        timeout_per_item_s * limit`` — and NEVER clamped by
        ``timeout_max_s``: a queue of N items each legitimately costing
        ``per_item`` seconds needs N×per_item wall time, so any fixed
        ceiling is a silent truncation of bounded work (the stage summary
        + real-work gates report what actually remains). With no limit
        the queue size is unknown at plan time, so the watchdog ceiling
        (when configured) is the only honest bound; a stage that does not
        scale keeps its declared timeout.
        """
        if self.timeout_per_item_s <= 0:
            return self.timeout_s
        if limit is None:
            return self.timeout_max_s if self.timeout_max_s is not None else self.timeout_s
        return self.timeout_s + self.timeout_per_item_s * limit

    def summary(self) -> str:
        """Short human-readable description used in plans and manifests."""
        parts: list[str] = []
        for token in self.argv_template:
            if token.startswith("-") or token not in PLACEHOLDERS:
                parts.append(token)
        return " ".join(parts[-4:])


@dataclass(frozen=True)
class CrossStageSpec:
    """Declarative cross-stage outcome requirement for an aggregate gate.

    When ``depends_on``'s aggregated counts have any positive
    ``materialised_keys`` counter, this stage must record at least
    ``min_outcome`` in ``outcome_key``. A recorded UNKNOWN in either side fails
    instead of being read as zero; an absent upstream stage means the gate
    selection did not include it, so the requirement does not fire.
    """

    depends_on: str
    materialised_keys: tuple[str, ...]
    outcome_key: str
    min_outcome: int
    outcome_label: str = "outcome"


@dataclass(frozen=True)
class GateSpec:
    """Per-stage gate matrix: dry-run plan, offline pytest ids, bounded work."""

    stage_id: str
    dry_run_limit: int | None
    pytest: tuple[str, ...]
    real_count_key: str | None
    real_min_count: int
    #: Per-run upper bound on ``real_count_key``; ``None`` (``limit: null``)
    #: declares the gate unbounded — a planned limit must not invent one.
    real_limit: int | None
    #: Count key for the work the stage was offered (acquire: ``selected``
    #: snapshots; extract: ``queued`` snapshots). Recorded as 0, the stage had
    #: nothing to do and ``min_count`` is waived; UNKNOWN still fails.
    real_offered_key: str | None = None
    #: Counters that each account for one offered item reaching a recorded
    #: outcome (acquire: parsed/refused/needs_review/failed; extract:
    #: extracted/refused/t3/...). With done keys configured, every offered item
    #: must be accounted for by their sum and ``min_count`` applies to that sum:
    #: a documented park or refusal is an outcome, a silent loss is not.
    real_done_keys: tuple[str, ...] = ()
    #: Optional cross-stage outcome requirement evaluated on the aggregate
    #: records (see :class:`CrossStageSpec`).
    real_cross_stage: CrossStageSpec | None = None


@dataclass(frozen=True)
class PipelineConfig:
    """Validated registry plus a hash of its exact bytes (manifest provenance)."""

    version: str
    defaults: dict[str, Any]
    env: dict[str, Any]
    stages: dict[str, StageSpec]
    chains: dict[str, tuple[str, ...]]
    gates: dict[str, GateSpec]
    #: Chain-level server teardown: ``script`` (start|stop|status|probe) and
    #: ``stop_timeout_s``. Empty script ⇒ no teardown is attempted.
    server_control: dict[str, Any]
    source_path: Path
    sha256: str

    def stage(self, stage_id: str) -> StageSpec:
        try:
            return self.stages[stage_id]
        except KeyError as exc:
            raise PipelineConfigError(
                f"unknown stage {stage_id!r}; known stages: {', '.join(sorted(self.stages))}"
            ) from exc

    def chain(self, value: str | Mapping[str, Any] | None) -> tuple[str, ...]:
        """Resolve a named chain or a comma-separated list of stage ids.

        Repetition is preserved: an arbitrary order (including the same stage
        twice) is a legitimate restart and is reported as such by insights.
        """
        if value is None:
            raise PipelineConfigError("a chain or a stage is required")
        if isinstance(value, Mapping):
            raw = value.get("chain")
            stage = value.get("stage")
            value = raw if stage is None else stage
        if value is None:
            raise PipelineConfigError("a chain or a stage is required")
        text = str(value).strip()
        if not text:
            raise PipelineConfigError("empty chain")
        if text in self.chains:
            return self.chains[text]
        ids = tuple(part.strip() for part in text.split(",") if part.strip())
        if not ids:
            raise PipelineConfigError(f"invalid chain {value!r}")
        for stage_id in ids:
            self.stage(stage_id)
        return ids


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PipelineConfigError(f"{label} must be a mapping")
    return dict(value)


def _positive_number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineConfigError(f"{label} must be a number") from exc
    if number <= 0:
        raise PipelineConfigError(f"{label} must be positive")
    return number


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PipelineConfigError(f"{label} must be a positive integer")
    return value


def _optional_positive_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PipelineConfigError(f"{label} must be a positive integer or null")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PipelineConfigError(f"{label} must be a non-negative integer")
    return value


def _optional_positive_number(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _positive_number(value, label)


def _nonnegative_number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineConfigError(f"{label} must be a number") from exc
    if number < 0:
        raise PipelineConfigError(f"{label} must not be negative")
    return number


def load_pipeline_config(config_dir: str | Path | None = None) -> PipelineConfig:
    """Load and validate ``pipeline.yaml`` from the resolved config registry."""
    try:
        root = resolve_config_dir(config_dir)
    except Exception as exc:  # PathResolutionError is intentionally generic
        raise PipelineConfigError(str(exc)) from exc
    path = root / "pipeline.yaml"
    if not path.is_file():
        raise PipelineConfigError(
            f"missing {path}. Pipeline orchestration is registry-driven; "
            "add pipeline.yaml to the config directory."
        )
    raw = path.read_bytes()
    try:
        doc = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PipelineConfigError(f"could not parse {path}: {exc}") from exc
    doc = _require_mapping(doc, "pipeline.yaml")

    version = str(doc.get("version", ""))
    if version != "1":
        raise PipelineConfigError(f"unsupported pipeline.yaml version {version!r} (expected '1')")

    defaults = _require_mapping(doc.get("defaults", {}), "defaults")
    defaults["timeout_s"] = _positive_number(defaults.get("timeout_s", 2400), "defaults.timeout_s")
    defaults["timeout_per_item_s"] = _nonnegative_number(
        defaults.get("timeout_per_item_s", 0), "defaults.timeout_per_item_s"
    )
    defaults["timeout_max_s"] = _optional_positive_number(
        defaults.get("timeout_max_s"), "defaults.timeout_max_s"
    )
    defaults["kill_grace_s"] = _positive_number(
        defaults.get("kill_grace_s", 10), "defaults.kill_grace_s"
    )
    defaults["progress_throttle_s"] = _nonnegative_number(
        defaults.get("progress_throttle_s", 0), "defaults.progress_throttle_s"
    )
    defaults["resource_interval_s"] = _positive_number(
        defaults.get("resource_interval_s", 15), "defaults.resource_interval_s"
    )
    defaults["idle_threshold_s"] = _nonnegative_number(
        defaults.get("idle_threshold_s", 60), "defaults.idle_threshold_s"
    )
    defaults.setdefault("log_root", "reports/pipeline-runs")
    defaults.setdefault("live", True)
    work_dir = str(defaults.get("work_dir", "packages/pipeline"))
    if not work_dir or Path(work_dir).is_absolute() or ".." in Path(work_dir).parts:
        raise PipelineConfigError("defaults.work_dir must be a relative path inside the repo")
    defaults["work_dir"] = work_dir

    env = _require_mapping(doc.get("env", {}), "env")
    env.setdefault("policy", "allowlist")
    if env["policy"] != "allowlist":
        raise PipelineConfigError(f"unsupported env.policy {env['policy']!r}")
    for key in ("inherit", "allowlist", "sanitize_names", "sanitize_patterns"):
        values = env.get(key, [])
        if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
            raise PipelineConfigError(f"env.{key} must be a list of strings")
        env[key] = tuple(values)
    env["set"] = _require_mapping(env.get("set", {}), "env.set")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in env["set"].items()):
        raise PipelineConfigError("env.set keys and values must be strings")
    for pattern in env["sanitize_patterns"]:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise PipelineConfigError(f"invalid env.sanitize_pattern {pattern!r}: {exc}") from exc

    raw_stages = _require_mapping(doc.get("stages", {}), "stages")
    if not raw_stages:
        raise PipelineConfigError("stages must not be empty")
    stages: dict[str, StageSpec] = {}
    for stage_id, entry in raw_stages.items():
        entry = _require_mapping(entry, f"stages.{stage_id}")
        argv = entry.get("argv")
        if (
            not isinstance(argv, (list, tuple))
            or not argv
            or not all(isinstance(token, str) for token in argv)
        ):
            raise PipelineConfigError(f"stages.{stage_id}.argv must be a non-empty list of strings")
        unknown = {tok for tok in argv if tok.startswith("{") and tok.endswith("}")} - {
            f"{{{p}}}" for p in PLACEHOLDERS
        }
        if unknown:
            raise PipelineConfigError(
                f"stages.{stage_id}.argv has unknown placeholders: {', '.join(sorted(unknown))}"
            )
        supports_limit = bool(entry.get("supports_limit", False))
        has_limit = "{limit}" in argv
        if has_limit != supports_limit:
            raise PipelineConfigError(
                f"stages.{stage_id}: supports_limit={supports_limit} but argv "
                f"{'has' if has_limit else 'has no'} {{limit}} token"
            )
        categories = entry.get("categories", [])
        if not isinstance(categories, (list, tuple)) or not all(
            isinstance(c, str) for c in categories
        ):
            raise PipelineConfigError(f"stages.{stage_id}.categories must be a list of strings")
        count_key = entry.get("count_key")
        if count_key is not None and not isinstance(count_key, str):
            raise PipelineConfigError(f"stages.{stage_id}.count_key must be a string or null")
        keep_server = bool(entry.get("keep_server", False))
        timeout_s = _positive_number(
            entry.get("timeout_s", defaults["timeout_s"]), f"stages.{stage_id}.timeout_s"
        )
        timeout_per_item_s = _nonnegative_number(
            entry.get("timeout_per_item_s", defaults["timeout_per_item_s"]),
            f"stages.{stage_id}.timeout_per_item_s",
        )
        timeout_max_s = _optional_positive_number(
            entry.get("timeout_max_s", defaults["timeout_max_s"]),
            f"stages.{stage_id}.timeout_max_s",
        )
        if timeout_max_s is not None and timeout_max_s < timeout_s:
            raise PipelineConfigError(
                f"stages.{stage_id}.timeout_max_s ({timeout_max_s:g}) must not be "
                f"below timeout_s ({timeout_s:g})"
            )
        stages[str(stage_id)] = StageSpec(
            id=str(stage_id),
            argv_template=tuple(argv),
            supports_limit=supports_limit,
            timeout_s=timeout_s,
            timeout_per_item_s=timeout_per_item_s,
            timeout_max_s=timeout_max_s,
            categories=tuple(categories),
            count_key=count_key,
            keep_server=keep_server,
        )

    raw_chains = _require_mapping(doc.get("chains", {}), "chains")
    chains: dict[str, tuple[str, ...]] = {}
    for name, ids in raw_chains.items():
        if not isinstance(ids, (list, tuple)) or not ids:
            raise PipelineConfigError(f"chains.{name} must be a non-empty list of stage ids")
        for stage_id in ids:
            if stage_id not in stages:
                raise PipelineConfigError(f"chains.{name} references unknown stage {stage_id!r}")
        chains[str(name)] = tuple(ids)

    raw_gates = _require_mapping(doc.get("gates", {}), "gates")
    gates: dict[str, GateSpec] = {}
    for stage_id, entry in raw_gates.items():
        if stage_id not in stages:
            raise PipelineConfigError(f"gates.{stage_id} references unknown stage {stage_id!r}")
        entry = _require_mapping(entry, f"gates.{stage_id}")
        dry = entry.get("dry_run")
        dry_limit = None
        if dry is not None:
            dry = _require_mapping(dry, f"gates.{stage_id}.dry_run")
            dry_limit = _optional_positive_int(dry.get("limit"), f"gates.{stage_id}.dry_run.limit")
        node_ids = entry.get("pytest", [])
        if (
            not isinstance(node_ids, (list, tuple))
            or not node_ids
            or not all(isinstance(node_id, str) and "::" in node_id for node_id in node_ids)
        ):
            raise PipelineConfigError(
                f"gates.{stage_id}.pytest must be a non-empty list of NODE_ID strings"
            )
        real = _require_mapping(entry.get("real_work", {}), f"gates.{stage_id}.real_work")
        count_key = real.get("count_key")
        if count_key is not None and not isinstance(count_key, str):
            raise PipelineConfigError(f"gates.{stage_id}.real_work.count_key must be a string")
        offered_key = real.get("offered_key")
        if offered_key is not None and not isinstance(offered_key, str):
            raise PipelineConfigError(f"gates.{stage_id}.real_work.offered_key must be a string")
        if "offered_all" in real:
            raise PipelineConfigError(
                f"gates.{stage_id}.real_work.offered_all was replaced by done_keys"
            )
        done_keys = real.get("done_keys", [])
        if not isinstance(done_keys, (list, tuple)) or not all(
            isinstance(done_key, str) and done_key for done_key in done_keys
        ):
            raise PipelineConfigError(
                f"gates.{stage_id}.real_work.done_keys must be a list of count-key strings"
            )
        if done_keys and offered_key is None:
            raise PipelineConfigError(f"gates.{stage_id}.real_work.done_keys needs an offered_key")
        cross = real.get("cross_stage")
        cross_spec: CrossStageSpec | None = None
        if cross is not None:
            cross = _require_mapping(cross, f"gates.{stage_id}.real_work.cross_stage")
            depends_on = cross.get("depends_on")
            if not isinstance(depends_on, str) or depends_on not in stages:
                raise PipelineConfigError(
                    f"gates.{stage_id}.real_work.cross_stage.depends_on must name a known stage"
                )
            if depends_on == stage_id:
                raise PipelineConfigError(
                    f"gates.{stage_id}.real_work.cross_stage.depends_on must name another stage"
                )
            materialised_keys = cross.get("materialised_keys")
            if (
                not isinstance(materialised_keys, (list, tuple))
                or not materialised_keys
                or not all(isinstance(key, str) and key for key in materialised_keys)
            ):
                raise PipelineConfigError(
                    f"gates.{stage_id}.real_work.cross_stage.materialised_keys "
                    "must be a non-empty list of count-key strings"
                )
            outcome_key = cross.get("outcome_key")
            if not isinstance(outcome_key, str) or not outcome_key:
                raise PipelineConfigError(
                    f"gates.{stage_id}.real_work.cross_stage.outcome_key must be a count-key string"
                )
            outcome_label = cross.get("outcome_label", "outcome")
            if not isinstance(outcome_label, str) or not outcome_label:
                raise PipelineConfigError(
                    f"gates.{stage_id}.real_work.cross_stage.outcome_label must be a string"
                )
            cross_spec = CrossStageSpec(
                depends_on=depends_on,
                materialised_keys=tuple(materialised_keys),
                outcome_key=outcome_key,
                min_outcome=_positive_int(
                    cross.get("min_outcome", 1),
                    f"gates.{stage_id}.real_work.cross_stage.min_outcome",
                ),
                outcome_label=outcome_label,
            )
        gates[str(stage_id)] = GateSpec(
            stage_id=str(stage_id),
            dry_run_limit=dry_limit,
            pytest=tuple(node_ids),
            real_count_key=count_key,
            real_min_count=_nonnegative_int(
                real.get("min_count", 0), f"gates.{stage_id}.real_work.min_count"
            ),
            real_limit=_optional_positive_int(
                real.get("limit"), f"gates.{stage_id}.real_work.limit"
            ),
            real_offered_key=offered_key,
            real_done_keys=tuple(done_keys),
            real_cross_stage=cross_spec,
        )
    missing_gates = sorted(set(stages) - set(gates))
    if missing_gates:
        raise PipelineConfigError(
            "gates must cover every stage; missing: " + ", ".join(missing_gates)
        )

    raw_server = _require_mapping(doc.get("server_control", {}), "server_control")
    server_script = raw_server.get("script")
    if server_script is not None and not isinstance(server_script, str):
        raise PipelineConfigError("server_control.script must be a string or null")
    keep_after_chain = raw_server.get("keep_after_chain", False)
    if not isinstance(keep_after_chain, bool):
        raise PipelineConfigError("server_control.keep_after_chain must be a boolean")
    server_control = {
        "script": server_script,
        "stop_timeout_s": _positive_number(
            raw_server.get("stop_timeout_s", 60), "server_control.stop_timeout_s"
        ),
        "keep_after_chain": keep_after_chain,
    }

    return PipelineConfig(
        version=version,
        defaults=defaults,
        env=env,
        stages=stages,
        chains=chains,
        gates=gates,
        server_control=server_control,
        source_path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def render_argv(
    stage: StageSpec,
    *,
    limit: int | None = None,
    run_dir: str | Path | None = None,
    repo_dir: str | Path | None = None,
    keep_server: bool | None = None,
) -> list[str]:
    """Materialise a stage's argv template with runtime-only values.

    ``{python}`` always resolves to ``sys.executable``: a stage runs in the
    interpreter that launched the pipeline, never in a second environment
    re-synced or built by a launcher.
    A ``{limit}`` token with no applicable limit is dropped together with the
    immediately preceding ``--limit`` flag, so we never emit a dangling flag.
    A ``--keep-server`` token is dropped unless the stage's ``keep_server`` is
    true, so a server-managed stage stops the server on exit by default. The
    plan may override that with ``keep_server`` (chain-aware): ``False``
    drops the token even for a ``keep_server: true`` stage when no following
    stage in the plan needs the server, so an extract-only chain stops the
    server itself instead of paying a slot restore nothing will use.
    A limit for a stage that does not support it is an error, never silently
    ignored.
    """
    if limit is not None and not stage.supports_limit:
        raise PipelineConfigError(f"stage {stage.id!r} does not support --limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise PipelineConfigError(f"--limit must be a positive integer, got {limit!r}")
    values = {
        "python": sys.executable,
        "limit": str(limit) if limit is not None else None,
        "run_dir": str(run_dir) if run_dir is not None else None,
        "repo_dir": str(repo_dir) if repo_dir is not None else None,
    }
    # The stage's own declaration decides unless the plan resolved the
    # chain-aware answer (a following LLM stage, or keep_after_chain).
    effective_keep_server = (
        stage.keep_server if keep_server is None else (stage.keep_server and keep_server)
    )
    rendered: list[str] = []
    for token in stage.argv_template:
        if token == "--keep-server" and not effective_keep_server:
            # keep_server=false (default): the stage must stop the server on
            # exit, so the token is dropped. keep_server=true keeps it.
            continue
        if token == "{limit}":
            if limit is None:
                if rendered and rendered[-1] == "--limit":
                    rendered.pop()
                continue
            rendered.append(str(limit))
            continue
        resolved = token
        for name in PLACEHOLDERS:
            marker = "{" + name + "}"
            if marker not in resolved:
                continue
            value = values.get(name)
            if value is None:
                raise PipelineConfigError(
                    f"stage {stage.id!r}: placeholder {{{name}}} has no runtime value"
                )
            resolved = resolved.replace(marker, value)
        rendered.append(resolved)
    return rendered


def build_child_env(
    parent: Mapping[str, str], config: PipelineConfig
) -> tuple[dict[str, str], dict[str, Any]]:
    """Return the sanitized child environment and a loggable policy summary.

    Only names are ever returned in the summary. Values of allowlisted settings
    (e.g. DATABASE_URL) are passed to the child but never written to a log, a
    manifest or an event — secrets must not leak through observability.

    ``env.set`` values are expanded against ``parent`` (``${NAME:-default}``),
    so a setting is always present in the child while an operator export still
    wins. That is how the llama.cpp serving geometry reaches every stage: the
    server started by the chain and the chunker that budgets its context read
    the same numbers.
    """
    inherit = list(config.env["inherit"]) + list(config.env["allowlist"])
    child: dict[str, str] = {}
    for name in inherit:
        if name in parent:
            child[name] = parent[name]
    for name, value in config.env["set"].items():
        try:
            expanded = interpolate_env(value, parent)
        except ConfigError as exc:
            raise PipelineConfigError(f"env.set {name}: {exc}") from exc
        if not isinstance(expanded, str) or not expanded:
            raise PipelineConfigError(
                f"env.set {name} resolved to {expanded!r}: every set value must "
                "resolve to a non-empty string (give an unset variable a "
                "${NAME:-default} fallback)"
            )
        child[name] = expanded

    patterns = [re.compile(p) for p in config.env["sanitize_patterns"]]
    forbidden = set(config.env["sanitize_names"])

    def is_sanitized(name: str) -> bool:
        return name in forbidden or any(pattern.match(name) for pattern in patterns)

    # Report every secret name we refused to forward, even when it was not in
    # the allowlist in the first place — that is the audit trail an operator
    # needs. Values are never included.
    removed = sorted({name for name in parent if is_sanitized(name)})
    for name in removed:
        child.pop(name, None)
    summary = {
        "policy": config.env["policy"],
        "inherit": sorted(set(config.env["inherit"])),
        "allowlist": sorted(config.env["allowlist"]),
        "set_names": sorted(config.env["set"]),
        "sanitize_names": sorted(forbidden),
        "sanitize_patterns": list(config.env["sanitize_patterns"]),
        "removed_from_child": removed,
    }
    return child, summary


__all__ = [
    "PLACEHOLDERS",
    "GateSpec",
    "PipelineConfig",
    "PipelineConfigError",
    "StageSpec",
    "build_child_env",
    "load_pipeline_config",
    "render_argv",
]
