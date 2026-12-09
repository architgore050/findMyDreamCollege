"""Model-ablation profiles and eval-report diffing.

An ablation answers "where would a bigger/better model actually help?" by
running the SAME golden set under two named profiles that differ in exactly
ONE model role (extract, verify, nlp, embed), then diffing the two
``fmd eval`` reports metric by metric.

This module is deliberately offline: it reads YAML and JSON, never a model or
the network. The shell driver (``scripts/model_ablation.sh``) applies a
profile's environment to each ``fmd eval`` run and calls :func:`diff_reports`
on the two reports.

Config is ``config/ablation.yaml``. A profile pins roles to
provider/model/revision/prompt_version; the role -> router-profile mapping is
config too, so adding a purpose never needs a Python edit.
"""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from fmd.config.loader import interpolate_env
from fmd.config.models import ModelsConfig, ProfileConfig

#: Model roles an ablation may swap. Each role maps to one router profile in
#: ``config/models.yaml`` (see ``roles`` in ``config/ablation.yaml``).
ABLATION_ROLES: tuple[str, ...] = ("extract", "verify", "nlp", "embed")

#: Two metric values closer than this are the same measurement.
METRIC_EPSILON = 1e-9

_MOVED = frozenset({"improved", "regressed", "changed", "appeared", "disappeared"})


class AblationError(RuntimeError):
    """The ablation config or the pair of reports cannot be used as requested."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must be a non-empty string")
    return value


class AblationRole(_StrictModel):
    """One ablative role and the router profile that resolves it."""

    model_profile: str

    @field_validator("model_profile")
    @classmethod
    def _profile_not_blank(cls, value: str) -> str:
        return _non_blank(value)


class ModelSpec(_StrictModel):
    """The model behind one role in one named profile.

    ``revision`` is a free-form weights revision (quant tag, hub commit, served
    alias). ``prompt_version`` is the prompt that produced the outputs; ``none``
    is an explicit value for roles with no versioned prompt (embed today).
    """

    provider: str
    model: str
    revision: str
    prompt_version: str

    @field_validator("provider", "model", "revision", "prompt_version")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        return _non_blank(value)


class AblationProfile(_StrictModel):
    """A named overlay: it pins the roles it lists and nothing else."""

    description: str | None = None
    roles: dict[str, ModelSpec]

    @field_validator("roles")
    @classmethod
    def _roles_not_empty(cls, value: dict[str, ModelSpec]) -> dict[str, ModelSpec]:
        if not value:
            raise ValueError("a profile must pin at least one role")
        return value

    @field_validator("description")
    @classmethod
    def _description_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("description must be null or a non-empty string")
        return value


class AblationConfig(_StrictModel):
    """Typed view of ``config/ablation.yaml``."""

    version: str
    roles: dict[str, AblationRole]
    profiles: dict[str, AblationProfile]

    @field_validator("version")
    @classmethod
    def _version_not_blank(cls, value: str) -> str:
        return _non_blank(value)

    @model_validator(mode="after")
    def _registry_shape(self) -> AblationConfig:
        if not self.roles:
            raise ValueError("`roles` must not be empty")
        unknown = sorted(set(self.roles) - set(ABLATION_ROLES))
        if unknown:
            raise ValueError(
                f"unknown role(s) {unknown}; known roles are {list(ABLATION_ROLES)} "
                "(add a new role in fmd/eval/ablation.py and map it to a models.yaml profile)"
            )
        if not self.profiles:
            raise ValueError("`profiles` must not be empty")
        for name, profile in self.profiles.items():
            undeclared = sorted(set(profile.roles) - set(self.roles))
            if undeclared:
                raise ValueError(
                    f"profile {name!r} pins undeclared role(s) {undeclared}; "
                    "declare them under `roles` first"
                )
        return self


def load_ablation_config(
    path: str | Path,
    *,
    models: ModelsConfig,
    env: Mapping[str, str] | None = None,
) -> AblationConfig:
    """Read, interpolate and validate an ablation config against models.yaml."""

    target = Path(path)
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise AblationError(f"cannot read ablation config {target}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise AblationError(f"{target}: ablation config must be a mapping")
    environment: Mapping[str, str] = os.environ if env is None else env
    try:
        resolved = interpolate_env(dict(raw), environment)
        config = AblationConfig.model_validate(resolved)
    except ValidationError as exc:
        raise AblationError(f"{target}: invalid ablation config:\n{exc}") from exc
    except KeyError as exc:
        raise AblationError(f"{target}: unresolved environment variable {exc}") from exc
    problems = _cross_check(config, models)
    if problems:
        joined = "\n".join(f"  - {problem}" for problem in problems)
        raise AblationError(f"{target}: ablation config conflicts with models.yaml:\n{joined}")
    return config


def _cross_check(config: AblationConfig, models: ModelsConfig) -> list[str]:
    problems: list[str] = []
    for role_name, role in config.roles.items():
        if role.model_profile not in models.profiles:
            problems.append(
                f"role {role_name!r} maps to model profile {role.model_profile!r}, "
                "which is not declared in models.yaml"
            )
    for profile_name, profile in config.profiles.items():
        for role_name, spec in profile.roles.items():
            if spec.provider not in models.providers:
                problems.append(
                    f"profile {profile_name!r} role {role_name!r}: provider "
                    f"{spec.provider!r} is not declared in models.yaml"
                )
    return problems


@dataclass(frozen=True)
class AblationSelection:
    """One resolved single-role ablation: specs, env swaps and labels."""

    role: str
    model_profile: str
    base: str
    candidate: str
    base_spec: ModelSpec
    candidate_spec: ModelSpec
    base_env: dict[str, str]
    candidate_env: dict[str, str]

    @staticmethod
    def _label(name: str, spec: ModelSpec) -> str:
        return f"{name}: {spec.provider}/{spec.model}@{spec.revision} prompt={spec.prompt_version}"

    @property
    def base_label(self) -> str:
        return self._label(self.base, self.base_spec)

    @property
    def candidate_label(self) -> str:
        return self._label(self.candidate, self.candidate_spec)

    def as_dict(self) -> dict[str, Any]:
        def side(name: str, spec: ModelSpec, env: Mapping[str, str]) -> dict[str, Any]:
            return {
                "profile": name,
                "provider": spec.provider,
                "model": spec.model,
                "revision": spec.revision,
                "prompt_version": spec.prompt_version,
                "env": dict(env),
                "label": self._label(name, spec),
            }

        return {
            "role": self.role,
            "model_profile": self.model_profile,
            "base": side(self.base, self.base_spec, self.base_env),
            "candidate": side(self.candidate, self.candidate_spec, self.candidate_env),
        }


def resolve_ablation(
    config: AblationConfig,
    models: ModelsConfig,
    *,
    base: str,
    candidate: str,
    role: str | None = None,
    allow_prompt_change: bool = False,
) -> AblationSelection:
    """Resolve exactly one ablated role and the environment swap it needs.

    Both profiles must pin the same role set. That is deliberate: a role absent
    from one profile would inherit whatever the shell already exported, so the
    two runs could silently differ in more than the role under test.
    """

    for name in (base, candidate):
        if name not in config.profiles:
            raise AblationError(
                f"unknown ablation profile {name!r}; declared: {sorted(config.profiles)}"
            )
    left = config.profiles[base]
    right = config.profiles[candidate]
    if set(left.roles) != set(right.roles):
        raise AblationError(
            "profiles must pin the same role set (an unlisted role would leak in from "
            f"the environment): {base!r} pins {sorted(left.roles)}, "
            f"{candidate!r} pins {sorted(right.roles)}"
        )
    differing = [name for name in sorted(left.roles) if left.roles[name] != right.roles[name]]
    if role is None:
        if not differing:
            raise AblationError(
                f"profiles {base!r} and {candidate!r} are identical; nothing to ablate"
            )
        if len(differing) > 1:
            raise AblationError(
                f"profiles differ in {len(differing)} roles ({', '.join(differing)}); "
                "pass --role to ablate one at a time"
            )
        role = differing[0]
    else:
        if role not in ABLATION_ROLES:
            raise AblationError(f"unknown role {role!r}; known roles are {list(ABLATION_ROLES)}")
        if role not in left.roles:
            raise AblationError(f"role {role!r} is not pinned by both profiles")
        if left.roles[role] == right.roles[role]:
            raise AblationError(f"role {role!r} is identical in both profiles; nothing to ablate")

    base_spec = left.roles[role]
    candidate_spec = right.roles[role]
    if not allow_prompt_change and base_spec.prompt_version != candidate_spec.prompt_version:
        raise AblationError(
            f"prompt_version differs for role {role!r} "
            f"({base_spec.prompt_version!r} vs {candidate_spec.prompt_version!r}); "
            "that confounds model quality with prompt changes. Use "
            "--allow-prompt-change only when that is the ablation you intend."
        )

    model_profile = config.roles[role].model_profile
    profile = models.profiles[model_profile]
    return AblationSelection(
        role=role,
        model_profile=model_profile,
        base=base,
        candidate=candidate,
        base_spec=base_spec,
        candidate_spec=candidate_spec,
        base_env=_env_for(profile, base_spec, role=role, model_profile=model_profile),
        candidate_env=_env_for(profile, candidate_spec, role=role, model_profile=model_profile),
    )


def _env_for(
    profile: ProfileConfig,
    spec: ModelSpec,
    *,
    role: str,
    model_profile: str,
) -> dict[str, str]:
    if not profile.provider_env or not profile.model_env:
        raise AblationError(
            f"role {role!r} maps to model profile {model_profile!r}, which has no "
            "provider_env/model_env in models.yaml; the ablation cannot switch it "
            "from the environment"
        )
    return {profile.provider_env: spec.provider, profile.model_env: spec.model}


def render_shell(selection: AblationSelection) -> str:
    """Shell assignments the driver can ``eval`` (all values shlex-quoted)."""

    def array(values: Mapping[str, str]) -> str:
        return "(" + " ".join(shlex.quote(f"{key}={value}") for key, value in values.items()) + ")"

    lines = [
        f"ROLE={shlex.quote(selection.role)}",
        f"MODEL_PROFILE={shlex.quote(selection.model_profile)}",
        f"BASE_PROFILE={shlex.quote(selection.base)}",
        f"CANDIDATE_PROFILE={shlex.quote(selection.candidate)}",
        f"BASE_LABEL={shlex.quote(selection.base_label)}",
        f"CANDIDATE_LABEL={shlex.quote(selection.candidate_label)}",
        f"BASE_ENV={array(selection.base_env)}",
        f"CANDIDATE_ENV={array(selection.candidate_env)}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- diff


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _direction(metric: str) -> str:
    leaf = metric.rsplit(".", 1)[-1]
    if leaf == "abstention_rate":
        return "neutral"
    if leaf.endswith("_accuracy") or leaf in {"accuracy", "precision", "recall", "f1", "coverage"}:
        return "higher_is_better"
    return "neutral"


@dataclass(frozen=True)
class MetricDelta:
    """One metric under both profiles. ``None`` means not measured."""

    metric: str
    base: float | None
    candidate: float | None
    delta: float | None
    direction: str
    status: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "base": self.base,
            "candidate": self.candidate,
            "delta": self.delta,
            "direction": self.direction,
            "status": self.status,
        }


def _delta(metric: str, base: float | None, candidate: float | None) -> MetricDelta:
    direction = _direction(metric)
    if base is None and candidate is None:
        return MetricDelta(metric, None, None, None, direction, "not_measured")
    if base is None:
        return MetricDelta(metric, None, candidate, None, direction, "appeared")
    if candidate is None:
        return MetricDelta(metric, base, None, None, direction, "disappeared")
    delta = round(candidate - base, 6)
    if abs(candidate - base) <= METRIC_EPSILON:
        status = "unchanged"
    elif direction == "higher_is_better":
        status = "improved" if delta > 0 else "regressed"
    elif direction == "lower_is_better":
        status = "improved" if delta < 0 else "regressed"
    else:
        status = "changed"
    return MetricDelta(metric, base, candidate, delta, direction, status)


def _section_metrics(report: Mapping[str, Any]) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {}
    for section in ("extraction", "rejection", "provenance", "interval_coverage"):
        block = report.get(section)
        if not isinstance(block, Mapping):
            continue
        for key, value in block.items():
            number = _number(value)
            if number is not None:
                metrics[f"{section}.{key}"] = number
            elif value is None:
                # A metric the report explicitly could not compute (e.g. rejection
                # P/R/F1 with no reject rows) is not_measured, never dropped.
                metrics[f"{section}.{key}"] = None
    return metrics


def _field_aggregates(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    block = report.get("extraction")
    rows = block.get("per_field") if isinstance(block, Mapping) else None
    aggregates: dict[str, dict[str, Any]] = {}
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        if row.get("status") != "verified" or row.get("expectation") not in {"value", "abstain"}:
            continue
        name = str(row.get("field") or "")
        if not name:
            continue
        bucket = aggregates.setdefault(
            name,
            {
                "n": 0,
                "exact": 0,
                "value_ok": 0,
                "unit_ok": 0,
                "abstained": 0,
                "abstention_correct": 0,
                "wrong_attributions": 0,
            },
        )
        bucket["n"] += 1
        for key, flag in (
            ("exact", "exact"),
            ("value_ok", "value_ok"),
            ("unit_ok", "unit_ok"),
            ("abstained", "abstained"),
            ("abstention_correct", "abstention_correct"),
            ("wrong_attributions", "wrong_attribution"),
        ):
            bucket[key] += 1 if row.get(flag) else 0
    for bucket in aggregates.values():
        bucket["accuracy"] = bucket["exact"] / bucket["n"] if bucket["n"] else None
    return aggregates


def _family_aggregates(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    canaries = report.get("canaries")
    aggregates: dict[str, dict[str, Any]] = {}
    if not isinstance(canaries, Mapping):
        return aggregates
    for canary in canaries.values():
        if not isinstance(canary, Mapping) or not canary.get("measured"):
            continue
        family = canary.get("family")
        extraction = canary.get("extraction")
        if not family or not isinstance(extraction, Mapping):
            continue
        bucket = aggregates.setdefault(
            str(family),
            {
                "evaluated": 0,
                "true_positives": 0,
                "false_positives": 0,
                "false_negatives": 0,
                "abstentions": 0,
                "wrong_attributions": 0,
            },
        )
        for key in bucket:
            bucket[key] += int(extraction.get(key) or 0)
    for bucket in aggregates.values():
        tp = bucket["true_positives"]
        fp = bucket["false_positives"]
        fn = bucket["false_negatives"]
        bucket["precision"] = tp / (tp + fp) if tp + fp else None
        bucket["recall"] = tp / (tp + fn) if tp + fn else None
        precision, recall = bucket["precision"], bucket["recall"]
        bucket["f1"] = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
    return aggregates


@dataclass
class AblationDiff:
    """Every metric (overall, per field, per family) under both profiles."""

    metrics: list[MetricDelta]
    per_field: dict[str, dict[str, MetricDelta]]
    per_family: dict[str, dict[str, MetricDelta]]

    def all_deltas(self) -> list[MetricDelta]:
        deltas = list(self.metrics)
        for block in (*self.per_field.values(), *self.per_family.values()):
            deltas.extend(block.values())
        return deltas

    @property
    def changed(self) -> bool:
        return any(delta.status in _MOVED for delta in self.all_deltas())

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for delta in self.all_deltas():
            counts[delta.status] = counts.get(delta.status, 0) + 1
        return dict(sorted(counts.items()))

    def as_dict(self, *, selection: AblationSelection | None = None) -> dict[str, Any]:
        role = selection.role if selection is not None else None
        return {
            "kind": "model_ablation_diff",
            "schema_version": 1,
            "role": role,
            "profiles": selection.as_dict() if selection is not None else None,
            "metrics": [delta.as_dict() for delta in self.metrics],
            "per_field": {
                name: {key: delta.as_dict() for key, delta in sorted(block.items())}
                for name, block in sorted(self.per_field.items())
            },
            "per_family": {
                name: {key: delta.as_dict() for key, delta in sorted(block.items())}
                for name, block in sorted(self.per_family.items())
            },
            "changed": self.changed,
            "summary": self.summary(),
            "interpretation": interpret_diff(self, role),
        }


def diff_reports(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> AblationDiff:
    """Diff two ``fmd eval`` JSON reports; pure and order-independent."""

    left_metrics = _section_metrics(base)
    right_metrics = _section_metrics(candidate)
    metrics = [
        _delta(metric, left_metrics.get(metric), right_metrics.get(metric))
        for metric in sorted(set(left_metrics) | set(right_metrics))
    ]

    left_fields = _field_aggregates(base)
    right_fields = _field_aggregates(candidate)
    per_field: dict[str, dict[str, MetricDelta]] = {}
    for name in sorted(set(left_fields) | set(right_fields)):
        left = left_fields.get(name, {})
        right = right_fields.get(name, {})
        per_field[name] = {
            key: _delta(f"field.{name}.{key}", left.get(key), right.get(key))
            for key in (
                "accuracy",
                "n",
                "exact",
                "value_ok",
                "unit_ok",
                "abstained",
                "abstention_correct",
                "wrong_attributions",
            )
        }

    left_families = _family_aggregates(base)
    right_families = _family_aggregates(candidate)
    per_family: dict[str, dict[str, MetricDelta]] = {}
    for name in sorted(set(left_families) | set(right_families)):
        left = left_families.get(name, {})
        right = right_families.get(name, {})
        per_family[name] = {
            key: _delta(f"family.{name}.{key}", left.get(key), right.get(key))
            for key in (
                "precision",
                "recall",
                "f1",
                "evaluated",
                "true_positives",
                "false_positives",
                "false_negatives",
                "abstentions",
                "wrong_attributions",
            )
        }

    return AblationDiff(metrics=metrics, per_field=per_field, per_family=per_family)


_ROLE_HINTS: dict[str, str] = {
    "extract": (
        "the golden extraction eval replays recorded LLM fixtures, so an extract "
        "swap only measures the model when those fixtures (or a live extraction "
        "stream) were produced by it"
    ),
    "verify": (
        "the verifier calls the router in `fmd eval --verify-fixtures`; check the "
        "verification call count before reading a flat diff as model equivalence"
    ),
    "nlp": "nlp_rubric is not on the golden extraction eval path",
    "embed": "embeddings are not on the golden extraction eval path",
}


def interpret_diff(diff: AblationDiff, role: str | None) -> str:
    """One honest sentence: did this ablation measure the model at all?"""

    if diff.changed:
        return (
            "metrics moved on the measured path; inspect the per-field and "
            "per-family rows before attributing the change to the model alone "
            "(prompt, fixtures and sampling are held equal only when both "
            "profiles pin the same prompt_version)"
        )
    hint = _ROLE_HINTS.get(role or "")
    if hint:
        return (
            f"no metric moved. {hint}. A flat diff here is harness-limited, "
            "not evidence that the model is equivalent"
        )
    return "no metric moved: the two reports are identical on every measured metric"


def render_diff(diff: AblationDiff, *, role: str | None = None) -> str:
    """Human-readable table: overall metrics, then moved field/family rows."""

    def value(number: float | None) -> str:
        return "-" if number is None else f"{number:.6g}"

    def row(delta: MetricDelta, label: str | None = None) -> str:
        return (
            f"  {label or delta.metric:<44} {value(delta.base):>10} {value(delta.candidate):>10} "
            f"{value(delta.delta):>10}  {delta.status}"
        )

    def moved(block: Mapping[str, MetricDelta]) -> list[MetricDelta]:
        return [delta for delta in block.values() if delta.status != "unchanged"]

    header = (
        f"model ablation diff{f' (role={role})' if role else ''}\n"
        f"  {'metric':<44} {'base':>10} {'candidate':>10} {'delta':>10}  status"
    )
    lines = [header]
    lines.extend(row(delta) for delta in diff.metrics)
    for title, blocks in (("per field", diff.per_field), ("per family", diff.per_family)):
        entries = [(name, moved(block)) for name, block in blocks.items()]
        entries = [(name, rows) for name, rows in entries if rows]
        if not entries:
            continue
        lines.append(f"{title} (moved rows only; use --json for every row):")
        for name, rows in entries:
            lines.append(f"  {name}")
            for delta in rows:
                leaf = delta.metric.rsplit(".", 1)[-1]
                lines.append(row(delta, leaf))
    summary = ", ".join(f"{key}={value}" for key, value in diff.summary().items())
    lines.append(f"summary: {summary}")
    lines.append(f"interpretation: {interpret_diff(diff, role)}")
    return "\n".join(lines)


def load_report(path: str | Path) -> dict[str, Any]:
    """Read one eval report JSON object."""

    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AblationError(f"cannot read eval report {target}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AblationError(f"{target}: an eval report must be a JSON object")
    return payload


__all__ = [
    "ABLATION_ROLES",
    "AblationConfig",
    "AblationDiff",
    "AblationError",
    "AblationProfile",
    "AblationRole",
    "AblationSelection",
    "MetricDelta",
    "ModelSpec",
    "diff_reports",
    "interpret_diff",
    "load_ablation_config",
    "load_report",
    "render_diff",
    "render_shell",
    "resolve_ablation",
]
