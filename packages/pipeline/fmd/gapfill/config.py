"""Registry loader for ``config/gapfill.yaml``.

Gap-fill is bounded and registry-driven: budgets, the outcome kinds that count
as a gap, the unavailable-backend policy and the search source all live in the
YAML, never in code. Loading fails loudly on a missing or malformed file (no
invented defaults for required knobs), and every budget must be positive.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator, model_validator

from fmd.config.models import ConfigModel
from fmd.paths import resolve_config_dir


class GapfillConfigError(RuntimeError):
    """The gap-fill registry is missing or invalid."""


class GapfillBudgets(ConfigModel):
    """Hard bounds. Every one of them is enforced by the agent loop."""

    max_gaps_per_run: int = Field(default=25, ge=1)
    max_steps_per_gap: int = Field(default=40, ge=1)
    #: Wall-clock budget per gap. Steps bound decisions; this bounds slow work
    #: (an LLM call, a search, a fetch with retries) that a step count cannot.
    max_seconds_per_gap: float = Field(default=300.0, gt=0)
    max_queries_per_gap: int = Field(default=4, ge=0)
    max_fetches_per_gap: int = Field(default=5, ge=0)
    #: Cheap observations per gap: a repeated query/URL is recorded but never
    #: consumes a step. This bound only stops a planner that repeats forever.
    max_observations_per_gap: int = Field(default=8, ge=0)
    #: Consecutive duplicate observations tolerated before the gap ends with
    #: ``planner_stalled``: a planner that ignores the duplicate feedback must
    #: not burn the whole observation budget on one repeated decision.
    max_consecutive_duplicates_per_gap: int = Field(default=3, ge=1)
    max_text_chars: int = Field(default=12000, ge=1)
    max_frontier_appends_per_gap: int = Field(default=3, ge=1)
    max_reextract_requests_per_gap: int = Field(default=1, ge=0)
    #: Durable per-(snapshot, field) bound for re-extraction requests
    #: (gapfill_requests.attempts, migration 0022). The per-run budget above
    #: bounds one gap-fill run; this bounds the whole lifecycle so a field that
    #: keeps abstaining is retried a bounded number of times, then left alone.
    max_attempts_per_field: int = Field(default=2, ge=1)
    #: A gap whose planning stalled with no durable output is parked with
    #: exponential backoff instead of being re-planned every cycle; after this
    #: many stalls the pair stays parked (migration 0027).
    stalled_max_attempts: int = Field(default=3, ge=1)
    #: Delay after the first stall; doubles per further stall, capped.
    stalled_backoff_s: int = Field(default=3600, ge=0)
    stalled_max_backoff_s: int = Field(default=86400, ge=0)
    max_extractions_scanned: int = Field(default=2000, ge=1)
    #: How long the extract drain may wait for a pending re-extraction whose
    #: target snapshot/document is still in retry backoff. The backoff is a
    #: clock, not a verdict: when it expires inside this horizon the work runs
    #: in the same run instead of hours later. A longer due time stays pending
    #: for the next run (recorded with its due time). 900 s covers the measured
    #: case (drained13t: retry due 9 min after the run ended) without holding a
    #: run for the multi-hour later attempts of a repeatedly failing document.
    retry_wait_s: float = Field(default=900.0, ge=0)

    @model_validator(mode="after")
    def _stalled_backoff_order(self) -> GapfillBudgets:
        if self.stalled_max_backoff_s < self.stalled_backoff_s:
            raise ValueError("stalled_max_backoff_s must be >= stalled_backoff_s")
        return self


class GapfillPolicy(ConfigModel):
    """Behaviour knobs that are not numeric budgets."""

    #: fail: raise when the model/search backend is unavailable (default).
    #: skip: record the reason per gap and continue with the next gap.
    on_unavailable: Literal["fail", "skip"] = "fail"
    #: Outcome kinds that count as an UNKNOWN field worth chasing. ``ambiguous``
    #: is a rejected claim whose span could not be pinned: the document holds
    #: the fact, so a focused re-extraction is the right next step, not silence.
    gap_outcomes: list[str] = Field(
        default_factory=lambda: ["abstained", "unresolved", "ambiguous"]
    )
    #: Abstain reason codes that are NOT a source gap (e.g. ``not_requested``
    #: when the document kind cannot carry the field). Empty chases everything.
    skip_reason_codes: list[str] = Field(default_factory=list)
    #: Only fetch/search the institution's own registrable domain.
    same_registrable_domain: bool = True
    #: Allow the browser tier? The ladder owns the order; this is recorded in
    #: the artifact so a run can be audited against its policy.
    allow_browser_tier: bool = True
    search_source_id: str = "searxng"
    planner_purpose: str = "gapfill"
    #: Frontier priority of a discovered candidate URL (higher = sooner).
    frontier_priority: int = 10


class GapfillConfig(ConfigModel):
    version: str
    budgets: GapfillBudgets = Field(default_factory=GapfillBudgets)
    policy: GapfillPolicy = Field(default_factory=GapfillPolicy)

    @field_validator("version")
    @classmethod
    def _supported_version(cls, value: str) -> str:
        if value != "1":
            raise ValueError(f"unsupported gapfill.yaml version {value!r} (expected '1')")
        return value


def load_gapfill_config(config_dir: str | Path | None = None) -> GapfillConfig:
    """Load and validate ``config/gapfill.yaml`` from the registry directory."""
    try:
        root = resolve_config_dir(config_dir)
    except Exception as exc:  # PathResolutionError is intentionally generic
        raise GapfillConfigError(str(exc)) from exc
    path = root / "gapfill.yaml"
    if not path.is_file():
        raise GapfillConfigError(
            f"missing {path}. Gap-fill is registry-driven; "
            "add gapfill.yaml to the config directory."
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise GapfillConfigError(f"could not parse {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise GapfillConfigError(f"{path}: top level must be a mapping")
    try:
        return GapfillConfig.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError, kept dependency-light
        raise GapfillConfigError(f"{path}: {exc}") from exc


__all__ = [
    "GapfillBudgets",
    "GapfillConfig",
    "GapfillConfigError",
    "GapfillPolicy",
    "load_gapfill_config",
]
