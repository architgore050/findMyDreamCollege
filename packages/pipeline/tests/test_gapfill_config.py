"""The gap-fill registry: bounds and policy come from config/gapfill.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest

from fmd.gapfill.config import GapfillConfigError, load_gapfill_config


def _write(path: Path, text: str) -> Path:
    (path / "countries.yaml").write_text("countries: {}\n", encoding="utf-8")
    (path / "gapfill.yaml").write_text(text, encoding="utf-8")
    return path


def test_committed_registry_loads_with_bounded_defaults(config_dir: Path) -> None:
    config = load_gapfill_config(config_dir)

    assert config.version == "1"
    assert config.budgets.max_gaps_per_run >= 1
    assert config.budgets.max_steps_per_gap >= 1
    assert config.budgets.max_seconds_per_gap > 0
    assert config.policy.on_unavailable == "fail"
    assert "abstained" in config.policy.gap_outcomes
    assert "ambiguous" in config.policy.gap_outcomes
    # not_requested (out of scope) and not_in_source (absent from the held
    # document) are terminal abstain reasons, so they are not chased as gaps.
    assert {"not_requested", "not_in_source"} <= set(config.policy.skip_reason_codes)


def test_missing_file_fails_loudly(tmp_path: Path) -> None:
    (tmp_path / "countries.yaml").write_text("countries: {}\n", encoding="utf-8")
    with pytest.raises(GapfillConfigError, match="missing"):
        load_gapfill_config(tmp_path)


@pytest.mark.parametrize(
    "text",
    [
        "version: '2'\n",
        "version: '1'\nbudgets: {max_steps_per_gap: 0}\n",
        "version: '1'\nbudgets: {max_seconds_per_gap: 0}\n",
        "version: '1'\nbudgets: {retry_wait_s: -1}\n",
        "version: '1'\nbudgets: {stalled_backoff_s: 10, stalled_max_backoff_s: 5}\n",
        "version: '1'\npolicy: {on_unavailable: maybe}\n",
    ],
)
def test_invalid_registry_fails_loudly(tmp_path: Path, text: str) -> None:
    _write(tmp_path, text)
    with pytest.raises(GapfillConfigError):
        load_gapfill_config(tmp_path)


def test_policy_values_are_read_not_defaulted(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "version: '1'\n"
        "budgets: {max_gaps_per_run: 3, max_steps_per_gap: 2, max_seconds_per_gap: 12.5}\n"
        "policy: {on_unavailable: skip, skip_reason_codes: [not_requested]}\n",
    )
    config = load_gapfill_config(tmp_path)

    assert config.budgets.max_gaps_per_run == 3
    assert config.budgets.max_steps_per_gap == 2
    assert config.budgets.max_seconds_per_gap == 12.5
    assert config.policy.on_unavailable == "skip"
    assert config.policy.skip_reason_codes == ["not_requested"]


def test_observation_budget_is_registry_data() -> None:
    config = load_gapfill_config()

    assert config.budgets.max_observations_per_gap >= 0
    assert config.budgets.max_consecutive_duplicates_per_gap >= 1


def test_stalled_cooldown_is_registry_data() -> None:
    config = load_gapfill_config()

    assert config.budgets.stalled_max_attempts >= 1
    assert config.budgets.stalled_max_backoff_s >= config.budgets.stalled_backoff_s >= 0


def test_retry_wait_is_registry_data(tmp_path: Path) -> None:
    _write(tmp_path, "version: '1'\nbudgets: {retry_wait_s: 12.5}\n")

    assert load_gapfill_config(tmp_path).budgets.retry_wait_s == 12.5


def test_programme_anchor_comes_from_the_taxonomy_label() -> None:
    from fmd.config.loader import load_registry
    from fmd.gapfill.targeting import programme_anchor

    registry = load_registry()
    assert programme_anchor(registry.programmes) == "B.Sc. Medical Laboratory Technology"
