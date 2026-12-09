"""Model-ablation harness tests.

Offline: YAML/JSON parsing plus the mock replay eval. Nothing here calls a
model, the network, or a GPU.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from fmd.cli import main
from fmd.eval.ablation import (
    AblationError,
    diff_reports,
    load_ablation_config,
    render_diff,
    render_shell,
    resolve_ablation,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "eval_ablation"
SCRIPT = REPO_ROOT / "scripts" / "model_ablation.sh"


# --------------------------------------------------------------------------- helpers


def _spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "provider": "local",
        "model": "gemma-test",
        "revision": "r1",
        "prompt_version": "p/v1",
    }
    spec.update(overrides)
    return spec


def _payload() -> dict[str, Any]:
    return {
        "version": "1",
        "roles": {"extract": {"model_profile": "bulk_extract"}},
        "profiles": {
            "base": {"roles": {"extract": _spec()}},
            "candidate": {"roles": {"extract": _spec(model="gemma-bigger")}},
        },
    }


def _write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "ablation.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _load(tmp_path: Path, registry, payload: dict[str, Any]):
    return load_ablation_config(_write(tmp_path, payload), models=registry.models)


def _request(payload: dict[str, Any], tmp_path: Path, registry, **kwargs: Any):
    config = _load(tmp_path, registry, payload)
    return resolve_ablation(config, registry.models, **kwargs)


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHON": sys.executable},
        timeout=180,
    )


# --------------------------------------------------------------------------- config


def test_committed_ablation_config_is_valid(registry) -> None:
    config = load_ablation_config(CONFIG_DIR / "ablation.yaml", models=registry.models)

    assert set(config.roles) == {"extract", "verify", "nlp", "embed"}
    assert {"baseline", "mock"} <= set(config.profiles)
    assert config.profiles["baseline"].roles["extract"].model == "gemma-4-26b-a4b-gguf"
    assert config.profiles["mock"].roles["extract"].provider == "mock"


def test_unknown_role_is_rejected(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["roles"] = {"gpu": {"model_profile": "bulk_extract"}}
    payload["profiles"] = {
        "base": {"roles": {"gpu": _spec()}},
        "candidate": {"roles": {"gpu": _spec(model="other")}},
    }
    with pytest.raises(AblationError, match="unknown role"):
        _load(tmp_path, registry, payload)


def test_profile_cannot_pin_an_undeclared_role(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["profiles"]["base"]["roles"]["verify"] = _spec()
    with pytest.raises(AblationError, match="undeclared role"):
        _load(tmp_path, registry, payload)


def test_unknown_provider_is_rejected(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["profiles"]["base"]["roles"]["extract"]["provider"] = "no-such-provider"
    with pytest.raises(AblationError, match="not declared in models.yaml"):
        _load(tmp_path, registry, payload)


def test_role_must_map_to_a_declared_model_profile(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["roles"]["extract"]["model_profile"] = "no-such-profile"
    with pytest.raises(AblationError, match="not declared in models.yaml"):
        _load(tmp_path, registry, payload)


def test_every_spec_records_revision_and_prompt_version(tmp_path: Path, registry) -> None:
    payload = _payload()
    del payload["profiles"]["candidate"]["roles"]["extract"]["revision"]
    with pytest.raises(AblationError, match="revision"):
        _load(tmp_path, registry, payload)

    payload = _payload()
    del payload["profiles"]["candidate"]["roles"]["extract"]["prompt_version"]
    with pytest.raises(AblationError, match="prompt_version"):
        _load(tmp_path, registry, payload)


# --------------------------------------------------------------------------- resolve


def test_resolve_infers_the_single_changed_role(tmp_path: Path, registry) -> None:
    selection = _request(_payload(), tmp_path, registry, base="base", candidate="candidate")

    assert selection.role == "extract"
    assert selection.model_profile == "bulk_extract"
    assert selection.base_env == {
        "FMD_EXTRACT_PROVIDER": "local",
        "FMD_EXTRACT_MODEL": "gemma-test",
    }
    assert selection.candidate_env == {
        "FMD_EXTRACT_PROVIDER": "local",
        "FMD_EXTRACT_MODEL": "gemma-bigger",
    }
    shell = render_shell(selection)
    assert "ROLE=extract" in shell
    assert "BASE_ENV=(FMD_EXTRACT_PROVIDER=local FMD_EXTRACT_MODEL=gemma-test)" in shell
    assert "prompt=p/v1" in shell


def test_resolve_rejects_different_role_sets(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["roles"]["verify"] = {"model_profile": "verify"}
    payload["profiles"]["candidate"]["roles"]["verify"] = _spec()
    with pytest.raises(AblationError, match="same role set"):
        _request(payload, tmp_path, registry, base="base", candidate="candidate")


def test_resolve_rejects_an_ambiguous_pair(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["roles"]["verify"] = {"model_profile": "verify"}
    payload["profiles"]["base"]["roles"]["verify"] = _spec()
    payload["profiles"]["candidate"]["roles"]["verify"] = _spec(model="other")
    with pytest.raises(AblationError, match="2 roles"):
        _request(payload, tmp_path, registry, base="base", candidate="candidate")


def test_resolve_rejects_identical_profiles(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["profiles"]["candidate"]["roles"]["extract"] = _spec()
    with pytest.raises(AblationError, match="identical"):
        _request(payload, tmp_path, registry, base="base", candidate="candidate")


def test_resolve_rejects_a_prompt_confound_unless_allowed(tmp_path: Path, registry) -> None:
    payload = _payload()
    payload["profiles"]["candidate"]["roles"]["extract"]["prompt_version"] = "p/v2"

    with pytest.raises(AblationError, match="prompt_version differs"):
        _request(payload, tmp_path, registry, base="base", candidate="candidate")

    selection = _request(
        payload,
        tmp_path,
        registry,
        base="base",
        candidate="candidate",
        allow_prompt_change=True,
    )
    assert selection.candidate_spec.prompt_version == "p/v2"


def test_resolve_rejects_an_unknown_profile_name(tmp_path: Path, registry) -> None:
    with pytest.raises(AblationError, match="unknown ablation profile"):
        _request(_payload(), tmp_path, registry, base="base", candidate="nope")


# --------------------------------------------------------------------------- diff


def test_diff_reports_tracks_metrics_fields_and_families() -> None:
    diff = diff_reports(_fixture("base.json"), _fixture("candidate.json"))
    by_metric = {delta.metric: delta for delta in diff.metrics}

    precision = by_metric["extraction.precision"]
    assert precision.status == "regressed"
    assert precision.direction == "higher_is_better"
    assert precision.delta == pytest.approx(0.666667 - 0.75, abs=1e-6)
    assert by_metric["extraction.row_attribution_accuracy"].status == "appeared"
    assert by_metric["rejection.precision"].status == "not_measured"
    assert by_metric["provenance.coverage"].status == "regressed"
    assert by_metric["extraction.evaluated"].status == "unchanged"
    assert by_metric["extraction.evaluated"].direction == "neutral"
    assert diff.changed

    rate = diff.per_field["placement.rate"]
    assert rate["accuracy"].base == 1.0
    assert rate["accuracy"].candidate == 0.5
    assert rate["accuracy"].status == "regressed"
    # Unverified golden rows never enter a per-field aggregate.
    assert "fee.tuition" not in diff.per_field

    family = diff.per_family["placement_report"]
    assert family["precision"].base == pytest.approx(0.75)
    assert family["precision"].candidate == pytest.approx(2 / 3)
    assert family["f1"].status == "regressed"


def test_diff_of_identical_reports_is_flat() -> None:
    report = _fixture("base.json")
    diff = diff_reports(report, report)

    assert diff.changed is False
    assert all(delta.status in {"unchanged", "not_measured"} for delta in diff.all_deltas())


def test_render_diff_prints_moved_rows_and_interpretation() -> None:
    text = render_diff(
        diff_reports(_fixture("base.json"), _fixture("candidate.json")), role="extract"
    )
    assert "per field (moved rows only" in text
    assert "placement.rate" in text
    assert "interpretation:" in text

    flat = render_diff(diff_reports(_fixture("base.json"), _fixture("base.json")), role="extract")
    assert "moved rows only" not in flat
    assert "harness-limited" in flat


# --------------------------------------------------------------------------- CLI


def test_cli_resolve_prints_sourceable_shell(capsys, tmp_path: Path) -> None:
    assert (
        main(
            [
                "eval-ablation",
                "resolve",
                "--base",
                "baseline",
                "--candidate",
                "mock",
                "--role",
                "extract",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "ROLE=extract" in output
    assert "BASE_ENV=(" in output

    script = tmp_path / "plan.sh"
    script.write_text(output + "\nprintf '%s' \"$ROLE\"\n", encoding="utf-8")
    checked = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr


def test_cli_diff_writes_the_payload(tmp_path: Path, capsys) -> None:
    target = tmp_path / "diff.json"
    assert (
        main(
            [
                "eval-ablation",
                "diff",
                "--base",
                str(FIXTURES / "base.json"),
                "--candidate",
                str(FIXTURES / "candidate.json"),
                "--report-out",
                str(target),
            ]
        )
        == 0
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["kind"] == "model_ablation_diff"
    assert payload["changed"] is True
    assert "model ablation diff" in capsys.readouterr().out


def test_cli_resolve_rejects_a_confounded_pair(capsys) -> None:
    assert (
        main(
            [
                "eval-ablation",
                "resolve",
                "--base",
                "baseline",
                "--candidate",
                "baseline",
                "--role",
                "extract",
            ]
        )
        == 1
    )
    assert "identical" in capsys.readouterr().err


# --------------------------------------------------------------------------- script


def test_script_dry_run_prints_commands_and_writes_nothing(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    completed = _run_script(
        "--base",
        "baseline",
        "--candidate",
        "mock",
        "--role",
        "extract",
        "--dry-run",
        "--out-dir",
        str(out_dir),
    )

    assert completed.returncode == 0, completed.stderr
    assert "would run:" in completed.stdout
    assert "base-extract.json" in completed.stdout
    assert not out_dir.exists()


def test_script_runs_offline_with_the_mock_provider(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    completed = _run_script(
        "--base",
        "baseline",
        "--candidate",
        "mock",
        "--role",
        "extract",
        "--out-dir",
        str(out_dir),
    )

    assert completed.returncode == 0, completed.stderr
    assert (out_dir / "base-extract.json").is_file()
    assert (out_dir / "candidate-extract.json").is_file()
    payload = json.loads((out_dir / "diff-extract.json").read_text(encoding="utf-8"))
    assert payload["role"] == "extract"
    # The golden extraction eval replays recorded fixtures: a profile swap moves nothing.
    assert payload["changed"] is False
