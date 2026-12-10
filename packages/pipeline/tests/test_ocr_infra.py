"""Offline pins for the OCR serving infrastructure (no GPU, no docker, no network).

A real sm_120 validation of PaddleOCR-VL 1.8 on 2026-12-10 found three
regressions that only show up at serve/build time:

* ``infra/ocr/requirements.txt`` was unsatisfiable: paddlex 3.8.0 pins
  ``pyyaml==6.0.2`` exactly, so the ``PyYAML==6.0.3`` line aborted the image
  build with "No solution found when resolving dependencies";
* vLLM 0.33 rejects PaddleOCR's per-request ``mm_processor_kwargs`` unless the
  server is started with ``--trust-request-mm-kwargs``;
* FlashInfer's JIT shells out to ``ninja``; invoking ``$VENV/bin/vllm`` by
  absolute path leaves the venv's bin off PATH and the server died with
  ``FileNotFoundError: 'ninja'``.

The Docker GPU prerequisite (NVIDIA container toolkit) is a host concern and is
documented in ``infra/docker-compose.yml`` and the inference runbook, not tested
here.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
OCR_REQUIREMENTS = REPO_ROOT / "infra" / "ocr" / "requirements.txt"
SERVE_OCR = REPO_ROOT / "scripts" / "serve_ocr.sh"
COMPOSE_PATH = REPO_ROOT / "infra" / "docker-compose.yml"


def _requirement_lines() -> list[str]:
    lines = []
    for raw in OCR_REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("--"):
            lines.append(line)
    return lines


def test_pyyaml_pin_matches_paddlex() -> None:
    # paddlex 3.8.0 declares PyYAML==6.0.2; any other pin makes the whole file
    # unsatisfiable and the ocr-paddle image build fails before it starts.
    pins = [line for line in _requirement_lines() if line.lower().startswith("pyyaml")]
    assert pins == ["PyYAML==6.0.2"], (
        f"PyYAML must stay at the version paddlex accepts, got {pins}"
    )


def test_no_requirement_is_declared_twice() -> None:
    names = [
        re.split(r"[\[<>=!~ ]", line, maxsplit=1)[0].lower() for line in _requirement_lines()
    ]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    assert not duplicates, f"duplicate requirements: {duplicates}"


def test_paddle_image_installs_the_paddle_requirements() -> None:
    compose = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    build = compose["services"]["ocr-paddle"]["build"]
    assert build["args"]["OCR_REQUIREMENTS"] == "requirements.txt"


def test_serve_ocr_script_is_valid_bash() -> None:
    subprocess.run(["bash", "-n", str(SERVE_OCR)], check=True)


def _fake_venv(tmp_path: Path, *, help_text: str) -> Path:
    """A venv whose `vllm` only prints help or records how it was launched."""
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    vllm = bin_dir / "vllm"
    vllm.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = serve ] && [ "$2" = --help=all ]; then\n'
        f"  cat <<'EOF'\n{help_text}\nEOF\n"
        "  exit 0\n"
        "fi\n"
        'printf "%s\\n" "$@" > "$FMD_TEST_ARGS"\n'
        'printf "%s\\n" "$PATH" > "$FMD_TEST_PATH"\n',
        encoding="utf-8",
    )
    vllm.chmod(0o755)
    return bin_dir.parent


def _run_vision_start(
    tmp_path: Path, command: str, *, help_text: str
) -> tuple[subprocess.CompletedProcess[str], Path, Path, Path]:
    venv = _fake_venv(tmp_path, help_text=help_text)
    models = tmp_path / "models"
    models.mkdir()
    args_file = tmp_path / "args.txt"
    path_file = tmp_path / "path.txt"
    env = {
        **os.environ,
        "FMD_VLLM_VENV": str(venv),
        "FMD_VLLM_OCR_MODEL": str(models),
        "FMD_RUN_DIR": str(tmp_path / "run"),
        "FMD_OCR_PADDLE_VLLM_PORT": "18118",
        "FMD_OCR_SERVED_NAME": "test-vl",
        "FMD_TEST_ARGS": str(args_file),
        "FMD_TEST_PATH": str(path_file),
    }
    result = subprocess.run(
        ["bash", str(SERVE_OCR), command],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return result, args_file, path_file, venv / "bin"


def _wait_for(path: Path, timeout_s: float = 10.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return path.read_text(encoding="utf-8")
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {path}")


def test_paddle_vision_passes_the_trust_flag_when_vllm_supports_it(tmp_path: Path) -> None:
    result, args_file, path_file, venv_bin = _run_vision_start(
        tmp_path, "paddle-vision-start", help_text="--trust-request-mm-kwargs"
    )
    assert result.returncode == 0, result.stderr
    args = _wait_for(args_file).splitlines()
    assert args[0] == "serve"
    assert "--trust-request-mm-kwargs" in args, (
        f"vLLM advertises the flag, so the Paddle server must trust mm kwargs: {args}"
    )
    # FlashInfer's JIT looks up `ninja` on PATH; the serving venv must come first.
    launched_path = _wait_for(path_file).splitlines()[0]
    assert launched_path.split(":")[0] == str(venv_bin), (
        f"the vLLM venv must lead PATH, got {launched_path}"
    )


def test_paddle_vision_refuses_a_vllm_without_the_trust_flag(tmp_path: Path) -> None:
    result, args_file, _, _ = _run_vision_start(
        tmp_path, "paddle-vision-start", help_text="usage: vllm serve [model_tag] [options]"
    )
    assert result.returncode != 0, "a vLLM without the flag must not be started silently"
    assert "--trust-request-mm-kwargs" in result.stderr, (
        f"the refusal must name the missing flag, got: {result.stderr}"
    )
    assert not args_file.exists(), "no vLLM process may be launched after the refusal"


def test_qwen_vision_does_not_pass_the_paddle_only_flag(tmp_path: Path) -> None:
    result, args_file, _, _ = _run_vision_start(
        tmp_path, "vision-start", help_text="--trust-request-mm-kwargs"
    )
    assert result.returncode == 0, result.stderr
    args = _wait_for(args_file).splitlines()
    assert "--trust-request-mm-kwargs" not in args, (
        "the T2 Qwen server does not send per-request mm kwargs; keep the trust flag "
        f"scoped to the Paddle tier: {args}"
    )
