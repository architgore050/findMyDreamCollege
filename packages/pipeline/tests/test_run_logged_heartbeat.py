"""scripts/run_logged.sh: the heartbeat contract, offline.

The START/END lines and the ``<log>.status`` file are machine contract; the
HEARTBEAT now also records a GPU line when nvidia-smi exists. This suite runs
the wrapper against a real ``sleep`` command — no GPU on the test host, which
is exactly the degrade path the GPU line must take (absent tool ⇒ no line,
never a crash).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "run_logged.sh"


def test_run_logged_heartbeat_and_status_contract(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    env = dict(os.environ, RUN_LOGGED_HEARTBEAT_S="1")
    result = subprocess.run(
        ["bash", str(SCRIPT), str(log), "sleep", "2"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("START")
    assert "END rc=0" in result.stdout

    status = Path(f"{log}.status")
    assert status.is_file()
    # The wrapper finished: the status file is the machine-readable record
    # (RUNNING while the child lives, DONE <rc> once it exits).
    assert status.read_text().startswith("DONE rc=0")

    text = log.read_text()
    assert "] START " in text and "] END rc=0 " in text
    assert "] HEARTBEAT" in text  # at least one heartbeat fired for sleep 2
    assert "PID" in text and "CMD" in text  # the ps table is still there


def test_run_logged_end_reports_free_gpu_when_nvidia_smi_exists(tmp_path: Path) -> None:
    """CR-86: END reports free VRAM; a fake nvidia-smi proves the exact line."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "nvidia-smi"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in\n'
        '  *utilization.gpu*) echo "42, 1000, 16000, 250" ;;\n'
        '  *) echo "1000,16000" ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    log = tmp_path / "run.log"
    env = dict(os.environ, RUN_LOGGED_HEARTBEAT_S="1", PATH=f"{bin_dir}:{os.environ['PATH']}")
    result = subprocess.run(
        ["bash", str(SCRIPT), str(log), "sleep", "2"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    text = log.read_text()
    assert "  GPU util%,mem_used_mib,mem_total_mib,power_w: 42, 1000, 16000, 250" in text
    assert "  END GPU free_mib=15000 mem_used_mib=1000 mem_total_mib=16000" in text


def test_run_logged_gpu_lines_absent_when_nvidia_smi_missing(tmp_path: Path) -> None:
    """Absent nvidia-smi ⇒ neither HEARTBEAT nor END GPU lines, no crash."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("bash", "date", "mkdir", "sleep", "ps", "sed", "head", "awk"):
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    path = str(bin_dir)
    assert shutil.which("nvidia-smi", path=path) is None
    log = tmp_path / "run.log"
    env = dict(os.environ, RUN_LOGGED_HEARTBEAT_S="1", PATH=path)
    result = subprocess.run(
        ["bash", str(SCRIPT), str(log), "true"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    text = log.read_text()
    assert "] END rc=0 " in text
    assert "END GPU" not in text
    assert "GPU util%" not in text


def test_run_logged_status_file_reflects_failure(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    result = subprocess.run(
        ["bash", str(SCRIPT), str(log), "false"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1
    assert "DONE rc=1" in Path(f"{log}.status").read_text()
    assert "] END rc=1 " in log.read_text()
