"""scripts/run_logged.sh: the heartbeat contract, offline.

The START/END lines and the ``<log>.status`` file are machine contract; the
HEARTBEAT now also records a GPU line when nvidia-smi exists. This suite runs
the wrapper against a real ``sleep`` command — no GPU on the test host, which
is exactly the degrade path the GPU line must take (absent tool ⇒ no line,
never a crash).
"""

from __future__ import annotations

import os
import re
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
    # Every heartbeat reports a real positive rss_mib (never UNKNOWN or 0 on
    # a /proc host), plus the raw ps rss column as evidence.
    rss_values = [int(m) for m in re.findall(r"\] HEARTBEAT rss_mib=(\d+)$", text, re.M)]
    assert rss_values, "no HEARTBEAT rss_mib line; got:\n" + text
    assert all(value > 0 for value in rss_values)
    assert "RSS" in text  # the ps table carries raw KiB rss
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


def test_run_logged_heartbeat_rss_unknown_when_no_proc_or_ps_rss(tmp_path: Path) -> None:
    """Portable degrade: with no /proc and no ps rss, rss_mib is UNKNOWN, not 0."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("bash", "date", "mkdir", "sleep", "sed", "head", "awk"):
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    fake_ps = bin_dir / "ps"
    fake_ps.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"-o rss="* ]]; then exit 0; fi\n'
        'echo "  PID  PPID ELAPSED %CPU %MEM STAT CMD"\n'
        'echo "  123     1  00:00:01  0.0  0.0 S    sleep 2"\n',
        encoding="utf-8",
    )
    fake_ps.chmod(0o755)
    empty_proc = tmp_path / "no-proc"
    empty_proc.mkdir()
    log = tmp_path / "run.log"
    env = dict(
        os.environ,
        RUN_LOGGED_HEARTBEAT_S="1",
        RUN_LOGGED_PROC_ROOT=str(empty_proc),
        PATH=str(bin_dir),
    )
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
    assert "] HEARTBEAT rss_mib=UNKNOWN" in text
    assert "rss_mib=0" not in text
