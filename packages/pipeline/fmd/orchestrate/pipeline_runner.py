"""Subprocess boundary for the pipeline platform (docs 21).

The orchestrator depends on the :class:`ProcessRunner` protocol, so tests
inject a deterministic fake runner and never spawn uv, a model server or a
crawl. The real runner drains stdout/stderr on two threads (no pipe deadlock),
writes both raw files verbatim and hands each line to the orchestrator's
progress parser as it arrives. Timeouts terminate the whole process group
(uv and any server it spawned), TERM first, KILL after the grace period.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

OnLine = Callable[[str, str], None]


@dataclass(frozen=True)
class ProcessResult:
    """Outcome of one child process."""

    returncode: int
    timed_out: bool = False
    signal: int | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class ProcessRunner(Protocol):
    """Injectable subprocess boundary."""

    def execute(
        self,
        *,
        argv: Sequence[str],
        env: Mapping[str, str],
        cwd: Path,
        stdout_path: Path,
        stderr_path: Path,
        on_line: OnLine,
        timeout_s: float,
        kill_grace_s: float,
        pid_holder: dict[str, int | None] | None = None,
    ) -> ProcessResult: ...  # pragma: no cover - protocol


class SubprocessRunner:
    """Real `subprocess.Popen` runner with group termination on timeout."""

    def execute(
        self,
        *,
        argv: Sequence[str],
        env: Mapping[str, str],
        cwd: Path,
        stdout_path: Path,
        stderr_path: Path,
        on_line: OnLine,
        timeout_s: float,
        kill_grace_s: float,
        pid_holder: dict[str, int | None] | None = None,
    ) -> ProcessResult:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(  # noqa: S603 - argv is registry data, shell=False
            list(argv),
            cwd=str(cwd),
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        if pid_holder is not None:
            pid_holder["pid"] = proc.pid

        threads = [
            threading.Thread(
                target=self._pump,
                args=(proc.stdout, stdout_path, "stdout", on_line),
                name=f"fmd-pipeline-{proc.pid}-stdout",
                daemon=True,
            ),
            threading.Thread(
                target=self._pump,
                args=(proc.stderr, stderr_path, "stderr", on_line),
                name=f"fmd-pipeline-{proc.pid}-stderr",
                daemon=True,
            ),
        ]
        for thread in threads:
            thread.start()

        timed_out = False
        signum: int | None = None
        try:
            returncode = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._terminate_group(proc, kill_grace_s)
            returncode = proc.wait()
            signum = -returncode if returncode < 0 else signal.SIGTERM
        finally:
            for thread in threads:
                thread.join(timeout=5.0)
        return ProcessResult(returncode=returncode, timed_out=timed_out, signal=signum)

    @staticmethod
    def _pump(pipe: Any, path: Path, stream: str, on_line: OnLine) -> None:
        with path.open("w", encoding="utf-8") as handle:
            try:
                for line in pipe:
                    handle.write(line)
                    handle.flush()
                    try:
                        on_line(stream, line.rstrip("\r\n"))
                    except Exception as exc:
                        # Progress parsing is telemetry: a parser bug must not
                        # kill the child, but it must be recorded, not hidden.
                        logger.warning("progress parser failed on %s line: %s", stream, exc)
                        handle.write(f"[fmd] progress parser error: {type(exc).__name__}: {exc}\n")
                        handle.flush()
                        continue
            finally:
                pipe.close()

    @staticmethod
    def _terminate_group(proc: subprocess.Popen[str], grace_s: float) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            pass
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)


__all__ = ["OnLine", "ProcessResult", "ProcessRunner", "SubprocessRunner"]
