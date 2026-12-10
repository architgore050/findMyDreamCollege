"""Batched extract: each cycle's CUDA conversion runs in a child, offline.

The parent owns the ``acquire_phase`` window (stop → child → restart); the
child is an in-process stand-in that writes a real summary and parses with the
harness's fake tiers. No GPU, no Docling, no real subprocess, no LLM beyond the
stub router. These tests assert the process-boundary contract on top of the
21 existing batched tests.
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from test_orchestrate_batched import BatchedHarness, HarnessChildRunner, _registry

from fmd.orchestrate.orchestrator import acquire_child_base_argv


class ControlledChildRunner(HarnessChildRunner):
    """Simulates a child that failed, without losing the harness's parses."""

    def __init__(
        self,
        harness: BatchedHarness,
        *,
        returncode: int = 0,
        summary_not_ok: bool = False,
        summary_missing: bool = False,
        stderr: str = "",
    ) -> None:
        super().__init__(harness)
        self.returncode = returncode
        self.summary_not_ok = summary_not_ok
        self.summary_missing = summary_missing
        self.stderr = stderr

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        super().__call__(argv, **kwargs)
        path = Path(argv[argv.index("--summary-json") + 1])
        if self.summary_missing:
            path.unlink()
        elif self.summary_not_ok:
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["ok"] = False
            payload.setdefault("failures", []).append(
                {"stage": "acquire", "reason": "docling_cuda_oom"}
            )
            path.write_text(json.dumps(payload), encoding="utf-8")
        return SimpleNamespace(returncode=self.returncode, stdout="", stderr=self.stderr)


def _harness(tmp_path: Path) -> BatchedHarness:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)
    return harness


def test_cycle_runs_child_inside_window_with_scoped_argv(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    runner = ControlledChildRunner(harness)
    harness.runner.child_runner = runner

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["cycles"] == 1
    assert summary.counts["extracted"] == 1
    # stop → child → restart: the child conversion is strictly inside the
    # window, before the server is started again.
    assert harness.events.index("stop") < harness.events.index("child")
    assert harness.events.index("child") < harness.events.index("start")
    assert harness.events.index("start") < harness.events.index("wait_ready")
    assert harness.controller.stopped is True  # run-final stop after extraction
    # Scoped to this cycle's snapshots with a bounded page budget.
    assert len(runner.calls) == 1
    argv = runner.calls[0]
    assert "--no-phased" in argv
    assert "--device" in argv and argv[argv.index("--device") + 1] == "cuda"
    assert "--snapshot-ids" in argv and argv[argv.index("--snapshot-ids") + 1]
    assert argv[argv.index("--pages") + 1] == "100"
    assert "--summary-json" in argv
    assert summary.counts["converted"] == 1  # counts adopted from the child


def test_child_nonzero_exit_fails_cycle_honestly(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    harness.runner.child_runner = ControlledChildRunner(harness, returncode=2)

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    assert any(f.get("reason") == "child_nonzero_exit" for f in summary.failures)
    assert summary.counts.get("extracted", 0) == 0  # no false success
    assert "child" in harness.events


def test_child_missing_summary_fails_cycle_honestly(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    harness.runner.child_runner = ControlledChildRunner(harness, summary_missing=True)

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    assert any(f.get("reason") == "child_summary_missing" for f in summary.failures)
    assert summary.counts.get("extracted", 0) == 0


def test_child_ok_false_fails_cycle_honestly(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    harness.runner.child_runner = ControlledChildRunner(harness, summary_not_ok=True)

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    assert any(f.get("reason") == "child_summary_reports_failure" for f in summary.failures)
    assert summary.counts.get("extracted", 0) == 0


def test_parent_never_imports_docling_or_converts_in_process(
    tmp_path: Path, monkeypatch: Any
) -> None:
    harness = _harness(tmp_path)
    runner = ControlledChildRunner(harness)
    harness.runner.child_runner = runner

    class SentinelStage:
        """The parent's own stage must never be executed."""

        def run(self, **kwargs: Any) -> None:
            raise AssertionError("batched parent ran AcquisitionStage in-process")

    harness.runner._acquisition_stage = lambda: SentinelStage()  # type: ignore[method-assign]

    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "docling" or name.startswith("docling."):
            raise AssertionError("batched parent imported Docling in-process")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 1
    assert len(runner.calls) == 1


def test_no_child_for_explicit_cpu_window(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    runner = ControlledChildRunner(harness)
    harness.runner.child_runner = runner
    harness.runner.device = "cpu"

    summary = harness.runner.run(limit=5)

    assert runner.calls == []
    assert summary.metadata["device"] == "cpu"
    assert summary.counts["extracted"] == 1  # in-process CPU conversion
    assert "start" not in harness.events and "wait_ready" not in harness.events


def test_missing_controller_is_a_hard_error(tmp_path: Path) -> None:
    """No controller ⇒ no batched run (invariant 11), never a CPU fallback."""
    import pytest

    from fmd.orchestrate.gpu_phases import ServerControlError

    harness = _harness(tmp_path)
    harness.runner.controller = None

    with pytest.raises(ServerControlError, match="server controller"):
        harness.runner.run(limit=5)

    assert harness.controller.events == []


def test_child_base_argv_is_shared_mechanism() -> None:
    argv = acquire_child_base_argv(database_url="postgresql://h", config_dir="/cfg")
    assert argv[:2] == [sys.executable, "-m"]
    assert argv[2] == "fmd.cli"
    assert "acquire" in argv and "--no-phased" in argv
    assert argv[argv.index("--database-url") + 1] == "postgresql://h"
    assert argv[argv.index("--config-dir") + 1] == "/cfg"
    assert "--summary-json" not in argv  # appended by the child helper
