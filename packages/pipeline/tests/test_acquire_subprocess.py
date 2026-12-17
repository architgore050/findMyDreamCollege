"""Phased CUDA acquisition runs conversion in a child process, offline.

The parent owns the ``ResourcePhaseManager`` window (stop → child → restart);
the child is a fake runner here that writes a summary JSON exactly like
``fmd acquire --no-phased`` would. No Docling, no GPU, no real subprocess, no
LLM — the tests prove the ordering/propagation contract only.
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_orchestrate_batched import BatchedHarness, _registry

from fmd.cli import _acquire_child_argv
from fmd.orchestrate.acquire import AcquisitionStage
from fmd.orchestrate.gpu_phases import SCRIPTED, ServerControlError

CHILD_BASE_ARGV = [sys.executable, "-m", "fmd.cli", "acquire", "--no-phased"]


def _child_summary(*, ok: bool = True, **overrides: Any) -> dict[str, Any]:
    """A child summary shaped like ``RunSummary.as_dict()``."""
    payload: dict[str, Any] = {
        "run_id": "child-run",
        "stage": "acquire",
        "ok": ok,
        "counts": {"selected": 1, "parsed": 1, "pages": 3},
        "failures": [] if ok else [{"stage": "acquire", "reason": "docling_cuda_oom"}],
        "metadata": {"device": "cuda", "zero_llm_calls": True},
    }
    payload.update(overrides)
    return payload


class FakeChildRunner:
    """Records its argv, appends a shared event and writes a child summary."""

    def __init__(
        self,
        events: list[str],
        *,
        returncode: int = 0,
        payload: dict[str, Any] | None = None,
        stderr: str = "",
    ) -> None:
        self.events = events
        self.returncode = returncode
        self.payload = payload if payload is not None else _child_summary(ok=returncode == 0)
        self.stderr = stderr
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        self.calls.append((list(argv), kwargs))
        self.events.append("child")
        summary_path = Path(argv[argv.index("--summary-json") + 1])
        summary_path.write_text(json.dumps(self.payload), encoding="utf-8")
        return SimpleNamespace(returncode=self.returncode, stdout="", stderr=self.stderr)


def _cuda_harness(tmp_path: Path) -> BatchedHarness:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)
    return harness


def _run(harness: BatchedHarness, runner: FakeChildRunner, **kwargs: Any) -> Any:
    return harness.orchestrator.acquire(
        limit=5,
        phased=True,
        line_sink=harness.lines.append,
        controller=harness.controller,
        gpu_memory_probe=harness.gpu_memory_probe,
        child_base_argv=CHILD_BASE_ARGV,
        child_runner=runner,
        **kwargs,
    )


# ---------------------------------------------------------------------- ordering


def test_parent_window_order_stop_child_then_restart(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    summary = _run(harness, runner)

    # The child runs strictly inside the window: server stopped first, then the
    # conversion child, then the LLM restart (which now sees a free card).
    assert harness.events == ["stop", "child", "start", "wait_ready"]
    assert harness.controller.stopped is False  # left running / health-ready
    assert summary.failed is False
    assert summary.counts == {"selected": 1, "parsed": 1, "pages": 3}
    assert summary.metadata["phased"] is True
    assert summary.metadata["phase_control"] == SCRIPTED
    assert summary.metadata["device"] == "cuda"
    assert summary.metadata["child_returncode"] == 0
    assert summary.metadata["zero_llm_calls"] is True
    # No in-process conversion event (the fake T1 would have appended "convert:r").
    assert "convert:r" not in harness.events


def test_child_argv_is_unphased_pinned_to_resolved_device(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    _run(harness, runner)

    assert len(runner.calls) == 1
    argv, kwargs = runner.calls[0]
    assert "--no-phased" in argv
    assert argv[argv.index("--device") + 1] == "cuda"
    assert "--summary-json" in argv
    assert kwargs.get("stdout") is not None  # discarded: parent stdout stays one JSON line
    assert kwargs.get("text") is True


def test_child_argv_forwards_snapshot_scope_and_page_budget(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    # A real queued snapshot id: an id the parent cannot resolve is no work,
    # and no window is opened for it.
    snapshot_id = str(harness.snapshots.rows[0].id)
    _run(harness, runner, snapshot_ids=snapshot_id, pages=7)

    assert len(runner.calls) == 1
    argv, _ = runner.calls[0]
    assert argv[argv.index("--snapshot-ids") + 1] == snapshot_id
    assert argv[argv.index("--pages") + 1] == "7"


# ------------------------------------------------------------------- child errors


def test_child_nonzero_exit_propagates_without_claiming_success(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(
        harness.events,
        returncode=2,
        stderr="RuntimeError: docling CUDA context exploded\n",
    )

    summary = _run(harness, runner)

    assert summary.failed is True
    assert any(f.get("reason") == "child_nonzero_exit" for f in summary.failures)
    assert summary.metadata["child_returncode"] == 2
    # The window still restarts the server so the box is left usable; the
    # failure is in the summary/ledger, not hidden by skipping the restart.
    assert harness.events == ["stop", "child", "start", "wait_ready"]
    assert harness.controller.stopped is False


def test_child_zero_exit_but_failed_summary_is_still_a_failure(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(
        harness.events,
        returncode=0,
        payload=_child_summary(ok=False),
    )

    summary = _run(harness, runner)

    assert summary.failed is True
    assert any(f.get("reason") == "child_summary_reports_failure" for f in summary.failures)


def test_missing_child_summary_is_a_failure(tmp_path: Path) -> None:
    class NoFileRunner(FakeChildRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> Any:
            self.calls.append((list(argv), kwargs))
            self.events.append("child")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    harness = _cuda_harness(tmp_path)
    runner = NoFileRunner(harness.events)

    summary = _run(harness, runner)

    assert summary.failed is True
    assert any(f.get("reason") == "child_summary_missing" for f in summary.failures)


def test_child_spawn_failure_is_recorded(tmp_path: Path) -> None:
    def boom(argv: list[str], **kwargs: Any) -> Any:
        raise OSError("No such file or directory: 'python'")

    harness = _cuda_harness(tmp_path)
    summary = harness.orchestrator.acquire(
        limit=5,
        phased=True,
        controller=harness.controller,
        gpu_memory_probe=harness.gpu_memory_probe,
        child_base_argv=CHILD_BASE_ARGV,
        child_runner=boom,
    )

    assert summary.failed is True
    assert any(f.get("reason") == "child_spawn_failed" for f in summary.failures)
    assert harness.events == ["stop", "start", "wait_ready"]  # window still restarts


def test_all_refused_child_summary_does_not_fail_the_phase(tmp_path: Path) -> None:
    """Every selected document refused by its own bounds: the stage stays ok.

    A refusal is a recorded document outcome, not a broken host - the drained8c
    failure was a child exit 1 caused only by two budget refusals.
    """
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(
        harness.events,
        payload=_child_summary(
            ok=True,
            counts={
                "selected": 1,
                "parsed": 0,
                "refused": 1,
                "refused:acquisition_budget_exceeded": 1,
            },
        ),
    )

    summary = _run(harness, runner)

    assert summary.failed is False
    assert summary.counts["refused"] == 1
    assert summary.metadata["child_returncode"] == 0


def test_zero_parsed_without_a_refusal_still_fails_the_phase(tmp_path: Path) -> None:
    """A selection that produced nothing and refused nothing is still failed."""
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(
        harness.events, payload=_child_summary(ok=True, counts={"selected": 1, "parsed": 0})
    )

    summary = _run(harness, runner)

    assert summary.failed is True


# ------------------------------------------------------------------- no-child paths


def test_no_child_for_unphased_run(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    summary = harness.orchestrator.acquire(
        limit=5,
        phased=False,
        line_sink=harness.lines.append,
        controller=harness.controller,
        gpu_memory_probe=harness.gpu_memory_probe,
        child_base_argv=CHILD_BASE_ARGV,
        child_runner=runner,
    )

    assert runner.calls == []
    assert "child" not in harness.events
    assert summary.counts["parsed"] == 1  # in-process conversion still happened
    assert "convert:r" in harness.events


def test_no_child_for_explicit_cpu_window(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    summary = _run(harness, runner, device="cpu")

    assert runner.calls == []
    assert summary.metadata["phase_control"] == "none"
    assert summary.metadata["device"] == "cpu"
    assert summary.counts["parsed"] == 1  # in-process CPU conversion
    assert "start" not in harness.events and "wait_ready" not in harness.events


def test_no_child_for_explicit_cpu_device(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    summary = _run(harness, runner, device="cpu")

    assert runner.calls == []
    assert summary.metadata["device"] == "cpu"
    assert summary.counts["parsed"] == 1


def test_no_child_for_dry_run(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    summary = _run(harness, runner, dry_run=True)

    assert runner.calls == []
    assert summary.metadata["phase_reason"] == "dry_run"
    assert harness.controller.events == []


# ------------------------------------------------- P0a: resolved device, not auto


def _starved_probe(free_mib: float):
    def probe():
        return {"vram_used_mib": 0.0, "vram_free_mib": free_mib, "vram_total_mib": 16303.0}

    return probe


def test_auto_starved_is_a_hard_error_not_a_cpu_window(tmp_path: Path) -> None:
    """invariant 11: ``--phased --device auto`` on a starved card raises with
    the measured reason - it never re-pins ``auto`` or runs a CPU window."""
    harness = _cuda_harness(tmp_path)
    # Starve the card below the T1 floor: auto cannot prove a CUDA window.
    harness.gpu_memory_probe = _starved_probe(500.0)  # 0.49 GiB free < 1.0 floor
    runner = FakeChildRunner(harness.events)

    with pytest.raises(ServerControlError, match="VRAM"):
        _run(harness, runner, device="auto")

    assert runner.calls == []
    assert "convert:r" not in harness.events
    assert not {"stop", "start", "wait_ready"} & set(harness.events)


# --------------------------------------------------------------- no Docling import


def test_parent_never_imports_docling_or_converts_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)
    real_import = builtins.__import__
    # The long-lived parent must never load a CUDA stack: a context built here
    # outlives the window and cannot be released by empty_cache (drained13j).
    cuda_modules = ("docling", "torch", "onnxruntime", "rapidocr")

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if any(name == module or name.startswith(f"{module}.") for module in cuda_modules):
            raise AssertionError(f"phased parent imported {name} in-process")
        return real_import(name, *args, **kwargs)

    def forbidden_run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("phased parent ran AcquisitionStage in-process")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(AcquisitionStage, "run", forbidden_run)

    summary = _run(harness, runner)

    assert summary.failed is False
    assert summary.counts["parsed"] == 1  # came from the child summary
    assert len(runner.calls) == 1


# ----------------------------------------------------------------- CLI argv helper


def test_cli_child_argv_forwards_global_flags_and_unphased() -> None:
    args = SimpleNamespace(
        database_url="postgresql://fmd:fmd@127.0.0.1:5433/fmd",
        config_dir="/tmp/config",
        limit=120,
        pages=50,
    )
    argv = _acquire_child_argv(args)

    assert argv[:2] == [sys.executable, "-m"]
    assert argv[2] == "fmd.cli"
    assert "--database-url" in argv and argv[argv.index("--database-url") + 1] == args.database_url
    assert "--config-dir" in argv and argv[argv.index("--config-dir") + 1] == "/tmp/config"
    assert "acquire" in argv and "--no-phased" in argv
    assert argv[argv.index("--limit") + 1] == "120"
    assert argv[argv.index("--pages") + 1] == "50"
    assert "--summary-json" not in argv  # the parent appends it with the temp path


# ---------------------------------------------- standalone run-dir raw capture


def test_child_captures_stdout_stderr_to_run_dir_raw(tmp_path: Path) -> None:
    """When a run_dir is given, the child's stdout/stderr land under raw/ and the
    child env is marked FMD_ACQUIRE_CHILD=1 (so the child never captures itself)."""
    harness = _cuda_harness(tmp_path)
    run_dir = tmp_path / "run"

    class HandleWritingRunner(FakeChildRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> Any:
            self.calls.append((list(argv), kwargs))
            self.events.append("child")
            summary_path = Path(argv[argv.index("--summary-json") + 1])
            summary_path.write_text(json.dumps(self.payload), encoding="utf-8")
            out = kwargs.get("stdout")
            err = kwargs.get("stderr")
            if hasattr(out, "write"):
                out.write("child-stdout-line\n")
            if hasattr(err, "write"):
                err.write("[acquire] doc=1 status=converted\n")
            return SimpleNamespace(returncode=self.returncode, stdout="", stderr=self.stderr)

    runner = HandleWritingRunner(harness.events)

    summary = _run(harness, runner, run_dir=run_dir)

    assert summary.failed is False
    _, kwargs = runner.calls[0]
    assert kwargs["env"]["FMD_ACQUIRE_CHILD"] == "1"
    # The parent's CUDA window is inherited by the conversion child (the
    # in-process context guard otherwise refuses to build CUDA sessions).
    assert kwargs["env"]["FMD_CUDA_WINDOW"] == "1"
    # stdout was redirected to a real file (not DEVNULL) and stderr captured.
    assert kwargs.get("stdout") is not None
    assert (run_dir / "raw").is_dir()
    assert "child-stdout-line" in (run_dir / "raw" / "child.stdout.log").read_text()
    assert "status=converted" in (run_dir / "raw" / "child.stderr.log").read_text()
    # The captured stderr is replayed to the parent log (line_sink).
    assert any("status=converted" in line for line in harness.lines)


def test_no_raw_capture_without_run_dir(tmp_path: Path) -> None:
    harness = _cuda_harness(tmp_path)
    runner = FakeChildRunner(harness.events)

    _run(harness, runner)  # no run_dir

    _, kwargs = runner.calls[0]
    # No run dir: stdout discarded (DEVNULL), child still marked internal.
    import subprocess

    assert kwargs.get("stdout") is subprocess.DEVNULL
    assert kwargs["env"]["FMD_ACQUIRE_CHILD"] == "1"
    assert kwargs["env"]["FMD_CUDA_WINDOW"] == "1"
