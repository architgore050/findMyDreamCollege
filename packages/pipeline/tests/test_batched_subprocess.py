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

import pytest
from test_orchestrate_batched import (
    BatchedHarness,
    HarnessChildRunner,
    _ample_gpu_probe,
    _pdf,
    _registry,
)

from fmd.orchestrate.gpu_phases import ServerControlError
from fmd.orchestrate.orchestrator import acquire_child_base_argv
from fmd.orchestrate.pipeline import ProcessResult, classify_failure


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
        failures: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(harness)
        self.returncode = returncode
        self.summary_not_ok = summary_not_ok
        self.summary_missing = summary_missing
        self.stderr = stderr
        self.failures = failures

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        super().__call__(argv, **kwargs)
        path = Path(argv[argv.index("--summary-json") + 1])
        if self.summary_missing:
            path.unlink()
        elif self.summary_not_ok:
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["ok"] = False
            payload.setdefault("failures", []).extend(
                self.failures or [{"stage": "acquire", "reason": "docling_cuda_oom"}]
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


def test_failed_child_summary_reaches_the_run_summary(tmp_path: Path) -> None:
    """The failed child's kept summary survives the cycle -> run summary merge."""
    harness = _harness(tmp_path)
    harness.runner.child_runner = ControlledChildRunner(harness, returncode=2)

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    assert summary.metadata["child_summary_bytes"] > 0
    assert summary.metadata["child_summary"]["stage"] == "acquire"
    assert "child_summary_artifact" not in summary.metadata


def test_failed_child_summary_is_written_under_the_run_dir(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    harness.runner.run_dir = tmp_path / "run"
    harness.runner.child_runner = ControlledChildRunner(harness, returncode=2)

    summary = harness.runner.run(limit=5)

    artifact = tmp_path / "run" / "raw" / "cycle-1-child-summary.json"
    assert artifact.is_file()
    assert summary.metadata["child_summary_artifact"] == str(artifact)
    assert json.loads(artifact.read_text(encoding="utf-8"))["stage"] == "acquire"


class DeferredChildRunner(HarnessChildRunner):
    """A conversion child whose whole selection was deferred by its budget."""

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        completed = super().__call__(argv, **kwargs)
        path = Path(argv[argv.index("--summary-json") + 1])
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["counts"] = {"selected": 5, "parsed": 0, "deferred": 4, "needs_review": 1}
        payload["outcomes"] = []
        path.write_text(json.dumps(payload), encoding="utf-8")
        return completed


def test_all_deferred_child_is_an_outcome_and_does_not_spin(tmp_path: Path) -> None:
    """A cycle that consumed nothing is a deferral, not a failure or a loop.

    Once an all-deferred child summary is ok, retrying the same queue forever
    would hang the run: the documents stay queued for the next run instead.
    """
    harness = _harness(tmp_path)
    runner = DeferredChildRunner(harness)
    harness.runner.child_runner = runner

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.metadata["stalled_cycle"]["deferred"] == 4
    assert summary.metadata["stalled_cycle"]["reason"] == "no_documents_consumed"
    assert len(runner.calls) == 1  # one cycle, never the same queue again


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


# ---------------------------------------------------------------- Phase B child


def _deferred_harness(
    tmp_path: Path,
    *,
    body: bytes,
    url: str,
    content_type: str,
    extraction_family: str | None = None,
    entity_id: int | None = None,
) -> tuple[BatchedHarness, Any]:
    """A harness whose only queued document is a Phase-A text deferral."""
    from test_w10_support import FETCHED_AT

    from fmd.db.repositories import DocumentUpsert, SnapshotCreate

    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    digest = harness.store.put(body)
    document = harness.documents.upsert(
        DocumentUpsert(
            url=url,
            domain="college.ac.in",
            kind="report",
            source_id="fixture",
            extraction_family=extraction_family,
            entity_id=entity_id,
            plan_state="planned",
            plan_reason="defer_for_text",
            role="evidence",
        )
    )
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type=content_type,
            fetched_at=FETCHED_AT,
        )
    )
    return harness, document


def _link_entity_planner(harness: BatchedHarness) -> None:
    """A planner that resolves a scan's family and entity from its text."""
    from fmd.er import EntityCandidate, ERConfig
    from fmd.plan import DocumentPlanner

    harness.orchestrator.planner = DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=7, canonical_name="Institute of Medical Laboratory Sciences")
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=harness.registry.plan,
    )


def test_phase_b_resolution_is_dispatched_to_the_conversion_child(tmp_path: Path) -> None:
    """Phase B converts in the same acquire child as the cycles.

    Regression (drained13g cycle 2): Phase B converted in-process, its live
    CUDA context kept ~503 MiB after the window, and the text-model restart
    failed at 14.98/15.00 GiB ("vram_oom at stage 'extract'").
    """
    harness, _document = _deferred_harness(
        tmp_path,
        body=_pdf("scan"),
        url="https://college.ac.in/files/seat-matrix-scan.pdf",
        content_type="application/pdf",
    )
    harness.t1_pages["scan"] = 3
    _link_entity_planner(harness)
    runner = ControlledChildRunner(harness)
    harness.runner.child_runner = runner

    summary = harness.runner.run(limit=5)

    assert summary.counts["plan.deferred"] == 1
    assert summary.counts["plan.phase_b.pages_extractable"] == 3
    phase_b = [argv for argv in runner.calls if "--phase-b" in argv]
    assert len(phase_b) == 1
    argv = phase_b[0]
    assert "--no-phased" in argv  # the one existing child mechanism
    assert argv[argv.index("--device") + 1] == "cuda"
    assert argv[argv.index("--limit") + 1] == "5"
    assert "--snapshot-ids" not in argv  # Phase B is not an acquire scope
    # The OCR ran inside the child, before the text-model restart.
    child = harness.events.index("child")
    convert = harness.events.index("convert:scan")
    start = harness.events.index("start")
    assert child < convert < start


def test_phase_b_restart_waits_for_child_exit_and_vram_probe(tmp_path: Path) -> None:
    harness, _document = _deferred_harness(
        tmp_path,
        body=_pdf("scan"),
        url="https://college.ac.in/files/seat-matrix-scan.pdf",
        content_type="application/pdf",
    )
    harness.t1_pages["scan"] = 3
    _link_entity_planner(harness)
    harness.runner.child_runner = ControlledChildRunner(harness)

    def probe() -> dict[str, float]:
        harness.events.append("probe")
        return _ample_gpu_probe()

    harness.runner._gpu_memory_probe = probe

    harness.runner.run(limit=5)

    child = harness.events.index("child")
    probe_after_child = harness.events.index("probe", child)
    assert child < harness.events.index("convert:scan") < probe_after_child
    # Restart (and its VRAM probe) only after the child exited.
    assert probe_after_child < harness.events.index("start") < harness.events.index("wait_ready")


def test_phase_b_child_vram_failure_propagates_as_vram_oom(tmp_path: Path) -> None:
    harness, _document = _deferred_harness(
        tmp_path,
        body=_pdf("scan"),
        url="https://college.ac.in/files/seat-matrix-scan.pdf",
        content_type="application/pdf",
    )
    harness.t1_pages["scan"] = 3
    harness.runner.child_runner = ControlledChildRunner(
        harness,
        summary_not_ok=True,
        failures=[{"stage": "acquire", "reason": "cuda_unavailable_vram"}],
    )

    with pytest.raises(ServerControlError) as excinfo:
        harness.runner.run(limit=5)

    message = str(excinfo.value)
    assert "cuda_unavailable_vram" in message  # the cause, never a generic exit
    assert classify_failure(ProcessResult(1), message) == "vram_oom"
    # No in-process conversion and no restart after the failed phase.
    assert harness.events.index("child") < harness.events.index("convert:scan")
    assert "start" not in harness.events


def test_phase_b_child_spawn_failure_is_hard(tmp_path: Path) -> None:
    """A child that cannot run fails with its recorded reason, never on CPU."""
    harness, _document = _deferred_harness(
        tmp_path,
        body=_pdf("scan"),
        url="https://college.ac.in/files/seat-matrix-scan.pdf",
        content_type="application/pdf",
    )
    harness.t1_pages["scan"] = 3

    class RaisingChildRunner(ControlledChildRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> Any:
            raise OSError("no such interpreter")

    harness.runner.child_runner = RaisingChildRunner(harness)

    with pytest.raises(ServerControlError, match="child_spawn_failed"):
        harness.runner.run(limit=5)

    assert "convert:scan" not in harness.events
    assert "start" not in harness.events


def test_phase_b_cuda_window_without_child_fails_hard(tmp_path: Path) -> None:
    """No child mechanism ⇒ no in-process CUDA fallback (invariants 11/12)."""
    harness, _document = _deferred_harness(
        tmp_path,
        body=_pdf("scan"),
        url="https://college.ac.in/files/seat-matrix-scan.pdf",
        content_type="application/pdf",
    )
    harness.t1_pages["scan"] = 3
    harness.runner.child_base_argv = None

    with pytest.raises(ServerControlError, match="conversion child"):
        harness.runner.run(limit=5)

    # The window opened (server stopped) but nothing converted in-process.
    assert "stop" in harness.events
    assert "convert:scan" not in harness.events
    assert "start" not in harness.events


def test_phase_b_cpu_window_resolves_in_process(tmp_path: Path) -> None:
    """An explicit CPU request keeps the in-process path (no CUDA context)."""
    harness, document = _deferred_harness(
        tmp_path,
        body=b"Placement report 2026\nMedical Laboratory Technology\nPlacement rate: 80%\n",
        url="https://college.ac.in/files/deferred.txt",
        content_type="text/plain",
        extraction_family="placement_report",
        entity_id=42,
    )
    runner = ControlledChildRunner(harness)
    harness.runner.child_runner = runner
    harness.runner.device = "cpu"

    summary = harness.runner.run(limit=5)

    assert [argv for argv in runner.calls if "--phase-b" in argv] == []
    assert summary.metadata["phase_b_gpu_window"]["device"] == "cpu"
    assert harness.documents.get(document.id).plan_state == "linked"
