"""ResourcePhaseManager (FMD-CLOUD-030): automatic GPU phases, offline.

The "model server" is a fake controller recording its call sequence; the GPU
probe is injected; no subprocess, no nvidia-smi, no Docling. Covers the
stop → pin → acquire → restart ordering, degradation reasons, restart/body
failure paths, the interrupt contract, ``fmd acquire``'s phased route and the
worker's automatic phased batched route.
"""

from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from test_orchestrate_batched import BatchedHarness, _registry

from fmd.obs.metrics import metrics_scope
from fmd.orchestrate.gpu_phases import (
    SCRIPTED,
    PhaseWindow,
    ResourcePhaseManager,
    ScriptServerController,
    ServerControlError,
    local_serve_phase,
    pin_device_env,
    resolve_controller,
)
from fmd.orchestrate.ledger import utcnow


class FakeController:
    """Records the control sequence; readiness is a flag."""

    def __init__(self, *, events: list[str], fail_start: bool = False) -> None:
        self.events = events
        self.fail_start = fail_start
        self.stopped = True

    def stop(self) -> None:
        self.events.append("stop")
        self.stopped = True

    def start(self, slots: int | None = None) -> None:
        self.events.append("start")
        self.slots = slots
        if self.fail_start:
            raise ServerControlError("simulated server start failure")
        self.stopped = False

    def wait_ready(self, timeout_s: float) -> None:
        self.events.append("wait_ready")
        if self.fail_start:
            raise ServerControlError("server not ready (fake)")
        self.stopped = False


def _memory_probe(free_mib: float | None):
    def probe():
        if free_mib is None:
            return None
        return {"vram_used_mib": 0.0, "vram_free_mib": free_mib, "vram_total_mib": 16303.0}

    return probe


def test_release_gpu_cache_records_a_cuda_failure(monkeypatch, caplog) -> None:
    """Cleanup runs in the window's finally: it records, never raises."""
    import sys
    import types

    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(
        # An ALREADY-initialized context is the only case the release may touch.
        is_initialized=lambda: True,
        empty_cache=lambda: (_ for _ in ()).throw(RuntimeError("cuda context wedged")),
    )
    fake_torch.cuda = fake_cuda
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with caplog.at_level("WARNING"):
        ResourcePhaseManager._release_gpu_cache()
    assert any("gpu cache release failed" in record.message for record in caplog.records)
    assert any("cuda context wedged" in record.message for record in caplog.records)


def test_release_gpu_cache_never_initializes_cuda(monkeypatch) -> None:
    """The release path must never create the context it claims to release.

    ``torch.cuda.is_available()`` / ``synchronize()`` initialize CUDA in a
    process that had none; the resulting context is exactly the parent-held
    residue that cannot be freed by ``empty_cache`` (drained13j). With no
    initialized context, the release must touch nothing.
    """
    import sys
    import types

    def forbidden(name: str):
        def call(*args, **kwargs):
            raise AssertionError(f"gpu cache release called cuda.{name}")

        return call

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        is_available=forbidden("is_available"),
        synchronize=forbidden("synchronize"),
        empty_cache=forbidden("empty_cache"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    ResourcePhaseManager._release_gpu_cache()  # must not raise


def test_release_gpu_cache_does_not_import_torch(monkeypatch) -> None:
    """No torch in the process: the release must not import (and so load) it."""
    import sys

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    ResourcePhaseManager._release_gpu_cache()
    assert "torch" not in sys.modules


def test_release_gpu_cache_without_torch_is_recorded(monkeypatch, caplog) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    with caplog.at_level("DEBUG"):
        ResourcePhaseManager._release_gpu_cache()
    assert any("torch not imported" in record.message for record in caplog.records)


# --------------------------------------------------------------------- manager


def test_acquire_phase_stops_pins_restarts_and_waits() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),  # server stopped: card measured free
    )
    with manager.acquire_phase(device="cuda", stage="acquire") as window:
        assert window.device == "cuda"
        assert window.control == SCRIPTED
        assert window.stopped_server is True
        assert events == ["stop"]  # stopped before the body runs
    assert events == ["stop", "start", "wait_ready"]  # restarted ready after
    assert window.ready is True


def test_acquire_phase_pins_both_device_envs_and_restores(monkeypatch) -> None:
    monkeypatch.delenv("FMD_DOCLING_DEVICE", raising=False)
    monkeypatch.delenv("FMD_OCR_DEVICE", raising=False)
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    seen: dict[str, str] = {}
    with manager.acquire_phase(device="cuda") as window:
        seen["docling"] = window.device
        import os

        seen["pinned"] = os.environ.get("FMD_DOCLING_DEVICE", "")
        seen["pinned_ocr"] = os.environ.get("FMD_OCR_DEVICE", "")
    import os

    assert seen["pinned"] == "cuda"
    assert seen["pinned_ocr"] == "cuda"
    assert "FMD_DOCLING_DEVICE" not in os.environ  # restored (was unset)
    assert "FMD_OCR_DEVICE" not in os.environ


def test_serve_phase_starts_waits_and_stops_after_the_body() -> None:
    """An LLM-only phase owns the server: up before the body, down after it."""
    events: list[str] = []
    manager = ResourcePhaseManager(controller=FakeController(events=events), device="cuda")
    with manager.serve_phase(stage="gapfill") as window:
        assert events == ["start", "wait_ready"]  # serving before the body runs
        assert window.ready is True
    assert events == ["start", "wait_ready", "stop"]


def test_serve_phase_stops_the_server_after_a_body_error() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(controller=FakeController(events=events), device="cuda")
    with pytest.raises(RuntimeError, match="planner exploded"), manager.serve_phase():
        raise RuntimeError("planner exploded")
    assert events == ["start", "wait_ready", "stop"]


def test_serve_phase_start_failure_stops_half_started_and_carries_the_error() -> None:
    """A start failure is the real error, the body never runs and no server stays."""
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events, fail_start=True), device="cuda"
    )
    with (
        pytest.raises(ServerControlError, match="simulated server start failure"),
        manager.serve_phase(),
    ):
        raise AssertionError("the body must never run without a serving model")
    assert events == ["start", "stop"]


def test_serve_phase_without_a_controller_is_a_visible_failure() -> None:
    """invariant 11: a needed model server without control is an error, not a skip."""
    manager = ResourcePhaseManager(controller=None)
    with (
        pytest.raises(ServerControlError, match="no controller is configured"),
        manager.serve_phase(),
    ):
        pass


def test_local_serve_phase_is_none_for_a_hosted_provider() -> None:
    """A hosted provider needs no local server: the stage runs its calls directly."""
    registry = SimpleNamespace(
        models=SimpleNamespace(profiles={"verify": SimpleNamespace(provider="api")})
    )
    assert local_serve_phase(registry, "verify") is None


def test_local_serve_phase_is_none_for_an_undeclared_purpose() -> None:
    """An unknown purpose is UNKNOWN, never a guessed local server."""
    registry = SimpleNamespace(models=SimpleNamespace(profiles={}))
    assert local_serve_phase(registry, "verify") is None


def test_local_serve_phase_serves_the_stage_on_the_local_provider(monkeypatch) -> None:
    """The factory drives serve_phase lazily, labelled with the pipeline stage."""
    events: list[tuple[str, str]] = []

    class FakeManager:
        def __init__(self, *, registry: Any, device: str) -> None:
            events.append(("manager", device))

        def serve_phase(self, *, stage: str) -> Any:
            events.append(("serve", stage))
            return contextlib.nullcontext()

    monkeypatch.setattr("fmd.orchestrate.gpu_phases.ResourcePhaseManager", FakeManager)
    registry = SimpleNamespace(
        models=SimpleNamespace(
            profiles={"programme_equivalence": SimpleNamespace(provider="local")}
        )
    )

    factory = local_serve_phase(registry, "programme_equivalence", stage="programmes")

    assert factory is not None
    assert events == []  # nothing starts before the stage enters a work window
    with factory():
        pass
    assert events == [("manager", "cuda"), ("serve", "programmes")]


def test_cuda_without_controller_is_a_hard_error() -> None:
    """invariant 11: no controller is a failure, never a CPU window."""
    manager = ResourcePhaseManager(controller=None, device="cuda")
    assert manager.has_control is False
    with pytest.raises(ServerControlError, match="server controller"):
        manager.resolve_device("cuda")
    with (
        pytest.raises(ServerControlError, match="server controller"),
        manager.acquire_phase(device="cuda"),
    ):
        pass
    # An explicit cpu request is still legitimate: nothing asked for the GPU.
    assert manager.resolve_device("cpu") == ("cpu", None)
    with manager.acquire_phase(device="cpu") as window:
        assert window.device == "cpu" and window.control == "none"


def test_auto_without_controller_never_asserts() -> None:
    """The latent bug: auto + enough VRAM + no controller used to return cuda
    and blow up as an AssertionError in ``_enter_window``. It must be a clear
    ``ServerControlError``."""
    manager = ResourcePhaseManager(
        controller=None, device="auto", gpu_memory_probe=_memory_probe(16000.0)
    )
    with pytest.raises(ServerControlError, match="server controller"):
        manager.resolve_device("auto")
    with (
        pytest.raises(ServerControlError, match="server controller"),
        manager.acquire_phase(device="auto"),
    ):
        pass


def test_fmd_server_control_off_is_a_hard_error(monkeypatch) -> None:
    """The degraded-mode opt-in was removed: setting the old switch raises."""
    monkeypatch.setenv("FMD_SERVER_CONTROL", "off")
    with pytest.raises(ServerControlError, match="no longer supported"):
        resolve_controller(server_script="scripts/serve_local.sh")
    with pytest.raises(ServerControlError, match="no longer supported"):
        ResourcePhaseManager(
            controller=FakeController(events=[]),
            device="cuda",
            gpu_memory_probe=_memory_probe(16000.0),
        )


def test_missing_server_script_hard_fails_by_default(monkeypatch, tmp_path) -> None:
    """invariant 11: a *configured* server script that is missing/unresolvable
    is a visible failure, never a silent CPU degrade."""
    monkeypatch.delenv("FMD_SERVER_CONTROL", raising=False)
    missing = tmp_path / "does-not-exist" / "serve_local.sh"
    with pytest.raises(ServerControlError, match="does not exist"):
        resolve_controller(server_script=str(missing))
    # The manager surfaces the same hard failure at construction (GPU path).
    with pytest.raises(ServerControlError, match="does not exist"):
        ResourcePhaseManager(server_script=str(missing), device="cuda")


def test_no_script_configured_has_no_controller(monkeypatch) -> None:
    """No script configured at all (not merely missing) yields no controller:
    an explicit CPU request still runs, a GPU request is a hard error."""
    monkeypatch.delenv("FMD_SERVER_CONTROL", raising=False)
    assert resolve_controller(server_script=None) is None
    manager = ResourcePhaseManager(controller=None, device="cuda")
    assert manager.has_control is False
    with pytest.raises(ServerControlError):
        manager.resolve_device("cuda")


def test_insufficient_vram_after_stop_is_a_hard_error() -> None:
    """The VRAM verdict is taken after the stop: a card still starved (some
    other consumer) fails the window instead of OOM-ing Docling or running the
    body on CPU."""
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(500.0),  # 0.5 GiB free < 1.0 floor
        min_free_vram_gib=1.0,
        server_min_free_vram_gib=0.4,  # free 0.49 GiB suffices for the fake server
        sleep_fn=lambda _: None,  # bounded 60 s VRAM grace is not slept offline
    )
    with (
        pytest.raises(ServerControlError, match="insufficient_gpu_memory"),
        manager.acquire_phase(device="cuda"),
    ):
        pass
    assert events == ["stop"]  # the stop happened before the verdict; no restart


def test_sufficient_vram_keeps_cuda() -> None:
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=_memory_probe(4000.0),
        min_free_vram_gib=1.0,
        server_min_free_vram_gib=1.0,
        sleep_fn=lambda _: None,  # bounded 60 s VRAM grace is not slept offline
    )
    with manager.acquire_phase(device="cuda") as window:
        assert window.device == "cuda"
        assert window.control == SCRIPTED


def test_window_waits_for_released_vram_then_opens() -> None:
    """The stop is followed by a bounded wait: a transient sliver (the driver
    still draining the stopped server, measured 0.48 GiB) is not a verdict."""
    sleeps: list[float] = []

    def probe():
        free = 500.0 if not sleeps else 4000.0
        return {"vram_used_mib": 0.0, "vram_free_mib": free, "vram_total_mib": 16303.0}

    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=probe,
        min_free_vram_gib=1.0,
        server_min_free_vram_gib=1.0,
        restart_probe_interval_s=5.0,
        restart_grace_s=60.0,
        sleep_fn=sleeps.append,
    )
    with manager.acquire_phase(device="cuda") as window:
        assert window.device == "cuda"
    assert sleeps == [5.0]  # one probe interval, then the card was free
    assert window.vram_wait_s == 5.0


def test_window_floor_is_the_strictest_gpu_backend() -> None:
    """T2's OCR floor governs the window, not just T1's: opening at 1.2 GiB
    would fail the OCR preflight at 0.48 GiB (the reproduced incident)."""
    manager = ResourcePhaseManager(controller=FakeController(events=[]), registry=_registry())
    # config/acquire.yaml: T1 1.0 GiB, T2 2.0 GiB -> the window guarantees 2.0.
    assert manager.min_free_vram_gib == 2.0


def test_auto_resolves_by_probe() -> None:
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="auto",
        gpu_memory_probe=_memory_probe(2000.0),
        min_free_vram_gib=1.0,
    )
    assert manager.resolve_device("auto") == ("cuda", None)
    starved = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="auto",
        gpu_memory_probe=_memory_probe(500.0),
        min_free_vram_gib=1.0,
    )
    with pytest.raises(ServerControlError, match="VRAM"):
        starved.resolve_device("auto")
    blind = ResourcePhaseManager(
        controller=FakeController(events=[]), device="auto", gpu_memory_probe=_memory_probe(None)
    )
    with pytest.raises(ServerControlError, match="probe"):
        blind.resolve_device("auto")


def test_auto_that_cannot_prove_vram_is_a_hard_error() -> None:
    """invariant 11: an ``auto`` request that cannot resolve to cuda raises -
    never a silent CPU window."""
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="auto",
        gpu_memory_probe=_memory_probe(500.0),  # 0.5 GiB free < 1.0 floor
        min_free_vram_gib=1.0,
    )
    with pytest.raises(ServerControlError, match="VRAM"), manager.acquire_phase(device="auto"):
        pass


def test_explicit_cpu_never_touches_the_server() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    with manager.acquire_phase(device="cpu") as window:
        assert window.device == "cpu"
        assert window.control == "none"  # not a degradation: nothing asked for GPU
    assert events == []  # no stop, no start


def test_probe_exception_propagates() -> None:
    """A probe that raises is a broken probe, not an unprobeable card."""

    def probe():
        raise RuntimeError("nvidia-smi exploded")

    manager = ResourcePhaseManager(controller=FakeController(events=[]), gpu_memory_probe=probe)
    with pytest.raises(RuntimeError, match="nvidia-smi exploded"):
        manager.resolve_device("auto")


def test_invalid_restart_policy_raises_instead_of_defaulting() -> None:
    """A bad policy number is a bug, never silently clamped to the default."""
    with pytest.raises(ValueError, match="restart_attempts"):
        ResourcePhaseManager(controller=FakeController(events=[]), restart_attempts=0)
    with pytest.raises(ValueError, match="server_min_free_vram_gib"):
        ResourcePhaseManager(controller=FakeController(events=[]), server_min_free_vram_gib=0)
    with pytest.raises(ValueError, match="min_free_vram_gib"):
        ResourcePhaseManager(controller=FakeController(events=[]), min_free_vram_gib=-1)


def test_start_failure_aborts_window_and_leaves_server_stopped() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events, fail_start=True),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
        sleep_fn=lambda _: None,  # bounded retry delays are deterministic offline
    )
    with (
        pytest.raises(ServerControlError),
        manager.acquire_phase(device="cuda"),
    ):
        pass
    # stop (enter) → start attempt → the failure path forces a stop
    assert events.count("stop") >= 2
    controller = manager.controller
    assert controller is not None and controller.stopped is True


def test_wait_ready_failure_retries_bounded_with_reason_and_metric(tmp_path) -> None:
    """The 2026-11-29 host bug: a half-started server is stopped and retried.

    First ``wait_ready`` raises (llama died on cudaMalloc OOM), the second
    succeeds. The retry is bounded, the reason is recorded on the window, and
    the attempt/delay counters reach the compute-metrics sink — no user data.
    """
    events: list[str] = []
    sleeps: list[float] = []

    class FlakyController(FakeController):
        def wait_ready(self, timeout_s: float) -> None:
            events.append("wait_ready")
            if len([event for event in events if event == "wait_ready"]) == 1:
                raise ServerControlError("server not ready (first attempt: cudaMalloc OOM)")
            self.stopped = False

    manager = ResourcePhaseManager(
        controller=FlakyController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),  # ample: no VRAM grace wait
        restart_attempts=3,
        restart_retry_delay_s=5.0,
        sleep_fn=sleeps.append,
    )
    with metrics_scope(root=tmp_path, enabled=True) as sink:
        with manager.acquire_phase(device="cuda", stage="acquire") as window:
            pass
        records = sink.read()

    # stop → convert → start → wait_ready (fails) → stop → start → wait_ready.
    assert events == ["stop", "start", "wait_ready", "stop", "start", "wait_ready"]
    assert sleeps == [5.0]  # one bounded retry delay, no more
    assert window.ready is True
    assert window.restart_attempts == 2
    assert window.restart_delay_s == 5.0
    assert window.restart_reason is not None and "attempt 1/3" in window.restart_reason
    retries = [row for row in records if row.get("phase") == "gpu_restart_retry"]
    assert len(retries) == 1
    assert retries[0]["status"] == "ok"
    assert retries[0]["extra"]["restart_attempts"] == 2
    assert retries[0]["extra"]["restart_delay_s"] == 5.0
    assert "cudaMalloc OOM" in (retries[0].get("reason") or "")


def test_post_cuda_vram_grace_waits_before_start(tmp_path) -> None:
    """A just-closed Docling context keeps VRAM; the start waits it out."""
    events: list[str] = []
    sleeps: list[float] = []

    def probe():
        # First probe (after the stop) sees a card that fits Docling but not
        # llama; the poll after the grace delay sees the released VRAM.
        free = 3000.0 if not sleeps else 16000.0
        return {"vram_used_mib": 0.0, "vram_free_mib": free, "vram_total_mib": 16303.0}

    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=probe,
        server_min_free_vram_gib=13.0,
        restart_probe_interval_s=5.0,
        restart_grace_s=60.0,
        sleep_fn=sleeps.append,
    )
    with manager.acquire_phase(device="cuda") as window:
        pass

    assert events == ["stop", "start", "wait_ready"]  # start happens only once
    assert sleeps == [5.0]
    assert window.restart_attempts == 1
    assert window.restart_wait_s == 5.0
    assert window.restart_reason is not None and "post_cuda_vram_grace" in window.restart_reason
    assert window.ready is True


def test_vram_grace_is_bounded_when_the_card_never_frees() -> None:
    """A permanently starved card cannot turn the grace into an unbounded wait."""
    events: list[str] = []
    sleeps: list[float] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(3000.0),  # fits the converter floor, never the server
        min_free_vram_gib=1.0,  # the window opens; the restart grace is the subject
        server_min_free_vram_gib=13.0,
        restart_grace_s=10.0,
        restart_probe_interval_s=5.0,
        sleep_fn=sleeps.append,
        gpu_processes_probe=lambda: [],  # no nvidia-smi in a unit test
    )
    # A permanently starved card cannot turn the grace into an unbounded wait,
    # and must never be started into a known cudaMalloc OOM.
    with (
        pytest.raises(ServerControlError, match="insufficient free VRAM"),
        manager.acquire_phase(device="cuda") as window,
    ):
        pass

    assert len(sleeps) == 8  # 2 grace polls × 3 attempts + 2 retry delays
    assert window.restart_wait_s == 30.0
    assert window.restart_attempts == 3
    assert "start" not in events and "wait_ready" not in events  # never start into OOM


# --------------------------------------------------- residual VRAM contract


def _sequence_probe(values: list[float]):
    readings = list(values)

    class Probe:
        calls = 0

        def __call__(self):
            value = readings[min(self.calls, len(readings) - 1)]
            self.calls += 1
            return {"vram_used_mib": 0.0, "vram_free_mib": value, "vram_total_mib": 16303.0}

    return Probe()


def test_window_records_baseline_and_a_clean_return() -> None:
    """A window that hands the card back records baseline == after, residual 0."""
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    with manager.acquire_phase(device="cuda") as window:
        pass

    assert window.vram_baseline_gib == pytest.approx(16000.0 / 1024.0)
    assert window.vram_after_gib == pytest.approx(16000.0 / 1024.0)
    assert window.vram_residual_gib == 0.0
    assert window.vram_residual_tolerance_gib == 0.1
    assert window.vram_residual_holder is None
    assert window.ready is True
    assert events == ["stop", "start", "wait_ready"]  # restart succeeded


def test_restart_error_names_the_residual_holder() -> None:
    """drained13j: a short card must say WHO holds the missing VRAM, not just a number."""
    import os

    lines: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        # Baseline after the stop, then the card stays short of the 15 GiB floor.
        gpu_memory_probe=_sequence_probe([16000.0, 14800.0]),
        gpu_processes_probe=lambda: [
            {"pid": os.getpid(), "process_name": "python", "used_mib": 612}
        ],
        restart_attempts=1,
        restart_grace_s=0.0,
        restart_probe_interval_s=5.0,
        restart_retry_delay_s=0.0,
        sleep_fn=lambda _: None,
        line_sink=lines.append,
    )
    with (
        pytest.raises(ServerControlError) as raised,
        manager.acquire_phase(device="cuda") as window,
    ):
        pass

    message = str(raised.value)
    assert "insufficient free VRAM" in message
    assert "14.45/15.00" in message
    assert f"pid {os.getpid()}" in message
    assert "python" in message and "612 MiB" in message
    assert "this process" in message
    assert "residual" in message and "baseline" in message
    # The operator learns it from the run log too, not only the traceback.
    assert any("residual VRAM" in line for line in lines)
    assert window.vram_residual_gib is not None and window.vram_residual_gib > 0.1


def test_parent_owned_residual_fails_even_when_the_model_would_fit() -> None:
    """Our own CUDA context is a defect, not something to restart around."""
    import os

    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        # 15.04 GiB free: above the 15.0 floor, but 0.59 GiB below the baseline.
        gpu_memory_probe=_sequence_probe([16000.0, 15400.0]),
        gpu_processes_probe=lambda: [
            {"pid": os.getpid(), "process_name": "python", "used_mib": 600}
        ],
        restart_attempts=1,
        restart_grace_s=0.0,
        restart_retry_delay_s=0.0,
        sleep_fn=lambda _: None,
    )
    with (
        pytest.raises(ServerControlError, match="did not return to its pre-window baseline"),
        manager.acquire_phase(device="cuda"),
    ):
        pass


def test_foreign_residual_is_reported_but_does_not_block_a_fitting_restart() -> None:
    """Another process's memory is named, but it is not ours to fail the run on."""
    lines: list[str] = []
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        # Baseline 15.62, then 15.04: above the floor, below the baseline.
        gpu_memory_probe=_sequence_probe([16000.0, 15400.0]),
        gpu_processes_probe=lambda: [{"pid": 424242, "process_name": "showtime", "used_mib": 220}],
        restart_attempts=1,
        restart_grace_s=0.0,
        restart_retry_delay_s=0.0,
        sleep_fn=lambda _: None,
        line_sink=lines.append,
    )
    with manager.acquire_phase(device="cuda") as window:
        pass

    assert window.ready is True
    assert events == ["stop", "start", "wait_ready"]
    assert window.vram_residual_ours is False
    assert window.vram_residual_holder is not None and "showtime" in window.vram_residual_holder
    assert any("residual VRAM" in line for line in lines)


def test_holder_probe_failure_is_named_not_raised() -> None:
    """A broken process query is diagnostics: the restart verdict still happens."""

    def broken_probe():
        raise RuntimeError("nvidia-smi compute-apps exploded")

    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=_sequence_probe([16000.0, 14800.0]),
        gpu_processes_probe=broken_probe,
        restart_attempts=1,
        restart_grace_s=0.0,
        restart_retry_delay_s=0.0,
        sleep_fn=lambda _: None,
    )
    with (
        pytest.raises(ServerControlError) as raised,
        manager.acquire_phase(device="cuda") as window,
    ):
        pass

    assert "compute-apps unavailable" in str(raised.value)
    assert "nvidia-smi compute-apps exploded" in str(raised.value)
    assert window.vram_residual_holder is not None


def test_short_restart_names_holders_even_without_a_baseline_delta() -> None:
    """A pre-existing consumer (masked by the baseline) is still named."""
    import os

    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=_memory_probe(14500.0),  # constant: no residual delta
        gpu_processes_probe=lambda: [
            {"pid": os.getpid(), "process_name": "python", "used_mib": 400}
        ],
        restart_attempts=1,
        restart_grace_s=0.0,
        restart_retry_delay_s=0.0,
        sleep_fn=lambda _: None,
    )
    with (
        pytest.raises(ServerControlError) as raised,
        manager.acquire_phase(device="cuda"),
    ):
        pass

    message = str(raised.value)
    assert "14.16/15.00" in message
    assert "GPU memory holders" in message
    assert f"pid {os.getpid()}" in message and "this process" in message


def test_conversion_child_runs_only_while_the_window_owns_the_card() -> None:
    """The child starts after the stop and no restart precedes its exit.

    The window timeline is the proof: ``server_stopped`` and ``vram_verified``
    precede ``child_start``; ``child_end`` precedes ``server_restart``; and the
    child's own view of the controller holds no start/wait_ready at all.
    """
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
        server_pid_probe=lambda: None,
    )
    seen: list[list[str]] = []
    with manager.acquire_phase(device="cuda", stage="phase_b") as window:
        assert events == ["stop"]
        with manager.conversion_child(window, context="phase_b"):
            seen.append(list(events))  # child's view: stopped, nothing restarted yet
        assert events == ["stop"]  # still nothing restarted before the child ended
    assert seen == [["stop"]]
    assert events == ["stop", "start", "wait_ready"]
    assert [entry["event"] for entry in window.timeline] == [
        "server_stopped",
        "vram_verified",
        "child_start",
        "child_end",
        "server_restart",
        "server_ready",
    ]
    assert window.vram_at_child_start_gib == pytest.approx(16000.0 / 1024.0)
    assert window.child_seconds is not None and window.child_seconds >= 0.0
    # The proof travels with the run summary record, not only the live window.
    payload = window.as_dict()
    assert payload["timeline"][2]["event"] == "child_start"
    assert payload["timeline"][2]["vram_free_gib"] == pytest.approx(15.625, abs=0.001)
    assert payload["child_seconds"] is not None


def test_conversion_child_self_reports_mid_window_vram_peak() -> None:
    """Fix 4: the window sampler catches a mid-child VRAM spike.

    The probe's used-VRAM jumps to 5000 MiB while the child body runs and
    falls back before exit; enter/exit-only sampling would miss it.
    """
    import time as _time

    state = {"used": 100.0}

    def probe():
        return {
            "vram_used_mib": state["used"],
            "vram_free_mib": 16000.0,
            "vram_total_mib": 16303.0,
        }

    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=probe,
        server_pid_probe=lambda: None,
        vram_sample_interval_s=0.005,
    )
    with (
        manager.acquire_phase(device="cuda", stage="phase_b") as window,
        manager.conversion_child(window, context="phase_b"),
    ):
        state["used"] = 5000.0
        _time.sleep(0.05)
        state["used"] = 200.0

    assert window.vram_conversion_peak_mib == 5000.0
    assert window.vram_conversion_samples >= 3
    assert window.vram_used_at_child_start_mib is not None
    payload = window.as_dict()
    assert payload["vram_conversion_peak_mib"] == 5000.0
    child_end = next(e for e in payload["timeline"] if e["event"] == "child_end")
    assert child_end["vram_conversion_peak_mib"] == 5000.0


def test_conversion_child_refuses_a_card_held_by_a_named_process() -> None:
    """drained13w: a card still held fails the window by name, never starts the child."""
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        # Window opens at 15.62 GiB, then the card is nearly full at child time.
        gpu_memory_probe=_sequence_probe([16000.0, 1040.0]),
        gpu_processes_probe=lambda: [
            {"pid": 4321, "process_name": "llama-server", "used_mib": 14000}
        ],
        server_pid_probe=lambda: None,
        restart_attempts=1,
        restart_grace_s=0.0,
        restart_retry_delay_s=0.0,
        sleep_fn=lambda _: None,
    )
    ran = False
    with (
        pytest.raises(ServerControlError) as raised,
        manager.acquire_phase(device="cuda") as window,
        manager.conversion_child(window, context="phase_b"),
    ):
        ran = True
    assert ran is False
    message = str(raised.value)
    assert "refusing to start the conversion child" in message
    assert "pid 4321" in message
    assert "llama-server" in message and "14000 MiB" in message
    assert "residual" in message and "pre-window baseline" in message
    assert [entry["event"] for entry in window.timeline] == [
        "server_stopped",
        "vram_verified",
    ]


def test_conversion_child_refuses_a_resident_text_server() -> None:
    """The server must be gone for the whole window: a live pid is named."""
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
        server_pid_probe=lambda: 4321,
    )
    ran = False
    with (
        pytest.raises(ServerControlError, match="pid 4321"),
        manager.acquire_phase(device="cuda") as window,
        manager.conversion_child(window, context="phase_b"),
    ):
        ran = True
    assert ran is False


def test_conversion_child_refuses_unmeasurable_vram() -> None:
    """No nvidia-smi reading: no proof the card is free, so no child."""
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=_sequence_probe([16000.0, None]),
        server_pid_probe=lambda: None,
    )
    with (
        pytest.raises(ServerControlError, match="could not be measured"),
        manager.acquire_phase(device="cuda") as window,
        manager.conversion_child(window, context="phase_b"),
    ):
        pass


def test_conversion_child_requires_an_active_window() -> None:
    """CUDA work outside a window is refused before any probe or child."""
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
        server_pid_probe=lambda: None,
    )
    window = PhaseWindow(requested="cuda", device="cuda")
    with (
        pytest.raises(ServerControlError, match="only inside a phase window"),
        manager.conversion_child(window, context="phase_b"),
    ):
        pass


def test_exhausted_restart_attempts_raise_and_leave_server_stopped(tmp_path) -> None:
    """A permanently failing restart still fails honestly after N attempts."""
    events: list[str] = []
    sleeps: list[float] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events, fail_start=True),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
        restart_attempts=3,
        restart_retry_delay_s=2.0,
        sleep_fn=sleeps.append,
    )
    with metrics_scope(root=tmp_path, enabled=True) as sink:
        with pytest.raises(ServerControlError), manager.acquire_phase(device="cuda"):
            pass
        records = sink.read()

    assert events.count("start") == 3
    assert sleeps == [2.0, 2.0]  # no delay after the final attempt
    controller = manager.controller
    assert controller is not None and controller.stopped is True
    retries = [row for row in records if row.get("phase") == "gpu_restart_retry"]
    assert len(retries) == 1
    assert retries[0]["status"] == "error"
    assert retries[0]["extra"]["restart_attempts"] == 3
    assert retries[0]["extra"]["restart_delay_s"] == 4.0


def test_body_error_propagates_unchanged_and_skips_restart() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )

    class Boom(RuntimeError):
        pass

    with (
        pytest.raises(Boom),
        manager.acquire_phase(device="cuda"),
    ):
        raise Boom("conversion exploded")
    assert "start" not in events  # never start a server nobody will use
    assert "wait_ready" not in events
    import os

    assert os.environ.get("FMD_DOCLING_DEVICE") != "cuda"  # env restored


def test_stop_event_skips_restart() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    stop = threading.Event()
    stop.set()
    with manager.acquire_phase(device="cuda", stop_event=stop) as window:
        pass
    assert "start" not in events
    assert window.ready is None


def test_cleanup_stop_failure_is_recorded_not_raised(caplog) -> None:
    """The interrupted-window cleanup stop is best-effort: record, never mask."""

    class CleanupFailsController(FakeController):
        def __init__(self) -> None:
            super().__init__(events=[])
            self.stop_calls = 0

        def stop(self) -> None:
            self.stop_calls += 1
            super().stop()
            if self.stop_calls > 1:
                raise RuntimeError("stop exploded")

    manager = ResourcePhaseManager(
        controller=CleanupFailsController(),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    stop = threading.Event()
    stop.set()
    with caplog.at_level("WARNING"), manager.acquire_phase(device="cuda", stop_event=stop):
        pass
    assert any("cleanup failed" in record.message for record in caplog.records)


def test_caller_can_set_restart_false() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    with manager.acquire_phase(device="cuda") as window:
        window.restart = False
    assert "start" not in events


def test_pin_device_env_round_trip(monkeypatch) -> None:
    monkeypatch.setenv("FMD_DOCLING_DEVICE", "auto")
    monkeypatch.delenv("FMD_OCR_DEVICE", raising=False)
    restore = pin_device_env("cuda")
    import os

    assert os.environ["FMD_DOCLING_DEVICE"] == "cuda"
    assert os.environ["FMD_OCR_DEVICE"] == "cuda"
    restore()
    assert os.environ["FMD_DOCLING_DEVICE"] == "auto"
    assert "FMD_OCR_DEVICE" not in os.environ


# ------------------------------------------------------- acquire --phased route


def test_orchestrator_acquire_phased_drives_the_server_lifecycle(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)

    summary = harness.orchestrator.acquire(
        limit=5,
        phased=True,
        line_sink=harness.lines.append,
        controller=harness.controller,
        gpu_memory_probe=harness.gpu_memory_probe,  # host-independent: keep SCRIPTED
    )

    assert summary.metadata["zero_llm_calls"] is True
    assert summary.metadata["phased"] is True
    assert summary.metadata["phase_control"] == SCRIPTED
    assert summary.metadata["device"] == "cuda"
    # stop → convert → start → wait_ready: the window restarts the server and
    # leaves it running/ready — the next `fmd extract` (or worker tick)
    # consumes the parses immediately, no manual start in between.
    assert harness.controller.events[0] == "stop"
    assert "convert:r" in harness.controller.events
    assert "start" in harness.controller.events and "wait_ready" in harness.controller.events
    assert harness.controller.stopped is False  # left running, /health-ready
    assert summary.counts["parsed"] == 1
    assert summary.metadata["device"] == "cuda"
    # The standalone summary carries the full window record (timeline incl.
    # the stop→verify→restart proof), not just phase_control=scripted.
    window = summary.metadata["acquire_gpu_window"]
    assert window["control"] == SCRIPTED
    assert window["stopped_server"] is True
    assert window["restart"] is True
    assert window["ready"] is True
    timeline_events = [entry["event"] for entry in window["timeline"]]
    assert timeline_events[0] == "server_stopped"
    assert "vram_verified" in timeline_events
    assert "server_restart" in timeline_events
    assert "server_ready" in timeline_events
    assert all(isinstance(entry["t_s"], (int, float)) for entry in window["timeline"])


def test_orchestrator_acquire_without_a_following_llm_stage_skips_the_restart(tmp_path) -> None:
    """Standalone single-stage acquire leaves the server stopped.

    Measured waste: the phased acquire restarted the 26B server (~15 s,
    ~15 GiB VRAM, ~8 GiB RAM) after the conversion window although no LLM
    stage followed in the plan, then the run killed it. With
    ``restart_server=False`` the controller sees stop → convert → (an
    idempotent cleanup stop) and never start/wait_ready.
    """
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)

    summary = harness.orchestrator.acquire(
        limit=5,
        phased=True,
        controller=harness.controller,
        gpu_memory_probe=harness.gpu_memory_probe,
        restart_server=False,
    )

    assert harness.controller.events[0] == "stop"
    assert "convert:r" in harness.controller.events
    assert "start" not in harness.controller.events
    assert "wait_ready" not in harness.controller.events
    assert harness.controller.stopped is True  # left stopped, explicitly
    window = summary.metadata["acquire_gpu_window"]
    assert window["restart"] is False
    assert window["ready"] is None
    assert summary.counts["parsed"] == 1


def test_orchestrator_acquire_skips_the_window_with_an_empty_queue(tmp_path) -> None:
    """An empty acquire queue must not stop the server or load the CUDA stack."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)

    summary = harness.orchestrator.acquire(
        limit=5,
        phased=True,
        controller=harness.controller,
        gpu_memory_probe=harness.gpu_memory_probe,
    )

    assert harness.controller.events == []  # no stop / start / wait_ready
    assert summary.metadata["phased"] is False
    assert summary.metadata["phase_reason"] == "no_work"
    assert summary.metadata["device"] == "none"
    assert summary.metadata["device_requested"] == "cuda"
    assert summary.counts["selected"] == 0


def test_orchestrator_acquire_phased_without_control_fails(tmp_path, monkeypatch) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    monkeypatch.setenv("FMD_SERVER_CONTROL", "off")

    with pytest.raises(ServerControlError, match="no longer supported"):
        harness.orchestrator.acquire(limit=5, phased=True, controller=harness.controller)

    # No server control was attempted and nothing converted.
    assert not {"stop", "start", "wait_ready"} & set(harness.controller.events)
    assert harness.t1.calls == []


def test_orchestrator_acquire_phased_dry_run_touches_nothing(tmp_path, monkeypatch) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    summary = harness.orchestrator.acquire(limit=5, phased=True, dry_run=True)

    assert summary.metadata["phase_reason"] == "dry_run"
    assert harness.controller.events == []
    assert summary.counts.get("to_convert") == 1


def test_acquire_emits_per_document_progress_lines(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)
    lines: list[str] = []

    stage_events = harness.controller.events
    harness.orchestrator.acquire(
        limit=5, phased=False, line_sink=lines.append, controller=harness.controller
    )

    assert lines, "progress lines must be emitted per document"
    started = [line for line in lines if "status=started" in line]
    done = [line for line in lines if "status=started" not in line]
    assert started, "a started line must be emitted before conversion"
    assert done, "a completion line must be emitted after conversion"
    assert all(line.startswith("[acquire] doc=") for line in lines)
    line = done[0]
    assert "pages=3" in line
    assert "cache_hit=False" in line
    assert "seconds=" in line
    assert "status=started" in started[0]
    assert not {"stop", "start", "wait_ready"} & set(stage_events)  # unphased: no server


# ------------------------------------------------------------ worker route


def _worker_orchestrator(tmp_path, registry):
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    return harness


def test_worker_phased_route_disabled_for_replay_router(tmp_path) -> None:
    """Offline tests (mock fixtures) never stop/start a real server."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    orchestrator = harness.orchestrator

    class _ReplayModels:
        profiles = {"bulk_extract": type("P", (), {"provider": "replay"})()}

    orchestrator.router.models = _ReplayModels()
    assert orchestrator._router_is_replay() is True
    assert orchestrator._phased_extract_enabled() is False
    summary = orchestrator._worker_extract(limit=5)
    assert summary.stage == "extract"
    assert harness.controller.events == []


def test_worker_phased_route_env_override(monkeypatch, tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    orchestrator = harness.orchestrator
    # Make the router look real (a non-replay provider list).
    orchestrator.router = type("FakeRealRouter", (), {})()
    orchestrator.router.models = None
    orchestrator._registry_override = True

    # models None ⇒ _router_is_replay returns True; give it a models stub:
    class _Models:
        profiles = {"bulk_extract": type("P", (), {"provider": "local"})()}

    orchestrator.router.models = _Models()
    assert orchestrator._router_is_replay() is False
    assert orchestrator._phased_extract_enabled() is True

    monkeypatch.setenv("FMD_PHASED_EXTRACT", "off")
    assert orchestrator._phased_extract_enabled() is False


def test_worker_phased_route_uses_batched_runner(tmp_path, monkeypatch) -> None:
    """With a real router + controller available, the tick routes phased."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    orchestrator = harness.orchestrator

    class _Models:
        profiles = {"bulk_extract": type("P", (), {"provider": "local"})()}

    class _Router:
        models = _Models()

    orchestrator.router = _Router()

    constructed: list[dict[str, Any]] = []

    class FakeRunner:
        def __init__(self, *, orchestrator, **kwargs) -> None:
            constructed.append({"device": kwargs.get("device"), "pages": kwargs.get("batch_pages")})

        def run(self, *, limit=None, dry_run=False, stop_event=None):
            from fmd.orchestrate.ledger import RunSummary

            return RunSummary(run_id="phased", stage="extract_batched", started_at=utcnow())

    monkeypatch.setattr("fmd.orchestrate.batched.BatchedRunner", FakeRunner)
    summary = orchestrator._worker_extract(limit=5)
    assert summary.stage == "extract_batched"
    assert summary.metadata["route"] == "phased_batched"
    assert constructed and constructed[0]["device"] == "cuda"  # config device
    assert constructed[0]["pages"] == 100  # acquire.yaml batch.pages


def test_wait_ready_fails_fast_when_server_process_dies(tmp_path) -> None:
    """A dead server can never become healthy: fail immediately, not after 600 s."""
    pid_file = tmp_path / "llama-server.pid"
    pid_file.write_text("99999999\n")  # no such process
    (tmp_path / "llama-server.log").write_text("exiting due to model loading error\n")
    controller = ScriptServerController(
        script="scripts/serve_local.sh",
        base_url="http://127.0.0.1:9/v1",  # unreachable: no real server answers
        poll_interval_s=0.01,
        pid_file=pid_file,
    )
    with pytest.raises(ServerControlError, match="died while waiting"):
        controller.wait_ready(60.0)


def test_wait_ready_rejects_a_corrupt_pid_file(tmp_path) -> None:
    """A pid file that is not a pid hides a broken server state: fail, never pass."""
    pid_file = tmp_path / "llama-server.pid"
    pid_file.write_text("not-a-pid\n")
    controller = ScriptServerController(
        script="scripts/serve_local.sh",
        base_url="http://127.0.0.1:9/v1",
        poll_interval_s=0.01,
        pid_file=pid_file,
    )
    with pytest.raises(ServerControlError, match="is not a pid"):
        controller.wait_ready(1.0)


def test_script_controller_start_carries_the_slot_count(tmp_path, monkeypatch) -> None:
    """``start(slots)`` hands serve_local.sh exactly the -np it must serve.

    The script reads FMD_PARALLEL_SLOTS; an explicit count wins over the
    ambient environment (a stale value must never decide the geometry), and a
    plain start/stop keeps the ambient one.
    """
    record = tmp_path / "record.txt"
    script = tmp_path / "server.sh"
    script.write_text(
        f'#!/usr/bin/env bash\necho "$1 slots=${{FMD_PARALLEL_SLOTS:-unset}}" >> {record}\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("FMD_PARALLEL_SLOTS", "9")
    controller = ScriptServerController(script=script, base_url="http://127.0.0.1:9/v1")

    controller.start(1)
    controller.start()
    controller.stop()

    assert record.read_text().splitlines() == [
        "start slots=1",  # explicit: the requested -np
        "start slots=9",  # no request: the ambient configuration
        "stop slots=9",
    ]


# --------------------------------------------------- CUDA window guard / probe


def test_unprobeable_vram_is_a_hard_error_before_the_body() -> None:
    """Without nvidia-smi there is no proof the server released its VRAM.

    Invariant 11: a card we cannot measure is not a card we can budget - the
    window refuses (recorded reason) instead of starting a CUDA context on
    faith (the host-OOM failure mode).
    """
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(None),
    )
    body_ran = False
    with (
        pytest.raises(ServerControlError, match="gpu_memory_unmeasurable"),
        manager.acquire_phase(device="cuda"),
    ):
        body_ran = True
    assert body_ran is False
    assert events == ["stop"]  # stopped, never restarted into unknown VRAM


def test_window_guard_is_active_only_around_the_body() -> None:
    """The guard (proof for in-process CUDA) exists exactly during the window."""
    from fmd.orchestrate.gpu_phases import cuda_window_active

    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    assert cuda_window_active() is False
    seen: list[bool] = []
    with manager.acquire_phase(device="cuda"):
        seen.append(cuda_window_active())
        seen.append(events == ["stop"])  # server stopped before the body
    assert seen == [True, True]
    assert cuda_window_active() is False  # left before the restart


def test_require_cuda_window_refuses_a_resident_server(tmp_path, monkeypatch) -> None:
    """In-process CUDA is refused while the text model server is resident."""
    import os

    from fmd.acquire.errors import AcquisitionFailed
    from fmd.orchestrate.gpu_phases import (
        CUDA_OUTSIDE_WINDOW,
        CUDA_WINDOW_ENV,
        cuda_window,
        require_cuda_window,
    )

    monkeypatch.setenv("FMD_RUN_DIR", str(tmp_path))
    monkeypatch.delenv(CUDA_WINDOW_ENV, raising=False)
    (tmp_path / "llama-server.pid").write_text(str(os.getpid()), encoding="utf-8")

    with pytest.raises(AcquisitionFailed) as raised:
        require_cuda_window("rapidocr/T2")
    assert CUDA_OUTSIDE_WINDOW in str(raised.value.reason)

    # Inside a window (the server was stopped by the manager) it is allowed.
    with cuda_window("test"):
        require_cuda_window("rapidocr/T2")
    # A conversion child inherits the parent's window through the env.
    monkeypatch.setenv(CUDA_WINDOW_ENV, "1")
    require_cuda_window("rapidocr/T2")


def test_require_cuda_window_allows_when_no_server_is_resident(tmp_path, monkeypatch) -> None:
    """No managed server process: nothing to time-share with, no refusal."""
    from fmd.orchestrate.gpu_phases import CUDA_WINDOW_ENV, require_cuda_window

    monkeypatch.setenv("FMD_RUN_DIR", str(tmp_path))
    monkeypatch.delenv(CUDA_WINDOW_ENV, raising=False)
    require_cuda_window("rapidocr/T2")  # no pid file: allowed

    # A stale pid file (dead process) is not a resident server either.
    (tmp_path / "llama-server.pid").write_text("999999999", encoding="utf-8")
    require_cuda_window("rapidocr/T2")


def test_real_cuda_backends_are_the_guarded_points(tmp_path, monkeypatch) -> None:
    """T1 (Docling) and T2 (RapidOCR) refuse to build a CUDA context unwindowed.

    The refusal is the first thing the real path does, before any import of
    docling/rapidocr - so this stays an offline unit test.
    """
    import os

    from fmd.acquire.errors import AcquisitionFailed
    from fmd.acquire.rapidocr_backend import build_rapidocr_runner
    from fmd.acquire.tiers import _docling_converter
    from fmd.orchestrate.gpu_phases import CUDA_WINDOW_ENV

    monkeypatch.setenv("FMD_RUN_DIR", str(tmp_path))
    monkeypatch.delenv(CUDA_WINDOW_ENV, raising=False)
    (tmp_path / "llama-server.pid").write_text(str(os.getpid()), encoding="utf-8")

    with pytest.raises(AcquisitionFailed, match="cuda_tier_outside_window"):
        build_rapidocr_runner(settings=None, device="cuda", models={})
    with pytest.raises(AcquisitionFailed, match="cuda_tier_outside_window"):
        _docling_converter(lambda **kwargs: object(), None, device="cuda")


def test_fused_extract_phase_b_runs_inside_a_cuda_window(tmp_path) -> None:
    """Phase B OCR in the fused route happens with the text server stopped.

    The batched route always wrapped Phase B in a window; the fused
    ``orchestrator.extract`` did not, so RapidOCR could run in-process while the
    26B held ~14.8 GiB. With a controller injected the conversion runs inside
    stop → convert → restart, and the restart happens before extraction.
    """
    from test_orchestrate_batched import PageCountT1, _pdf
    from test_w10_support import FETCHED_AT

    from fmd.db.repositories import DocumentUpsert, SnapshotCreate
    from fmd.er import EntityCandidate, ERConfig
    from fmd.orchestrate.gpu_phases import cuda_window_active
    from fmd.plan import DocumentPlanner

    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.orchestrator.planner = DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=7, canonical_name="Institute of Medical Laboratory Sciences")
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=registry.plan,
    )

    class WindowSpyT1(PageCountT1):
        window_seen: list[bool]

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.window_seen = []

        def __call__(self, data: bytes) -> Any:
            self.window_seen.append(cuda_window_active())
            return super().__call__(data)

    marker = "scan"
    harness.t1_pages[marker] = 3
    spy = WindowSpyT1(harness.t1_pages, events=harness.events)
    harness.orchestrator.t1 = spy
    digest = harness.store.put(_pdf(marker))
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/files/seat-matrix-scan.pdf",
            domain="college.ac.in",
            role="evidence",
            plan_state="planned",
            plan_reason="defer_for_text",
        )
    )
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="application/pdf",
            fetched_at=FETCHED_AT,
        )
    )
    harness.events.clear()

    summary = harness.orchestrator.extract(
        limit=5,
        controller=harness.controller,
        gpu_memory_probe=harness.gpu_memory_probe,
    )

    # The converter ran while the window was open (server stopped)...
    assert spy.window_seen == [True]
    stop_index = harness.events.index("stop")
    convert_index = harness.events.index(f"convert:{marker}")
    start_index = harness.events.index("start")
    assert stop_index < convert_index < start_index
    # ...and the server was restarted ready before extraction.
    assert "wait_ready" in harness.events
    assert harness.controller.stopped is False
    assert summary.metadata["phase_b_gpu_window"]["device"] == "cuda"
    assert summary.counts["plan.phase_b.pages_extractable"] == 3


def test_nested_cuda_window_is_refused() -> None:
    """Two windows at once would restart the server while the outer one needs it
    stopped (and the guard would then allow CUDA beside a resident server)."""
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(16000.0),
    )
    with (
        manager.acquire_phase(device="cuda"),
        pytest.raises(ServerControlError, match="already active"),
        manager.acquire_phase(device="cuda"),
    ):
        pass
    # Outer: one stop, one restart; the refused inner never touched the server.
    assert events == ["stop", "start", "wait_ready"]
