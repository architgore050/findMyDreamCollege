"""ResourcePhaseManager (FMD-CLOUD-030): automatic GPU phases, offline.

The "model server" is a fake controller recording its call sequence; the GPU
probe is injected; no subprocess, no nvidia-smi, no Docling. Covers the
stop → pin → acquire → restart ordering, degradation reasons, restart/body
failure paths, the interrupt contract, ``fmd acquire``'s phased route and the
worker's automatic phased batched route.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from test_orchestrate_batched import BatchedHarness, _registry

from fmd.obs.metrics import metrics_scope
from fmd.orchestrate.gpu_phases import (
    SCRIPTED,
    ResourcePhaseManager,
    ScriptServerController,
    ServerControlError,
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

    def start(self) -> None:
        self.events.append("start")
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


# --------------------------------------------------------------------- manager


def test_acquire_phase_stops_pins_restarts_and_waits() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(None),  # unprobeable: keep cuda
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
        controller=FakeController(events=[]), device="cuda", gpu_memory_probe=_memory_probe(None)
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
            gpu_memory_probe=_memory_probe(None),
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
        gpu_memory_probe=_memory_probe(None),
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
        gpu_memory_probe=_memory_probe(None),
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


def test_exhausted_restart_attempts_raise_and_leave_server_stopped(tmp_path) -> None:
    """A permanently failing restart still fails honestly after N attempts."""
    events: list[str] = []
    sleeps: list[float] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events, fail_start=True),
        device="cuda",
        gpu_memory_probe=_memory_probe(None),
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
        gpu_memory_probe=_memory_probe(None),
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
        gpu_memory_probe=_memory_probe(None),
    )
    stop = threading.Event()
    stop.set()
    with manager.acquire_phase(device="cuda", stop_event=stop) as window:
        pass
    assert "start" not in events
    assert window.ready is None


def test_caller_can_set_restart_false() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        gpu_memory_probe=_memory_probe(None),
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


# ---------------------------------------------------------------- residency
# acquire.yaml:batch.residency. `phased` (default) time-shares the card;
# `co_resident` keeps the text model up and converts beside it. The preflight
# is hard: an unprobeable or starved card fails visibly, never silently.


def test_residency_defaults_to_phased() -> None:
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]), device="cuda", gpu_memory_probe=_memory_probe(None)
    )
    assert manager.residency == "phased"


def test_residency_reads_the_registry() -> None:
    registry = _registry()
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        registry=registry,
        gpu_memory_probe=_memory_probe(None),
    )
    assert registry.acquire.batch.residency == "phased"
    assert manager.residency == "phased"


def test_unknown_residency_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown residency"):
        ResourcePhaseManager(controller=None, residency="both")


def test_co_resident_keeps_the_server_up_through_the_window() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        residency="co_resident",
        gpu_memory_probe=_memory_probe(8000.0),
        min_free_vram_gib=1.0,
    )
    with manager.acquire_phase(device="cuda", stage="extract_batched") as window:
        assert window.residency == "co_resident"
        assert window.stopped_server is False
        assert window.device == "cuda"
        assert window.ready is True
        assert events == ["start", "wait_ready"]  # ensured, never stopped
    assert events == ["start", "wait_ready"]  # no restart on exit either
    controller = manager.controller
    assert controller is not None and controller.stopped is False


def test_co_resident_preflight_fails_visibly_when_vram_is_insufficient() -> None:
    """invariant 11: a starved card fails the window loudly, never degrades."""
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        residency="co_resident",
        gpu_memory_probe=_memory_probe(500.0),  # 0.49 GiB < 1.0 floor
        min_free_vram_gib=1.0,
    )
    with (
        pytest.raises(ServerControlError, match="co_resident VRAM preflight"),
        manager.acquire_phase(device="cuda"),
    ):
        pass
    assert "stop" not in events  # the server was never stopped


def test_co_resident_preflight_fails_visibly_when_vram_is_unprobeable() -> None:
    manager = ResourcePhaseManager(
        controller=FakeController(events=[]),
        device="cuda",
        residency="co_resident",
        gpu_memory_probe=_memory_probe(None),
        min_free_vram_gib=1.0,
    )
    with (
        pytest.raises(ServerControlError, match="unprobeable"),
        manager.acquire_phase(device="cuda"),
    ):
        pass


def test_co_resident_explicit_cpu_never_touches_the_server() -> None:
    events: list[str] = []
    manager = ResourcePhaseManager(
        controller=FakeController(events=events),
        device="cuda",
        residency="co_resident",
        gpu_memory_probe=_memory_probe(500.0),
    )
    with manager.acquire_phase(device="cpu") as window:
        assert window.device == "cpu"
        assert window.residency == "phased"  # no GPU window was ever opened
    assert events == []


def test_batched_runner_co_resident_never_stops_the_server_mid_run(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)
    harness.runner.residency = "co_resident"

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.metadata["residency"] == "co_resident"
    assert summary.counts["extracted"] == 1
    # The window kept the server: the only stop is the run-final cleanup.
    assert harness.events.count("stop") == 1
    assert harness.events.index("stop") > harness.events.index("llm_call")
    assert harness.events.index("wait_ready") < harness.events.index("convert:r")


def test_batched_runner_co_resident_preflight_failure_fails_the_run(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)
    harness.runner.residency = "co_resident"
    harness.runner._gpu_memory_probe = _memory_probe(500.0)

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    assert any("co_resident" in str(row.get("reason") or "") for row in summary.failures)
    assert "convert:r" not in harness.events  # nothing was converted into an OOM
    assert summary.counts.get("extracted", 0) == 0
