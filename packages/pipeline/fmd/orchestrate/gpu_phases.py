"""Automatic resource phase manager (FMD-CLOUD-030): one GPU, time-shared.

The repo already had the correct pattern — ``fmd extract --batched`` stops the
model server, converts one page-batch on CUDA, restarts the server, extracts —
but the capability was trapped inside that one command. This module extracts
the server lifecycle into a reusable :class:`ResourcePhaseManager` so every
acquisition path (``fmd acquire --phased``, the worker's batched route, the
batched extractor) drives the same stop → pin → acquire → restart window with
zero manual care.

Why (measured, runbook §6): Docling converts 2–6× faster on CUDA
(0.166 vs 1.31 s/page) but OOMs while the 26B text model holds its 64k KV
cache (~589 MiB free after the CUDA context; Docling needs ~1.0–1.3 GiB), so
the two GPU consumers must be time-multiplexed.

Failure contract (invariant 11): there is no CPU/degraded alternative. A
missing controller (no server script) or a starved card (nvidia-smi probe below
``min_free_vram_gib`` even after the stop) raises :class:`ServerControlError`
with the measured reason; the phase never runs its body on CPU. An explicit
``cpu`` device request is the only CPU path (nothing asked for GPU). The VRAM
verdict is taken **after** the stop: with a resident 26B the card always looks
starved, and the stop is exactly what frees it.

Restart contract (2026-11-29): Docling's CUDA context can keep holding VRAM for
a few seconds after the window closes. llama-server's 26B at 64k needs ~13 GiB
for its CUDA buffer and exits with ``cudaMalloc failed: out of memory`` if
started inside that grace, even though nvidia-smi reports it free moments
later. Every restart therefore waits (bounded) for enough free VRAM before
``start()``, polls readiness after it, and on a failed readiness check stops
the half-started server and retries — autonomously, with the attempts and
delays recorded as compute metrics. A final failure is still an honest
``ServerControlError`` with no server left running.

Residual contract (drained13j): a CUDA window must hand the card back at its
pre-window baseline (free VRAM after the stop, before any CUDA work), within
``vram_residual_tolerance_gib``. A live CUDA context or ONNX session cannot be
released by ``empty_cache``; it is a defect of the long-lived parent, not a
number to wait out. Every window records baseline / after / residual, and when
the residual exceeds the tolerance the restart error names the holder
(pid/process/bytes from nvidia-smi, plus whether it is this process) so the
failure is actionable. The text-model floor is never lowered and there is no
degraded path.

Server control stays injected: any object with ``stop()``/``start()``
/``wait_ready(timeout_s)`` works; :class:`ScriptServerController` shells out to
``scripts/serve_local.sh``. This module reuses those controllers — there is no
second lifecycle implementation.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from fmd.obs.metrics import query_gpu_memory, query_gpu_processes

LOGGER = logging.getLogger(__name__)

SCRIPTED = "scripted"

#: Child-process handshake: a child launched inside an already-open CUDA window
#: inherits this env var so its own in-process CUDA work is allowed (the parent
#: owns the stop/restart lifecycle, the child only converts).
CUDA_WINDOW_ENV = "FMD_CUDA_WINDOW"

#: Stable failure reason: in-process CUDA work was attempted while the text
#: model server was still resident (and no window owned the card). Recorded on
#: the document; never a CPU fallback.
CUDA_OUTSIDE_WINDOW = "cuda_tier_outside_window"

#: Device env vars pinned for the duration of an acquire phase. Docling reads
#: ``FMD_DOCLING_DEVICE`` (tiers.docling_device); the in-process OCR runner
#: reads ``FMD_OCR_DEVICE`` (rapidocr_backend). Both must follow the window's
#: resolved device, or a CUDA window would still convert on CPU.
DEVICE_ENV = "FMD_DOCLING_DEVICE"
OCR_DEVICE_ENV = "FMD_OCR_DEVICE"

#: Conservative floor when no registry is available for the T1 backend's own
#: ``min_free_vram_gib``: Docling needs ~1.0–1.3 GiB (runbook §6); 1.5 leaves
#: margin without demanding the whole card.
DEFAULT_MIN_FREE_VRAM_GIB = 1.5

#: The text model's own restart requirement. Measured on the operator host:
#: llama-server asks for 12952.27 MiB to load the 26B's CUDA buffer at 64k and
#: dies with ``cudaMalloc failed: out of memory`` when Docling's context has
#: not released yet. 13 GiB leaves ~1 GiB of headroom over that allocation.
#: Registry-driven via ``acquire.yaml:batch.server_min_free_vram_gib``; this
#: constant is only the fallback when no registry is supplied. No paid service.
DEFAULT_SERVER_MIN_FREE_VRAM_GIB = 15.0
DEFAULT_RESTART_ATTEMPTS = 3
DEFAULT_RESTART_GRACE_S = 60.0
DEFAULT_RESTART_PROBE_INTERVAL_S = 5.0
DEFAULT_RESTART_RETRY_DELAY_S = 5.0
#: How far free VRAM may sit below the pre-window baseline before the window is
#: considered to have leaked. Driver bookkeeping moves a few MiB; a CUDA context
#: or an ONNX session is hundreds of MiB. Registry-driven via
#: ``acquire.yaml:batch.vram_residual_tolerance_gib``; this is the fallback.
DEFAULT_RESIDUAL_TOLERANCE_GIB = 0.1


class ServerControlError(RuntimeError):
    """A stop/start/readiness operation failed; the phase aborts, server stopped."""


class InsufficientVramError(ServerControlError):
    """Free VRAM stayed below the converter floor after the bounded wait.

    Carries the measured numbers so the caller can decide to shrink the batch
    (fewer pages/documents) and retry; when it cannot shrink further the
    error is the honest failure (invariant 11: never a CPU body).
    """

    def __init__(
        self,
        message: str,
        *,
        free_gib: float | None = None,
        required_gib: float | None = None,
        waited_s: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.free_gib = free_gib
        self.required_gib = required_gib
        self.waited_s = waited_s

    def as_dict(self) -> dict[str, Any]:
        return {
            "free_gib": self.free_gib,
            "required_gib": self.required_gib,
            "waited_s": round(self.waited_s, 3),
            "reason": str(self),
        }


#: Stable acquisition failure reasons that mean "the card was short", not
#: "the document is bad": the caller may shrink the batch and retry, never
#: switch device (invariant 11).
VRAM_SHORT_REASONS = frozenset(
    {"cuda_unavailable_vram", "insufficient_gpu_memory", "docling_cuda_oom"}
)
#: Stable failure reasons that mean "host RAM was short": same response as a
#: short card - shrink the batch; at the floor, fail that document with the
#: recorded reason (never be OOM-killed).
HOST_MEMORY_SHORT_REASONS = frozenset({"host_memory_exhausted"})
#: Prefixes a failure reason may carry before the stable code.
_REASON_PREFIXES = ("acquisition_failed:", "tier_unavailable:")


def _reason_code(reason: Any) -> str:
    code = str(reason or "").strip()
    for prefix in _REASON_PREFIXES:
        if code.startswith(prefix):
            code = code[len(prefix) :]
            break
    return code.split(":", 1)[0].strip()


def is_vram_short_reason(reason: Any) -> bool:
    """Does ``reason`` (prefixed or bare) name a VRAM-short failure?"""
    return _reason_code(reason) in VRAM_SHORT_REASONS


def is_host_memory_short_reason(reason: Any) -> bool:
    """Does ``reason`` (prefixed or bare) name a host-RAM-short failure?"""
    return _reason_code(reason) in HOST_MEMORY_SHORT_REASONS


def is_resource_short_reason(reason: Any) -> bool:
    """Either memory was short: shrink the batch, never change device."""
    return is_vram_short_reason(reason) or is_host_memory_short_reason(reason)


class ServerController(Protocol):
    """The seam the phase manager drives. Tests inject a fake.

    ``stop``/``start`` are "ensure" operations: calling them twice in a row is
    legal. ``start`` takes the slot count to serve (llama.cpp ``-np``); ``None``
    keeps the ambient configuration (``FMD_PARALLEL_SLOTS``). A server cannot
    be resized in place - ``-np`` is fixed at start - so a different count is
    always a stop followed by a ``start(slots)``. ``wait_ready`` polls until
    the server answers ``/health`` or raises :class:`ServerControlError` after
    ``timeout_s``.
    """

    def stop(self) -> None: ...

    def start(self, slots: int | None = None) -> None: ...

    def wait_ready(self, timeout_s: float) -> None: ...


def resolve_script(path: str | Path) -> Path:
    """Resolve the server script: absolute, cwd-relative, then repo-relative."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    if candidate.is_file():
        return candidate
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        resolved = parent / candidate
        if resolved.is_file():
            return resolved
    return candidate


def local_base_url(registry: Any) -> str | None:
    """The local text model's base URL from the registry (env-interpolated)."""
    models = getattr(registry, "models", None)
    providers = getattr(models, "providers", None) or {}
    local = providers.get("local")
    url = getattr(local, "base_url", None)
    return str(url) if url else None


class ScriptServerController:
    """Default adapter: shells out to a start|stop|status|probe script and
    polls ``/health`` on the local text model's URL.

    The script contract is ``scripts/serve_local.sh``'s: ``stop`` SIGTERMs the
    process group, ``start`` backgrounds the server (no-op when already
    healthy), and readiness is the model server's own ``/health`` endpoint —
    derived from the registry's local provider base URL with any ``/v1``
    suffix stripped.
    """

    def __init__(
        self,
        script: str | Path,
        *,
        base_url: str | None = None,
        poll_interval_s: float = 2.0,
        timeout_s: float = 60.0,
        pid_file: str | Path | None = None,
    ) -> None:
        self.script = resolve_script(script)
        self.base_url = (base_url or "").rstrip("/")
        self.poll_interval_s = poll_interval_s
        self.timeout_s = timeout_s
        self.pid_file = (
            Path(pid_file)
            if pid_file is not None
            else Path(os.environ.get("FMD_RUN_DIR", "/tmp/opencode/fmd-serve")) / "llama-server.pid"
        )

    # ------------------------------------------------------------------ helpers
    def _run(self, action: str, *, slots: int | None = None) -> None:
        if not self.script.is_file():
            raise ServerControlError(
                f"server script {str(self.script)!r} does not exist; set "
                "acquire.yaml:batch.server_script to a real start|stop script"
            )
        env = None
        if slots is not None:
            # serve_local.sh reads FMD_PARALLEL_SLOTS for -np; the explicit
            # value wins over the ambient one so a reconfigured start is the
            # one that was asked for, never a stale environment.
            env = {**os.environ, "FMD_PARALLEL_SLOTS": str(int(slots))}
        try:
            result = subprocess.run(
                [str(self.script), action],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise ServerControlError(f"server script {action!r} timed out: {exc}") from exc
        if result.returncode != 0:
            raise ServerControlError(
                f"server script {action} exited {result.returncode}: "
                f"{(result.stderr or result.stdout or '').strip()[:500]}"
            )

    @property
    def health_url(self) -> str:
        root = self.base_url
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        return f"{root}/health"

    # ------------------------------------------------------------------ control
    def stop(self) -> None:
        self._run("stop")

    def start(self, slots: int | None = None) -> None:
        self._run("start", slots=slots)

    def wait_ready(self, timeout_s: float) -> None:
        if not self.base_url:
            raise ServerControlError(
                "no local model URL configured; cannot poll /health (set "
                "FMD_LOCAL_LLM_URL or providers.local.base_url)"
            )
        deadline = time.monotonic() + max(timeout_s, 0.0)
        last_error: str | None = None
        while time.monotonic() < deadline:
            try:
                response = httpx.get(self.health_url, timeout=min(self.poll_interval_s, 10.0))
                if response.status_code == 200:
                    return
                last_error = f"/health answered {response.status_code}"
            except httpx.HTTPError as exc:
                last_error = str(exc)
            # Fail fast when the server process is gone: a dead process can
            # never become healthy, and a 600 s poll would idle the host.
            if self.pid_file.is_file():
                try:
                    pid_text = self.pid_file.read_text().strip()
                except OSError:
                    # The server is rewriting/removing its pid file: no verdict.
                    pid_text = ""
                if pid_text:
                    try:
                        pid = int(pid_text)
                    except ValueError as exc:
                        # A corrupt pid file hides a real failure (a dead or
                        # unmanageable server): fail loudly, never ignore it.
                        raise ServerControlError(
                            f"server pid file {str(self.pid_file)!r} is not a pid: {pid_text!r}"
                        ) from exc
                    if pid > 0 and not Path(f"/proc/{pid}").exists():
                        detail = ""
                        log_file = self.pid_file.with_name("llama-server.log")
                        if log_file.is_file():
                            detail = (
                                " | log: "
                                + " ".join(log_file.read_text(errors="replace").splitlines()[-3:])[
                                    -400:
                                ]
                            )
                        raise ServerControlError(
                            f"server process {pid} died while waiting for readiness"
                            + (f" ({last_error})" if last_error else "")
                            + detail
                        )
            time.sleep(self.poll_interval_s)
        raise ServerControlError(
            f"server not ready after {timeout_s:g}s at {self.health_url}"
            + (f" (last: {last_error})" if last_error else "")
        )


def reject_server_control_off() -> None:
    """``FMD_SERVER_CONTROL`` is gone; any value is a hard error (invariant 11).

    The variable used to opt a run into CPU/degraded mode. That mode no longer
    exists, so a stale setting must fail loudly instead of silently doing
    nothing (or leaving the operator believing the server is untouched).
    """
    value = os.environ.get("FMD_SERVER_CONTROL")
    if value is None or not value.strip():
        return
    raise ServerControlError(
        f"FMD_SERVER_CONTROL={value.strip()!r} is no longer supported: the "
        "CPU/degraded phase mode was removed (invariant 11). Unset it; the "
        "phase manager always drives the GPU server lifecycle."
    )


#: Per-thread depth of an open CUDA window. A window is entered only after the
#: text model server was stopped and its VRAM was verified free, and left
#: before the server restarts: it is the proof in-process CUDA work can trust.
_WINDOW_STATE = threading.local()


@contextlib.contextmanager
def cuda_window(name: str = "phase") -> Iterator[None]:
    """Mark the current thread as owning the GPU for in-process CUDA work.

    Entered by :meth:`ResourcePhaseManager.acquire_phase` around the yielded
    body (after the server stop + free-VRAM verdict, before the restart), and
    inherited by conversion children through :data:`CUDA_WINDOW_ENV`. ``name``
    labels the window for debugging; nesting is tracked as a depth.
    """
    depth = int(getattr(_WINDOW_STATE, "depth", 0))
    _WINDOW_STATE.depth = depth + 1
    try:
        yield
    finally:
        _WINDOW_STATE.depth = depth


def cuda_window_active() -> bool:
    """Is in-process CUDA work allowed right now (this thread or a window child)?"""
    if int(getattr(_WINDOW_STATE, "depth", 0)) > 0:
        return True
    return os.environ.get(CUDA_WINDOW_ENV, "").strip() == "1"


def text_model_server_pid(*, pid_file: str | Path | None = None) -> int | None:
    """The live pid of the managed text model server, or ``None``.

    Reads the same pid file ``scripts/serve_local.sh`` writes and the
    :class:`ScriptServerController` stops (``$FMD_RUN_DIR/llama-server.pid``):
    the check is the server's actual process, not a bookkeeping flag. A stale
    pid file (dead process) reports ``None``.
    """
    path = (
        Path(pid_file)
        if pid_file is not None
        else Path(os.environ.get("FMD_RUN_DIR", "/tmp/opencode/fmd-serve")) / "llama-server.pid"
    )
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    if pid <= 0 or not Path(f"/proc/{pid}").exists():
        return None
    return pid


def require_cuda_window(context: str) -> None:
    """Refuse in-process CUDA work while the text model server is resident.

    Invariant 11: the 16 GB card cannot hold the 26B text model (~14.8 GiB) and
    a converter's CUDA context at once, and there is no CPU fallback. Every
    real CUDA context (Docling T1, RapidOCR T2) is built only inside a
    :func:`cuda_window` (or a child that inherited one), and a window is only
    opened after the server was stopped and its VRAM verified free. When no
    window is active and the server process is alive, this raises the stable
    ``acquisition_failed:cuda_tier_outside_window`` reason instead of letting
    both residents OOM the host.
    """
    if cuda_window_active():
        return
    pid = text_model_server_pid()
    if pid is None:
        # No managed server process: nothing to time-share with. The device's
        # own VRAM preflight still guards against an unmanaged consumer.
        return
    from fmd.acquire.errors import ACQUISITION_FAILED_PREFIX, AcquisitionFailed

    raise AcquisitionFailed(
        f"{ACQUISITION_FAILED_PREFIX}{CUDA_OUTSIDE_WINDOW}",
        f"{context}: the text model server (pid {pid}) is resident and no CUDA "
        "phase window is active; stop the server first (the phase manager does "
        "this automatically) - never run both on the one GPU (invariant 11)",
    )


def pin_device_env(device: str):
    """Pin both acquisition device env vars for a phase; restore after.

    The phase sets ``FMD_DOCLING_DEVICE`` and ``FMD_OCR_DEVICE`` around the
    window so converters follow the resolved device without editing config.
    The previous values are always restored.
    """
    previous = {env: os.environ.get(env) for env in (DEVICE_ENV, OCR_DEVICE_ENV)}

    def restore() -> None:
        for env, value in previous.items():
            if value is None:
                os.environ.pop(env, None)
            else:
                os.environ[env] = value

    os.environ[DEVICE_ENV] = device
    os.environ[OCR_DEVICE_ENV] = device
    return restore


def _rounded(value: float | None) -> float | None:
    """A GiB measurement rounded for the summary (None stays None)."""
    return None if value is None else round(value, 3)


@dataclass
class PhaseWindow:
    """What one acquire-phase window decided and did (mutable by the caller).

    ``restart`` is the caller's escape hatch: a driver that knows the run is
    ending (SIGINT, drained queue) sets it to ``False`` so the manager never
    starts a server nobody will use. The manager itself also honours the
    ``stop_event`` it was given.
    """

    requested: str
    device: str
    control: str = "none"  # scripted | none
    reason: str | None = None
    stopped_server: bool = False
    restart: bool = True
    ready: bool | None = None
    stop_s: float | None = None
    start_s: float | None = None
    wait_ready_s: float | None = None
    #: Bounded wait for the converter floor after the server stop (seconds).
    vram_wait_s: float = 0.0
    # Pre-window baseline: free VRAM (GiB) right after the stop, before any
    # CUDA work in this window; and the measurement after the body.
    vram_baseline_gib: float | None = None
    vram_after_gib: float | None = None
    #: Baseline minus after, clamped at 0: VRAM the window did not hand back.
    vram_residual_gib: float | None = None
    vram_residual_tolerance_gib: float | None = None
    #: Who holds the residual when it exceeds the tolerance (pid/name/bytes),
    #: and whether that holder is this process (a parent-held CUDA context).
    vram_residual_holder: str | None = None
    vram_residual_ours: bool = False
    error: str | None = None
    # Post-CUDA restart telemetry: attempts used, VRAM grace waited, retry
    # delays waited, and the last reason (no document text ever goes here).
    restart_attempts: int = 0
    restart_wait_s: float = 0.0
    restart_delay_s: float = 0.0
    restart_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    #: Ordered proof of what this window did, in seconds since it opened:
    #: ``server_stopped`` -> ``vram_verified`` -> ``child_start`` ->
    #: ``child_end`` -> ``server_restart`` -> ``server_ready``. A restart or
    #: slot change between ``child_start`` and ``child_end`` would appear here,
    #: so an overlap is provable from the run summary instead of inferred.
    timeline: list[dict[str, Any]] = field(default_factory=list)
    #: Free VRAM (GiB) measured immediately before the conversion child started
    #: (the proof the child did not start on a card the server still held), and
    #: how long the child owned the card.
    vram_at_child_start_gib: float | None = None
    child_seconds: float | None = None
    #: Used VRAM (MiB) when the conversion child started, and the peak used
    #: VRAM sampled while the child ran (enter/exit samples plus the
    #: window-scoped sampler): the self-reported conversion peak a batched
    #: stage carries into its summary instead of a stage-level guess.
    vram_used_at_child_start_mib: float | None = None
    vram_conversion_peak_mib: float | None = None
    #: How many used-VRAM samples the peak rests on (0 = never measured).
    vram_conversion_samples: int = 0
    #: Monotonic origin for :attr:`timeline`; never emitted.
    opened_at: float = field(default_factory=time.monotonic)

    def record(self, event: str, *, seconds: float, **detail: Any) -> None:
        """Append one timeline entry (seconds since the window opened)."""
        self.timeline.append({"event": event, "t_s": round(seconds, 3), **detail})

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "device": self.device,
            "control": self.control,
            "reason": self.reason,
            "stopped_server": self.stopped_server,
            "restart": self.restart,
            "ready": self.ready,
            "stop_s": self.stop_s,
            "start_s": self.start_s,
            "wait_ready_s": self.wait_ready_s,
            "vram_wait_s": round(self.vram_wait_s, 3),
            "vram_baseline_gib": _rounded(self.vram_baseline_gib),
            "vram_after_gib": _rounded(self.vram_after_gib),
            "vram_residual_gib": _rounded(self.vram_residual_gib),
            "vram_residual_tolerance_gib": self.vram_residual_tolerance_gib,
            "vram_residual_holder": self.vram_residual_holder,
            "vram_residual_ours": self.vram_residual_ours,
            "error": self.error,
            "restart_attempts": self.restart_attempts,
            "restart_wait_s": self.restart_wait_s,
            "restart_delay_s": self.restart_delay_s,
            "restart_reason": self.restart_reason,
            "timeline": list(self.timeline),
            "vram_at_child_start_gib": _rounded(self.vram_at_child_start_gib),
            "child_seconds": None if self.child_seconds is None else round(self.child_seconds, 3),
            "vram_used_at_child_start_mib": None
            if self.vram_used_at_child_start_mib is None
            else round(self.vram_used_at_child_start_mib, 3),
            "vram_conversion_peak_mib": None
            if self.vram_conversion_peak_mib is None
            else round(self.vram_conversion_peak_mib, 3),
            "vram_conversion_samples": self.vram_conversion_samples,
        }


@contextlib.contextmanager
def _null_phase() -> Iterator[dict[str, Any]]:
    """Stand-in for ``ComputeMetrics.phase`` when no metrics sink is active."""
    yield {}


def resolve_controller(
    *,
    controller: ServerController | None = None,
    server_script: str | Path | None = None,
    registry: Any | None = None,
) -> ServerController | None:
    """The effective controller: injected wins, then the registry's script.

    There is no off switch: ``FMD_SERVER_CONTROL`` was removed and setting it
    raises (invariant 11). A *configured* script that cannot be resolved to a
    file is a visible failure (``ServerControlError``): the GPU path must never
    silently degrade to CPU because a script went missing. No script configured
    at all (unset/empty, and no registry value) yields ``None``; the caller then
    decides whether it can run without server control (an explicit CPU request
    can, a GPU phase raises).
    """
    reject_server_control_off()
    if controller is not None:
        return controller
    script = server_script
    if not script and registry is not None:
        batch = getattr(getattr(registry, "acquire", None), "batch", None)
        script = getattr(batch, "server_script", None)
    if not script:
        return None
    resolved = resolve_script(script)
    if not resolved.is_file():
        raise ServerControlError(
            f"server script {str(resolved)!r} does not exist; set "
            "acquire.yaml:batch.server_script to a real start|stop script"
        )
    return ScriptServerController(script, base_url=local_base_url(registry))


def local_serve_phase(
    registry: Any, purpose: str, *, stage: str | None = None
) -> Callable[[], contextlib.AbstractContextManager[Any]] | None:
    """The :meth:`ResourcePhaseManager.serve_phase` factory for ``purpose``.

    Returns ``None`` when the purpose resolves to anything but the local
    provider: a hosted provider needs no local server, and starting one would
    be wrong on a host without the weights. The factory builds the manager
    lazily, so a missing server script surfaces inside the stage (recorded with
    its real error chain) instead of at CLI parse time. The stage enters the
    phase only when it has model work, and the phase always stops the server
    afterwards - no stage assumes another left it running.
    """
    profile = getattr(getattr(registry, "models", None), "profiles", {}).get(purpose)
    if getattr(profile, "provider", None) != "local":
        return None

    def serve() -> contextlib.AbstractContextManager[Any]:
        manager = ResourcePhaseManager(registry=registry, device="cuda")
        return manager.serve_phase(stage=stage or purpose)

    return serve


class ResourcePhaseManager:
    """Reusable automatic GPU phase manager.

    One instance per run; ``acquire_phase`` may be entered many times (the
    batched runner opens one window per cycle). The manager never calls the
    model and never touches documents — it owns only the device env and the
    server lifecycle around the yielded window.
    """

    def __init__(
        self,
        *,
        controller: ServerController | None = None,
        server_script: str | Path | None = None,
        registry: Any | None = None,
        device: str = "cuda",
        poll_timeout_s: float = 180.0,
        keep_server: bool = False,
        line_sink: Any | None = None,
        gpu_memory_probe: Any | None = None,
        min_free_vram_gib: float | None = None,
        on_restarted: Any | None = None,
        server_min_free_vram_gib: float | None = None,
        restart_attempts: int | None = None,
        restart_grace_s: float | None = None,
        restart_probe_interval_s: float | None = None,
        restart_retry_delay_s: float | None = None,
        vram_residual_tolerance_gib: float | None = None,
        gpu_processes_probe: Any | None = None,
        sleep_fn: Any | None = None,
        server_pid_probe: Any | None = None,
        vram_sample_interval_s: float = 1.0,
    ) -> None:
        self.controller = resolve_controller(
            controller=controller, server_script=server_script, registry=registry
        )
        self.device = device
        self.poll_timeout_s = float(poll_timeout_s)
        self.keep_server = bool(keep_server)
        self.line_sink = line_sink or _stderr_line
        self._gpu_memory_probe = gpu_memory_probe or query_gpu_memory
        if min_free_vram_gib is not None:
            value = float(min_free_vram_gib)
            if value <= 0:
                raise ValueError(f"min_free_vram_gib must be > 0, got {min_free_vram_gib!r}")
            self.min_free_vram_gib = value
        else:
            self.min_free_vram_gib = self._configured_min_vram(registry)
        # Restart policy is registry-driven (acquire.yaml:batch) with safe
        # constants when no registry is supplied; ``sleep_fn`` is the test seam
        # that makes the bounded waits deterministic (no real sleeping).
        batch = self._configured_batch(registry)
        self.server_min_free_vram_gib = self._positive(
            server_min_free_vram_gib,
            batch,
            "server_min_free_vram_gib",
            DEFAULT_SERVER_MIN_FREE_VRAM_GIB,
        )
        attempts = self._positive(
            restart_attempts, batch, "restart_attempts", DEFAULT_RESTART_ATTEMPTS
        )
        if attempts != int(attempts):
            raise ValueError(
                f"acquire.yaml: batch.restart_attempts must be an integer, got {attempts:g}"
            )
        self.restart_attempts = int(attempts)
        self.restart_grace_s = self._nonnegative(
            restart_grace_s, batch, "restart_grace_s", DEFAULT_RESTART_GRACE_S
        )
        self.restart_probe_interval_s = self._positive(
            restart_probe_interval_s,
            batch,
            "restart_probe_interval_s",
            DEFAULT_RESTART_PROBE_INTERVAL_S,
        )
        self.restart_retry_delay_s = self._nonnegative(
            restart_retry_delay_s, batch, "restart_retry_delay_s", DEFAULT_RESTART_RETRY_DELAY_S
        )
        # How far free VRAM may sit below the pre-window baseline before the
        # window is judged to have leaked (registry-driven, recorded on every
        # window). A leaked CUDA context is not something to wait out.
        self.vram_residual_tolerance_gib = self._nonnegative(
            vram_residual_tolerance_gib,
            batch,
            "vram_residual_tolerance_gib",
            DEFAULT_RESIDUAL_TOLERANCE_GIB,
        )
        # Diagnostic seam: "who holds the GPU memory" (nvidia-smi in production).
        self._gpu_processes_probe = gpu_processes_probe or query_gpu_processes
        # Residency seam: the live pid of the managed text model server. The
        # default reads the same pid file the controller stops; tests inject a
        # fake so they never depend on the host's server state.
        self._server_pid_probe = server_pid_probe or text_model_server_pid
        self._sleep = sleep_fn or time.sleep
        self.on_restarted = on_restarted
        # Window-scoped conversion sampler cadence: one VRAM probe per
        # second while a conversion child runs (child windows last minutes;
        # the probe is one nvidia-smi query). Tests inject a tiny interval.
        if float(vram_sample_interval_s) <= 0:
            raise ValueError(f"vram_sample_interval_s must be > 0, got {vram_sample_interval_s!r}")
        self.vram_sample_interval_s = float(vram_sample_interval_s)

    # ------------------------------------------------------------------ probes
    @staticmethod
    def _configured_batch(registry: Any) -> Any | None:
        """The batch config block, when a registry is available."""
        return getattr(getattr(registry, "acquire", None), "batch", None)

    @staticmethod
    def _mark(window: PhaseWindow, event: str, **detail: Any) -> None:
        """Append one entry to the window's timeline (seconds since it opened)."""
        window.record(event, seconds=time.monotonic() - window.opened_at, **detail)

    @staticmethod
    def _policy_number(
        explicit: Any, batch: Any, key: str, *, default: float, minimum: float, exclusive: bool
    ) -> float:
        """A registry-driven policy number: absent ⇒ default, invalid ⇒ raise.

        The loader validates every value, so a bad one reaching here is a bug
        (or an explicit override), never something to clamp: falling back to
        the default would hide a real misconfiguration behind a plausible
        number (invariant 11).
        """
        raw = explicit if explicit is not None else getattr(batch, key, None)
        if raw is None:
            return default
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"acquire.yaml: batch.{key} must be a number, got {raw!r}") from exc
        if value < minimum or (exclusive and value == minimum):
            relation = ">" if exclusive else ">="
            raise ValueError(
                f"acquire.yaml: batch.{key} must be {relation} {minimum:g}, got {value:g}"
            )
        return value

    @classmethod
    def _positive(cls, explicit: Any, batch: Any, key: str, default: float) -> float:
        return cls._policy_number(
            explicit, batch, key, default=default, minimum=0.0, exclusive=True
        )

    @classmethod
    def _nonnegative(cls, explicit: Any, batch: Any, key: str, default: float) -> float:
        return cls._policy_number(
            explicit, batch, key, default=default, minimum=0.0, exclusive=False
        )

    @staticmethod
    def _configured_min_vram(registry: Any) -> float:
        """The strictest CUDA floor among the GPU backends, when configured.

        Any tier may run inside a window (T1 Docling, T2 in-process RapidOCR
        or the paddleocr/qwen3vl HTTP backend), so the window must guarantee
        the largest floor, not
        just T1's: a 1.0 GiB T1 floor let a window open at 1.2 GiB and the T2
        OCR preflight then failed at 0.48 GiB. Every declared value is
        validated; a bad one is a hard error, never silently skipped.
        """
        backends = getattr(getattr(registry, "acquire", None), "backends", None) or {}
        floors: list[float] = []
        for tier in ("T1", "T2"):
            spec = backends.get(tier)
            raw = getattr(spec, "min_free_vram_gib", None)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"acquire.yaml: backends.{tier}.min_free_vram_gib must be a number, got {raw!r}"
                ) from exc
            if value <= 0:
                raise ValueError(
                    f"acquire.yaml: backends.{tier}.min_free_vram_gib must be > 0, got {value:g}"
                )
            floors.append(value)
        return max(floors) if floors else DEFAULT_MIN_FREE_VRAM_GIB

    @staticmethod
    def _release_gpu_cache() -> None:
        """Drop cached CUDA blocks in THIS process; never initialize CUDA.

        Cleanup, not a decision: it runs in the window's ``finally`` before the
        server restart, so it must never raise (that would skip ``_exit_window``
        and leave the server stopped). A failure is recorded instead of hidden.

        It must also never CREATE a CUDA context: ``torch.cuda.is_available()``
        / ``synchronize()`` initialize one in a process that had none, and a
        live context keeps hundreds of MiB that ``empty_cache`` cannot drop -
        exactly the parent-held residue that failed drained13j's restart. So
        torch is touched only when it was already imported AND its CUDA state is
        already initialized; otherwise there is nothing this process can
        release. Long-lived parents do their CUDA work in the short-lived
        conversion child, whose context dies with it.
        """
        import gc
        import sys

        gc.collect()
        torch = sys.modules.get("torch")
        if torch is None:
            LOGGER.debug("gpu cache release: torch not imported in this process")
            return
        try:
            if not torch.cuda.is_initialized():
                # No context in this process: importing/initializing one here
                # just to empty its cache would be the leak we are fixing.
                return
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - cleanup must not skip the restart
            LOGGER.warning("gpu cache release failed: %s: %s", type(exc).__name__, exc)

    def _gpu_holders(self) -> tuple[list[dict[str, Any]] | None, str | None]:
        """Who holds GPU memory: ``(processes, probe_error)``.

        Diagnostic only: a broken process query must never mask the restart
        verdict, so its failure is returned (and named in the error) instead of
        raised. ``processes is None`` means unprobeable, ``[]`` means nobody.
        """
        try:
            return self._gpu_processes_probe(), None
        except Exception as exc:  # noqa: BLE001 - diagnostics, not a decision
            return None, f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _describe_holders(
        processes: list[dict[str, Any]] | None, error: str | None
    ) -> tuple[str, bool]:
        """Describe the VRAM holders and whether one of them is this process."""
        if processes is None:
            detail = "nvidia-smi compute-apps unavailable"
            return (f"{detail} ({error})" if error else detail), False
        if not processes:
            return "no process reported by nvidia-smi (driver-internal allocation)", False
        me = os.getpid()
        ours = False
        parts: list[str] = []
        for proc in processes:
            pid = proc.get("pid")
            name = proc.get("process_name") or "?"
            used = proc.get("used_mib")
            size = f"{used:.0f} MiB" if used is not None else "bytes unknown"
            mine = pid == me
            ours = ours or mine
            parts.append(f"pid {pid} ({name}, {size}{', this process' if mine else ''})")
        return "; ".join(parts), ours

    def _record_vram_residual(self, window: PhaseWindow) -> None:
        """Compare post-body free VRAM with the pre-window baseline.

        Records baseline/after/residual on the window; never raises (it runs in
        the finally that must still reach the restart). When the residual
        exceeds the tolerance, the holder is probed and named and one line goes
        to the run log: a live CUDA context or ONNX session cannot be waited
        out, so the operator must see who holds it.
        """
        window.vram_residual_tolerance_gib = self.vram_residual_tolerance_gib
        try:
            after = self._free_vram_gib()
        except Exception as exc:  # noqa: BLE001 - never mask the phase/body error
            # A broken probe is a hard error for a VRAM verdict (invariant 11),
            # but this is diagnostics in a finally: the restart path re-probes
            # and raises there. Record it instead of replacing the body error.
            LOGGER.warning("residual VRAM probe failed: %s: %s", type(exc).__name__, exc)
            return
        window.vram_after_gib = after
        if window.vram_baseline_gib is None or after is None:
            return
        residual = max(0.0, window.vram_baseline_gib - after)
        window.vram_residual_gib = residual
        if residual <= self.vram_residual_tolerance_gib:
            return
        processes, error = self._gpu_holders()
        holder, ours = self._describe_holders(processes, error)
        window.vram_residual_holder = holder
        window.vram_residual_ours = ours
        line = (
            f"[gpu] residual VRAM after the CUDA window: {residual:.2f} GiB above the "
            f"{window.vram_baseline_gib:.2f} GiB baseline (tolerance "
            f"{self.vram_residual_tolerance_gib:.2f} GiB) held by {holder}"
        )
        try:
            self.line_sink(line)
        except Exception:  # noqa: BLE001 - logging must not skip the restart
            LOGGER.debug("residual VRAM line could not be delivered")

    def _residual_detail(self, window: PhaseWindow) -> str | None:
        """One actionable sentence for a residual over tolerance, else None."""
        residual = window.vram_residual_gib
        if residual is None or residual <= self.vram_residual_tolerance_gib:
            return None
        parts = [
            f"pre-window baseline {window.vram_baseline_gib:.2f} GiB",
            f"now {window.vram_after_gib:.2f} GiB",
            f"residual {residual:.2f} GiB > tolerance {self.vram_residual_tolerance_gib:.2f} GiB",
        ]
        if window.vram_residual_holder:
            parts.append(f"held by {window.vram_residual_holder}")
        if window.vram_residual_ours:
            parts.append(
                "the holder is this process: a CUDA context/ONNX session in the "
                "long-lived parent cannot be released by empty_cache - move the "
                "CUDA work into the conversion child"
            )
        return "; ".join(parts)

    def _free_vram_gib(self) -> float | None:
        """Free VRAM (GiB) via the injected probe; None when unprobeable.

        A probe that *raises* is a broken probe, not an unprobeable card: the
        exception propagates (invariant 11) instead of being read as "no GPU".
        """
        memory = self._gpu_memory_probe()
        if not memory:
            return None
        free = memory.get("vram_free_mib")
        return float(free) / 1024.0 if free is not None else None

    def _used_vram_mib(self) -> float | None:
        """Used VRAM (MiB) via the injected probe; None when unprobeable."""
        memory = self._gpu_memory_probe()
        if not memory:
            return None
        used = memory.get("vram_used_mib")
        if isinstance(used, bool) or not isinstance(used, (int, float)):
            return None
        return float(used)

    @contextlib.contextmanager
    def _conversion_vram_sampler(self, window: PhaseWindow) -> Iterator[None]:
        """Sample used VRAM while a conversion child runs; record the peak.

        Enter/exit samples bracket the child and a sampler thread reads
        every ``vram_sample_interval_s`` in between, so a mid-window spike
        is measured, not guessed from stage-level samples. The peak folds
        into ``window.vram_conversion_peak_mib`` (max across children in
        the window). Sampling is diagnostics: a probe failure is logged
        and counted as no sample, never allowed to kill the child work.
        """
        state: dict[str, Any] = {"peak": None, "samples": 0, "error": None}
        lock = threading.Lock()

        def record() -> None:
            try:
                used = self._used_vram_mib()
            except Exception as exc:  # noqa: BLE001 - diagnostics, not a decision
                with lock:
                    if state["error"] is None:
                        state["error"] = f"{type(exc).__name__}: {exc}"
                return
            if used is None:
                return
            with lock:
                state["samples"] += 1
                if state["peak"] is None or used > state["peak"]:
                    state["peak"] = used

        record()  # enter sample
        if state["peak"] is not None:
            window.vram_used_at_child_start_mib = state["peak"]
        stop = threading.Event()

        def loop() -> None:
            while not stop.wait(self.vram_sample_interval_s):
                record()

        thread = threading.Thread(target=loop, name="conversion-vram-sampler", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            record()  # exit sample, before the thread is joined
            thread.join(timeout=max(1.0, 2 * self.vram_sample_interval_s))
            if state["error"] is not None:
                LOGGER.warning("conversion VRAM sampling failed: %s", state["error"])
            if state["peak"] is not None:
                previous = window.vram_conversion_peak_mib
                window.vram_conversion_peak_mib = (
                    state["peak"] if previous is None else max(previous, state["peak"])
                )
            window.vram_conversion_samples += int(state["samples"])

    def _await_vram(self, required: float) -> tuple[float, float | None]:
        """Bounded wait until ``required`` GiB are free; returns (waited, free).

        Polls the injected probe (nvidia-smi in production) at most
        ``restart_grace_s / restart_probe_interval_s`` times. An unprobeable
        card returns at once: the caller decides what that means (advisory for
        a restart, a hard error for a CUDA window). Never unbounded: a card
        that never frees costs exactly one configured grace.
        """
        free = self._free_vram_gib()
        if free is None or free >= required:
            return 0.0, free
        interval = self.restart_probe_interval_s
        polls = max(1, math.ceil(self.restart_grace_s / interval))
        waited = 0.0
        for _ in range(polls):
            step = min(interval, self.restart_grace_s - waited)
            if step <= 0:
                break
            self._sleep(step)
            waited += step
            free = self._free_vram_gib()
            if free is None or free >= required:
                break
        return waited, free

    def _await_server_vram(self) -> tuple[float, str | None]:
        """Bounded grace wait for the text model's own VRAM requirement.

        Docling's CUDA context may still own VRAM a few seconds after the
        window closes; starting llama-server then fails with cudaMalloc OOM.
        Poll the injected probe at most ``restart_grace_s /
        restart_probe_interval_s`` times. An unprobeable card is advisory — it
        never blocks the start; the readiness poll still decides the outcome.
        Returns ``(seconds_waited, reason)``.
        """
        required = max(self.min_free_vram_gib, self.server_min_free_vram_gib)
        waited, free = self._await_vram(required)
        if waited == 0.0:
            # Nothing waited: no grace event to report (same as before).
            return 0.0, None
        detail = (
            f"{free:.2f}/{required:.2f}GiB after {waited:g}s"
            if free is not None
            else f"unprobeable after {waited:g}s"
        )
        return waited, f"post_cuda_vram_grace({detail})"

    # ------------------------------------------------------------------ public
    @property
    def has_control(self) -> bool:
        return self.controller is not None

    def resolve_device(
        self, requested: str | None = None, *, free_gib: float | None = None
    ) -> tuple[str, str | None]:
        """Pre-flight device resolution (no server interaction).

        Returns ``(device, reason)`` for a request that can run: an explicit
        ``cpu`` is always honoured (reason ``None``). ``auto`` resolves to cuda
        only when a controller exists and the GPU probe sees enough free VRAM;
        otherwise it raises with the measured reason. A ``cuda`` request without
        a controller raises too: there is no CPU/degraded alternative
        (invariant 11), and an assert is not a failure mode.

        ``free_gib`` is an override for callers that probed themselves; the
        manager does **not** probe before stopping the server — with a resident
        26B the card always looks starved, and the stop is what frees it.
        """
        value = str(requested or self.device).strip().lower()
        base = value.split(":", 1)[0]
        if base == "cpu":
            return "cpu", None
        if self.controller is None:
            raise ServerControlError(
                f"device {value!r} needs a server controller, but none is configured: "
                "set acquire.yaml:batch.server_script (or pass a controller). The "
                "CPU/degraded phase mode was removed (invariant 11)."
            )
        if base == "auto":
            free = self._free_vram_gib() if free_gib is None else free_gib
            if free is None:
                raise ServerControlError(
                    "device 'auto' cannot be resolved: the GPU memory probe is "
                    "unavailable (nvidia-smi absent); request --device cuda explicitly "
                    "or fix the probe"
                )
            if free < self.min_free_vram_gib:
                raise ServerControlError(
                    f"device 'auto' cannot be resolved: only {free:.2f} GiB VRAM free, "
                    f"below the {self.min_free_vram_gib:.2f} GiB converter floor"
                )
            return "cuda", None
        # cuda / cuda:N — the VRAM verdict is taken after the stop instead.
        if free_gib is not None and free_gib < self.min_free_vram_gib:
            raise ServerControlError(
                f"device {value!r} needs {self.min_free_vram_gib:.2f} GiB free VRAM, "
                f"only {free_gib:.2f} GiB available"
            )
        return value, None

    @contextlib.contextmanager
    def acquire_phase(
        self,
        *,
        device: str | None = None,
        stage: str = "acquire",
        stop_event: threading.Event | None = None,
    ) -> Iterator[PhaseWindow]:
        """One automatic acquisition window: stop server → pin devices → yield
        → restart + wait_ready (try/finally).

        Raises ``ServerControlError`` when the requested device cannot run on
        the GPU (no controller, unprobeable card, not enough VRAM even after
        the stop) instead of degrading to CPU (invariant 11). Every exit path
        is safe: the env pin is always restored, and a restart failure is
        re-raised (as ``ServerControlError``) only when the body itself was not
        already failing.
        """
        requested = str(device or self.device).strip().lower()
        sink = _active_sink()
        if sink is not None:
            phase_cm = sink.phase(stage, "acquire_window", device=requested, control=None)
        else:
            phase_cm = _null_phase()
        with phase_cm as rec:
            window = self._enter_window(requested, rec)
            restore = pin_device_env(window.device)
            body_error: BaseException | None = None
            try:
                if window.device.startswith("cuda"):
                    # The guard is entered only after the stop + free-VRAM
                    # verdict: real CUDA context creation (Docling, RapidOCR)
                    # refuses to run outside it.
                    with cuda_window(stage):
                        yield window
                else:
                    yield window
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                # Release this process's cached CUDA blocks before the restart
                # probe; otherwise Docling's ~3 GiB makes the LLM allocation OOM.
                self._release_gpu_cache()
                # Record what the window failed to hand back (baseline vs now,
                # plus the holder) before the restart decides what to do.
                self._record_vram_residual(window)
                self._exit_window(window, restore, stop_event, body_error, rec)

    @contextlib.contextmanager
    def conversion_child(self, window: PhaseWindow, *, context: str) -> Iterator[None]:
        """Run a CUDA conversion child only while this window provably owns the card.

        The window already stopped the text model and verified the card before
        yielding, but the child is the point of no return: it builds a real CUDA
        context and cannot share the one GPU with a resident 26B. So the two
        residency facts are re-checked immediately before it starts:

        * the managed text model server has no live process (its pid file is
          gone - the same process fact the controller stops, not a flag);
        * ``nvidia-smi`` reports at least the converter floor free.

        When either fails the child is **never started**: the error names the
        measured free VRAM and the holder (pid/process/bytes) so the operator
        can free the card, and the window's own finally still restarts the
        server. ``child_start``/``child_end`` (with the free VRAM at start and
        the child's duration) land on the window timeline, so an overlap with a
        restart or a slot change is provable from the run summary.
        """
        if not cuda_window_active():
            raise ServerControlError(
                f"{context}: the conversion child is CUDA work and runs only "
                "inside a phase window (the text model server stopped and the "
                "card verified free)"
            )
        pid = self._server_pid_probe()
        if pid is not None:
            raise ServerControlError(
                f"{context}: refusing to start the conversion child while the "
                f"text model server (pid {pid}) is resident; the server must "
                "stay stopped for the whole CUDA window (invariant 11)"
            )
        free = self._free_vram_gib()
        if free is None:
            raise ServerControlError(
                f"{context}: refusing to start the conversion child: free VRAM "
                "could not be measured (nvidia-smi returned no reading); a card "
                "we cannot measure is not a card we can budget (invariant 11)"
            )
        if free < self.min_free_vram_gib:
            processes, error = self._gpu_holders()
            holder, _ours = self._describe_holders(processes, error)
            residual_detail = ""
            if window.vram_baseline_gib is not None:
                residual = max(0.0, window.vram_baseline_gib - free)
                if residual > self.vram_residual_tolerance_gib:
                    residual_detail = (
                        f"; residual {residual:.2f} GiB above the "
                        f"{window.vram_baseline_gib:.2f} GiB pre-window baseline"
                    )
            raise ServerControlError(
                f"{context}: refusing to start the conversion child: "
                f"{free:.2f} GiB free < converter floor "
                f"{self.min_free_vram_gib:.2f} GiB, held by {holder}{residual_detail}"
            )
        window.vram_at_child_start_gib = free
        self._mark(window, "child_start", vram_free_gib=_rounded(free), context=context)
        started = time.perf_counter()
        try:
            # Window-scoped VRAM sampling: enter/exit samples plus periodic
            # reads while the child runs, so the window self-reports its
            # conversion peak instead of the stage sampler guessing later.
            with self._conversion_vram_sampler(window):
                yield
        finally:
            window.child_seconds = time.perf_counter() - started
            self._mark(
                window,
                "child_end",
                child_seconds=round(window.child_seconds, 3),
                vram_conversion_peak_mib=(
                    None
                    if window.vram_conversion_peak_mib is None
                    else round(window.vram_conversion_peak_mib, 3)
                ),
                vram_conversion_samples=window.vram_conversion_samples,
            )

    @contextlib.contextmanager
    def serve_phase(self, *, stage: str = "gapfill") -> Iterator[PhaseWindow]:
        """Ensure the text model server is up for an LLM phase, then stop it.

        The inverse of :meth:`acquire_phase`: an LLM-only stage needs the
        server serving for the body, not the card free for a CUDA window. It
        drives the same controller (``scripts/serve_local.sh``): ``start``
        (idempotent on a healthy server) then ``wait_ready``. The server is
        always stopped on the way out, so a standalone run leaves the machine
        clean. A start or readiness failure stops the half-started server and
        propagates the real error (invariant 11: never a degraded body).
        """
        controller = self.controller
        if controller is None:
            raise ServerControlError(
                "the text model server is needed but no controller is configured: "
                "set acquire.yaml:batch.server_script (or pass a controller)"
            )
        sink = _active_sink()
        if sink is not None:
            phase_cm = sink.phase(stage, "model_server", device="cuda", control=None)
        else:
            phase_cm = _null_phase()
        with phase_cm as rec:
            window = PhaseWindow(requested="server", device="cuda")
            window.control = SCRIPTED
            try:
                started = time.perf_counter()
                controller.start()
                window.start_s = time.perf_counter() - started
                started = time.perf_counter()
                controller.wait_ready(self.poll_timeout_s)
                window.wait_ready_s = time.perf_counter() - started
                window.ready = True
            except BaseException as exc:
                window.error = f"{type(exc).__name__}: {exc}"
                rec.update(window.as_dict())
                # Leave the box safe: a half-started server must not survive.
                try:
                    controller.stop()
                except Exception as stop_exc:  # noqa: BLE001 - cleanup is recorded
                    LOGGER.warning(
                        "server stop after a failed start failed: %s: %s",
                        type(stop_exc).__name__,
                        stop_exc,
                    )
                raise
            rec.update(window.as_dict())
            body_error: BaseException | None = None
            try:
                yield window
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                try:
                    started = time.perf_counter()
                    controller.stop()
                    window.stop_s = time.perf_counter() - started
                    window.stopped_server = True
                except Exception as stop_exc:  # noqa: BLE001 - cleanup is recorded
                    window.error = f"{type(stop_exc).__name__}: {stop_exc}"
                    LOGGER.warning("server stop after the LLM phase failed: %s", stop_exc)
                    if body_error is None:
                        raise
                finally:
                    rec.update(window.as_dict())

    # ----------------------------------------------------------------- windows
    def _enter_window(self, requested: str, rec: dict[str, Any]) -> PhaseWindow:
        resolved, reason = self.resolve_device(requested)
        if resolved.startswith("cuda") and cuda_window_active():
            # Nesting would restart the server on the inner exit while the
            # outer window still needs it stopped (and the guard would then
            # allow CUDA beside a resident server). One window at a time.
            raise ServerControlError(
                "a CUDA phase window is already active in this process/thread: "
                "nesting a second window would restart the text model while the "
                "outer window still requires it stopped"
            )
        window = PhaseWindow(requested=requested, device=resolved, reason=reason)
        if resolved == "cpu":
            # Only an explicit ``cpu`` request lands here: resolve_device
            # raises for every cuda/auto request that cannot run on the GPU.
            window.control = "none"
            rec.update(window.as_dict())
            return window
        controller = self.controller
        if controller is None:  # resolve_device guarantees this; never assert
            raise ServerControlError(
                f"device {resolved!r} needs a server controller, but none is configured"
            )
        started = time.perf_counter()
        controller.stop()
        window.stop_s = time.perf_counter() - started
        window.stopped_server = True
        window.control = SCRIPTED
        self._mark(window, "server_stopped", stop_s=round(window.stop_s, 3))
        # The stop was the whole point: wait (bounded) for the released VRAM,
        # then probe. With a resident 26B the card always looks starved before
        # the stop; after it, the driver may still be draining the process, so
        # an immediate probe can read a transient sliver (0.48 GiB measured)
        # and hard-fail a document that a few seconds of wait would have let
        # run. A card that is still starved after the grace is a hard failure
        # (invariant 11) instead of OOM-ing the converter - and never a CPU
        # body. The caller may shrink the batch and retry (InsufficientVramError).
        # An UNPROBEABLE card is a failure too: without nvidia-smi there is no
        # proof the server released its 14.8 GiB, and starting a CUDA context
        # on faith is exactly how the host OOM happened (invariant 11: a card
        # we cannot measure is not a card we can budget).
        waited, free = self._await_vram(self.min_free_vram_gib)
        window.vram_wait_s = waited
        if free is None:
            window.error = (
                "gpu_memory_unmeasurable: the GPU memory probe (nvidia-smi) "
                f"returned no reading after stopping the server and waiting {waited:g}s; "
                "cannot prove the text model released its VRAM before in-process "
                "CUDA work; the model server was left stopped"
            )
            window.reason = window.error
            rec.update(window.as_dict())
            raise InsufficientVramError(
                window.error,
                free_gib=None,
                required_gib=self.min_free_vram_gib,
                waited_s=waited,
            )
        if free < self.min_free_vram_gib:
            window.error = (
                f"insufficient_gpu_memory: {free:.2f} GiB free after stopping the "
                f"server and waiting {waited:g}s, below the "
                f"{self.min_free_vram_gib:.2f} GiB converter floor; "
                "the model server was left stopped"
            )
            window.reason = window.error
            rec.update(window.as_dict())
            raise InsufficientVramError(
                window.error,
                free_gib=free,
                required_gib=self.min_free_vram_gib,
                waited_s=waited,
            )
        # The pre-window baseline for the residual contract: the card's free
        # VRAM after the stop, before this window does any CUDA work. Whatever
        # the body takes must be handed back by the time it ends.
        window.vram_baseline_gib = free
        self._mark(
            window,
            "vram_verified",
            vram_free_gib=_rounded(free),
            required_gib=self.min_free_vram_gib,
        )
        rec.update(window.as_dict())
        return window

    def _exit_window(
        self,
        window: PhaseWindow,
        restore: Any,
        stop_event: threading.Event | None,
        body_error: BaseException | None,
        rec: dict[str, Any],
    ) -> None:
        restore()
        interrupted = stop_event is not None and stop_event.is_set()
        restart = (
            window.stopped_server and window.restart and not interrupted and body_error is None
        )
        if restart:
            self._restart(window, body_error, rec=rec)
        elif window.stopped_server and (interrupted or body_error is None):
            # Interrupted, or a caller-set restart=False: leave it stopped, but
            # make "stopped" explicit (the controller ops are idempotent).
            try:
                self.controller.stop()  # type: ignore[union-attr]
            except Exception as exc:  # noqa: BLE001 - cleanup: record, never mask the phase error
                LOGGER.warning(
                    "server stop during phase cleanup failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        rec.update(window.as_dict())

    def _restart(
        self,
        window: PhaseWindow,
        body_error: BaseException | None,
        *,
        rec: dict[str, Any] | None = None,
    ) -> None:
        """Restart the server with a bounded post-CUDA VRAM grace + retry.

        One attempt = retry the cache release → wait (bounded) for the text
        model's VRAM → ``start()`` → ``wait_ready(timeout)``. A failed attempt
        stops the half-started server (the controller ops are idempotent), waits
        a short bounded delay and retries, up to ``restart_attempts``. The final
        failure still raises ``ServerControlError`` and leaves no server
        running. Every short-VRAM error carries the measured residual against
        the pre-window baseline and the named holder (pid/process/bytes), so a
        context that cannot be released is actionable instead of a bare
        number. Attempts, waits and delays land on the window and on the
        compute-metrics sink.
        """
        controller = self.controller
        if controller is None:
            raise ServerControlError("cannot restart the model server: no controller is configured")
        attempts = self.restart_attempts
        last_exc: Exception | None = None
        stage = str((rec or {}).get("stage") or "acquire")
        for attempt in range(1, attempts + 1):
            try:
                # Retry the release inside the retry loop: objects collected
                # between attempts can return their allocator blocks; a live
                # context cannot, which is why the holder is named below.
                self._release_gpu_cache()
                grace, vram_reason = self._await_server_vram()
                window.restart_wait_s += grace
                if vram_reason:
                    window.restart_reason = vram_reason
                free = self._free_vram_gib()
                # Only the text-model floor matters here: the converter floor
                # was already checked when the window opened.
                required = self.server_min_free_vram_gib
                residual = self._residual_detail(window)
                if free is not None and free < required:
                    # Never start into a known OOM: fail fast with the measured
                    # number and the residual holder instead of burning a 600s
                    # readiness timeout. The floor is never lowered.
                    detail = f" (attempt {attempt}/{attempts})"
                    if residual:
                        detail += f"; {residual}"
                    else:
                        # No baseline delta to blame (the holder may predate
                        # the window): still name who has the card.
                        processes, error = self._gpu_holders()
                        holder, _ = self._describe_holders(processes, error)
                        detail += f"; GPU memory holders: {holder}"
                    raise ServerControlError(
                        f"insufficient free VRAM for the text model: "
                        f"{free:.2f}/{required:.2f} GiB after the post-CUDA grace{detail}"
                    )
                if residual and window.vram_residual_ours:
                    # The card may fit the model, but a CUDA context owned by
                    # this long-lived parent is a leak that will keep growing
                    # across windows: fail with the named holder, never
                    # restart around it.
                    raise ServerControlError(
                        f"VRAM did not return to its pre-window baseline after the "
                        f"CUDA window: {residual}"
                    )
                started = time.perf_counter()
                free_before_start = self._free_vram_gib()
                self._mark(
                    window,
                    "server_restart",
                    attempt=attempt,
                    vram_free_gib=_rounded(free_before_start),
                )
                controller.start()
                window.start_s = time.perf_counter() - started
                if self.on_restarted is not None:
                    self.on_restarted(window)
                started = time.perf_counter()
                controller.wait_ready(self.poll_timeout_s)
                window.wait_ready_s = time.perf_counter() - started
                window.ready = True
                window.restart_attempts = attempt
                self._mark(
                    window,
                    "server_ready",
                    attempt=attempt,
                    wait_ready_s=round(window.wait_ready_s, 3),
                )
                self._emit_restart_metric(window, stage=stage, ok=True)
                return
            except Exception as exc:
                last_exc = exc
                window.ready = False
                window.error = str(exc)
                window.restart_attempts = attempt
                window.restart_reason = f"attempt {attempt}/{attempts}: {type(exc).__name__}: {exc}"
                self._mark(
                    window,
                    "restart_failed",
                    attempt=attempt,
                    reason=f"{type(exc).__name__}: {exc}"[:300],
                )
                # Leave the box safe: a half-started server must not survive a
                # failed attempt (or the final, propagated failure).
                try:
                    controller.stop()
                except Exception as stop_exc:  # noqa: BLE001 - cleanup is recorded
                    LOGGER.warning(
                        "server stop after a failed restart attempt failed: %s: %s",
                        type(stop_exc).__name__,
                        stop_exc,
                    )
                if attempt < attempts:
                    self._sleep(self.restart_retry_delay_s)
                    window.restart_delay_s += self.restart_retry_delay_s
        self._emit_restart_metric(window, stage=stage, ok=False)
        if body_error is None:
            if isinstance(last_exc, ServerControlError):
                raise last_exc
            raise ServerControlError(
                f"server restart failed after {attempts} attempts: {last_exc}"
            ) from last_exc

    @staticmethod
    def _emit_restart_metric(window: PhaseWindow, *, stage: str, ok: bool) -> None:
        """Record retry attempts/delays on the active metrics sink, if any.

        Only counts, seconds and a failure reason — never a URL or document
        content. A steady single-attempt restart emits nothing.
        """
        if (
            window.restart_attempts <= 1
            and not window.restart_wait_s
            and not window.restart_delay_s
        ):
            return
        from fmd.obs.metrics import emit

        emit(
            stage=stage,
            phase="gpu_restart_retry",
            device=window.device,
            status="ok" if ok else "error",
            reason=window.restart_reason,
            restart_attempts=window.restart_attempts,
            restart_wait_s=round(window.restart_wait_s, 3),
            restart_delay_s=round(window.restart_delay_s, 3),
        )


def _active_sink() -> Any:
    """The active compute-metrics sink (no-op recording when none is active)."""
    from fmd.obs.metrics import active

    return active()


def _stderr_line(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


__all__ = [
    "CUDA_OUTSIDE_WINDOW",
    "CUDA_WINDOW_ENV",
    "DEFAULT_MIN_FREE_VRAM_GIB",
    "DEFAULT_RESIDUAL_TOLERANCE_GIB",
    "DEFAULT_RESTART_ATTEMPTS",
    "DEFAULT_RESTART_GRACE_S",
    "DEFAULT_RESTART_PROBE_INTERVAL_S",
    "DEFAULT_RESTART_RETRY_DELAY_S",
    "DEFAULT_SERVER_MIN_FREE_VRAM_GIB",
    "DEVICE_ENV",
    "HOST_MEMORY_SHORT_REASONS",
    "InsufficientVramError",
    "OCR_DEVICE_ENV",
    "PhaseWindow",
    "ResourcePhaseManager",
    "SCRIPTED",
    "ScriptServerController",
    "ServerControlError",
    "ServerController",
    "VRAM_SHORT_REASONS",
    "cuda_window",
    "cuda_window_active",
    "is_host_memory_short_reason",
    "is_resource_short_reason",
    "is_vram_short_reason",
    "local_base_url",
    "local_serve_phase",
    "pin_device_env",
    "reject_server_control_off",
    "require_cuda_window",
    "resolve_controller",
    "resolve_script",
    "text_model_server_pid",
]
