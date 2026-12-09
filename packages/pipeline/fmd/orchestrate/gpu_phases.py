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

Degradation contract: a run never fails purely for missing GPU control. No
controller (``FMD_SERVER_CONTROL=off`` or no server script) or a starved card
(nvidia-smi probe below ``min_free_vram_gib`` even after the stop) resolves the
phase to CPU with an explicit recorded reason — matching the batched runner's
historical degraded mode. The VRAM verdict is taken **after** the stop: with a
resident 26B the card always looks starved, and the stop is exactly what frees
it.

Restart contract (2026-11-29): Docling's CUDA context can keep holding VRAM for
a few seconds after the window closes. llama-server's 26B at 64k needs ~13 GiB
for its CUDA buffer and exits with ``cudaMalloc failed: out of memory`` if
started inside that grace, even though nvidia-smi reports it free moments
later. Every restart therefore waits (bounded) for enough free VRAM before
``start()``, polls readiness after it, and on a failed readiness check stops
the half-started server and retries — autonomously, with the attempts and
delays recorded as compute metrics. A final failure is still an honest
``ServerControlError`` with no server left running.

Server control stays injected: any object with ``stop()``/``start()``
/``wait_ready(timeout_s)`` works; :class:`ScriptServerController` shells out to
``scripts/serve_local.sh``. This module reuses those controllers — there is no
second lifecycle implementation.
"""

from __future__ import annotations

import contextlib
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from fmd.obs.metrics import query_gpu_memory

#: Forces degraded mode for one run (no server control, no GPU batch window).
SERVER_CONTROL_OFF = "off"
DEGRADED = "degraded"
SCRIPTED = "scripted"

#: GPU residency across an acquisition window (acquire.yaml:batch.residency).
#: ``phased`` time-shares the card: stop the text model, convert, restart.
#: ``co_resident`` keeps the text model resident and converts beside it.
PHASED = "phased"
CO_RESIDENT = "co_resident"
RESIDENCY_MODES = (PHASED, CO_RESIDENT)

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


class ServerControlError(RuntimeError):
    """A stop/start/readiness operation failed; the phase aborts, server stopped."""


class ServerController(Protocol):
    """The seam the phase manager drives. Tests inject a fake.

    ``stop``/``start`` are "ensure" operations: calling them twice in a row is
    legal. ``wait_ready`` polls until the server answers ``/health`` or raises
    :class:`ServerControlError` after ``timeout_s``.
    """

    def stop(self) -> None: ...

    def start(self) -> None: ...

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
    def _run(self, action: str) -> None:
        if not self.script.is_file():
            raise ServerControlError(
                f"server script {str(self.script)!r} does not exist; set "
                "acquire.yaml:batch.server_script or run with FMD_SERVER_CONTROL=off "
                "for degraded CPU mode"
            )
        try:
            result = subprocess.run(
                [str(self.script), action],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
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

    def start(self) -> None:
        self._run("start")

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
                    pid = int(self.pid_file.read_text().strip())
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
                except ValueError:
                    pass
            time.sleep(self.poll_interval_s)
        raise ServerControlError(
            f"server not ready after {timeout_s:g}s at {self.health_url}"
            + (f" (last: {last_error})" if last_error else "")
        )


class NullServerController:
    """Degraded-mode controller: server control is explicitly off."""

    def stop(self) -> None:
        return None

    def start(self) -> None:
        return None

    def wait_ready(self, timeout_s: float) -> None:
        return None


def control_off() -> bool:
    """Is server control explicitly disabled for this process?"""
    return os.environ.get("FMD_SERVER_CONTROL", "").strip().lower() == SERVER_CONTROL_OFF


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
    control: str = "none"  # scripted | degraded | none
    reason: str | None = None
    degraded: bool = False
    stopped_server: bool = False
    restart: bool = True
    ready: bool | None = None
    #: GPU residency this window ran under (``phased`` | ``co_resident``).
    residency: str = PHASED
    stop_s: float | None = None
    start_s: float | None = None
    wait_ready_s: float | None = None
    error: str | None = None
    # Post-CUDA restart telemetry: attempts used, VRAM grace waited, retry
    # delays waited, and the last reason (no document text ever goes here).
    restart_attempts: int = 0
    restart_wait_s: float = 0.0
    restart_delay_s: float = 0.0
    restart_reason: str | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "device": self.device,
            "control": self.control,
            "reason": self.reason,
            "degraded": self.degraded,
            "stopped_server": self.stopped_server,
            "restart": self.restart,
            "ready": self.ready,
            "residency": self.residency,
            "stop_s": self.stop_s,
            "start_s": self.start_s,
            "wait_ready_s": self.wait_ready_s,
            "error": self.error,
            "restart_attempts": self.restart_attempts,
            "restart_wait_s": self.restart_wait_s,
            "restart_delay_s": self.restart_delay_s,
            "restart_reason": self.restart_reason,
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

    ``FMD_SERVER_CONTROL=off`` (the operator's switch) wins over everything and
    yields ``None`` — degraded mode, the one legitimate CPU opt-in. A *configured*
    script that cannot be resolved to a file is a visible failure
    (``ServerControlError``, invariant 11): the GPU path must never silently
    degrade to CPU because a script went missing. No script configured at all
    (unset/empty, and no registry value) yields ``None`` — a legitimate
    CPU-only configuration with nothing to drive.
    """
    if control_off():
        return None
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
            "acquire.yaml:batch.server_script or run with FMD_SERVER_CONTROL=off "
            "for degraded CPU mode"
        )
    return ScriptServerController(script, base_url=local_base_url(registry))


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
        sleep_fn: Any | None = None,
        residency: str | None = None,
    ) -> None:
        self.controller = resolve_controller(
            controller=controller, server_script=server_script, registry=registry
        )
        self.device = device
        self.poll_timeout_s = float(poll_timeout_s)
        self.keep_server = bool(keep_server)
        self.line_sink = line_sink or _stderr_line
        self._gpu_memory_probe = gpu_memory_probe or query_gpu_memory
        self.min_free_vram_gib = (
            float(min_free_vram_gib)
            if min_free_vram_gib is not None
            else self._configured_min_vram(registry)
        )
        # Restart policy is registry-driven (acquire.yaml:batch) with safe
        # constants when no registry is supplied; ``sleep_fn`` is the test seam
        # that makes the bounded waits deterministic (no real sleeping).
        batch = self._configured_batch(registry)
        # Residency: explicit wins, then acquire.yaml batch.residency, then the
        # pre-existing phased behaviour (the default until co-residency is
        # measured on the GPU).
        raw_residency = residency if residency is not None else getattr(batch, "residency", PHASED)
        self.residency = str(raw_residency or PHASED).strip().lower()
        if self.residency not in RESIDENCY_MODES:
            raise ValueError(
                f"unknown residency {raw_residency!r}: expected one of {', '.join(RESIDENCY_MODES)}"
            )
        self.server_min_free_vram_gib = self._positive(
            server_min_free_vram_gib,
            batch,
            "server_min_free_vram_gib",
            DEFAULT_SERVER_MIN_FREE_VRAM_GIB,
        )
        self.restart_attempts = max(
            1,
            int(
                self._positive(
                    restart_attempts, batch, "restart_attempts", DEFAULT_RESTART_ATTEMPTS
                )
            ),
        )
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
        self._sleep = sleep_fn or time.sleep
        self.on_restarted = on_restarted

    # ------------------------------------------------------------------ probes
    @staticmethod
    def _configured_batch(registry: Any) -> Any | None:
        """The batch config block, when a registry is available."""
        return getattr(getattr(registry, "acquire", None), "batch", None)

    @staticmethod
    def _positive(explicit: Any, batch: Any, key: str, default: float) -> float:
        raw = explicit if explicit is not None else getattr(batch, key, None)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return default
        return value if value > 0 else default

    @staticmethod
    def _nonnegative(explicit: Any, batch: Any, key: str, default: float) -> float:
        raw = explicit if explicit is not None else getattr(batch, key, None)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return default
        return value if value >= 0 else default

    @staticmethod
    def _configured_min_vram(registry: Any) -> float:
        """T1's own CUDA floor from the registry, when one is configured."""
        backends = getattr(getattr(registry, "acquire", None), "backends", None) or {}
        spec = backends.get("T1")
        raw = getattr(spec, "min_free_vram_gib", None)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return DEFAULT_MIN_FREE_VRAM_GIB
        return value if value > 0 else DEFAULT_MIN_FREE_VRAM_GIB

    @staticmethod
    def _release_gpu_cache() -> None:
        """Drop Docling/PyTorch's cached CUDA blocks held in THIS process.

        Best-effort only, and a no-op for the phased ``fmd acquire --device
        cuda`` path: there the conversion runs in a child process whose CUDA
        context dies on exit, before this window closes and the LLM restarts.
        Emptying the allocator is not enough on its own — a live context keeps
        ~2.2 GiB that makes the 26B + 64k KV restart OOM. This method remains
        for the in-process (batched/unphased) paths and is harmless here.
        """
        try:
            import gc

            gc.collect()
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

    def _free_vram_gib(self) -> float | None:
        """Free VRAM (GiB) via the injected probe; None when unprobeable."""
        try:
            memory = self._gpu_memory_probe()
        except Exception:
            return None
        if not memory:
            return None
        free = memory.get("vram_free_mib")
        return float(free) / 1024.0 if free is not None else None

    def _await_server_vram(self) -> tuple[float, str | None]:
        """Bounded grace wait for the text model's own VRAM requirement.

        Docling's CUDA context may still own VRAM a few seconds after the
        window closes; starting llama-server then fails with cudaMalloc OOM.
        Poll the injected probe (nvidia-smi in production) at most
        ``restart_grace_s / restart_probe_interval_s`` times. An unprobeable
        card is advisory — it never blocks the start; the readiness poll still
        decides the outcome. Returns ``(seconds_waited, reason)``.
        """
        required = max(self.min_free_vram_gib, self.server_min_free_vram_gib)
        free = self._free_vram_gib()
        if free is None or free >= required:
            return 0.0, None
        interval = self.restart_probe_interval_s
        polls = max(1, math.ceil(self.restart_grace_s / interval)) if interval > 0 else 1
        waited = 0.0
        for _ in range(polls):
            step = min(interval, self.restart_grace_s - waited) if interval > 0 else 0.0
            if step <= 0:
                break
            self._sleep(step)
            waited += step
            free = self._free_vram_gib()
            if free is None or free >= required:
                break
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

        Returns ``(device, reason)``. ``auto`` becomes cuda only when the GPU
        probe can see a card with enough free VRAM; anything else degrades to
        cpu with the reason recorded. A cuda request without a controller is a
        degradation (``no_server_control``), matching the historical
        run-level fallback.

        ``free_gib`` is an override for callers that probed themselves; the
        manager does **not** probe before stopping the server — with a resident
        26B the card always looks starved, and the stop is what frees it.
        """
        value = str(requested or self.device).strip().lower()
        base = value.split(":", 1)[0]
        if base == "cpu":
            return "cpu", None
        if base == "auto":
            free = self._free_vram_gib() if free_gib is None else free_gib
            if free is None:
                return "cpu", "auto:gpu_unprobeable (nvidia-smi absent)"
            if free < self.min_free_vram_gib:
                return "cpu", f"auto:insufficient_gpu_memory({free:.2f}GiB free)"
            return "cuda", None
        # cuda / cuda:N — the VRAM verdict is taken after the stop instead.
        if self.controller is None:
            return "cpu", "no_server_control"
        if free_gib is not None and free_gib < self.min_free_vram_gib:
            return "cpu", f"insufficient_gpu_memory({free_gib:.2f}GiB free)"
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

        Degrades to CPU — with an explicit reason on the yielded window and in
        the metrics record — when there is no controller or the card cannot
        fit the converters even after the stop. Every exit path is safe: the
        env pin is always restored, and a restart failure is re-raised (as
        ``ServerControlError``) only when the body itself was not already
        failing.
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
                yield window
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                # Release this process's cached CUDA blocks before the restart
                # probe; otherwise Docling's ~3 GiB makes the LLM allocation OOM.
                self._release_gpu_cache()
                self._exit_window(window, restore, stop_event, body_error, rec)

    # ----------------------------------------------------------------- windows
    def _enter_window(self, requested: str, rec: dict[str, Any]) -> PhaseWindow:
        if (
            self.residency == CO_RESIDENT
            and self.controller is not None
            and not requested.startswith("cpu")
        ):
            return self._enter_co_resident(requested, rec)
        resolved, reason = self.resolve_device(requested)
        window = PhaseWindow(requested=requested, device=resolved, reason=reason)
        window.residency = PHASED
        if not resolved.startswith("cuda"):
            # cpu: an explicit ``cpu`` request is legitimate (nothing asked for
            # GPU). A ``cuda`` or ``auto`` request that resolved to cpu is an
            # explicit, recorded degradation (invariant 11) — announced with its
            # reason, never a silent downgrade that a summary could misread as a
            # requested CPU run.
            window.control = DEGRADED if requested.startswith("cuda") else "none"
            window.degraded = requested != "cpu"
            self._announce(window)
            rec.update(window.as_dict())
            return window
        controller = self.controller
        assert controller is not None  # resolve_device guarantees this
        started = time.perf_counter()
        controller.stop()
        window.stop_s = time.perf_counter() - started
        window.stopped_server = True
        window.control = SCRIPTED
        # The stop was the whole point: probe with the card now free. A card
        # that is still starved degrades the window to CPU instead of OOM-ing
        # Docling after it loads weights (the runbook's old failure mode).
        free = self._free_vram_gib()
        if free is not None and free < self.min_free_vram_gib:
            window.device = "cpu"
            window.reason = f"insufficient_gpu_memory({free:.2f}GiB free after stop)"
            window.control = DEGRADED
            window.degraded = True
            self._announce(window)
        rec.update(window.as_dict())
        return window

    def _enter_co_resident(self, requested: str, rec: dict[str, Any]) -> PhaseWindow:
        """Keep the text model resident and convert beside it (no stop/start).

        User decision: batch several generations on one resident model instead
        of holding models serially. The server is ensured running, then the
        remaining VRAM is checked against the converter floor. That preflight
        is **hard** (invariant 11): a card that cannot be probed, or that does
        not show enough free VRAM for the converters, raises
        :class:`ServerControlError` and fails the cycle visibly. It never
        silently degrades to CPU and never starts a conversion into a known
        OOM.

        Note the honest sizing: with 64k q8 KV the resident model measured
        15,052–15,150 MiB used of 16,303 MiB (runbook §2.7/§2.8), leaving
        ~1.1–1.25 GiB free. Whether a given context/slot configuration leaves
        room for Docling is a measurement, not an assumption here.
        """
        controller = self.controller
        assert controller is not None  # the caller checked
        window = PhaseWindow(
            requested=requested,
            device=requested if requested.startswith("cuda") else "cuda",
            control=SCRIPTED,
            reason="server_resident",
            residency=CO_RESIDENT,
        )
        started = time.perf_counter()
        controller.start()  # ensure: a no-op when the server is already healthy
        window.start_s = time.perf_counter() - started
        started = time.perf_counter()
        controller.wait_ready(self.poll_timeout_s)
        window.wait_ready_s = time.perf_counter() - started
        window.ready = True
        free = self._free_vram_gib()
        if free is None:
            raise ServerControlError(
                "co_resident VRAM preflight failed: free VRAM is unprobeable; "
                "refusing to convert beside the resident text model blind"
            )
        if free < self.min_free_vram_gib:
            raise ServerControlError(
                f"co_resident VRAM preflight failed: {free:.2f} GiB free < "
                f"{self.min_free_vram_gib:.2f} GiB required by the converters while the "
                "text model stays resident. Lower the served context/slot count, free the "
                "card, or use residency: phased (stop the server for the CUDA window)."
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
            with contextlib.suppress(Exception):
                self.controller.stop()  # type: ignore[union-attr]
        rec.update(window.as_dict())

    def _restart(
        self,
        window: PhaseWindow,
        body_error: BaseException | None,
        *,
        rec: dict[str, Any] | None = None,
    ) -> None:
        """Restart the server with a bounded post-CUDA VRAM grace + retry.

        One attempt = wait (bounded) for the text model's VRAM → ``start()`` →
        ``wait_ready(timeout)``. A failed attempt stops the half-started server
        (the controller ops are idempotent), waits a short bounded delay and
        retries, up to ``restart_attempts``. The final failure still raises
        ``ServerControlError`` and leaves no server running. Attempts, waits
        and delays land on the window and on the compute-metrics sink.
        """
        controller = self.controller
        assert controller is not None
        attempts = max(1, int(self.restart_attempts))
        last_exc: Exception | None = None
        stage = str((rec or {}).get("stage") or "acquire")
        for attempt in range(1, attempts + 1):
            try:
                grace, vram_reason = self._await_server_vram()
                window.restart_wait_s += grace
                if vram_reason:
                    window.restart_reason = vram_reason
                free = self._free_vram_gib()
                # Only the text-model floor matters here: a CPU-degraded Docling
                # window still has its own (lower) converter floor.
                required = self.server_min_free_vram_gib
                if free is not None and free < required:
                    # Never start into a known OOM: fail fast with the measured
                    # number instead of burning a 600s readiness timeout.
                    raise ServerControlError(
                        f"insufficient free VRAM for the text model: "
                        f"{free:.2f}/{required:.2f} GiB after the post-CUDA grace"
                    )
                started = time.perf_counter()
                controller.start()
                window.start_s = time.perf_counter() - started
                if self.on_restarted is not None:
                    self.on_restarted(window)
                started = time.perf_counter()
                controller.wait_ready(self.poll_timeout_s)
                window.wait_ready_s = time.perf_counter() - started
                window.ready = True
                window.restart_attempts = attempt
                self._emit_restart_metric(window, stage=stage, ok=True)
                return
            except Exception as exc:
                last_exc = exc
                window.ready = False
                window.error = str(exc)
                window.restart_attempts = attempt
                window.restart_reason = f"attempt {attempt}/{attempts}: {type(exc).__name__}: {exc}"
                # Leave the box safe: a half-started server must not survive a
                # failed attempt (or the final, propagated failure).
                with contextlib.suppress(Exception):
                    controller.stop()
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
        self._announce(window, stage=f"restart failed after {type(body_error).__name__}")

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

    def _announce(self, window: PhaseWindow, *, stage: str | None = None) -> None:
        """One flushed stderr line per degraded decision (logs that say why)."""
        if not window.degraded:
            return
        suffix = f" ({stage})" if stage else ""
        self.line_sink(
            f"[gpu-phases] device={window.device} control={window.control} "
            f"reason={window.reason}{suffix}"
        )


def _active_sink() -> Any:
    """The active compute-metrics sink (no-op recording when none is active)."""
    from fmd.obs.metrics import active

    return active()


def _stderr_line(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


__all__ = [
    "CO_RESIDENT",
    "DEFAULT_MIN_FREE_VRAM_GIB",
    "DEFAULT_RESTART_ATTEMPTS",
    "DEFAULT_RESTART_GRACE_S",
    "DEFAULT_RESTART_PROBE_INTERVAL_S",
    "DEFAULT_RESTART_RETRY_DELAY_S",
    "DEFAULT_SERVER_MIN_FREE_VRAM_GIB",
    "DEGRADED",
    "DEVICE_ENV",
    "OCR_DEVICE_ENV",
    "NullServerController",
    "PHASED",
    "PhaseWindow",
    "RESIDENCY_MODES",
    "ResourcePhaseManager",
    "SCRIPTED",
    "SERVER_CONTROL_OFF",
    "ScriptServerController",
    "ServerControlError",
    "ServerController",
    "control_off",
    "local_base_url",
    "pin_device_env",
    "resolve_controller",
    "resolve_script",
]
