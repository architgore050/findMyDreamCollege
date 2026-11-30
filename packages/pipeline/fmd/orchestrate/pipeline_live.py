"""Stdlib-only live view that tails the run's NDJSON event log (docs 21).

The renderer is deliberately independent from the runner: it reads the same
append-only events an analyst reads afterwards. It always shows current stage,
elapsed, real item count/rate, the last progress line, failure count and the
latest CPU/GPU sample. A resource heartbeat is never displayed as the only
information — that was the exact failure mode of the old /tmp driver.

ANSI is used only when the output stream is a TTY (or when explicitly forced
by a test); plain mode emits clean, greppable lines. No rich, no tqdm.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from fmd.obs.metrics import utcnow_iso

UNKNOWN = "UNKNOWN"


def _as_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return UNKNOWN
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


@dataclass
class LiveView:
    """Polling tail + renderer for one run's ``events.ndjson``."""

    events_path: Path
    idle_threshold_s: float = 60.0
    stream: TextIO | None = None
    ansi: bool | None = None
    now_fn: Callable[[], str] = utcnow_iso
    min_render_interval_s: float = 0.5
    _offset: int = field(default=0, init=False)
    _last_render: float = field(default=0.0, init=False)
    _state: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.stream is None:
            self.stream = sys.stderr
        if self.ansi is None:
            self.ansi = bool(getattr(self.stream, "isatty", lambda: False)())

    # ------------------------------------------------------------------ tailing
    def poll(self) -> bool:
        """Read newly appended complete lines; return True if state changed."""
        path = Path(self.events_path)
        if not path.is_file():
            return False
        with path.open("rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
        if not chunk:
            return False
        boundary = chunk.rfind(b"\n")
        if boundary < 0:
            return False
        complete = chunk[: boundary + 1]
        self._offset += len(complete)
        changed = False
        for raw in complete.splitlines():
            if not raw.strip():
                continue
            self._apply_json(raw.decode("utf-8", errors="replace"))
            changed = True
        return changed

    def _apply_json(self, raw: str) -> None:
        import json

        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            return
        if isinstance(event, dict):
            self._apply(event)

    def _apply(self, event: dict[str, Any]) -> None:
        state = self._state
        kind = event.get("event")
        if kind in {"run.start", "run.end"}:
            state["run_id"] = event.get("run_id")
            if kind == "run.start":
                state["chain"] = event.get("chain", [])
                state["run_started"] = event.get("started_at") or event.get("ts")
            else:
                state["status"] = event.get("status")
                state["exit_code"] = event.get("exit_code")
        elif kind == "stage.start":
            state["current"] = event.get("stage")
            state["index"] = event.get("index")
            state["total"] = event.get("total")
            state["stage_started"] = event.get("started_at") or event.get("ts")
            state["items_done"] = None
            state["rate"] = None
            state["last_progress"] = None
            state["counts"] = None
        elif kind == "stage.progress":
            if event.get("stage") == state.get("current"):
                state["items_done"] = event.get("items_done")
                state["rate"] = event.get("rate_per_s")
                state["last_progress"] = event.get("raw")
                state["counts"] = event.get("counts")
        elif kind == "resource.sample":
            state["cpu_percent"] = event.get("cpu_percent")
            state["gpu_util_pct"] = event.get("gpu_util_pct")
            state["vram_used_mib"] = event.get("vram_used_mib")
        elif kind in {"stage.end", "stage.failed"}:
            stage = event.get("stage")
            ok = kind == "stage.end"
            line = (
                f"{stage}  {_fmt(event.get('duration_s'), 's')}  "
                f"exit={_fmt(event.get('returncode'))}  "
                f"out={_fmt(event.get('items_out'))}  "
                f"rate={_fmt(event.get('throughput_per_s'), '/s')}  "
                f"{'ok' if ok else 'FAILED:' + str(event.get('reason'))}"
            )
            state.setdefault("completed", []).append(line)
            if not ok:
                state.setdefault("failures", []).append(
                    f"{stage}: {event.get('reason')} ({event.get('detail', '')})"
                )
            state["current"] = None
        elif kind == "stage.restart":
            state.setdefault("restarts", []).append(event.get("stage"))

    # ------------------------------------------------------------------ control
    def tick(self) -> None:
        """Poll and render, rate-limited so a fast child cannot flood the TTY."""
        import time

        changed = self.poll()
        now = time.monotonic()
        if changed and now - self._last_render >= self.min_render_interval_s:
            self.render()
            self._last_render = now

    def render(self, *, final: bool = False) -> None:
        """Render one complete snapshot; safe before any event has arrived."""
        stream = self.stream or sys.stderr
        state = self._state
        now = _as_datetime(self.now_fn())
        run_elapsed = self._elapsed(state.get("run_started"), now)
        stage_elapsed = self._elapsed(state.get("stage_started"), now)
        counts = state.get("counts") or {}
        counts_text = ",".join(f"{key}:{value}" for key, value in sorted(counts.items()))

        header = (
            f"pipeline live  run={_fmt(state.get('run_id'))}  "
            f"status={state.get('status', 'running')}  elapsed={_fmt(run_elapsed, 's')}  "
            f"chain={','.join(state.get('chain', [])) or '(none yet)'}"
        )
        current = (
            f"stage {_fmt(state.get('current'), '') if state.get('current') else '(none yet)'}  "
            f"({_fmt(state.get('index'))}/{_fmt(state.get('total'))})  "
            f"elapsed={_fmt(stage_elapsed, 's')}  items_done={_fmt(state.get('items_done'))}  "
            f"rate={_fmt(state.get('rate'), '/s')}"
        )
        progress = f"last progress: {state.get('last_progress') or 'awaiting first progress event'}"
        if counts_text:
            progress += f"  counts={counts_text}"
        health = (
            f"failures={len(state.get('failures', []))}  "
            f"idle_threshold={_fmt(self.idle_threshold_s, 's')}  "
            f"cpu={_fmt(state.get('cpu_percent'), '%')}  "
            f"gpu={_fmt(state.get('gpu_util_pct'), '%')}  "
            f"vram={_fmt(state.get('vram_used_mib'), 'MiB')}"
        )
        completed = state.get("completed", [])
        completed_lines = [f"  done: {line}" for line in completed[-5:]] or [
            "  done: none yet"
        ]
        lines = [header, current, progress, health, "completed stages:"] + completed_lines
        if final:
            lines.append(
                f"final: status={state.get('status', 'running')} "
                f"exit={_fmt(state.get('exit_code'))} log={self.events_path.parent}"
            )

        if self.ansi:
            body = "\n".join(lines)
            stream.write(f"\x1b[H\x1b[2J{body}\n")
        else:
            stream.write("\n".join(lines) + "\n")
        stream.flush()

    @staticmethod
    def _elapsed(started: str | None, now: datetime | None) -> float | None:
        start = _as_datetime(started)
        if start is None or now is None:
            return None
        return round(max((now - start).total_seconds(), 0.0), 1)


__all__ = ["LiveView"]
