"""Append-only NDJSON event log for one pipeline run (docs 21).

One event per line, written with a lock and flushed immediately so a live tail
never shows a partially written record. Events carry ``ts``, ``seq`` and
``run_id`` on every record; stage-specific fields are additive, so an old
reader can still display a newer event type without breaking.

No secrets are written here: the environment policy summary stores names only.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fmd.obs.metrics import utcnow_iso

EVENTS_FILENAME = "events.ndjson"


class EventLogError(ValueError):
    """Raised when a recorded event stream cannot be read."""


@dataclass
class EventLog:
    """Writer for one run's ``events.ndjson``."""

    path: Path
    run_id: str
    _seq: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _handle: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Append one event and return the exact record that was written."""
        with self._lock:
            self._seq += 1
            record: dict[str, Any] = {
                "ts": utcnow_iso(),
                "seq": self._seq,
                "run_id": self.run_id,
                "event": event,
            }
            record.update(fields)
            self._handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
            self._handle.flush()
            return record

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None

    def __enter__(self) -> EventLog:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def iter_events(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield events from an ``events.ndjson`` file or the run directory.

    Blank lines are ignored. A malformed line is an error, not a skipped
    record: silently dropping an event would make insights dishonest.
    """
    root = Path(path)
    target = root / EVENTS_FILENAME if root.is_dir() else root
    if not target.is_file():
        raise EventLogError(f"no event log at {target}")
    with target.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EventLogError(f"{target}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise EventLogError(f"{target}:{line_no}: event must be a JSON object")
            yield record


def read_events(path: str | Path) -> list[dict[str, Any]]:
    """Materialise an event stream for insights and tests."""
    return list(iter_events(path))


def events_for_run(events: Iterable[dict[str, Any]], run_id: str | None) -> list[dict[str, Any]]:
    """Events belonging to one run; an unscoped stream is returned unchanged.

    Every event written by ``EventLog`` carries its ``run_id``, so a log dir
    shared by several cycles is split exactly. A legacy record without a run id
    (it predates the field) is kept only when no other run is recorded: it can
    then only be this run's, and is never attributed to one of several cycles.
    """
    materialised = list(events)
    if run_id is None:
        return materialised
    recorded = {event.get("run_id") for event in materialised if event.get("run_id") is not None}
    if recorded <= {run_id}:
        return [event for event in materialised if event.get("run_id") in (None, run_id)]
    return [event for event in materialised if event.get("run_id") == run_id]


__all__ = [
    "EVENTS_FILENAME",
    "EventLog",
    "EventLogError",
    "events_for_run",
    "iter_events",
    "read_events",
]
