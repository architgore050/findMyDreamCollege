"""Per-gap incident artifacts for the gap-fill stage.

Every decision, query, visited URL, bounded page slice and model output is
written beside the run, so a gap can be reviewed later without replaying the
network: ``<run_dir>/gapfill/incidents/<gap_id>.json`` plus one
``summary.json``. Writes are atomic (tmp file + replace) so a killed run never
leaves a half-written incident. The summary is read back before a later cycle
writes it, so the run's gap-fill work accumulates instead of being overwritten.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fmd.gapfill.types import GapResult


class GapArtifactError(RuntimeError):
    """A summary artifact exists but cannot be read back (corrupt, wrong shape)."""


class GapArtifactWriter:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.incidents = self.root / "incidents"
        self.incidents.mkdir(parents=True, exist_ok=True)

    def write_gap(self, result: GapResult) -> Path:
        return self._write(
            self.incidents / f"{result.gap.gap_id}.json",
            result.as_dict(),
        )

    def read_summary(self) -> dict[str, Any] | None:
        """The run's accumulated summary, or ``None`` when no cycle wrote one.

        A corrupt file is an error, never silently replaced: it is the only
        durable record of the earlier cycles' work.
        """
        path = self.root / "summary.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GapArtifactError(f"{path}: unreadable gap-fill summary: {exc}") from exc
        if not isinstance(payload, dict):
            raise GapArtifactError(f"{path}: gap-fill summary is not a JSON object")
        return payload

    def write_summary(self, summary: dict[str, Any]) -> Path:
        return self._write(self.root / "summary.json", summary)

    @staticmethod
    def _write(path: Path, payload: Any) -> Path:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
        return path


__all__ = ["GapArtifactError", "GapArtifactWriter"]
