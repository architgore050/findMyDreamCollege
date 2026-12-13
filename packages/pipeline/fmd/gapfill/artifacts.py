"""Per-gap incident artifacts for the gap-fill stage.

Every decision, query, visited URL, bounded page slice and model output is
written beside the run, so a gap can be reviewed later without replaying the
network: ``<run_dir>/gapfill/incidents/<gap_id>.json`` plus one
``summary.json``. Writes are atomic (tmp file + replace) so a killed run never
leaves a half-written incident.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fmd.gapfill.types import GapResult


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


__all__ = ["GapArtifactWriter"]
