"""Parsing of REAL progress numbers from our own CLI's output (docs 21).

Two sources are understood, both emitted by the pipeline itself:

* a compact JSON summary line (``RunSummary.as_json()`` sorts keys, so it
  starts with ``{\"counts\":...}``) — the counts are taken verbatim;
* ``[acquire] doc=...`` lines from the acquisition stage — each line is one
  real document observed, so the cumulative document count is a real count;
* crawl ref lines (``{"counts":...,"source":"crawl_ref"}``) emitted once per
  planned and once per drained ref, with cumulative verbatim counts;
* adapter progress lines (``{"counts":...,"source":"adapter_progress"}``) emitted
  from inside a long adapter fetch, with cumulative integer-only counters.

Adapter counters are a live view of work inside a network call; the crawl ledger
(``crawl_ref``) and the final summary remain authoritative. Nothing here invents
or estimates a number. A stage with no parseable progress stays UNKNOWN
(``None``) rather than being reported as zero.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_DOC_LINE = re.compile(r"\[acquire\]\s+doc=(\S+)")
_STARTED_MARKER = "status=started"
_MAX_RAW_CHARS = 240


@dataclass(frozen=True)
class ProgressUpdate:
    """One parsed progress observation, with cumulative values only."""

    source: str
    counts: dict[str, int]
    raw: str

    def as_event_fields(self, *, elapsed_s: float, count_key: str | None) -> dict[str, Any]:
        """Render the event payload; ``items_done`` is UNKNOWN when unparseable."""
        items_done: int | None = None
        if count_key and count_key in self.counts:
            items_done = self.counts[count_key]
        elif "documents" in self.counts:
            items_done = self.counts["documents"]
        elif self.counts:
            items_done = max(self.counts.values())
        return {
            "source": self.source,
            "counts": dict(sorted(self.counts.items())),
            "items_done": items_done,
            "rate_per_s": round(items_done / elapsed_s, 3) if items_done is not None else None,
            "elapsed_s": round(elapsed_s, 3),
            "raw": self.raw,
        }


def parse_progress_line(line: str) -> ProgressUpdate | None:
    """Parse one output line, or return ``None`` when it carries no counts."""
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        if isinstance(payload, dict):
            counts = payload.get("counts")
            if isinstance(counts, dict) and counts and all(
                isinstance(key, str)
                and isinstance(value, int)
                and not isinstance(value, bool)
                for key, value in counts.items()
            ):
                values = dict(counts)
                # RunSummary derives `effective` at the top level; fold it into
                # the count stream so the final summary can confirm a zero-work
                # run instead of leaving the earlier real counts in place.
                effective = payload.get("effective")
                if isinstance(effective, int) and not isinstance(effective, bool):
                    values["effective"] = effective
                payload_source = payload.get("source")
                if payload_source == "crawl_ref":
                    source = "crawl_ref"
                elif payload_source == "adapter_progress":
                    source = "adapter_progress"
                else:
                    source = "json_counts"
                return ProgressUpdate(
                    source=source,
                    counts=values,
                    raw=stripped[:_MAX_RAW_CHARS],
                )
        return None
    if _DOC_LINE.search(stripped):
        if _STARTED_MARKER in stripped:
            # Activity only: a document is being worked on, but nothing has
            # completed. Counting it as output would fake progress.
            return ProgressUpdate(
                source="acquire_started", counts={}, raw=stripped[:_MAX_RAW_CHARS]
            )
        return ProgressUpdate(
            source="acquire_doc",
            counts={"documents": 1},
            raw=stripped[:_MAX_RAW_CHARS],
        )
    return None


class ProgressAccumulator:
    """Folds cumulative counts (final summary, crawl refs, adapter) and doc increments.

    Crawl ref lines already carry cumulative ledger counts — including
    ``fetched``, ``stored``, ``deduped`` and ``not_modified`` — and adapter lines
    carry cumulative integer counters, so both replace rather than add to the
    current totals. Only the per-document ``acquire`` lines are increments.
    """

    def __init__(self, count_key: str | None = None) -> None:
        self.count_key = count_key
        self.counts: dict[str, int] = {}
        self.updates = 0

    def observe(self, line: str) -> ProgressUpdate | None:
        update = parse_progress_line(line)
        if update is None:
            return None
        self.updates += 1
        if update.source == "acquire_started":
            # In-flight activity: visible in the event stream, but it must not
            # add to any output count.
            return ProgressUpdate(source=update.source, counts=dict(self.counts), raw=update.raw)
        if update.source in {"json_counts", "crawl_ref", "adapter_progress"}:
            self.counts.update(update.counts)  # real cumulative numbers, final wins
            cumulative = dict(self.counts)
        else:
            self.counts["documents"] = self.counts.get("documents", 0) + 1
            cumulative = dict(self.counts)
        return ProgressUpdate(source=update.source, counts=cumulative, raw=update.raw)

    def items_out(self) -> int | None:
        """The stage's declared item count, or UNKNOWN when it never appeared."""
        if self.count_key and self.count_key in self.counts:
            return self.counts[self.count_key]
        if "documents" in self.counts and self.count_key is None:
            return self.counts["documents"]
        return None


__all__ = [
    "ProgressAccumulator",
    "ProgressUpdate",
    "parse_progress_line",
]
