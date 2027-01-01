"""Run ledger for the orchestration layer (brief §7, §22).

Every ``fmd crawl|extract|score|worker`` run produces one :class:`RunSummary`
that is printed to stdout as a single JSON object and persisted by a
:class:`RunLedger`.

Two implementations, one interface:

* :class:`SqlLedger` writes a ``pipeline_runs`` row (migration 0003). This is
  the default whenever a database is available: the ledger is queryable in SQL
  (counts and errors are JSONB, status is a closed set).
* :class:`JsonFileLedger` writes ``runs/<run_id>.json`` plus
  ``heartbeat.json`` under the snapshot root for offline runs and tests.

The interface stays a protocol so a caller can inject either.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from fmd.db.repositories import PipelineRunCreate, PipelineRunsRepo

#: Crawl's effective work: distinct pages that preserve usable evidence.
#: ``stored`` is a new snapshot; ``not_modified`` is a conditional
#: revalidation that keeps an existing snapshot valid. ``fetched`` is the same
#: page as ``stored``/``deduped`` and must never be added to it (one page is
#: one unit), ``deduped`` adds no new evidence, and ``rejected`` (404/410),
#: failures, abstentions, deferrals and queue bookkeeping are not work.
CRAWL_EFFECTIVE_COUNT_KEYS = ("stored", "not_modified")

#: Maximum length of a stage counter key. Longer keys are repaired by
#: :func:`counter_code` (trailing segments dropped) at the ledger boundary.
MAX_COUNTER_KEY_LENGTH = 80

#: The code vocabulary a counter key must stay inside: lowercase snake tokens
#: joined by ``.`` / ``:`` / ``_`` / ``-``. Prose never belongs in a key.
_COUNTER_KEY_RE = re.compile(r"^[a-z0-9]+(?:[._:-][a-z0-9]+)*$")
_COUNTER_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
#: A guard trip's prose reason is ``page 106: page_truncated — measured ...``:
#: the stable code is the word immediately before the em dash. Page numbers
#: and measured values stay in the outcome/incident record, never the key.
_ANOMALY_CODE_WORD = re.compile(r"\b([a-z][a-z0-9_]*)\s+—")

#: Counter key for a reason no code could be recovered from. The full prose
#: stays in the outcome/metadata record that produced the count.
UNKNOWN_COUNTER_KEY = "unknown_reason"


def counter_code(key: str) -> str:
    """The stable short code for a counter key (the ledger's one vocabulary).

    A key already inside the code vocabulary passes through unchanged, so
    every well-formed emitter is untouched. A key built from free text —
    a verifier's prose rejection reason, a per-page guard trip — is repaired
    segment by segment: code segments keep their place, an anomaly-prose
    segment collapses to its guard code, and any other prose segment drops
    (it remains fully available in the outcome/metadata record). Totals are
    never lost: collapsing segments only renames the bucket the count lands
    in, never drops the count.
    """
    text = str(key or "").strip()
    if text and len(text) <= MAX_COUNTER_KEY_LENGTH and _COUNTER_KEY_RE.match(text):
        return text
    kept: list[tuple[str | None, str]] = []
    delimiter: str | None = None
    for token in re.split(r"([.:])", text):
        if token in (".", ":"):
            delimiter = token
            continue
        segment = token.strip()
        if not segment:
            delimiter = None
            continue
        if _COUNTER_SEGMENT_RE.match(segment):
            kept.append((delimiter, segment))
        else:
            match = _ANOMALY_CODE_WORD.search(segment)
            if match is not None and _COUNTER_SEGMENT_RE.match(match.group(1)):
                kept.append((delimiter, match.group(1)))
            # Otherwise the segment is prose: dropped from the key, kept in
            # the outcome/metadata record that carried it.
        delimiter = None
    if not kept:
        return UNKNOWN_COUNTER_KEY
    rendered = kept[0][1] + "".join(f"{delim or '.'}{segment}" for delim, segment in kept[1:])
    while len(rendered) > MAX_COUNTER_KEY_LENGTH and len(kept) > 1:
        kept.pop()
        rendered = kept[0][1] + "".join(f"{delim or '.'}{segment}" for delim, segment in kept[1:])
    return rendered[:MAX_COUNTER_KEY_LENGTH] if len(rendered) > MAX_COUNTER_KEY_LENGTH else rendered


#: Per-stage work counters: the stage's own items-out (the ``count_key`` in
#: ``config/pipeline.yaml:stages``) plus committed outcomes. ``effective`` sums
#: only the counters of the summary's own stage, so an extract is never judged
#: by a crawl's fetch keys. A stage absent here has no definition: UNKNOWN
#: (``None``), never a fabricated 0.
EFFECTIVE_COUNT_KEYS_BY_STAGE: dict[str, tuple[str, ...]] = {
    "crawl": CRAWL_EFFECTIVE_COUNT_KEYS,
    "acquire": ("parsed",),
    "extract": ("extracted",),
    "extract_batched": ("extracted",),
    "gapfill": ("gaps_processed",),
    "verify": ("verified",),
    "programmes": ("programmes",),
    "score": ("programmes",),
    "ingest": ("records", "entities_reclassified_hospital"),
}

#: The planning pass records under ``stage='crawl'`` (``pipeline_runs.stage`` is
#: a closed set); its work is a plan decision, not a fetch.
PLANNING_PASS_EFFECTIVE_COUNT_KEYS = ("planned",)

#: Backwards-compatible crawl definition (the original single-stage name).
EFFECTIVE_COUNT_KEYS = CRAWL_EFFECTIVE_COUNT_KEYS

#: Detail entries a run summary keeps in ``outcomes``. The counters stay exact
#: and unbounded; this list is review detail, and a drain of tens of thousands
#: of refs would otherwise retain one dict per ref for the whole cycle (measured
#: ~2 KiB each: 25k outcomes = ~48 MiB, doubled while the manifest serialises).
#: 1000 keeps every reason kind observable while a manifest stays a few MiB.
MAX_RETAINED_OUTCOMES = 1000
#: Planned URLs are the dry run's deliverable (~100 B each): 10k = ~1 MiB. A
#: production drain does not fill this list at all (enqueue is the durable plan).
MAX_RETAINED_PLANNED_URLS = 10_000


class BoundedDetailList(list[Any]):
    """A detail list bounded in memory whose totals stay exact.

    Every appended entry is tallied before the cap decides whether the entry
    itself is kept, so a truncated list still reports exactly how many of each
    kind happened (``by_kind``) and how many were dropped. The authoritative
    counters live in the run summary's ``counts``; this only bounds the detail.
    """

    def __init__(self, max_entries: int) -> None:
        super().__init__()
        self.max_entries = max(0, int(max_entries))
        self.dropped = 0
        self.by_kind: dict[str, int] = {}

    @staticmethod
    def kind(entry: Any) -> str:
        if not isinstance(entry, dict):
            return "entry"
        kind = str(entry.get("outcome") or entry.get("status") or "unknown")
        reason = str(entry.get("reason") or "")
        return counter_code(f"{kind}:{reason}" if reason else kind)

    def append(self, entry: Any) -> None:
        kind = self.kind(entry)
        self.by_kind[kind] = self.by_kind.get(kind, 0) + 1
        if len(self) < self.max_entries:
            super().append(entry)
        else:
            self.dropped += 1

    def extend(self, entries: Iterable[Any]) -> None:
        for entry in entries:
            self.append(entry)

    def bounded(self) -> dict[str, Any] | None:
        """Honest marker for a truncated list, or ``None`` when nothing was lost."""
        if not self.dropped:
            return None
        return {
            "kept": len(self),
            "dropped": self.dropped,
            "total": len(self) + self.dropped,
            "by_kind": dict(sorted(self.by_kind.items())),
        }


def utcnow() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.astimezone(UTC).isoformat()


@dataclass
class RunSummary:
    """One stage execution: what it was asked to do and what happened."""

    run_id: str
    stage: str
    started_at: datetime
    finished_at: datetime | None = None
    dry_run: bool = False
    counts: dict[str, int] = field(default_factory=dict)
    sources: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    planned_urls: list[str] = field(
        default_factory=lambda: BoundedDetailList(MAX_RETAINED_PLANNED_URLS)
    )
    outcomes: list[dict[str, Any]] = field(
        default_factory=lambda: BoundedDetailList(MAX_RETAINED_OUTCOMES)
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    failed: bool = False

    @property
    def duration_ms(self) -> int:
        if self.finished_at is None:
            return 0
        return max(0, int((self.finished_at - self.started_at).total_seconds() * 1000))

    def bump(self, key: str, amount: int = 1) -> None:
        # Every counter key passes the one code vocabulary at this boundary:
        # emitters build keys from reason codes, and a legacy/free-text reason
        # collapses to its code here instead of embedding prose in counts.
        coded = counter_code(key)
        self.counts[coded] = self.counts.get(coded, 0) + amount

    def _effective_keys(self) -> tuple[str, ...] | None:
        """The work counters that define this run's effective work (None: UNKNOWN)."""
        if self.stage == "crawl" and (self.metadata or {}).get("stage_detail") == "planning_pass":
            return PLANNING_PASS_EFFECTIVE_COUNT_KEYS
        return EFFECTIVE_COUNT_KEYS_BY_STAGE.get(self.stage)

    @property
    def effective(self) -> int | None:
        """Real outcomes for this stage, derived from its recorded counts.

        Each stage is judged on its own counters (documents extracted, claims
        verified, programmes written, …). A stage with no definition is
        UNKNOWN (``None``): the value is never estimated and never defaulted to
        0. A defined counter that was not recorded is a measured zero (the
        stages only bump their work keys when the work happens).
        """
        keys = self._effective_keys()
        if keys is None:
            return None
        return sum(self.counts.get(key, 0) for key in keys)

    @property
    def zero_effective_work(self) -> bool:
        """True only when the stage's own counters prove it produced nothing.

        UNKNOWN effective work (``None``) is not zero: an undefined stage never
        gets a no-op finding fabricated for it.
        """
        return self.effective == 0

    def fail(self, stage: str, reason: str, **detail: Any) -> None:
        """Record an isolated failure; never raises by itself."""
        entry: dict[str, Any] = {"stage": stage, "reason": reason}
        entry.update({key: value for key, value in detail.items() if value is not None})
        self.failures.append(entry)
        self.failed = True

    def as_dict(self) -> dict[str, Any]:
        # Emit every defined work counter, including an explicit zero: a key
        # omitted because the work never happened would be read as UNKNOWN by
        # the real-work gates, and UNKNOWN is a value, not a measured zero.
        counts = dict(self.counts)
        for key in self._effective_keys() or ():
            counts.setdefault(key, 0)
        if self.stage in {"extract", "extract_batched"}:
            # Contract §3 counters: no chunking is a measured zero, emitted
            # explicitly — never an absent key that reads as "not looked".
            counts.setdefault("chunk_windows", 0)
            counts.setdefault("chunked_documents", 0)
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "stage": self.stage,
            "started_at": _iso(self.started_at),
            "finished_at": _iso(self.finished_at),
            "duration_ms": self.duration_ms,
            "dry_run": self.dry_run,
            "ok": not self.failed,
            "counts": dict(sorted(counts.items())),
            "effective": self.effective,
            "zero_effective_work": self.zero_effective_work,
            "failures": self.failures,
        }
        if self.sources:
            payload["sources"] = self.sources
        if self.planned_urls:
            payload["planned_urls"] = self.planned_urls
        if self.outcomes:
            payload["outcomes"] = self.outcomes
        # A bounded detail list says what it dropped: the counters above stay
        # exact, so a truncated manifest can never look like a complete one.
        bounded: dict[str, Any] = {}
        details: list[tuple[str, Any]] = [
            ("outcomes", self.outcomes),
            ("planned_urls", self.planned_urls),
            *self.metadata.items(),
        ]
        for name, value in details:
            if not isinstance(value, BoundedDetailList):
                continue
            marker = value.bounded()
            if marker is not None and name not in bounded:
                bounded[name] = marker
        metadata = self.metadata
        if bounded:
            metadata = {**metadata, "detail_bounded": bounded}
        if metadata:
            payload["metadata"] = metadata
        return payload

    def as_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))

    def finish(self) -> RunSummary:
        self.finished_at = utcnow()
        return self


class RunLedger(Protocol):
    def record(self, summary: RunSummary) -> Path | None:  # pragma: no cover - protocol
        ...

    def heartbeat(self, payload: dict[str, Any]) -> Path | None:  # pragma: no cover - protocol
        ...


class NullLedger:
    """Ledger used by unit tests; persists nothing."""

    def record(self, summary: RunSummary) -> Path | None:
        return None

    def heartbeat(self, payload: dict[str, Any]) -> Path | None:
        return None


class SqlLedger:
    """Persist each run as a ``pipeline_runs`` row (the production default).

    The row is written even for a dry run, with ``status='dry_run'``: knowing
    that a dry run happened is observability, not evidence, and it never enters
    the evidence tables. ``record`` returns ``None`` because there is no file.
    """

    def __init__(self, database: Any = None, *, repo: Any | None = None) -> None:
        if repo is None and database is None:
            raise ValueError("SqlLedger needs a database or a PipelineRunsRepo")
        self.repo = repo if repo is not None else PipelineRunsRepo(database)

    def record(self, summary: RunSummary) -> Path | None:
        if summary.finished_at is None:
            summary.finish()
        status = "dry_run" if summary.dry_run else ("failed" if summary.failed else "succeeded")
        self.repo.record(
            PipelineRunCreate(
                run_id=summary.run_id,
                stage=summary.stage,
                started_at=summary.started_at,
                finished_at=summary.finished_at,
                counts=dict(summary.counts),
                errors=list(summary.failures),
                status=status,
            )
        )
        return None

    def heartbeat(self, payload: dict[str, Any]) -> Path | None:
        # Worker liveness is process-local; the run rows are the durable record.
        return None


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


class JsonFileLedger:
    """Persist one JSON document per run plus a worker heartbeat file."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def heartbeat_path(self) -> Path:
        return self.root / "heartbeat.json"

    def record(self, summary: RunSummary) -> Path | None:
        if summary.dry_run:
            return None
        path = self.runs_dir / f"{summary.run_id}.json"
        _atomic_write(path, json.dumps(summary.as_dict(), indent=2, sort_keys=True) + "\n")
        return path

    def heartbeat(self, payload: dict[str, Any]) -> Path | None:
        body = {"observed_at": utcnow().isoformat(), **payload}
        _atomic_write(self.heartbeat_path, json.dumps(body, sort_keys=True) + "\n")
        return self.heartbeat_path
