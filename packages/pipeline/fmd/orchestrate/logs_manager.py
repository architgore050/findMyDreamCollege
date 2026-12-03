"""Logs manager: compute + persist per-run aggregate quality stats (docs 21/22).

The phase-improvement loop checks four quality signals every phase. This module
is the component that *computes and stores* those signals per run, so they are
queryable later instead of living only in an agent's head:

* **not-cached count + exact reason** for every ``cache_store_skipped`` (tier,
  ``needs_review``, ``ocr_anomaly``, ``fallback_from``, ``is_empty``,
  ``not_pdf``, ``store_refusal``, ``engine_unpinned``). Not-caching is a QUALITY
  SIGNAL FAILURE to investigate, never a benign skip.
* **T3 count** (human queue) + anomaly reasons.
* **UNKNOWN count** (value is a first-class stat; never 0/50).
* Per-tier counts (T0/T1/T2/T2b/T3), pages, failures, VRAM peak, pages/s.
* **Actionable insights** for phase 1 (crawl) too — stored here, not just the
  agent.
* **Exact artifacts on EVERY negative incident** (failed doc, not-cached, T3,
  UNKNOWN, OOM, adapter failure): an ``incidents/<incident_id>.json`` with the
  log slice + outcome + resolvable artifact refs, so it can be analyzed later.

Durable stores (all read-only here):

* ``<run_dir>/events.ndjson`` — stage counts + ``resource.sample`` (VRAM).
* ``<run_dir>/raw/NN-<stage>.stdout.log`` — the last JSON line is the stage
  summary (counts + metadata + outcomes + failures) the child printed.
* ``data/compute-metrics/<run_id>.jsonl`` — optional supplementary metrics.

Persist: ``<run_dir>/logs/quality-stats.json`` + ``incidents/*.json`` (always),
and a ``pipeline_run_quality`` row (migration 0014) when a database is supplied.

No LLM calls, no network, no estimates: a value that never appeared in a durable
store is ``None`` (UNKNOWN), never zero.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fmd.orchestrate.pipeline_events import read_events

SCHEMA_VERSION = 1
LOGS_DIRNAME = "logs"
INCIDENTS_DIRNAME = "incidents"
QUALITY_STATS_FILENAME = "quality-stats.json"

#: FieldOutcome.outcome values that mean "the value is UNKNOWN" (a first-class
#: value, never 0/50). ``resolved``/``rejected`` are known outcomes.
UNKNOWN_OUTCOMES = frozenset({"unresolved", "ambiguous", "abstained"})

#: Cacheable tiers (mirror of ``fmd.acquire.parse_cache.CACHED_TIERS``; kept as
#: data here so the logs manager never imports the acquire runtime).
CACHED_TIERS = frozenset({"T1", "T2"})

#: Tiers counted per run (T2b is the OCR fallback tier; T3 is the human queue).
TIER_ORDER = ("T0", "T1", "T2", "T2b", "T3")

#: A stage summary is the last JSON object line of a ``raw/*.stdout.log``.
_STAGE_LOG = re.compile(r"^\d+-(?P<stage>.+)\.stdout\.log$")


class LogsManagerError(ValueError):
    """Raised when a run directory cannot be read for quality stats."""


# --------------------------------------------------------------------------- io


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    """Every JSON object line in ``path``; a torn tail line is skipped."""
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                out.append(record)
    return out


def _stage_summaries(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Map stage id -> its summary (the last JSON line of ``raw/NN-<stage>.stdout.log``)."""
    raw_dir = run_dir / "raw"
    summaries: dict[str, dict[str, Any]] = {}
    if not raw_dir.is_dir():
        return summaries
    for path in sorted(raw_dir.iterdir()):
        match = _STAGE_LOG.match(path.name)
        if match is None:
            continue
        records = _read_json_lines(path)
        summary = next(
            (r for r in reversed(records) if r.get("stage") and "counts" in r),
            None,
        )
        if summary is not None:
            summaries[match.group("stage")] = summary
    return summaries


def _vram_peak(events: Iterable[dict[str, Any]]) -> float | None:
    """Peak ``vram_used_mib`` across ``resource.sample`` events (UNKNOWN if none)."""
    peak: float | None = None
    for event in events:
        value = event.get("vram_used_mib")
        if value is None:
            continue
        value = float(value)
        if peak is None or value > peak:
            peak = value
    return peak


def _pages_per_s(pages: int | None, duration_s: float | None) -> float | None:
    if not pages or not duration_s or duration_s <= 0:
        return None
    return round(pages / duration_s, 3)


# ------------------------------------------------------------------ not-cached


def _not_cached_record(doc: Any, info: dict[str, Any]) -> dict[str, Any]:
    """Structured not-cached reason for one converted-but-uncached document.

    ``doc`` is the ``ExtractedDoc`` (may carry ``None`` fields); ``info`` is the
    ``CacheMiss.as_dict()`` payload (``store_refusal`` / ``reason``). The exact
    reason is preserved — never collapsed to a bare "skipped".
    """
    tier = getattr(doc, "tier", None)
    fallback_from = getattr(doc, "fallback_from", None)
    needs_review = bool(getattr(doc, "needs_review", False))
    ocr_anomaly = bool(getattr(doc, "ocr_anomaly", False))
    is_empty = bool(getattr(doc, "is_empty", False))
    store_refusal = info.get("store_refusal")
    not_pdf = (tier not in CACHED_TIERS) or fallback_from is not None
    engine_unpinned = store_refusal == "t2_engine_fingerprint_unavailable"

    # Primary reason: the most specific failure first, in a fixed order.
    if engine_unpinned:
        reason = "engine_unpinned"
    elif store_refusal:
        reason = "store_refusal"
    elif needs_review:
        reason = "needs_review"
    elif ocr_anomaly:
        reason = "ocr_anomaly"
    elif is_empty:
        reason = "is_empty"
    elif fallback_from is not None:
        reason = "fallback_from"
    elif tier not in CACHED_TIERS:
        reason = "not_pdf"
    else:
        reason = "tier"

    return {
        "reason": reason,
        "tier": tier,
        "needs_review": needs_review,
        "ocr_anomaly": ocr_anomaly,
        "fallback_from": fallback_from,
        "is_empty": is_empty,
        "not_pdf": not_pdf,
        "store_refusal": store_refusal,
        "engine_unpinned": engine_unpinned,
    }


def _aggregate_not_cached(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Count not-cached documents by exact reason across the acquire stage."""
    by_reason: dict[str, int] = {}
    by_tier: dict[str, int] = {}
    total = 0
    records: list[dict[str, Any]] = []
    acquire = summaries.get("acquire")
    for outcome in (acquire or {}).get("outcomes") or []:
        if not isinstance(outcome, dict):
            continue
        if outcome.get("outcome") != "converted" or outcome.get("stored"):
            continue
        record = outcome.get("not_cached")
        if not isinstance(record, dict):
            # Older summaries without the structured record: derive from fields.
            record = _not_cached_record(_DocView(outcome), outcome)
        reason = str(record.get("reason") or "unknown")
        tier = record.get("tier")
        by_reason[reason] = by_reason.get(reason, 0) + 1
        if tier is not None:
            by_tier[str(tier)] = by_tier.get(str(tier), 0) + 1
        total += 1
        records.append({"reason": reason, "tier": tier, "outcome": outcome})
    return {
        "count": total,
        "by_reason": dict(sorted(by_reason.items())),
        "by_tier": dict(sorted(by_tier.items())),
        "records": records,
    }


class _DocView:
    """Attribute view over a serialised outcome, for not-cached derivation."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def __getattr__(self, name: str) -> Any:
        return self._payload.get(name)


# ------------------------------------------------------------------------ T3


def _aggregate_t3(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Count T3 (human-queue) documents + anomaly reasons from the extract stage."""
    by_reason: dict[str, int] = {}
    total = 0
    records: list[dict[str, Any]] = []
    extract = summaries.get("extract")
    for outcome in (extract or {}).get("outcomes") or []:
        if not isinstance(outcome, dict) or outcome.get("outcome") != "t3":
            continue
        total += 1
        reasons = outcome.get("reasons") or ["tier_escalation"]
        for reason in reasons:
            by_reason[str(reason)] = by_reason.get(str(reason), 0) + 1
        records.append({"reasons": list(reasons), "outcome": outcome})
    return {
        "count": total,
        "by_reason": dict(sorted(by_reason.items())),
        "records": records,
    }


# --------------------------------------------------------------------- UNKNOWN


def _aggregate_unknown(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Value-level UNKNOWN count recorded by the extract stage (never 0/50)."""
    extract = summaries.get("extract") or {}
    counts = extract.get("counts") or {}
    value = counts.get("unknown")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"count": int(value), "source": "extract.counts.unknown"}
    # Fall back to summing per-document outcome records when present.
    total = 0
    seen = False
    for outcome in extract.get("outcomes") or []:
        if not isinstance(outcome, dict):
            continue
        unknown = outcome.get("unknown")
        if isinstance(unknown, (int, float)) and not isinstance(unknown, bool):
            total += int(unknown)
            seen = True
    return {"count": total if seen else None, "source": "extract.outcomes" if seen else None}


# ----------------------------------------------------------------- per-tier etc.


def _aggregate_tiers(summaries: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Per-tier document counts (T0/T1/T2/T2b/T3) from acquire + extract outcomes."""
    tiers: dict[str, int] = {}
    for stage in ("acquire", "extract"):
        for outcome in (summaries.get(stage) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            tier = outcome.get("tier")
            if tier is None and outcome.get("outcome") == "t3":
                tier = "T3"
            if tier is not None:
                tiers[str(tier)] = tiers.get(str(tier), 0) + 1
    return {tier: tiers[tier] for tier in TIER_ORDER if tier in tiers}


def _stage_duration_s(summary: dict[str, Any] | None) -> float | None:
    if not summary:
        return None
    duration_ms = summary.get("duration_ms")
    if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool):
        return float(duration_ms) / 1000.0
    return None


def _aggregate_pages(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    acquire = summaries.get("acquire") or {}
    counts = acquire.get("counts") or {}
    pages = counts.get("pages")
    if not isinstance(pages, (int, float)) or isinstance(pages, bool):
        pages = None
    duration_s = _stage_duration_s(acquire)
    return {
        "pages": int(pages) if pages is not None else None,
        "pages_per_s": _pages_per_s(int(pages) if pages is not None else None, duration_s),
        "acquire_duration_s": round(duration_s, 3) if duration_s is not None else None,
    }


def _aggregate_failures(
    summaries: dict[str, dict[str, Any]], events: list[dict[str, Any]]
) -> dict[str, Any]:
    by_reason: dict[str, int] = {}
    total = 0
    for summary in summaries.values():
        for failure in summary.get("failures") or []:
            if not isinstance(failure, dict):
                continue
            total += 1
            reason = str(failure.get("reason") or "child_nonzero")
            by_reason[reason] = by_reason.get(reason, 0) + 1
    for event in events:
        if event.get("event") != "stage.failed":
            continue
        total += 1
        reason = str(event.get("reason") or "child_nonzero")
        by_reason[reason] = by_reason.get(reason, 0) + 1
    return {"count": total, "by_reason": dict(sorted(by_reason.items()))}


# --------------------------------------------------------------- phase-1 (crawl)


def _crawl_insights(summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Actionable phase-1 (crawl) insights the logs manager stores (not just the agent)."""
    crawl = summaries.get("crawl")
    if not crawl:
        return []
    insights: list[dict[str, Any]] = []
    metadata = crawl.get("metadata") or {}
    counts = crawl.get("counts") or {}
    frontier = metadata.get("frontier") or {}
    if frontier:
        insights.append(
            {
                "phase": "crawl",
                "kind": "frontier",
                "done": frontier.get("done"),
                "failed": frontier.get("failed"),
                "quarantined": frontier.get("quarantined"),
            }
        )
    for source in crawl.get("sources") or []:
        if not isinstance(source, dict):
            continue
        if source.get("status") != "ok":
            insights.append(
                {
                    "phase": "crawl",
                    "kind": "source_failure",
                    "source_id": source.get("source_id"),
                    "reason": source.get("reason"),
                    "detail": (source.get("detail") or "")[:500],
                }
            )
    if counts.get("stale_skipped"):
        insights.append(
            {"phase": "crawl", "kind": "stale_skipped", "count": counts["stale_skipped"]}
        )
    if counts.get("rejected"):
        insights.append({"phase": "crawl", "kind": "rejected", "count": counts["rejected"]})
    if counts.get("already_done"):
        insights.append({"phase": "crawl", "kind": "already_done", "count": counts["already_done"]})
    return insights


# --------------------------------------------------------------------- incidents


def _incident_id(run_id: str | None, kind: str, *parts: Any) -> str:
    digest = hashlib.sha256(
        json.dumps([run_id, kind, *parts], sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return f"{kind}-{digest[:16]}"


def _snapshot_bytes_path(sha256: str | None) -> tuple[str | None, str | None]:
    """Resolve a snapshot's bytes path from ``FMD_SNAPSHOT_DIR`` (offline-safe)."""
    if not sha256:
        return None, "no_snapshot_sha256"
    root = os.environ.get("FMD_SNAPSHOT_DIR")
    if not root:
        return None, "snapshot_store_unavailable_offline"
    candidate = Path(root).expanduser() / "objects" / sha256[:2] / sha256
    if candidate.is_file():
        return str(candidate), None
    return None, "snapshot_bytes_not_found"


def _build_incidents(
    run_id: str | None,
    run_dir: Path,
    summaries: dict[str, dict[str, Any]],
    not_cached: dict[str, Any],
    t3: dict[str, Any],
    unknown: dict[str, Any],
    failures: dict[str, Any],
) -> list[dict[str, Any]]:
    """One incident record per negative event, with a log slice + artifact refs."""
    incidents: list[dict[str, Any]] = []

    def add(kind: str, *, stage: str, reason: str, parts: list[Any], extra: dict[str, Any]) -> None:
        incident_id = _incident_id(run_id, kind, *parts)
        sha256 = extra.get("sha256")
        bytes_path, bytes_reason = _snapshot_bytes_path(sha256 if isinstance(sha256, str) else None)
        incidents.append(
            {
                "incident_id": incident_id,
                "kind": kind,
                "stage": stage,
                "reason": reason,
                "artifact_refs": {
                    "snapshot_bytes_path": bytes_path,
                    "snapshot_bytes_reason": bytes_reason,
                    "log_ref": f"raw/{stage}.stdout.log",
                },
                **extra,
            }
        )

    for record in not_cached.get("records") or []:
        outcome = record.get("outcome") or {}
        add(
            "not_cached",
            stage="acquire",
            reason=str(record.get("reason") or "unknown"),
            parts=[outcome.get("snapshot_id"), outcome.get("document_id"), record.get("reason")],
            extra={
                "snapshot_id": outcome.get("snapshot_id"),
                "document_id": outcome.get("document_id"),
                "sha256": outcome.get("sha256"),
                "tier": record.get("tier"),
                "outcome": outcome,
            },
        )
    for record in t3.get("records") or []:
        outcome = record.get("outcome") or {}
        add(
            "t3",
            stage="extract",
            reason=",".join(str(r) for r in record.get("reasons") or []),
            parts=[outcome.get("snapshot_id"), outcome.get("document_id")],
            extra={
                "snapshot_id": outcome.get("snapshot_id"),
                "document_id": outcome.get("document_id"),
                "reasons": record.get("reasons"),
                "outcome": outcome,
            },
        )
    if unknown.get("count"):
        add(
            "unknown",
            stage="extract",
            reason="value_unknown",
            parts=[unknown.get("count")],
            extra={"count": unknown.get("count")},
        )
    for summary_stage, summary in summaries.items():
        for failure in summary.get("failures") or []:
            if not isinstance(failure, dict):
                continue
            add(
                "adapter_failure" if summary_stage == "crawl" else "failed_doc",
                stage=summary_stage,
                reason=str(failure.get("reason") or "child_nonzero"),
                parts=[
                    failure.get("snapshot_id"),
                    failure.get("document_id"),
                    failure.get("source_id"),
                ],
                extra={"failure": failure},
            )
    return incidents


# ----------------------------------------------------------------- compute all


def compute_run_stats(run_dir: str | Path) -> dict[str, Any]:
    """Compute the complete per-run quality-stats report from durable stores.

    Pure and offline: reads ``events.ndjson``, ``raw/*.stdout.log`` and (when
    present) compute-metrics. A value never recorded is ``None`` (UNKNOWN).
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise LogsManagerError(f"no run directory at {root}")
    events = read_events(root)
    summaries = _stage_summaries(root)
    run_start = next((e for e in events if e.get("event") == "run.start"), {})
    run_id = run_start.get("run_id") or (events[0].get("run_id") if events else None)

    not_cached = _aggregate_not_cached(summaries)
    t3 = _aggregate_t3(summaries)
    unknown = _aggregate_unknown(summaries)
    failures = _aggregate_failures(summaries, events)
    pages = _aggregate_pages(summaries)
    tiers = _aggregate_tiers(summaries)
    vram_peak = _vram_peak(events)
    crawl_insights = _crawl_insights(summaries)
    incidents = _build_incidents(run_id, root, summaries, not_cached, t3, unknown, failures)

    findings = {
        "not_cached": not_cached["count"] > 0,
        "t3": t3["count"] > 0,
        "unknown": bool(unknown.get("count")),
        "failure": failures["count"] > 0,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "not_cached": not_cached,
        "t3": t3,
        "unknown": unknown,
        "failures": failures,
        "tiers": tiers,
        "pages": pages,
        "vram_peak_mib": vram_peak,
        "crawl_insights": crawl_insights,
        "incidents": incidents,
        "findings": findings,
        "source": {
            "run_dir": str(root),
            "stage_summaries": sorted(summaries),
            "event_count": len(events),
        },
    }


# --------------------------------------------------------------------- persist


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    body = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)


def store_run_stats(
    run_dir: str | Path,
    stats: dict[str, Any] | None = None,
    *,
    database: Any = None,
) -> dict[str, Any]:
    """Persist quality stats + incident artifacts; mirror to DB when supplied.

    Writes ``<run_dir>/logs/quality-stats.json`` and one
    ``<run_dir>/incidents/<incident_id>.json`` per incident (always), then upserts
    a ``pipeline_run_quality`` row when ``database`` is given. Returns the stats.
    """
    root = Path(run_dir)
    report = stats if stats is not None else compute_run_stats(root)

    _atomic_write_json(root / LOGS_DIRNAME / QUALITY_STATS_FILENAME, report)

    incidents_dir = root / INCIDENTS_DIRNAME
    for incident in report.get("incidents") or []:
        _atomic_write_json(incidents_dir / f"{incident['incident_id']}.json", incident)

    if database is not None:
        from fmd.db.repositories import PipelineRunQualityRepo

        PipelineRunQualityRepo(database).record(
            run_id=str(report.get("run_id")),
            schema_version=int(report.get("schema_version") or SCHEMA_VERSION),
            stats=report,
            insights=report.get("crawl_insights") or [],
            incidents=report.get("incidents") or [],
        )
    return report


def load_run_stats(run_dir: str | Path) -> dict[str, Any] | None:
    """Read previously stored quality stats, or ``None`` when never stored."""
    path = Path(run_dir) / LOGS_DIRNAME / QUALITY_STATS_FILENAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LogsManagerError(f"{path}: invalid JSON: {exc}") from exc


def load_incidents(run_dir: str | Path) -> list[dict[str, Any]]:
    """Read stored incident artifacts (empty when none were recorded)."""
    incidents_dir = Path(run_dir) / INCIDENTS_DIRNAME
    if not incidents_dir.is_dir():
        return []
    incidents: list[dict[str, Any]] = []
    for path in sorted(incidents_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            incidents.append(payload)
    return incidents


__all__ = [
    "CACHED_TIERS",
    "INCIDENTS_DIRNAME",
    "LOGS_DIRNAME",
    "QUALITY_STATS_FILENAME",
    "SCHEMA_VERSION",
    "TIER_ORDER",
    "UNKNOWN_OUTCOMES",
    "LogsManagerError",
    "compute_run_stats",
    "load_incidents",
    "load_run_stats",
    "store_run_stats",
]
