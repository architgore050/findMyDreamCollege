"""Logs manager: compute + persist per-run aggregate quality stats (docs 21/22).

The phase-improvement loop checks four quality signals every phase. This module
is the component that *computes and stores* those signals per run, so they are
queryable later instead of living only in an agent's head:

* **not-cached count + exact reason** for every ``cache_store_skipped`` (tier,
  ``needs_review``, ``ocr_anomaly``, ``fallback_from``, ``is_empty``,
  ``tier_uncached``, ``store_refusal``, ``engine_unpinned``). Not-caching is a
  QUALITY SIGNAL FAILURE to investigate, never a benign skip.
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
RAW_DIRNAME = "raw"
SUMMARY_FILENAME = "summary.json"
QUALITY_STATS_FILENAME = "quality-stats.json"

#: FieldOutcome.outcome values that mean "the value is UNKNOWN" (a first-class
#: value, never 0/50). ``resolved``/``rejected`` are known outcomes.
UNKNOWN_OUTCOMES = frozenset({"unresolved", "ambiguous", "abstained"})

#: The four structured abstain reason codes (``fmd.extract.schemas.base``).
#: Kept as data here (and in a fixed order) so a report always shows the same
#: source-vs-pipeline split, even when a reason has zero observed flags.
ABSTAIN_REASONS = ("not_in_source", "not_visible", "not_requested", "extraction_failed")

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
    """Map stage id -> its summary (the last JSON line of ``raw/NN-<stage>.stdout.log``).

    A standalone ``fmd <phase>`` run that was never captured has no ``raw/`` but
    does have a ``summary.json`` — which is exactly that stage's summary. It is
    used as a fallback so quality stats are correct even without capture.
    """
    raw_dir = run_dir / "raw"
    summaries: dict[str, dict[str, Any]] = {}
    if raw_dir.is_dir():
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
    if not summaries:
        summary_path = run_dir / SUMMARY_FILENAME
        if summary_path.is_file():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and payload.get("stage") and "counts" in payload:
                summaries[str(payload["stage"])] = payload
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
    reason is preserved — never collapsed to a bare "skipped". A real PDF whose
    tier is simply not cacheable (T0 native parser) is ``tier_uncached`` with
    its tier attached, never ``not_pdf``.
    """
    tier = getattr(doc, "tier", None)
    fallback_from = getattr(doc, "fallback_from", None)
    needs_review = bool(getattr(doc, "needs_review", False))
    ocr_anomaly = bool(getattr(doc, "ocr_anomaly", False))
    is_empty = bool(getattr(doc, "is_empty", False))
    store_refusal = info.get("store_refusal")
    tier_uncached = (tier not in CACHED_TIERS) or fallback_from is not None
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
        reason = "tier_uncached"
    else:
        reason = "tier"

    return {
        "reason": reason,
        "tier": tier,
        "needs_review": needs_review,
        "ocr_anomaly": ocr_anomaly,
        "fallback_from": fallback_from,
        "is_empty": is_empty,
        "tier_uncached": tier_uncached,
        "store_refusal": store_refusal,
        "engine_unpinned": engine_unpinned,
    }


def _aggregate_not_cached(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Count not-cached documents by exact reason across conversion stages.

    ``extract_batched`` runs its own acquisition window, so its outcomes carry
    the same ``converted`` + ``not_cached`` records as a standalone acquire.
    """
    by_reason: dict[str, int] = {}
    by_tier: dict[str, int] = {}
    total = 0
    records: list[dict[str, Any]] = []
    for stage_name in ("acquire", "extract_batched"):
        acquire = summaries.get(stage_name)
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
    """Count T3 (human-queue) documents + anomaly reasons across stages.

    The extract stage records an explicit ``outcome == "t3"`` with escalation
    reasons. A standalone ``fmd acquire`` never runs extract, but it still
    converts T3-tier documents (``tier == "T3"``, parked ``needs_review``): those
    are counted here too so a standalone phase run reports its human-queue load
    instead of a false zero. ``extract_batched`` does both halves in one run, so
    a document is counted **once** (by snapshot id) even when the acquire and
    extract halves both saw it.
    """
    by_reason: dict[str, int] = {}
    total = 0
    records: list[dict[str, Any]] = []
    seen: set[Any] = set()

    def add(stage: str, outcome: dict[str, Any], reasons: list[str]) -> None:
        nonlocal total
        snapshot_id = outcome.get("snapshot_id")
        key: Any = ("snapshot", snapshot_id) if snapshot_id is not None else id(outcome)
        if key in seen:
            return
        seen.add(key)
        total += 1
        for reason in reasons:
            by_reason[str(reason)] = by_reason.get(str(reason), 0) + 1
        records.append({"stage": stage, "reasons": list(reasons), "outcome": outcome})

    for stage_name in ("extract", "extract_batched"):
        for outcome in (summaries.get(stage_name) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict) or outcome.get("outcome") != "t3":
                continue
            add(stage_name, outcome, list(outcome.get("reasons") or ["tier_escalation"]))

    for stage_name in ("acquire", "extract_batched"):
        for outcome in (summaries.get(stage_name) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict) or outcome.get("tier") != "T3":
                continue
            not_cached = outcome.get("not_cached") or {}
            add(stage_name, outcome, [str(not_cached.get("reason") or "needs_review")])

    return {
        "count": total,
        "by_reason": dict(sorted(by_reason.items())),
        "records": records,
    }


# --------------------------------------------------------------------- UNKNOWN


def _aggregate_unknown(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Value-level UNKNOWN count recorded by the extract stage (never 0/50)."""
    for stage_name in ("extract", "extract_batched"):
        extract = summaries.get(stage_name) or {}
        counts = extract.get("counts") or {}
        value = counts.get("unknown")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return {"count": int(value), "source": f"{stage_name}.counts.unknown"}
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
        if seen:
            return {"count": total, "source": f"{stage_name}.outcomes"}
    return {"count": None, "source": None}


# ------------------------------------------------------- structured abstain flags


def _aggregate_flags(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate structured abstain reasons per run (source vs pipeline faults).

    A field can be empty for three very different reasons, and the reason is
    what decides the next action: ``not_in_source`` means find better source
    data, ``not_visible`` means the conversion/window lost readable text,
    ``not_requested`` means the document kind never carried the field, and
    ``extraction_failed`` means the prompt/model could not turn readable text
    into one exact quote. ``unflagged`` keeps the legacy silent nulls countable
    so a prompt that stopped emitting flags is visible, not hidden.

    Read from each extract outcome's ``flags`` (the full model output per
    field); older summaries that only carry ``flags_by_reason`` are counted
    from the aggregate with no per-field record.
    """
    by_reason: dict[str, int] = {}
    by_field: dict[str, int] = {}
    unflagged = 0
    records: list[dict[str, Any]] = []
    stages: set[str] = set()

    def bump(reason: str, field_name: str | None) -> None:
        by_reason[reason] = by_reason.get(reason, 0) + 1
        if field_name:
            by_field[field_name] = by_field.get(field_name, 0) + 1

    for stage_name in ("extract", "extract_batched"):
        extract = summaries.get(stage_name)
        if not extract:
            continue
        stages.add(stage_name)
        for outcome in extract.get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            if isinstance(outcome.get("abstain_unflagged"), (int, float)) and not isinstance(
                outcome.get("abstain_unflagged"), bool
            ):
                unflagged += int(outcome["abstain_unflagged"])
            flags = outcome.get("flags")
            if isinstance(flags, list):
                for flag in flags:
                    if not isinstance(flag, dict):
                        continue
                    reason = str(flag.get("reason_code") or "unclassified")
                    field_name = flag.get("field")
                    bump(reason, field_name if isinstance(field_name, str) else None)
                    records.append(
                        {
                            "stage": stage_name,
                            "snapshot_id": outcome.get("snapshot_id"),
                            "document_id": outcome.get("document_id"),
                            "extraction_id": outcome.get("extraction_id"),
                            "field": field_name,
                            "predicate": flag.get("predicate"),
                            "reason_code": reason,
                            "reason_text": flag.get("reason_text"),
                            "pages_examined": flag.get("pages_examined"),
                            "window": flag.get("window"),
                            "quote": flag.get("quote"),
                            "outcome_detail": flag.get("outcome_detail"),
                            "model_output": {
                                "reason_code": flag.get("reason_code"),
                                "reason_text": flag.get("reason_text"),
                                "pages_examined": flag.get("pages_examined"),
                            },
                        }
                    )
                continue
            # Older summaries: only the per-reason counts survived.
            counts = outcome.get("flags_by_reason")
            if isinstance(counts, dict):
                for reason, count in counts.items():
                    if not isinstance(count, (int, float)) or isinstance(count, bool):
                        continue
                    for _ in range(int(count)):
                        bump(str(reason), None)
                    records.append(
                        {
                            "stage": stage_name,
                            "snapshot_id": outcome.get("snapshot_id"),
                            "document_id": outcome.get("document_id"),
                            "extraction_id": outcome.get("extraction_id"),
                            "reason_code": str(reason),
                            "count": int(count),
                            "model_output": None,
                        }
                    )

    ordered: dict[str, int] = {}
    for reason in ABSTAIN_REASONS:
        if reason in by_reason:
            ordered[reason] = by_reason[reason]
    for reason in sorted(by_reason):
        if reason not in ordered:
            ordered[reason] = by_reason[reason]

    return {
        "count": sum(by_reason.values()),
        "by_reason": ordered,
        "by_field": dict(sorted(by_field.items())),
        "unflagged": unflagged,
        "stages": sorted(stages),
        "records": records,
    }


# ----------------------------------------------------------------- per-tier etc.


def _aggregate_tiers(summaries: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Per-tier document counts (T0/T1/T2/T2b/T3) from acquire + extract outcomes."""
    tiers: dict[str, int] = {}
    seen: set[Any] = set()
    for stage in ("acquire", "extract", "extract_batched"):
        for outcome in (summaries.get(stage) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            tier = outcome.get("tier")
            if tier is None and outcome.get("outcome") == "t3":
                tier = "T3"
            if tier is None:
                continue
            snapshot_id = outcome.get("snapshot_id")
            key: Any = ("snapshot", snapshot_id) if snapshot_id is not None else id(outcome)
            if key in seen:
                continue
            seen.add(key)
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
    """Pages processed + conversion throughput from the stage that converted.

    A standalone acquire records ``pages``; an ``extract_batched`` run records
    ``pages`` (processed), ``pages_converted`` (live conversion only) and, in
    metadata, the conversion-only seconds. ``pages_per_s`` keeps its historical
    definition (pages over the stage duration); ``pages_converted_per_s`` is the
    honest converter throughput (converted pages over conversion time).
    """
    summary: dict[str, Any] = {}
    for stage_name in ("acquire", "extract_batched", "extract"):
        candidate = summaries.get(stage_name) or {}
        counts = candidate.get("counts") or {}
        pages = counts.get("pages")
        if isinstance(pages, (int, float)) and not isinstance(pages, bool):
            summary = candidate
            break
    counts = summary.get("counts") or {}
    metadata = summary.get("metadata") or {}
    pages = counts.get("pages")
    if not isinstance(pages, (int, float)) or isinstance(pages, bool):
        pages = None
    converted = counts.get("pages_converted")
    if not isinstance(converted, (int, float)) or isinstance(converted, bool):
        converted = None
    conversion_s = metadata.get("conversion_seconds")
    if not isinstance(conversion_s, (int, float)) or isinstance(conversion_s, bool):
        conversion_s = None
    duration_s = _stage_duration_s(summary)
    return {
        "pages": int(pages) if pages is not None else None,
        "pages_converted": int(converted) if converted is not None else None,
        "pages_per_s": _pages_per_s(int(pages) if pages is not None else None, duration_s),
        "pages_converted_per_s": _pages_per_s(
            int(converted) if converted is not None else None,
            float(conversion_s) if conversion_s is not None else None,
        ),
        "acquire_duration_s": round(duration_s, 3) if duration_s is not None else None,
        "conversion_s": round(float(conversion_s), 3) if conversion_s is not None else None,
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
    flags: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One incident record per negative event, with a log slice + artifact refs."""
    incidents: list[dict[str, Any]] = []

    def add(
        kind: str,
        *,
        stage: str,
        reason: str,
        parts: list[Any],
        extra: dict[str, Any],
        artifact_refs: dict[str, Any] | None = None,
    ) -> None:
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
                    **(artifact_refs or {}),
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
    for record in (flags or {}).get("records") or []:
        stage = str(record.get("stage") or "extract")
        extraction_id = record.get("extraction_id")
        add(
            "abstain_flag",
            stage=stage,
            reason=str(record.get("reason_code") or "unclassified"),
            parts=[
                record.get("snapshot_id"),
                record.get("document_id"),
                record.get("field"),
                record.get("reason_code"),
                record.get("window"),
            ],
            extra={
                "snapshot_id": record.get("snapshot_id"),
                "document_id": record.get("document_id"),
                "extraction_id": extraction_id,
                "field": record.get("field"),
                "predicate": record.get("predicate"),
                "input_quote": record.get("quote"),
                "pages_examined": record.get("pages_examined"),
                "window": record.get("window"),
                "reason_text": record.get("reason_text"),
                "outcome_detail": record.get("outcome_detail"),
                "model_output": record.get("model_output"),
            },
            artifact_refs=(
                {"extraction_structure_ref": (f"extractions/{extraction_id}/structure_json.flags")}
                if extraction_id is not None
                else None
            ),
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


def _read_events_or_synthesise(root: Path) -> list[dict[str, Any]]:
    """Read ``events.ndjson``, or synthesise it from ``summary.json`` when absent.

    A standalone ``fmd <phase>`` run writes only ``summary.json``; synthesising
    the same minimal stream the capture path writes lets the logs manager compute
    quality stats for an uncaptured standalone run directory too. A real
    ``events.ndjson`` is always preferred.
    """
    if (root / "events.ndjson").is_file():
        return read_events(root)
    summary_path = root / SUMMARY_FILENAME
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise LogsManagerError(f"{summary_path}: invalid JSON: {exc}") from exc
        return events_from_summary(summary, run_dir=root)
    return []


def compute_run_stats(run_dir: str | Path) -> dict[str, Any]:
    """Compute the complete per-run quality-stats report from durable stores.

    Pure and offline: reads ``events.ndjson``, ``raw/*.stdout.log`` and (when
    present) compute-metrics. A value never recorded is ``None`` (UNKNOWN).
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise LogsManagerError(f"no run directory at {root}")
    events = _read_events_or_synthesise(root)
    summaries = _stage_summaries(root)
    run_start = next((e for e in events if e.get("event") == "run.start"), {})
    run_id = run_start.get("run_id") or (events[0].get("run_id") if events else None)

    not_cached = _aggregate_not_cached(summaries)
    t3 = _aggregate_t3(summaries)
    unknown = _aggregate_unknown(summaries)
    flags = _aggregate_flags(summaries)
    failures = _aggregate_failures(summaries, events)
    pages = _aggregate_pages(summaries)
    tiers = _aggregate_tiers(summaries)
    vram_peak = _vram_peak(events)
    crawl_insights = _crawl_insights(summaries)
    incidents = _build_incidents(run_id, root, summaries, not_cached, t3, unknown, failures, flags)

    findings = {
        "not_cached": not_cached["count"] > 0,
        "t3": t3["count"] > 0,
        "unknown": bool(unknown.get("count")),
        "abstain_flags": flags["count"] > 0,
        "failure": failures["count"] > 0,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "not_cached": not_cached,
        "t3": t3,
        "unknown": unknown,
        "abstain_flags": flags,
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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------- standalone phase runs

#: Per-stage event categories, so a synthesised ``stage.start`` carries the same
#: ``categories`` a real ``fmd pipeline run`` would (GPU-idle analysis keys off
#: these). Unknown stages get an empty tuple (UNKNOWN, never a false "gpu").
_STAGE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "crawl": ("network", "frontier"),
    "acquire": ("gpu", "ocr"),
    "extract": ("gpu", "llm"),
    "extract_batched": ("gpu", "llm", "ocr"),
    "verify": ("gpu", "llm"),
    "score": ("cpu",),
    "plan": ("cpu",),
    "ingest": ("network",),
}

#: The items-out counter a stage reports (mirrors ``pipeline.py`` count_key).
_STAGE_COUNT_KEY: dict[str, str] = {
    "crawl": "planned",
    "acquire": "parsed",
    "extract": "extracted",
    "extract_batched": "extracted",
    "verify": "verified",
    "score": "programmes",
    "plan": "planned",
    "ingest": "inserted",
}

#: ``RunSummary.effective`` keys — a crawl's real-work signal.
_EFFECTIVE_COUNT_KEYS = ("fetched", "stored", "deduped", "not_modified", "rejected")


def _summary_items_out(stage: str, counts: dict[str, Any]) -> int | None:
    """The stage's items-out from a summary's counts (UNKNOWN when absent)."""
    key = _STAGE_COUNT_KEY.get(stage)
    if (
        key is not None
        and isinstance(counts.get(key), (int, float))
        and not isinstance(counts.get(key), bool)
    ):
        return int(counts[key])
    if stage == "crawl":
        present = [k for k in _EFFECTIVE_COUNT_KEYS if k in counts]
        if present:
            return sum(int(counts[k]) for k in present)
    return None


def events_from_summary(
    summary: dict[str, Any], *, run_dir: str | Path | None = None
) -> list[dict[str, Any]]:
    """Synthesise a minimal ``events.ndjson`` stream from a standalone summary.

    A standalone ``fmd acquire --phased`` (and any standalone phase command)
    writes only ``summary.json`` — no ``events.ndjson`` — so ``fmd pipeline
    insights`` (which is event-derived) cannot read it. This builds the smallest
    honest event stream (``run.start`` → ``stage.start`` → ``stage.end`` →
    ``run.end``) from the summary the stage already produced, so the existing
    insights + logs-manager machinery works unchanged. No value is invented: a
    counter absent from the summary stays ``None`` (UNKNOWN).

    ``stage.end``/``run.end`` use ``status=ok`` iff ``summary['ok']`` is truthy;
    a failed standalone run is recorded as failed, never green.
    """
    stage = str(summary.get("stage") or "acquire")
    run_id = summary.get("run_id")
    started_at = summary.get("started_at")
    finished_at = summary.get("finished_at") or started_at
    duration_ms = summary.get("duration_ms")
    duration_s = (
        round(float(duration_ms) / 1000.0, 3)
        if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool)
        else None
    )
    counts = summary.get("counts") or {}
    ok = bool(summary.get("ok", not summary.get("failures")))
    categories = list(_STAGE_CATEGORIES.get(stage, ()))
    items_in = counts.get("selected", counts.get("planned"))
    items_out = _summary_items_out(stage, counts)
    throughput = round(items_out / duration_s, 3) if items_out is not None and duration_s else None
    base = {"run_id": run_id, "ts": started_at}
    events: list[dict[str, Any]] = [
        {
            **base,
            "event": "run.start",
            "chain": [stage],
            "started_at": started_at,
            "dry_run": bool(summary.get("dry_run")),
            "log_dir": str(run_dir) if run_dir is not None else None,
            "git_sha": (summary.get("metadata") or {}).get("git_sha"),
            "config_sha256": (summary.get("metadata") or {}).get("config_sha256"),
        },
        {
            **base,
            "event": "stage.start",
            "index": 1,
            "stage": stage,
            "categories": categories,
            "count_key": _STAGE_COUNT_KEY.get(stage),
            "items_in": items_in,
            "started_at": started_at,
        },
        {
            "run_id": run_id,
            "ts": finished_at,
            "event": "stage.end",
            "index": 1,
            "stage": stage,
            "counts": dict(counts),
            "duration_s": duration_s,
            "items_in": items_in,
            "items_out": items_out,
            "throughput_per_s": throughput,
            "progress_events": 0,
            "returncode": 0 if ok else 1,
        },
        {
            "run_id": run_id,
            "ts": finished_at,
            "event": "run.end",
            "status": "ok" if ok else "failed",
            "exit_code": 0 if ok else 1,
            "duration_s": duration_s,
            "failure_reason": None if ok else "standalone_stage_failed",
        },
    ]
    return events


def _write_events(run_dir: Path, events: list[dict[str, Any]]) -> None:
    """Write ``events.ndjson`` (one JSON object per line, ``seq`` assigned)."""
    body = "".join(
        json.dumps({**event, "seq": index}, sort_keys=True, separators=(",", ":")) + "\n"
        for index, event in enumerate(events, 1)
    )
    _atomic_write_text(run_dir / "events.ndjson", body)


def capture_standalone_run(
    run_dir: str | Path,
    summary: dict[str, Any],
    *,
    raw_logs: dict[str, str] | None = None,
    database: Any = None,
) -> dict[str, Any]:
    """Persist the full logs-manager artifacts for a standalone phase run.

    A standalone ``fmd <phase>`` writes only ``summary.json``; this makes its run
    directory a first-class run the logs manager and ``fmd pipeline insights``
    can read:

    * always creates ``incidents/`` and ``raw/`` under the run dir;
    * writes the summary as ``raw/01-<stage>.stdout.log`` (the authoritative
      stage summary the logs manager aggregates not-cached/T3/tiers/pages from);
    * writes any captured child ``stdout``/``stderr`` to ``raw/`` (best-effort);
    * synthesises a minimal ``events.ndjson`` (only when none exists) so insights
      works unchanged;
    * computes + persists quality stats + incidents (and a DB row when given).

    Best-effort and never raises: an observability failure must not mask the run
    verdict. Returns the computed stats report (or ``{}`` on failure).
    """
    root = Path(run_dir)
    try:
        (root / RAW_DIRNAME).mkdir(parents=True, exist_ok=True)
        (root / INCIDENTS_DIRNAME).mkdir(parents=True, exist_ok=True)
        (root / LOGS_DIRNAME).mkdir(parents=True, exist_ok=True)

        stage = str(summary.get("stage") or "acquire")
        # The summary itself at the root: the canonical artifact a deep analysis
        # reads, and the fallback event source when events.ndjson is absent.
        _atomic_write_json(root / SUMMARY_FILENAME, summary)
        # The authoritative stage summary (last JSON line = the summary itself).
        _atomic_write_text(
            root / RAW_DIRNAME / f"01-{stage}.stdout.log",
            json.dumps(summary, sort_keys=True, default=str) + "\n",
        )
        # Captured child output, if any (names avoid the NN-<stage> pattern so
        # they are never mistaken for a stage summary).
        for name, text in (raw_logs or {}).items():
            if text:
                _atomic_write_text(root / RAW_DIRNAME / name, text)

        if not (root / "events.ndjson").is_file():
            _write_events(root, events_from_summary(summary, run_dir=root))

        return store_run_stats(root, database=database)
    except Exception:  # never mask the run verdict
        return {}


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

    if database is not None and report.get("run_id"):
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
    "ABSTAIN_REASONS",
    "CACHED_TIERS",
    "INCIDENTS_DIRNAME",
    "LOGS_DIRNAME",
    "QUALITY_STATS_FILENAME",
    "RAW_DIRNAME",
    "SCHEMA_VERSION",
    "SUMMARY_FILENAME",
    "TIER_ORDER",
    "UNKNOWN_OUTCOMES",
    "LogsManagerError",
    "capture_standalone_run",
    "compute_run_stats",
    "events_from_summary",
    "load_incidents",
    "load_run_stats",
    "store_run_stats",
]
