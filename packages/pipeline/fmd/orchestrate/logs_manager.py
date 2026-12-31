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
* **Context-vs-failure per document** (``context_failures``): each document's
  context size (tokens, with explicit ``token_source: measured|estimated``),
  windows, UNKNOWN values, rejected claims by reason, abstain/T3 flags,
  verification outcomes and the derived failure/claims rates, plus a
  context-size bucket aggregate. This is how the "large annual reports hold
  the most value and fail the most" question is measured instead of guessed:
  a document count is not a value count.

Durable stores (all read-only here):

* ``<run_dir>/events.ndjson`` — stage counts + ``resource.sample`` (VRAM). One
  log dir may hold several runs (a drain repeats the chain), so every event is
  scoped by its ``run_id`` and cycles are never mixed.
* ``<run_dir>/raw/<run_id>/NN-<stage>.stdout.log`` — the last JSON line is the
  stage summary (counts + metadata + outcomes + failures) the child printed.
  A standalone capture (one run per dir) keeps the flat ``raw/`` layout.
* ``data/compute-metrics/<run_id>.jsonl`` — optional supplementary metrics.

Persist: ``<run_dir>/logs/quality-stats.json`` (the latest report) +
``<run_dir>/logs/<run_id>/quality-stats.json`` (one report per run, never
overwritten) + ``<run_dir>/logs/context-failures.jsonl`` + ``incidents/*.json``
(always), and one ``pipeline_run_quality`` row per ``run_id`` (migration 0014)
when a database is supplied.
``schema_version`` 2 adds the ``context_failures`` block to the stats payload
(additive JSONB; no migration).

No LLM calls, no network, no estimates: a value that never appeared in a durable
store is ``None`` (UNKNOWN), never zero.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from fmd.orchestrate.ledger import counter_code
from fmd.orchestrate.pipeline_events import events_for_run, read_events
from fmd.paths import resolve_snapshot_dir

logger = logging.getLogger(__name__)

#: Bumped when the quality-stats report gains/changes fields (v3: peak RSS,
#: overall and per stage, so an OOM is attributable from the durable report;
#: v4: page-quarantine counts and shares, so pages a guard dropped are never
#: mistaken for a complete document; v5: whole-tree RSS peak beside the pid
#: peak, so a grandchild-heavy stage is not read as its small stage pid;
#: v6: rejection records carry top-level quote + snapshot sha, DB rejection
#: tuples are authoritative when a database is supplied, conversion peaks
#: may be declared by conversion windows, and field semantics are stated;
#: v7: the extract-stage rejection section is named ``stage_rejected_claims``
#: (``rejected_claims`` kept as a same-count alias) so it cannot be conflated
#: with the verify stage's ``verification_rejected``; UNKNOWN gains per-
#: document records, and refused/unknown incidents stamp snapshot shas).
SCHEMA_VERSION = 7
LOGS_DIRNAME = "logs"
INCIDENTS_DIRNAME = "incidents"
RAW_DIRNAME = "raw"
SUMMARY_FILENAME = "summary.json"
QUALITY_STATS_FILENAME = "quality-stats.json"
CONTEXT_FAILURES_FILENAME = "context-failures.jsonl"

#: FieldOutcome.outcome values that mean "the value is UNKNOWN" (a first-class
#: value, never 0/50). ``resolved``/``rejected`` are known outcomes.
UNKNOWN_OUTCOMES = frozenset({"unresolved", "ambiguous", "abstained"})

#: The four structured abstain reason codes (``fmd.extract.schemas.base``).
#: Kept as data here (and in a fixed order) so a report always shows the same
#: source-vs-pipeline split, even when a reason has zero observed flags.
ABSTAIN_REASONS = ("not_in_source", "not_visible", "not_requested", "extraction_failed")

#: Cacheable tiers (mirror of ``fmd.acquire.parse_cache.CACHED_TIERS``; kept as
#: data here so the logs manager never imports the acquire runtime). T3 is the
#: human queue and never yields a cacheable parse.
CACHED_TIERS = frozenset({"T0", "T1", "T2"})

#: Tiers counted per run (T2b is the OCR fallback tier; T3 is the human queue).
TIER_ORDER = ("T0", "T1", "T2", "T2b", "T3")

#: Context-size buckets for the per-document failure metrics, in tokens:
#: ``(label, lower_inclusive, upper_exclusive)``. Intervals are half-open, so
#: exactly 65536 tokens lands in ``64-128k``. A document whose context could
#: not be determined is bucketed as ``unknown`` (never treated as 0 tokens).
CONTEXT_BUCKETS: tuple[tuple[str, int | None, int | None], ...] = (
    ("<8k", None, 8_192),
    ("8-32k", 8_192, 32_768),
    ("32-64k", 32_768, 65_536),
    ("64-128k", 65_536, 131_072),
    ("128k+", 131_072, None),
)

#: Bucket for documents whose input context could not be determined.
UNKNOWN_CONTEXT_BUCKET = "unknown"

#: Conservative text-to-token estimate when the served GGUF tokenizer is not
#: available on this host (mirrors ``config/models.yaml:chunking``).
DEFAULT_CHARS_PER_TOKEN = 4.0

#: Outcome kinds that mean this document failed to produce an extraction.
DOCUMENT_FAILURE_OUTCOMES = frozenset(
    {"abstained", "t3", "acquisition_failed", "refused", "failed"}
)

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


def _read_stage_summaries(raw_dir: Path) -> dict[str, dict[str, Any]]:
    """Stage summaries in one raw dir (last JSON line of each NN-<stage> log)."""
    summaries: dict[str, dict[str, Any]] = {}
    if not raw_dir.is_dir():
        return summaries
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file():
            continue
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


def _summary_json(run_dir: Path) -> dict[str, Any] | None:
    """The run's root ``summary.json`` payload, or None when absent/invalid."""
    path = run_dir / SUMMARY_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _stage_summaries(
    run_dir: Path, *, run_id: str | None = None, latest_run_id: str | None = None
) -> dict[str, dict[str, Any]]:
    """Map stage id -> its summary for ONE run (never another cycle's).

    The current pipeline layout is ``raw/<run_id>/NN-<stage>.stdout.log``, so a
    log dir shared by several cycles keeps each run's summaries separate. Flat
    ``raw/`` is the standalone-capture (and legacy) layout and holds exactly one
    run's logs: the run in ``summary.json`` when present, else the latest run in
    ``events.ndjson``. It is read only for that owner; a run whose logs were
    overwritten gets no summaries (its values stay UNKNOWN), never another
    run's numbers.

    A standalone ``fmd <phase>`` run that was never captured has no ``raw/`` but
    does have a ``summary.json`` — which is exactly that stage's summary. It is
    used as a fallback so quality stats are correct even without capture.
    """
    if run_id is not None:
        summaries = _read_stage_summaries(run_dir / RAW_DIRNAME / run_id)
        if summaries:
            return summaries
    payload = _summary_json(run_dir)
    owner = (payload or {}).get("run_id") or latest_run_id
    if run_id is None or owner is None or owner == run_id:
        summaries = _read_stage_summaries(run_dir / RAW_DIRNAME)
        if summaries:
            return summaries
    if (
        payload is not None
        and payload.get("stage")
        and "counts" in payload
        and (run_id is None or payload.get("run_id") in (None, run_id))
    ):
        return {str(payload["stage"]): payload}
    return {}


#: Stages whose in-window VRAM is conversion work. Only samples from these
#: stages may be labelled a conversion peak; an extract/LLM stage's samples
#: measure the model server, however large they are.
_CONVERSION_STAGES = frozenset({"acquire"})


def _vram_peaks(
    events: Iterable[dict[str, Any]],
) -> tuple[float | None, float | None, float | None]:
    """``(conversion_peak, server_peak, restart_peak)`` VRAM (MiB).

    Samples the pipeline sampler marked ``post_exit`` (taken after the stage
    child exited — the sampler's final sample on stop) measure the host
    after the stage, e.g. a model server restarted inside the acquire
    window before the child died. They are the restart peak, never the
    conversion peak: attributing the restarted server's 14.7 GiB to a
    1.9 GiB conversion is exactly the misattribution this split exists to
    prevent. In-window samples from a converting stage (``acquire``) are the
    conversion peak; in-window samples from any other stage — extract is
    the measured case — measure the LLM server and are the server peak:
    labelling the server's 14 GiB a "conversion peak" for a stage that
    converts nothing is the same misattribution in the other direction.
    Samples without a stage are unattributed, hence server-side, never
    conversion. Either peak is ``None`` (UNKNOWN) when no sample of its
    kind exists.
    """
    conversion: float | None = None
    server: float | None = None
    restart: float | None = None
    for event in events:
        value = event.get("vram_used_mib")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if event.get("post_exit") is True:
            if restart is None or numeric > restart:
                restart = numeric
        elif str(event.get("stage") or "") in _CONVERSION_STAGES:
            if conversion is None or numeric > conversion:
                conversion = numeric
        elif server is None or numeric > server:
            server = numeric
    return conversion, server, restart


def _declared_conversion_peak(summaries: dict[str, dict[str, Any]]) -> float | None:
    """Conversion peak (MiB) self-reported by conversion windows, or ``None``.

    A batched run converts inside short CUDA windows nested in the
    ``extract_batched`` stage, whose 15 s resource samples measure the LLM
    server for most of the stage. The window itself samples VRAM while
    its conversion child runs and records ``vram_conversion_peak_mib``
    (phase-B window in summary metadata, per-cycle window timelines);
    that self-reported peak is conversion evidence the stage-level
    sampler cannot attribute. Acquire-stage event samples keep their
    existing semantics; this only adds window-declared peaks.
    """
    best: float | None = None

    def walk(node: Any, depth: int) -> None:
        nonlocal best
        if depth > 8:
            return
        if isinstance(node, dict):
            value = node.get("vram_conversion_peak_mib")
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and (best is None or float(value) > best)
            ):
                best = float(value)
            for child in node.values():
                walk(child, depth + 1)
        elif isinstance(node, list):
            for child in node:
                walk(child, depth + 1)

    for summary in summaries.values():
        if isinstance(summary, dict):
            walk(summary.get("metadata") or {}, 0)
    return best


def _vram_peak(events: Iterable[dict[str, Any]]) -> float | None:
    """In-window peak ``vram_used_mib`` (UNKNOWN if none sampled).

    Post-exit samples are excluded (see :func:`_vram_peaks`): the headline
    peak answers "how much VRAM did the stage's own work use", never "how
    much did the restarted server hold afterwards".
    """
    conversion, server, _restart = _vram_peaks(events)
    peaks = [peak for peak in (conversion, server) if peak is not None]
    return max(peaks) if peaks else None


def _rss_peak(events: Iterable[dict[str, Any]]) -> tuple[float | None, dict[str, float]]:
    """Peak host RSS (MiB) across ``resource.sample`` events, overall and per stage.

    The sampler records one sample per interval (and one final sample on stop),
    so the peak is the best durable answer to "which stage ate the RAM" when the
    host OOM killer takes the process. UNKNOWN (``None``) when nothing sampled.
    """
    peak: float | None = None
    by_stage: dict[str, float] = {}
    for event in events:
        value = event.get("rss_mib")
        if value is None:
            continue
        value = float(value)
        if peak is None or value > peak:
            peak = value
        stage = str(event.get("stage") or "unknown")
        if value > by_stage.get(stage, 0.0):
            by_stage[stage] = value
    return peak, dict(sorted(by_stage.items()))


def _rss_tree_peak(
    events: Iterable[dict[str, Any]],
) -> tuple[
    float | None,
    dict[str, float],
    dict[str, str],
    dict[str, str],
    float | None,
    dict[str, float],
    float | None,
    dict[str, float],
    dict[str, str],
    dict[str, str],
]:
    """Whole-tree RSS peaks (MiB): overall, conversion-phase and unit, per stage.

    Reads ``rss_tree_mib`` on ``resource.sample`` events and the stage-end
    ``rss_tree_peak_mib`` the pipeline records, taking the max of either —
    the overall peak, labelled distinctly from the single-pid
    ``rss_peak_mib``: a stage that spawned a ~1 GiB grandchild peaks here
    while its pid stays small.

    Two further peaks are held apart so post-window memory never
    masquerades as conversion memory:

    * conversion-phase: in-window samples only (``post_exit`` samples are
      the restarted server's, not the converter's), plus the stage-end
      ``rss_conversion_tree_peak_mib`` the pipeline froze while the child
      ran;
    * unit: the stage-end ``rss_unit_peak_mib`` read directly from the
      unit cgroup at stage end, which includes post-window work the stage
      started in the same unit (a restarted model server).

    UNKNOWN (``None``/empty) when nothing tree-shaped was ever sampled.
    """
    peak: float | None = None
    by_stage: dict[str, float] = {}
    source_by_stage: dict[str, str] = {}
    cgroup_by_stage: dict[str, str] = {}
    conversion_peak: float | None = None
    conversion_by_stage: dict[str, float] = {}
    unit_peak: float | None = None
    unit_by_stage: dict[str, float] = {}
    unit_source_by_stage: dict[str, str] = {}
    unit_cgroup_by_stage: dict[str, str] = {}

    def _numeric(raw: Any) -> float | None:
        return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None

    for event in events:
        kind = event.get("event")
        stage = str(event.get("stage") or "unknown")
        if kind == "resource.sample":
            raw_value, source_key, cgroup_key = (
                event.get("rss_tree_mib"),
                "rss_tree_source",
                "rss_tree_cgroup",
            )
            conversion_value = raw_value if event.get("post_exit") is not True else None
        elif kind in ("stage.end", "stage.failed"):
            raw_value, source_key, cgroup_key = (
                event.get("rss_tree_peak_mib"),
                "rss_tree_peak_source",
                "rss_tree_cgroup",
            )
            conversion_value = event.get("rss_conversion_tree_peak_mib")
            unit_value = _numeric(event.get("rss_unit_peak_mib"))
            if unit_value is not None:
                if unit_value >= unit_by_stage.get(stage, -1.0):
                    unit_by_stage[stage] = unit_value
                    if event.get("rss_unit_peak_source"):
                        unit_source_by_stage[stage] = str(event["rss_unit_peak_source"])
                    if event.get("rss_unit_cgroup"):
                        unit_cgroup_by_stage[stage] = str(event["rss_unit_cgroup"])
                if unit_peak is None or unit_value > unit_peak:
                    unit_peak = unit_value
        else:
            continue
        value = _numeric(raw_value)
        if value is not None:
            if value >= by_stage.get(stage, -1.0):
                by_stage[stage] = value
                if event.get(source_key):
                    source_by_stage[stage] = str(event[source_key])
                if event.get(cgroup_key):
                    cgroup_by_stage[stage] = str(event[cgroup_key])
            if peak is None or value > peak:
                peak = value
        converted = _numeric(conversion_value)
        if converted is not None:
            if converted >= conversion_by_stage.get(stage, -1.0):
                conversion_by_stage[stage] = converted
            if conversion_peak is None or converted > conversion_peak:
                conversion_peak = converted
    return (
        peak,
        dict(sorted(by_stage.items())),
        dict(sorted(source_by_stage.items())),
        dict(sorted(cgroup_by_stage.items())),
        conversion_peak,
        dict(sorted(conversion_by_stage.items())),
        unit_peak,
        dict(sorted(unit_by_stage.items())),
        dict(sorted(unit_source_by_stage.items())),
        dict(sorted(unit_cgroup_by_stage.items())),
    )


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
    tier is not cacheable (the T3 human queue, or a fallback parse) is
    ``tier_uncached`` with its tier attached, never ``not_pdf``.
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
        "review_reason": getattr(doc, "review_reason", None),
        "review_detail": getattr(doc, "review_detail", None),
        "anomaly_reasons": list(getattr(doc, "anomaly_reasons", ()) or ()),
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
            # ``needs_review`` is a conversion the cache refused (T3/human
            # queue): it still carries a not-cached record and must be counted
            # by its exact reason, never dropped from the stats.
            if outcome.get("outcome") not in {"converted", "needs_review"}:
                continue
            if outcome.get("stored"):
                continue
            record = outcome.get("not_cached")
            if not isinstance(record, dict):
                # Older summaries without the structured record: derive from fields.
                record = _not_cached_record(_DocView(outcome), outcome)
            reason = str(record.get("reason") or "unknown")
            tier = record.get("tier")
            coded = counter_code(reason)
            by_reason[coded] = by_reason.get(coded, 0) + 1
            if tier is not None:
                by_tier[str(tier)] = by_tier.get(str(tier), 0) + 1
            total += 1
            records.append({"reason": reason, "tier": tier, "outcome": outcome})
    # Tri-state (ARCH-24): no acquire/extract_batched summary means the
    # stage never ran — count is UNKNOWN (None), never a fabricated 0.
    observed = any(summaries.get(name) is not None for name in ("acquire", "extract_batched"))
    return {
        "count": total if observed else None,
        "observed": observed,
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
            # by_reason keys are counter codes; the record keeps the reasons
            # exactly as the outcome carried them (legacy prose included).
            coded = counter_code(str(reason))
            by_reason[coded] = by_reason.get(coded, 0) + 1
        records.append({"stage": stage, "reasons": list(reasons), "outcome": outcome})

    for stage_name in ("extract", "extract_batched"):
        for outcome in (summaries.get(stage_name) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict) or outcome.get("outcome") != "t3":
                continue
            add(stage_name, outcome, list(outcome.get("reasons") or ["tier_escalation"]))

    for stage_name in ("acquire", "extract_batched"):
        for outcome in (summaries.get(stage_name) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            # A T3 parse is either explicitly ``needs_review`` (the parked
            # outcome) or the legacy ``converted`` row whose tier is T3.
            if outcome.get("outcome") != "needs_review" and outcome.get("tier") != "T3":
                continue
            not_cached = outcome.get("not_cached") or {}
            review = outcome.get("review") or {}
            reasons = [str(reason) for reason in outcome.get("reasons") or []]
            reasons.extend(str(reason) for reason in review.get("reasons") or [])
            reasons.extend(str(reason) for reason in not_cached.get("anomaly_reasons") or [])
            if not_cached.get("review_reason"):
                reasons.append(str(not_cached["review_reason"]))
            if not reasons:
                reasons = [str(not_cached.get("reason") or "needs_review")]
            add(stage_name, outcome, list(dict.fromkeys(reasons)))

    # Tri-state (ARCH-24): no extract/extract_batched/acquire summary means
    # no conversion stage was observed — UNKNOWN (None), never 0.
    observed = any(
        summaries.get(name) is not None for name in ("extract", "extract_batched", "acquire")
    )
    return {
        "count": total if observed else None,
        "observed": observed,
        "by_reason": dict(sorted(by_reason.items())),
        "records": records,
    }


# --------------------------------------------------------------------- UNKNOWN


def _aggregate_unknown(
    summaries: dict[str, dict[str, Any]],
    *,
    document_context: Any = None,
) -> dict[str, Any]:
    """Value-level UNKNOWN count recorded by the extract stage (never 0/50).

    Per-document ``records`` (one per outcome carrying an UNKNOWN count,
    snapshot sha stamped from the outcome or the document-context DB join)
    let unknown incidents resolve artifacts instead of one aggregate
    incident with ``no_snapshot_sha256``. The aggregate ``count`` remains
    the stage total; record counts sum to it when outcomes carry the split.
    """

    def sha_for(outcome: dict[str, Any]) -> str | None:
        for key in ("sha256", "snapshot_sha256"):
            value = outcome.get(key)
            if isinstance(value, str) and value:
                return value
        context, _reason = _context_for(
            document_context, outcome.get("snapshot_id"), outcome.get("document_id")
        )
        if context:
            for key in ("sha256", "snapshot_sha256"):
                value = context.get(key)
                if isinstance(value, str) and value:
                    return value
        return None

    records: list[dict[str, Any]] = []
    for stage_name in ("extract", "extract_batched"):
        extract = summaries.get(stage_name) or {}
        for outcome in extract.get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            unknown = outcome.get("unknown")
            if not isinstance(unknown, (int, float)) or isinstance(unknown, bool):
                continue
            if int(unknown) <= 0:
                continue
            sha = sha_for(outcome)
            breakdown = outcome.get("unknown_by_outcome")
            records.append(
                {
                    "stage": stage_name,
                    "snapshot_id": outcome.get("snapshot_id"),
                    "document_id": outcome.get("document_id"),
                    "url": outcome.get("url"),
                    "extraction_id": outcome.get("extraction_id"),
                    "sha256": sha,
                    "snapshot_sha256": sha,
                    "unknown": int(unknown),
                    "unknown_by_outcome": (
                        dict(breakdown) if isinstance(breakdown, dict) else None
                    ),
                }
            )
    # Honest decomposition: abstained + ambiguous + unresolved +
    # rejected_outcome. Summed over the per-document records that carry the
    # split; None (UNKNOWN) when no record kept it, never a fabricated split.
    by_outcome: dict[str, int] | None = None
    for record in records:
        breakdown = record.get("unknown_by_outcome")
        if not isinstance(breakdown, dict):
            continue
        if by_outcome is None:
            by_outcome = {}
        for bucket, count in breakdown.items():
            if isinstance(count, (int, float)) and not isinstance(count, bool):
                by_outcome[str(bucket)] = by_outcome.get(str(bucket), 0) + int(count)
    for stage_name in ("extract", "extract_batched"):
        extract = summaries.get(stage_name) or {}
        counts = extract.get("counts") or {}
        value = counts.get("unknown")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return {
                "count": int(value),
                "source": f"{stage_name}.counts.unknown",
                "by_outcome": by_outcome,
                "records": records,
            }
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
            return {
                "count": total,
                "source": f"{stage_name}.outcomes",
                "by_outcome": by_outcome,
                "records": records,
            }
    return {"count": None, "source": None, "by_outcome": by_outcome, "records": records}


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
        coded = counter_code(reason)
        by_reason[coded] = by_reason.get(coded, 0) + 1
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
                            "url": outcome.get("url"),
                            "extraction_id": outcome.get("extraction_id"),
                            "sha256": outcome.get("sha256") or outcome.get("snapshot_sha256"),
                            "snapshot_sha256": outcome.get("sha256")
                            or outcome.get("snapshot_sha256"),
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
                            "url": outcome.get("url"),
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
        # Tri-state (ARCH-24): no extract summary observed -> UNKNOWN.
        "count": sum(by_reason.values()) if stages else None,
        "observed": bool(stages),
        "by_reason": ordered,
        "by_field": dict(sorted(by_field.items())),
        "unflagged": unflagged,
        "stages": sorted(stages),
        "records": records,
    }


# ------------------------------------------------------- rejected claim records


def _bounded_guard_evidence(value: Any) -> Any:
    """Guard trigger evidence as stored, excerpt re-bounded to 500 chars.

    Extraction already bounds the excerpt; re-bounding here keeps a QS /
    incident record a record even when a summary or DB tuple carries an
    unbounded excerpt from another producer. Non-dict values (older
    records without the key) pass through unchanged.
    """
    if not isinstance(value, dict):
        return value
    evidence = dict(value)
    excerpt = evidence.get("excerpt")
    if isinstance(excerpt, str) and len(excerpt) > 500:
        evidence["excerpt"] = excerpt[:500]
    return evidence


def _aggregate_rejections(
    summaries: dict[str, dict[str, Any]],
    *,
    document_context: Any = None,
    db_rejections: Any = None,
) -> dict[str, Any]:
    """Every rejected claim, by reason and field, with its model output.

    A rejection is a question, not a success: the record keeps the field, the
    attempted quote, the reason and detail so a dropped claim can be traced to
    the source or to the pipeline. Older summaries carry only ``reasons``
    strings; those are counted with no per-field record (never dropped).

    When a database resolver is supplied, the extraction row's stored
    ``structure_json.rejections`` tuples are authoritative: QS records are
    built from them matched on ``(extraction_id, field, quote, window)``
    (the summary's records then only contribute a ``model_output`` that
    matches a tuple exactly — a window-shifted summary record can never
    override the DB tuple). Every record carries top-level ``quote`` and
    the snapshot sha (``sha256``/``snapshot_sha256``) from the outcome or
    the document-context DB join.
    """
    by_reason: dict[str, int] = {}
    by_field: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    stages: set[str] = set()
    sha_cache: dict[tuple[Any, Any], str | None] = {}

    def sha_for(outcome: dict[str, Any], item: dict[str, Any] | None = None) -> str | None:
        for source in (item or {}, outcome):
            for key in ("sha256", "snapshot_sha256"):
                value = source.get(key)
                if isinstance(value, str) and value:
                    return value
        cache_key = (outcome.get("snapshot_id"), outcome.get("document_id"))
        if cache_key not in sha_cache:
            sha: str | None = None
            context, _reason = _context_for(
                document_context, outcome.get("snapshot_id"), outcome.get("document_id")
            )
            if context:
                for key in ("sha256", "snapshot_sha256"):
                    value = context.get(key)
                    if isinstance(value, str) and value:
                        sha = value
                        break
            sha_cache[cache_key] = sha
        return sha_cache[cache_key]

    def db_tuples_for(extraction_id: Any) -> list[dict[str, Any]] | None:
        if db_rejections is None or extraction_id is None:
            return None
        try:
            if callable(db_rejections):
                tuples = db_rejections(int(extraction_id))
            elif isinstance(db_rejections, Mapping):
                tuples = db_rejections.get(int(extraction_id))
            else:
                return None
        except Exception as exc:  # a broken lookup degrades to summary records
            logger.warning("db rejection lookup failed for %s: %s", extraction_id, exc)
            return None
        if not isinstance(tuples, list):
            return None
        return [dict(item) for item in tuples if isinstance(item, Mapping)]

    def bump(reason: str, field_name: Any) -> None:
        by_reason[counter_code(reason)] = by_reason.get(counter_code(reason), 0) + 1
        if isinstance(field_name, str):
            by_field[field_name] = by_field.get(field_name, 0) + 1

    for stage_name in ("extract", "extract_batched"):
        extract = summaries.get(stage_name)
        if not extract:
            continue
        stages.add(stage_name)
        for outcome in extract.get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            if outcome.get("outcome") != "extracted":
                # T3/abstained/skipped outcomes carry their own reasons; only
                # rejected claims of an extracted document are claim rejections.
                continue
            summary_rejections = outcome.get("rejections")
            summary_rejections = (
                [item for item in summary_rejections if isinstance(item, dict)]
                if isinstance(summary_rejections, list)
                else []
            )
            tuples = db_tuples_for(outcome.get("extraction_id"))
            if tuples is not None:
                # DB tuples are authoritative for this extraction. A
                # summary model_output attaches only on an exact
                # (field, quote, window) match; otherwise the tuple's own
                # quote/window is the model output record.
                pool = list(summary_rejections)
                for item in tuples:
                    reason = str(item.get("reason") or "unknown")
                    bump(reason, item.get("field"))
                    matched = next(
                        (
                            candidate
                            for candidate in pool
                            if candidate.get("field") == item.get("field")
                            and candidate.get("quote") == item.get("quote")
                            and candidate.get("window") == item.get("window")
                        ),
                        None,
                    )
                    if matched is not None:
                        pool.remove(matched)
                        candidate = matched.get("model_output")
                        # A summary model_output that disagrees with its
                        # own tuple (the window-shifted shape) never
                        # attaches: the DB tuple's quote/window wins.
                        if (
                            isinstance(candidate, dict)
                            and candidate.get("quote", item.get("quote")) == item.get("quote")
                            and candidate.get("window", item.get("window")) == item.get("window")
                        ):
                            model_output = candidate
                        else:
                            model_output = {
                                "quote": item.get("quote"),
                                "window": item.get("window"),
                            }
                    else:
                        model_output = {
                            "quote": item.get("quote"),
                            "window": item.get("window"),
                        }
                    sha = sha_for(outcome, item)
                    records.append(
                        {
                            "stage": stage_name,
                            "snapshot_id": outcome.get("snapshot_id"),
                            "document_id": outcome.get("document_id"),
                            "url": outcome.get("url"),
                            "extraction_id": outcome.get("extraction_id"),
                            "field": item.get("field"),
                            "predicate": item.get("predicate"),
                            "reason": reason,
                            "detail": item.get("detail"),
                            "quote": item.get("quote"),
                            "input_quote": item.get("quote"),
                            "window": item.get("window"),
                            "guard": item.get("guard"),
                            "guard_evidence": _bounded_guard_evidence(item.get("guard_evidence")),
                            "sha256": sha,
                            "snapshot_sha256": sha,
                            "model_output": model_output,
                            "source": "db_structure_json",
                        }
                    )
                continue
            if isinstance(outcome.get("rejections"), list):
                for item in summary_rejections:
                    reason = str(item.get("reason") or "unknown")
                    bump(reason, item.get("field"))
                    sha = sha_for(outcome, item)
                    records.append(
                        {
                            "stage": stage_name,
                            "snapshot_id": outcome.get("snapshot_id"),
                            "document_id": outcome.get("document_id"),
                            "url": outcome.get("url"),
                            "extraction_id": outcome.get("extraction_id"),
                            "field": item.get("field"),
                            "predicate": item.get("predicate"),
                            "reason": reason,
                            "detail": item.get("detail"),
                            "quote": item.get("quote"),
                            "input_quote": item.get("quote"),
                            "window": item.get("window"),
                            "guard": item.get("guard"),
                            "guard_evidence": _bounded_guard_evidence(item.get("guard_evidence")),
                            "sha256": sha,
                            "snapshot_sha256": sha,
                            "model_output": item.get("model_output"),
                        }
                    )
                continue
            for reason in outcome.get("reasons") or []:
                bump(str(reason), None)
                sha = sha_for(outcome)
                records.append(
                    {
                        "stage": stage_name,
                        "snapshot_id": outcome.get("snapshot_id"),
                        "document_id": outcome.get("document_id"),
                        "url": outcome.get("url"),
                        "extraction_id": outcome.get("extraction_id"),
                        "reason": str(reason),
                        "quote": None,
                        "sha256": sha,
                        "snapshot_sha256": sha,
                        "model_output": None,
                    }
                )
    return {
        # Tri-state (ARCH-24): no extract summary observed -> UNKNOWN.
        "count": sum(by_reason.values()) if stages else None,
        "observed": bool(stages),
        "by_reason": dict(sorted(by_reason.items())),
        "by_field": dict(sorted(by_field.items())),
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


def _aggregate_page_quarantine(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pages a guard quarantined while the document was kept (or parked).

    A quarantine is a quality signal, not a silent drop: the converter hit a
    per-page limit (``page_truncated``) and the document continued without
    those pages - or was parked when no page was usable. Counts and shares come
    from the structured ``quarantine`` record the acquire stage writes per
    document; an older summary without it is read from the T3 review record
    (``anomalous_pages`` / ``page_count``) so past runs stay analyzable.
    """
    documents = 0
    pages = 0
    by_guard: dict[str, int] = {}
    shares: list[float] = []
    records: list[dict[str, Any]] = []
    for stage_name in ("acquire", "extract_batched"):
        for outcome in (summaries.get(stage_name) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            record = outcome.get("quarantine")
            if not isinstance(record, dict):
                review = outcome.get("review") or {}
                anomalous = review.get("anomalous_pages") or []
                if not anomalous:
                    continue
                total = int(review.get("page_count") or 0)
                record = {
                    "pages": list(anomalous),
                    "count": len(anomalous),
                    "total_pages": total,
                    "share": round(len(anomalous) / total, 4) if total else None,
                    "by_guard": review.get("guard_trips_by_name") or {},
                }
            count = int(record.get("count") or 0)
            if count <= 0:
                continue
            documents += 1
            pages += count
            for guard, trips in (record.get("by_guard") or {}).items():
                by_guard[str(guard)] = by_guard.get(str(guard), 0) + int(trips)
            share = record.get("share")
            if isinstance(share, (int, float)) and not isinstance(share, bool):
                shares.append(float(share))
            records.append(
                {
                    "stage": stage_name,
                    "snapshot_id": outcome.get("snapshot_id"),
                    "document_id": outcome.get("document_id"),
                    "url": outcome.get("url"),
                    "outcome": outcome.get("outcome"),
                    "tier": outcome.get("tier"),
                    "pages_quarantined": count,
                    "total_pages": record.get("total_pages"),
                    "share": share,
                    "by_guard": record.get("by_guard") or {},
                }
            )
    # Tri-state (ARCH-24): neither conversion stage observed -> UNKNOWN.
    observed = any(summaries.get(name) is not None for name in ("acquire", "extract_batched"))
    return {
        "documents": documents if observed else None,
        "pages": pages if observed else None,
        "observed": observed,
        "by_guard": dict(sorted(by_guard.items())),
        "share": {
            "mean": round(sum(shares) / len(shares), 4) if shares else None,
            "max": round(max(shares), 4) if shares else None,
        },
        "records": records,
    }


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


def _stage_failed_failure_records(
    summaries: dict[str, dict[str, Any]], events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Canonical ``stage.failed`` failure records not already in summaries.

    A failed stage is carried twice — per-document ``failures[]`` in its
    summary and one ``stage.failed`` event from the pipeline — and the
    rollup used to count both (ARCH-24). The event merges into the summary
    failures when they name the same failure: a present
    ``recorded_reason`` is authoritative (it must equal / code-match a
    summary reason), otherwise the event's (classified) reason codes to
    the same counter code as one. An event
    with no matching summary failure — a child killed by OOM/timeout
    before writing failures, or a distinct stage-level failure — is its
    own canonical record. Identical repeated events dedupe by
    (stage, index, reason, recorded_reason, detail).
    """
    records: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for event in events:
        if event.get("event") != "stage.failed":
            continue
        stage = str(event.get("stage") or "")
        reason = str(event.get("reason") or "child_nonzero")
        recorded = event.get("recorded_reason")
        summary_failures = [
            failure
            for failure in ((summaries.get(stage) or {}).get("failures") or [])
            if isinstance(failure, dict)
        ]
        if recorded:
            # Authoritative: a generic classified reason must not false-merge
            # a distinct event into a summary failure it does not name.
            merged = any(
                str(failure.get("reason") or "") == str(recorded)
                or counter_code(str(failure.get("reason") or "")) == counter_code(str(recorded))
                for failure in summary_failures
            )
        else:
            merged = any(
                counter_code(str(failure.get("reason") or "")) == counter_code(reason)
                for failure in summary_failures
            )
        if merged:
            continue
        key = (
            stage,
            event.get("index"),
            reason,
            str(recorded or ""),
            str(event.get("detail") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        records.append(
            {
                "stage": stage,
                "index": event.get("index"),
                "reason": reason,
                "recorded_reason": recorded,
                "detail": event.get("detail"),
                "signal": event.get("signal"),
                "returncode": event.get("returncode"),
            }
        )
    return records


def _aggregate_failures(
    summaries: dict[str, dict[str, Any]], events: list[dict[str, Any]]
) -> dict[str, Any]:
    by_reason: dict[str, int] = {}
    total = 0
    seen_failures: set[tuple[Any, ...]] = set()
    for stage_name, summary in summaries.items():
        for failure in summary.get("failures") or []:
            if not isinstance(failure, dict):
                continue
            # One canonical record per failure identity: the same document
            # failing for the same reason written twice is one failure.
            identity = (
                stage_name,
                failure.get("url"),
                failure.get("snapshot_id"),
                failure.get("document_id"),
                failure.get("source_id"),
                str(failure.get("reason") or ""),
            )
            if identity in seen_failures:
                continue
            seen_failures.add(identity)
            total += 1
            coded = counter_code(str(failure.get("reason") or "child_nonzero"))
            by_reason[coded] = by_reason.get(coded, 0) + 1
    for record in _stage_failed_failure_records(summaries, events):
        total += 1
        coded = counter_code(record["reason"])
        by_reason[coded] = by_reason.get(coded, 0) + 1
    # Transfer-timeout parks are recorded crawl outcomes, not stage failures
    # (a retryable timeout never reaches ``summary.fail``), so the rollup
    # above misses exactly the transfers that burned the drain. Count each
    # park once, skipping any already present in the failures list.
    crawl = summaries.get("crawl") or {}
    failure_keys = {
        (failure.get("url"), str(failure.get("reason") or ""))
        for failure in crawl.get("failures") or []
        if isinstance(failure, dict)
    }
    for record in _transfer_timeout_records(crawl):
        if (record.get("url"), record.get("reason")) in failure_keys:
            continue
        total += 1
        by_reason["transfer_timeout"] = by_reason.get("transfer_timeout", 0) + 1
    # Retryable fetch failures (http_500 park/requeue and kin) are recorded
    # outcomes that never reach ``summary.fail`` either, so the rollup above
    # undercounted them (4 vs 5 failed). By crawl construction a failed
    # outcome absent from the failures list IS the retryable set (every
    # non-retryable failure calls ``summary.fail``), so count each such
    # outcome once here — transfer parks excluded, they have their bucket.
    for record in _retryable_failed_records(crawl):
        if (record.get("url"), record.get("reason")) in failure_keys:
            continue
        total += 1
        coded = counter_code(record.get("reason") or "child_nonzero")
        by_reason[coded] = by_reason.get(coded, 0) + 1
    return {"count": total, "by_reason": dict(sorted(by_reason.items()))}


# ------------------------------------------------- context size vs failures
# One record per document: how large was its INPUT context, and how much did
# extraction fail on it? A document count alone is misleading (94% of documents
# may fit 64k while the largest, most valuable annual reports do not), so the
# question is measured per document and then bucketed by context size.


def _int_or_none(value: Any) -> int | None:
    """An int for a real number, else None (UNKNOWN). Booleans are not numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _bump(counter: dict[str, int], key: str, amount: int = 1) -> None:
    if amount:
        counter[key] = counter.get(key, 0) + amount


def _context_bucket(context_tokens: int | None) -> str:
    """Bucket label for a document's context size (``unknown`` when UNKNOWN)."""
    if context_tokens is None:
        return UNKNOWN_CONTEXT_BUCKET
    for label, lower, upper in CONTEXT_BUCKETS:
        if (lower is None or context_tokens >= lower) and (upper is None or context_tokens < upper):
            return label
    return UNKNOWN_CONTEXT_BUCKET


def _gguf_model_path() -> Path | None:
    """The served GGUF weights path from the environment, when configured.

    Only explicit paths are consulted (``FMD_TOKENIZER_GGUF``, then
    ``FMD_VLLM_MODEL``): guessing a model from a weights directory could load
    an unrelated vocabulary and silently measure the wrong tokenizer.
    """
    for name in ("FMD_TOKENIZER_GGUF", "FMD_VLLM_MODEL"):
        raw = os.environ.get(name)
        if not raw:
            continue
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            ggufs = sorted(
                candidate.glob("*.gguf"), key=lambda path: path.stat().st_size, reverse=True
            )
            if ggufs:
                return ggufs[0]
    return None


@lru_cache(maxsize=1)
def _served_gguf_token_counter() -> Callable[[str], int] | None:
    """Token counter over the served GGUF vocabulary on CPU, or None.

    llama.cpp's Python bindings load the vocabulary only (``vocab_only``,
    ``n_gpu_layers=0``): no GPU memory, no model compute. When the bindings or
    the weights are absent this returns None and the caller estimates from
    characters, recording ``token_source: estimated`` — the provenance is
    explicit, never a silent wrong count.
    """
    model_path = _gguf_model_path()
    if model_path is None:
        return None
    try:
        from llama_cpp import Llama
    except Exception as exc:
        logger.warning("served tokenizer unavailable (llama_cpp import): %s", exc)
        return None
    try:
        llama = Llama(
            model_path=str(model_path),
            vocab_only=True,
            n_ctx=512,
            n_gpu_layers=0,
            verbose=False,
        )
    except Exception as exc:
        logger.warning("served tokenizer unavailable (vocab load): %s", exc)
        return None
    return lambda text: len(llama.tokenize(text.encode("utf-8"), add_bos=False, special=False))


def _context_for(
    document_context: Mapping[int, Mapping[str, Any]] | Callable[..., Mapping[str, Any]] | None,
    snapshot_id: int | None,
    document_id: int | None,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """(INPUT context, unavailable reason) for one document.

    A mapping is keyed by snapshot id first, then document id. A callable is the
    lazy DB-backed lookup. A failing lookup is reported with its reason so the
    degradation is visible in the record (never a silent 0).
    """
    if document_context is None:
        return None, None
    if callable(document_context):
        try:
            context = document_context(snapshot_id=snapshot_id, document_id=document_id)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        return (context, None) if isinstance(context, Mapping) else (None, None)
    for key in (snapshot_id, document_id):
        if key is not None and key in document_context:
            value = document_context[key]
            return (value, None) if isinstance(value, Mapping) else (None, None)
    return None, None


def _per_document_records(
    summaries: dict[str, dict[str, Any]],
    *,
    document_context: Mapping[int, Mapping[str, Any]]
    | Callable[..., Mapping[str, Any]]
    | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> list[dict[str, Any]]:
    """One record per document: INPUT context size vs extraction failures.

    Sources, in order of preference for ``context_tokens``:

    1. an explicit token count recorded in a stage outcome;
    2. a ``document_context`` entry (DB-backed in production): an explicit
       count, else the document text counted with ``token_counter``
       (``measured``) or the char/4 estimate (``estimated``);
    3. ``input_chars`` recorded in the run dir (char/4, ``estimated``).

    Anything unavailable is UNKNOWN (None) with an explicit reason in
    ``context_source``; it is never zero. ``failures_per_1k_tokens`` counts
    rejected claims + UNKNOWN values + failed windows + a document-level
    failure flag, over the document's context tokens.
    """
    records: dict[Any, dict[str, Any]] = {}

    def record_for(outcome: dict[str, Any]) -> dict[str, Any]:
        snapshot_id = _int_or_none(outcome.get("snapshot_id"))
        document_id = _int_or_none(outcome.get("document_id"))
        extraction_id = _int_or_none(outcome.get("extraction_id"))
        if snapshot_id is not None:
            key: Any = ("snapshot", snapshot_id)
        elif document_id is not None:
            key = ("document", document_id)
        elif extraction_id is not None:
            # Verify-phase2 Fix 4: group by extraction when the snapshot
            # linkage is absent instead of one phantom record per outcome.
            key = ("extraction", extraction_id)
        else:
            key = ("outcome", id(outcome))
        record = records.get(key)
        if record is None:
            record = {
                "document_id": document_id,
                "snapshot_id": snapshot_id,
                "content_type": None,
                "pages": None,
                "input_chars": None,
                "context_tokens": None,
                "token_source": None,
                "context_source": None,
                "windows": None,
                "outcomes": [],
                "claims": None,
                "unknown_count": None,
                "rejected_claims_by_reason": {},
                "abstain_flags_by_reason": {},
                "t3_flags_by_reason": {},
                "failed_windows": None,
                "verified": None,
                "unverified": None,
                "verification_rejected": None,
                "_rejected_total": None,
                # Verify-stage accumulators (Fix 4): per-claim verify
                # outcomes SUM into these; applied at finalise so an
                # extract outcome's own claims/verified counters are
                # never double-counted by the verify stage.
                "_verify_claims": 0,
                "_verify_verified": 0,
                "_verify_unverified": 0,
                "_verify_rejected": 0,
                "_verify_seen": False,
            }
            records[key] = record
        if record["document_id"] is None and document_id is not None:
            record["document_id"] = document_id
        if record["snapshot_id"] is None and snapshot_id is not None:
            record["snapshot_id"] = snapshot_id
        return record

    # Verify outcomes carrying no document linkage at all (legacy
    # summaries: rejected decisions only, no ids) must not mint one
    # phantom document per claim (verify-phase2 Fix 4: 196 null-id
    # duplicates for one verify-only run). They are collected here and
    # folded into ONE aggregate record from the verify summary counts
    # after the loop, so claims/documents/verified_rate stay computable.
    idless_verify_outcomes: list[dict[str, Any]] = []

    for stage_name in ("acquire", "extract", "extract_batched", "verify"):
        summary = summaries.get(stage_name) or {}
        for outcome in summary.get("outcomes") or []:
            if not isinstance(outcome, dict):
                continue
            if stage_name == "verify" and all(
                _int_or_none(outcome.get(field)) is None
                for field in ("snapshot_id", "document_id", "extraction_id")
            ):
                idless_verify_outcomes.append(outcome)
                continue
            record = record_for(outcome)
            if stage_name == "verify":
                # Per-claim verify outcome: SUM its increments into the
                # document accumulators (applied at finalise); never let
                # it overwrite the extract stage's own claims counters.
                status = str(outcome.get("status") or outcome.get("outcome") or "")
                if status:
                    record["outcomes"].append(status)
                verified_inc = _int_or_none(outcome.get("verified"))
                if verified_inc is None:
                    verified_inc = 1 if status == "supported" else 0
                unverified_inc = _int_or_none(outcome.get("unverified"))
                if unverified_inc is None:
                    unverified_inc = 1 if status == "unverified" else 0
                rejected_inc = _int_or_none(outcome.get("verification_rejected"))
                if rejected_inc is None:
                    rejected_inc = 1 if status == "rejected" else 0
                claims_inc = _int_or_none(outcome.get("claims"))
                record["_verify_claims"] += claims_inc if claims_inc is not None else 1
                record["_verify_verified"] += verified_inc
                record["_verify_unverified"] += unverified_inc
                record["_verify_rejected"] += rejected_inc
                record["_verify_seen"] = True
                continue
            chunking = outcome.get("chunking")
            chunking = chunking if isinstance(chunking, dict) else {}
            acquire = outcome.get("acquire")
            acquire = acquire if isinstance(acquire, dict) else {}

            if record["content_type"] is None and outcome.get("content_type"):
                record["content_type"] = str(outcome["content_type"])
            if record["pages"] is None:
                for candidate in (
                    outcome.get("pages"),
                    acquire.get("pages"),
                    chunking.get("pages_total"),
                ):
                    pages = _int_or_none(candidate)
                    if pages is not None:
                        record["pages"] = pages
                        break
            chars = _int_or_none(outcome.get("input_chars"))
            if chars is None:
                chars = _int_or_none(chunking.get("total_chars"))
            if chars is not None:
                record["input_chars"] = max(record["input_chars"] or 0, chars)
            explicit_tokens = _int_or_none(outcome.get("context_tokens"))
            if explicit_tokens is not None:
                record["context_tokens"] = explicit_tokens
                record["token_source"] = str(outcome.get("token_source") or "measured")
                record["context_source"] = f"{stage_name}.context_tokens"
            windows = _int_or_none(chunking.get("window_count"))
            if windows is not None:
                record["windows"] = max(record["windows"] or 0, windows)

            kind = outcome.get("outcome")
            if isinstance(kind, str):
                record["outcomes"].append(kind)
            if kind == "abstained":
                _bump(
                    record["abstain_flags_by_reason"],
                    counter_code(str(outcome.get("reason") or "abstained")),
                )
            if kind == "t3":
                for reason in outcome.get("reasons") or ["tier_escalation"]:
                    _bump(record["t3_flags_by_reason"], counter_code(str(reason)))

            for field in ("claims", "unknown", "verified", "unverified", "verification_rejected"):
                value = _int_or_none(outcome.get(field))
                if value is not None:
                    record["unknown_count" if field == "unknown" else field] = value
            rejected = _int_or_none(outcome.get("rejected"))
            if rejected is not None:
                record["_rejected_total"] = rejected
            # ``reasons`` on a T3 outcome are anomaly reasons (counted in
            # t3_flags), not claim rejections; only an extracted outcome's
            # reasons are one-per-rejected-claim.
            if kind == "extracted":
                for reason in [str(item) for item in outcome.get("reasons") or []]:
                    _bump(record["rejected_claims_by_reason"], counter_code(reason))
            failed = outcome.get("chunk_failed_windows")
            if isinstance(failed, list):
                record["failed_windows"] = len(failed)
            elif record["failed_windows"] is None and isinstance(
                chunking.get("failed_windows"), list
            ):
                record["failed_windows"] = len(chunking["failed_windows"])

    # Aggregate fallback (Fix 4): a verify summary whose outcomes carry no
    # document linkage (legacy summaries) still contributes its counts as
    # ONE aggregate record, so claims and verified_rate are computable
    # (227 verified of 829 considered = 227/829) instead of null.
    verify_summary = summaries.get("verify") or {}
    if verify_summary and not any(r.get("_verify_seen") for r in records.values()):
        vcounts = verify_summary.get("counts") or {}
        verified_total = _int_or_none(vcounts.get("verified"))
        unverified_total = _int_or_none(vcounts.get("unverified"))
        rejected_total = _int_or_none(vcounts.get("verification_rejected"))
        attempted_total = _int_or_none(vcounts.get("considered"))
        if attempted_total is None:
            attempted_total = _int_or_none(vcounts.get("attempted"))
        if verified_total is None or unverified_total is None or rejected_total is None:
            derived = {"supported": 0, "rejected": 0, "unverified": 0}
            for outcome in idless_verify_outcomes:
                status = str(outcome.get("status") or outcome.get("outcome") or "")
                if status in derived:
                    derived[status] += 1
            if verified_total is None:
                verified_total = derived["supported"]
            if unverified_total is None:
                unverified_total = derived["unverified"]
            if rejected_total is None:
                rejected_total = derived["rejected"]
            if attempted_total is None and (
                derived["supported"] or derived["rejected"] or derived["unverified"]
            ):
                attempted_total = sum(derived.values())
        if attempted_total:
            aggregate = {
                "document_id": None,
                "snapshot_id": None,
                "content_type": None,
                "pages": None,
                "input_chars": None,
                "context_tokens": None,
                "token_source": None,
                "context_source": "verify_summary.counts",
                "windows": None,
                "outcomes": [],
                "claims": None,
                "unknown_count": None,
                "rejected_claims_by_reason": {},
                "abstain_flags_by_reason": {},
                "t3_flags_by_reason": {},
                "failed_windows": None,
                "verified": None,
                "unverified": None,
                "verification_rejected": None,
                "_rejected_total": None,
                "_verify_claims": attempted_total,
                "_verify_verified": verified_total or 0,
                "_verify_unverified": unverified_total or 0,
                "_verify_rejected": rejected_total or 0,
                "_verify_seen": True,
            }
            records[("verify-aggregate", 0)] = aggregate

    documents: list[dict[str, Any]] = []
    for record in records.values():
        context, context_reason = _context_for(
            document_context, record["snapshot_id"], record["document_id"]
        )
        if context:
            if record["content_type"] is None and context.get("content_type"):
                record["content_type"] = str(context["content_type"])
            if record["pages"] is None:
                record["pages"] = _int_or_none(context.get("pages"))
            if record["context_tokens"] is None:
                explicit = _int_or_none(context.get("context_tokens"))
                if explicit is not None:
                    record["context_tokens"] = explicit
                    record["token_source"] = str(context.get("token_source") or "measured")
                    record["context_source"] = "document_context.context_tokens"
                else:
                    text = context.get("text")
                    if isinstance(text, str) and text:
                        if token_counter is not None:
                            record["context_tokens"] = int(token_counter(text))
                            record["token_source"] = "measured"
                        else:
                            record["context_tokens"] = math.ceil(
                                len(text) / DEFAULT_CHARS_PER_TOKEN
                            )
                            record["token_source"] = "estimated"
                        record["context_source"] = "document_context.text"
        if record["context_tokens"] is None and record["input_chars"] is not None:
            record["context_tokens"] = math.ceil(record["input_chars"] / DEFAULT_CHARS_PER_TOKEN)
            record["token_source"] = "estimated"
            record["context_source"] = "run_dir.input_chars"
        if record["context_tokens"] is None and context_reason is not None:
            record["context_source"] = f"unavailable:{context_reason}"
        if record["windows"] is None and "extracted" in record["outcomes"]:
            record["windows"] = 1

        # Verify accumulators (Fix 4): the verify stage's per-claim sums
        # become this document's verification counters; ``claims`` only
        # falls back to the verify count when extraction recorded none
        # (a verify-only run), never double-counting extracted claims.
        if record.get("_verify_seen"):
            record["verified"] = record["_verify_verified"]
            record["unverified"] = record["_verify_unverified"]
            record["verification_rejected"] = record["_verify_rejected"]
            if record["claims"] is None:
                record["claims"] = record["_verify_claims"]
        for _verify_key in (
            "_verify_claims",
            "_verify_verified",
            "_verify_unverified",
            "_verify_rejected",
            "_verify_seen",
        ):
            record.pop(_verify_key, None)

        rejected_by_reason = record["rejected_claims_by_reason"]
        rejected_total = sum(rejected_by_reason.values())
        if record["_rejected_total"] is not None and rejected_total < record["_rejected_total"]:
            _bump(rejected_by_reason, "unclassified", record["_rejected_total"] - rejected_total)
            rejected_total = record["_rejected_total"]
        rejected_known = bool(rejected_by_reason) or record["_rejected_total"] is not None
        record.pop("_rejected_total", None)

        unknown = record["unknown_count"]
        failed_windows = record["failed_windows"]
        document_failed = bool(set(record["outcomes"]) & DOCUMENT_FAILURE_OUTCOMES)
        extracted = "extracted" in record["outcomes"]
        components_known = (
            rejected_known
            or unknown is not None
            or failed_windows is not None
            or extracted
            or document_failed
        )
        failure_count = (
            rejected_total + (unknown or 0) + (failed_windows or 0) + (1 if document_failed else 0)
            if components_known
            else None
        )
        context_tokens = record["context_tokens"]
        abstain_flags = record["abstain_flags_by_reason"]
        t3_flags = record["t3_flags_by_reason"]
        record.update(
            extracted=extracted,
            document_failed=document_failed,
            context_bucket=_context_bucket(context_tokens),
            rejected_claims={
                "count": rejected_total,
                "by_reason": dict(sorted(rejected_by_reason.items())),
            },
            abstain_flags={
                "count": sum(abstain_flags.values()),
                "by_reason": dict(sorted(abstain_flags.items())),
            },
            t3_flags={
                "count": sum(t3_flags.values()),
                "by_reason": dict(sorted(t3_flags.items())),
            },
            failure_count=failure_count,
            failures_per_1k_tokens=(
                round(failure_count / context_tokens * 1000, 3)
                if failure_count is not None and context_tokens
                else None
            ),
            claims_per_1k_tokens=(
                round(record["claims"] / context_tokens * 1000, 3)
                if record["claims"] is not None and context_tokens
                else None
            ),
        )
        # The merged counters are now exposed under their public keys.
        for key in ("rejected_claims_by_reason", "abstain_flags_by_reason", "t3_flags_by_reason"):
            record.pop(key, None)
        documents.append(record)

    documents.sort(
        key=lambda item: (
            item["snapshot_id"] if item["snapshot_id"] is not None else -1,
            item["document_id"] if item["document_id"] is not None else -1,
        )
    )
    return documents


#: Raw bucket counters summed to build the ``all`` totals row.
_CONTEXT_SUM_KEYS = (
    "documents",
    "documents_with_extraction",
    "documents_measured_tokens",
    "documents_estimated_tokens",
    "context_tokens",
    "context_tokens_documents",
    "unknown_values",
    "unknown_documents",
    "claims",
    "rejected_claims",
    "verified",
    "unverified",
    "verification_rejected",
    "failed_windows",
    "failure_count",
)


def _empty_context_bucket(label: str) -> dict[str, Any]:
    return {
        "context": label,
        "documents": 0,
        "documents_with_extraction": 0,
        "documents_measured_tokens": 0,
        "documents_estimated_tokens": 0,
        "context_tokens": 0,
        "context_tokens_documents": 0,
        "unknown_values": 0,
        "unknown_documents": 0,
        "mean_unknown": None,
        "claims": 0,
        "rejected_claims": 0,
        "rejection_rate": None,
        "claims_per_doc": None,
        "verified": 0,
        "unverified": 0,
        "verification_rejected": 0,
        "verified_rate": None,
        "failed_windows": 0,
        "failure_count": 0,
        "failures_per_1k_tokens": None,
    }


def _finalise_context_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    """Derived rates for one bucket; None when the denominator is absent."""
    if bucket["unknown_documents"]:
        bucket["mean_unknown"] = round(bucket["unknown_values"] / bucket["unknown_documents"], 3)
    denominator = bucket["claims"] + bucket["rejected_claims"]
    if denominator:
        bucket["rejection_rate"] = round(bucket["rejected_claims"] / denominator, 3)
    if bucket["documents_with_extraction"]:
        bucket["claims_per_doc"] = round(bucket["claims"] / bucket["documents_with_extraction"], 3)
    verified_denominator = (
        bucket["verified"] + bucket["unverified"] + bucket["verification_rejected"]
    )
    if verified_denominator:
        bucket["verified_rate"] = round(bucket["verified"] / verified_denominator, 3)
    if bucket["context_tokens"]:
        bucket["failures_per_1k_tokens"] = round(
            bucket["failure_count"] / bucket["context_tokens"] * 1000, 3
        )
    return bucket


def _aggregate_context_failures(documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Bucket the per-document records by context size and derive the rates.

    Every bucket exists even when empty, and every rate is None (UNKNOWN) when
    its denominator is absent: an empty bucket is not a 0 % rejection rate.
    """
    labels = [label for label, _, _ in CONTEXT_BUCKETS] + [UNKNOWN_CONTEXT_BUCKET]
    buckets = {label: _empty_context_bucket(label) for label in labels}
    token_source = {"measured": 0, "estimated": 0, "unknown": 0}
    for record in documents:
        bucket = buckets[record["context_bucket"]]
        bucket["documents"] += 1
        if record["extracted"]:
            bucket["documents_with_extraction"] += 1
        source = record.get("token_source")
        if source in ("measured", "estimated"):
            bucket[f"documents_{source}_tokens"] += 1
            token_source[source] += 1
        else:
            token_source["unknown"] += 1
        tokens = record.get("context_tokens")
        if tokens is not None:
            bucket["context_tokens"] += int(tokens)
            bucket["context_tokens_documents"] += 1
        unknown = record.get("unknown_count")
        if unknown is not None:
            bucket["unknown_values"] += int(unknown)
            bucket["unknown_documents"] += 1
        claims = record.get("claims")
        if claims is not None:
            bucket["claims"] += int(claims)
        rejected = (record.get("rejected_claims") or {}).get("count")
        if rejected is not None:
            bucket["rejected_claims"] += int(rejected)
        for field in ("verified", "unverified", "verification_rejected"):
            value = record.get(field)
            if value is not None:
                bucket[field] += int(value)
        failed = record.get("failed_windows")
        if failed is not None:
            bucket["failed_windows"] += int(failed)
        failures = record.get("failure_count")
        if failures is not None:
            bucket["failure_count"] += int(failures)
    for bucket in buckets.values():
        _finalise_context_bucket(bucket)
    totals = _empty_context_bucket("all")
    for bucket in buckets.values():
        for key in _CONTEXT_SUM_KEYS:
            totals[key] += bucket[key]
    _finalise_context_bucket(totals)
    return {
        "document_count": len(documents),
        "token_source": token_source,
        "bucket_edges_tokens": {
            label: {"lower": lower, "upper": upper} for label, lower, upper in CONTEXT_BUCKETS
        },
        "buckets": buckets,
        "totals": totals,
        "documents": documents,
    }


# --------------------------------------------------------------- phase-1 (crawl)


#: Per-park records retained in the transfer-timeout insight. The count
#: stays exact from the summary counters; the retained list is review detail
#: (the outcomes it is parsed from are already bounded upstream).
_MAX_TRANSFER_PARK_RECORDS = 100

_TRANSFER_FIELD_RE = re.compile(
    r"(transfer_rate_bps|transfer_elapsed_s|content_length|bytes|elapsed_s|deadline_s|rate_bps|projected_s)"
    r"=([0-9]+(?:\.[0-9]+)?|None)"
)


def _retryable_failed_records(crawl: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Retryable fetch-failure outcomes from a crawl summary (park/requeue).

    A crawl ``failed`` outcome that never reached ``summary.failures`` was
    retryable by construction (the frontier requeues/parks it; only a
    non-retryable failure is recorded as a stage failure). Transfer-timeout
    parks are excluded here: they already roll up under their own coded
    bucket in :func:`_transfer_timeout_records`. Callers dedupe against the
    failures list by ``(url, reason)`` so a non-retryable outcome present in
    both places is counted exactly once.
    """
    records: list[dict[str, Any]] = []
    for outcome in (crawl or {}).get("outcomes") or []:
        if not isinstance(outcome, dict) or outcome.get("outcome") != "failed":
            continue
        reason = str(outcome.get("reason") or "")
        if reason.startswith("transfer_timeout"):
            continue
        records.append(
            {
                "url": outcome.get("url"),
                "reason": reason,
                "retry_state": outcome.get("retry_state"),
                "outcome": outcome,
            }
        )
    return records


def _transfer_timeout_records(crawl: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Structured transfer-timeout parks parsed from a crawl summary's outcomes.

    A park is a recorded outcome, not a stage failure (retryable timeouts
    never reach ``summary.fail``), so without this parse a run that burned
    its drain on dripping transfers reports zero failures and zero
    incidents. The measurements ride in the outcome reason
    (``transfer_timeout: ... bytes=.. elapsed_s=.. rate_bps=..``); a field
    the reason does not carry is ``None`` (UNKNOWN), never invented.
    """
    records: list[dict[str, Any]] = []
    for outcome in (crawl or {}).get("outcomes") or []:
        if not isinstance(outcome, dict):
            continue
        reason = str(outcome.get("reason") or "")
        if not reason.startswith("transfer_timeout"):
            continue
        fields: dict[str, Any] = {}
        for name, raw in _TRANSFER_FIELD_RE.findall(reason):
            fields[name] = None if raw == "None" else float(raw)
        records.append(
            {
                "url": outcome.get("url"),
                "reason": reason,
                "retry_state": outcome.get("retry_state"),
                "bytes": int(fields["bytes"]) if fields.get("bytes") is not None else None,
                "elapsed_s": fields.get("elapsed_s"),
                "rate_bps": fields.get("rate_bps"),
                "deadline_s": fields.get("deadline_s"),
                "projected_s": fields.get("projected_s"),
                # Transfer-phase measurements: projected_s recomputes from
                # these stored fields alone (elapsed + remaining/rate).
                "transfer_elapsed_s": fields.get("transfer_elapsed_s"),
                "transfer_rate_bps": fields.get("transfer_rate_bps"),
                "content_length": (
                    int(fields["content_length"])
                    if fields.get("content_length") is not None
                    else None
                ),
            }
        )
    return records


#: Field probes for a ``fetch_completed`` payload carried in a truncated
#: ``stage.progress`` raw line (the progress parser keeps ``raw[:240]``; the
#: sorted-key payload puts bytes/elapsed/kind/status before the URL, so the
#: measurements survive truncation even when the JSON does not).
_FETCH_RAW_RES = {
    "bytes": re.compile(r'"bytes":\s*(\d+)'),
    "elapsed_ms": re.compile(r'"elapsed_ms":\s*([0-9]+(?:\.[0-9]+)?)'),
    "kind": re.compile(r'"kind":\s*"([^"]*)"'),
    "status": re.compile(r'"status":\s*(\d+)'),
}


def _fetch_completed_payload(event: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ``fetch_completed`` payload inside one recorded event, if any.

    Real runs never carry a top-level ``fetch_completed`` event: the
    pipeline runner wraps every child progress line in ``stage.progress``
    with the child's JSON (truncated) in ``raw``. A top-level payload is
    still accepted (direct capture), but the wrapped shape is the one
    production produces.
    """
    if event.get("event") == "fetch_completed":
        return dict(event)
    if event.get("event") != "stage.progress":
        return None
    raw = event.get("raw")
    if not isinstance(raw, str) or "fetch_completed" not in raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and parsed.get("event") == "fetch_completed":
        return parsed
    payload: dict[str, Any] = {}
    for name, pattern in _FETCH_RAW_RES.items():
        match = pattern.search(raw)
        if match is not None:
            payload[name] = match.group(1)
    return payload or None


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _crawl_fetch_completion_insight(
    events: list[dict[str, Any]], crawl: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Fetch-completion counts plus ok-bytes throughput and E[T].

    ``mb_per_s`` is fetched ok bytes over the drain window (the crawl
    summary duration, else the last completion's stage elapsed);
    ``mean_ok_elapsed_s`` is E[T], the mean fetch elapsed of ok fetches.
    A measurement no event recorded stays ``None`` (UNKNOWN), never 0.
    """
    by_status: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    total_bytes = 0
    fetched_ok_bytes = 0
    total = 0
    ok_attempts = 0
    ok_elapsed_s: list[float] = []
    max_stage_elapsed_s: float | None = None
    for event in events:
        payload = _fetch_completed_payload(event)
        if payload is None:
            continue
        total += 1
        elapsed_s = _number(event.get("elapsed_s"))
        if elapsed_s is not None:
            max_stage_elapsed_s = (
                elapsed_s if max_stage_elapsed_s is None else max(max_stage_elapsed_s, elapsed_s)
            )
        status = _number(payload.get("status"))
        status_key = str(int(status)) if status is not None else str(payload.get("status"))
        by_status[status_key] = by_status.get(status_key, 0) + 1
        kind = str(payload.get("kind") or "unknown")
        by_kind[kind] = by_kind.get(kind, 0) + 1
        nbytes = _number(payload.get("bytes"))
        if nbytes is not None:
            total_bytes += int(nbytes)
            if kind == "ok":
                fetched_ok_bytes += int(nbytes)
        if kind == "ok":
            ok_attempts += 1
            elapsed_ms = _number(payload.get("elapsed_ms"))
            if elapsed_ms is not None:
                ok_elapsed_s.append(elapsed_ms / 1000.0)
    if not total:
        return None
    window_s = _number((crawl or {}).get("duration_ms"))
    window_s = window_s / 1000.0 if window_s else max_stage_elapsed_s
    return {
        "phase": "crawl",
        "kind": "fetch_completions",
        "total": total,
        "attempts": total,
        "by_status": dict(sorted(by_status.items())),
        "by_kind": dict(sorted(by_kind.items())),
        "bytes": total_bytes,
        "fetched_ok_bytes": fetched_ok_bytes,
        "ok_attempts": ok_attempts,
        "mean_ok_elapsed_s": (
            round(sum(ok_elapsed_s) / len(ok_elapsed_s), 6) if ok_elapsed_s else None
        ),
        "drain_window_s": round(window_s, 6) if window_s else None,
        "mb_per_s": (round(fetched_ok_bytes / 1_000_000 / window_s, 6) if window_s else None),
    }


def _crawl_insights(
    summaries: dict[str, dict[str, Any]], events: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Actionable phase-1 (crawl) insights the logs manager stores (not just the agent)."""
    crawl = summaries.get("crawl")
    if not crawl:
        return []
    insights: list[dict[str, Any]] = []
    metadata = crawl.get("metadata") or {}
    counts = crawl.get("counts") or {}
    completions = _crawl_fetch_completion_insight(events or [], crawl=crawl)
    if completions is not None:
        insights.append(completions)
    parks = _transfer_timeout_records(crawl)
    if parks or counts.get("parked_timeout") or counts.get("timeout_deferred"):
        insights.append(
            {
                "phase": "crawl",
                "kind": "transfer_timeout_parks",
                # Total transfer-timeout records parsed from outcomes;
                # parked_timeout below is only the failed-retry subset, so
                # ``total`` keeps a deferred-only run from reading as
                # "no parks" when that subset counter is 0.
                "total": len(parks),
                "parked_timeout": counts.get("parked_timeout", 0),
                "timeout_deferred": counts.get("timeout_deferred", 0),
                "records": parks[:_MAX_TRANSFER_PARK_RECORDS],
                "records_dropped": max(0, len(parks) - _MAX_TRANSFER_PARK_RECORDS),
            }
        )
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
    """Resolve a snapshot's bytes path via the shared store resolver.

    ``resolve_snapshot_dir()`` is the one resolution the store itself uses
    (``FMD_SNAPSHOT_DIR`` → walk-up ``snapshots/`` → ``~/fmd-snap2``), so an
    incident resolves its bytes exactly when the store could — with no env
    var required (ARCH-24).
    """
    if not sha256:
        return None, "no_snapshot_sha256"
    try:
        root = resolve_snapshot_dir()
    except Exception:  # resolution must never fail incident building
        return None, "snapshot_store_unavailable_offline"
    candidate = root / "objects" / sha256[:2] / sha256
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
    rejections: dict[str, Any] | None = None,
    document_context: Any = None,
    verifier_rejected: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """One incident record per negative event, with a log slice + artifact refs."""
    incidents: list[dict[str, Any]] = []

    def sha_for(outcome: dict[str, Any]) -> str | None:
        """Snapshot sha from the outcome, else the document-context DB join.

        Refused outcomes written before the source stamp (and any summary
        whose outcome omits it) still resolve: the join is keyed by
        snapshot/document id exactly like the rejection-record join, so a
        refused_doc incident never reads ``no_snapshot_sha256`` while the
        DB holds the sha.
        """
        for key in ("sha256", "snapshot_sha256"):
            value = outcome.get(key)
            if isinstance(value, str) and value:
                return value
        context, _reason = _context_for(
            document_context, outcome.get("snapshot_id"), outcome.get("document_id")
        )
        if context:
            for key in ("sha256", "snapshot_sha256"):
                value = context.get(key)
                if isinstance(value, str) and value:
                    return value
        return None

    # The stage logs of a captured pipeline run live under raw/<run_id>/; a
    # standalone capture keeps the flat raw/ layout.
    raw_ref = (
        f"{RAW_DIRNAME}/{run_id}/"
        if run_id and (run_dir / RAW_DIRNAME / run_id).is_dir()
        else f"{RAW_DIRNAME}/"
    )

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
                    # The snapshot sha is stamped whenever the builder
                    # carries it (outcome/DB join), so the bytes resolve
                    # offline instead of reading no_snapshot_sha256 on
                    # incidents whose snapshot sha exists in the DB.
                    "snapshot_sha256": sha256 if isinstance(sha256, str) else None,
                    "snapshot_bytes_path": bytes_path,
                    "snapshot_bytes_reason": bytes_reason,
                    "log_ref": raw_ref,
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
            # The URL identifies the document: two URLs of one document (or one
            # source) must never collapse into the same incident.
            parts=[
                outcome.get("snapshot_id"),
                outcome.get("document_id"),
                record.get("reason"),
                outcome.get("url"),
            ],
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
            parts=[outcome.get("snapshot_id"), outcome.get("document_id"), outcome.get("url")],
            extra={
                "snapshot_id": outcome.get("snapshot_id"),
                "document_id": outcome.get("document_id"),
                "sha256": outcome.get("sha256") or outcome.get("snapshot_sha256"),
                "reasons": record.get("reasons"),
                "outcome": outcome,
            },
        )
    if unknown.get("count"):
        unknown_records = [
            record for record in (unknown.get("records") or []) if isinstance(record, dict)
        ]
        if unknown_records:
            # One incident per document carrying UNKNOWN values, each
            # sha-stamped (outcome or DB join); per-record counts sum to
            # the aggregate count above.
            for record in unknown_records:
                add(
                    "unknown",
                    stage=str(record.get("stage") or "extract"),
                    reason="value_unknown",
                    parts=[
                        record.get("snapshot_id"),
                        record.get("document_id"),
                        record.get("unknown"),
                    ],
                    extra={
                        "snapshot_id": record.get("snapshot_id"),
                        "document_id": record.get("document_id"),
                        "extraction_id": record.get("extraction_id"),
                        "sha256": record.get("sha256") or record.get("snapshot_sha256"),
                        "url": record.get("url"),
                        "count": record.get("unknown"),
                        "aggregate_count": unknown.get("count"),
                    },
                )
        else:
            # No per-document split survived in the summary: one aggregate
            # incident, honestly sha-less (nothing to join against).
            add(
                "unknown",
                stage="extract",
                reason="value_unknown",
                parts=[unknown.get("count")],
                extra={"count": unknown.get("count")},
            )
    for stage_name in ("extract", "extract_batched"):
        for outcome in (summaries.get(stage_name) or {}).get("outcomes") or []:
            if not isinstance(outcome, dict) or outcome.get("outcome") != "refused":
                continue
            # A refused document (admission gate: no_mlt_programme and kin)
            # made no model call and wrote no claims, but it is a negative
            # incident like any other: without this record the refusal was
            # visible only as a counter, with no artifact to analyse.
            reason = str(outcome.get("reason") or "refused")
            add(
                "refused_doc",
                stage=stage_name,
                reason=reason,
                parts=[
                    outcome.get("snapshot_id"),
                    outcome.get("document_id"),
                    reason,
                    outcome.get("url"),
                ],
                extra={
                    "snapshot_id": outcome.get("snapshot_id"),
                    "document_id": outcome.get("document_id"),
                    "sha256": sha_for(outcome),
                    "url": outcome.get("url"),
                    "signals": outcome.get("signals"),
                    "plan_recorded": outcome.get("plan_recorded"),
                },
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
                record.get("url"),
            ],
            extra={
                "snapshot_id": record.get("snapshot_id"),
                "document_id": record.get("document_id"),
                "extraction_id": extraction_id,
                "sha256": record.get("sha256") or record.get("snapshot_sha256"),
                "field": record.get("field"),
                "predicate": record.get("predicate"),
                "quote": record.get("quote"),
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
    for record in (rejections or {}).get("records") or []:
        stage = str(record.get("stage") or "extract")
        extraction_id = record.get("extraction_id")
        add(
            "rejected_claim",
            stage=stage,
            reason=str(record.get("reason") or "unknown"),
            # Identity includes quote + window: the same field rejected in
            # two chunk windows (or with two different quotes) is two
            # incidents — collapsing them by field+reason alone lost records
            # (103 rejection records -> 96 incident files, measured).
            parts=[
                record.get("snapshot_id"),
                record.get("document_id"),
                record.get("field"),
                record.get("reason"),
                record.get("input_quote"),
                record.get("window"),
                record.get("url"),
            ],
            extra={
                "snapshot_id": record.get("snapshot_id"),
                "document_id": record.get("document_id"),
                "extraction_id": extraction_id,
                "sha256": record.get("sha256") or record.get("snapshot_sha256"),
                "field": record.get("field"),
                "predicate": record.get("predicate"),
                "quote": record.get("quote") or record.get("input_quote"),
                "input_quote": record.get("input_quote"),
                "window": record.get("window"),
                "detail": record.get("detail"),
                "guard": record.get("guard"),
                "guard_evidence": _bounded_guard_evidence(record.get("guard_evidence")),
                "model_output": record.get("model_output"),
            },
            artifact_refs=(
                {
                    "extraction_structure_ref": (
                        f"extractions/{extraction_id}/structure_json.rejections"
                    )
                }
                if extraction_id is not None
                else None
            ),
        )
    # Same identity tuple as _aggregate_failures: a duplicated summary
    # failure is one failure and must yield exactly one incident.
    seen_summary_failures: set[tuple[Any, ...]] = set()
    for summary_stage, summary in summaries.items():
        for failure in summary.get("failures") or []:
            if not isinstance(failure, dict):
                continue
            identity = (
                summary_stage,
                failure.get("url"),
                failure.get("snapshot_id"),
                failure.get("document_id"),
                failure.get("source_id"),
                str(failure.get("reason") or ""),
            )
            if identity in seen_summary_failures:
                continue
            seen_summary_failures.add(identity)
            add(
                "adapter_failure" if summary_stage == "crawl" else "failed_doc",
                stage=summary_stage,
                reason=str(failure.get("reason") or "child_nonzero"),
                # URL + reason are part of the identity: the same source and
                # document can fail on several URLs (and for several reasons).
                parts=[
                    failure.get("snapshot_id"),
                    failure.get("document_id"),
                    failure.get("source_id"),
                    failure.get("url"),
                    failure.get("reason"),
                ],
                extra={"failure": failure},
            )
        if summary_stage == "crawl":
            # A transfer-timeout park burned a worker for its whole deadline
            # yet is a retryable outcome, so it never reached ``failures``
            # above. One incident per park keeps it analyzable (url, rate,
            # deadline, projection), deduped against the failures list.
            failure_keys = {
                (failure.get("url"), str(failure.get("reason") or ""))
                for failure in summary.get("failures") or []
                if isinstance(failure, dict)
            }
            for record in _transfer_timeout_records(summary):
                if (record.get("url"), record.get("reason")) in failure_keys:
                    continue
                add(
                    "transfer_timeout",
                    stage="crawl",
                    reason="transfer_timeout",
                    parts=[
                        record.get("url"),
                        record.get("retry_state"),
                        record.get("bytes"),
                        record.get("elapsed_s"),
                    ],
                    extra={
                        **{key: value for key, value in record.items() if key != "reason"},
                        "detail": record.get("reason"),
                    },
                )
            # Retryable fetch failures (http_500 park/requeue and kin) never
            # reached ``failures`` above either: one incident per outcome,
            # deduped the same way, so the incident set reconciles with the
            # failures rollup by reason.
            for record in _retryable_failed_records(summary):
                if (record.get("url"), record.get("reason")) in failure_keys:
                    continue
                coded_reason = counter_code(record.get("reason") or "child_nonzero")
                add(
                    "fetch_failed",
                    stage="crawl",
                    reason=coded_reason,
                    parts=[
                        record.get("url"),
                        record.get("retry_state"),
                        record.get("reason"),
                    ],
                    extra={
                        "url": record.get("url"),
                        "retry_state": record.get("retry_state"),
                        "detail": record.get("reason"),
                        "outcome": record.get("outcome"),
                    },
                )
        # A parked institution domain is a bounded, cooled-down source outcome
        # (a warning in the summary, never a stage failure): keep one incident
        # artifact per domain so the failure stays analyzable.
        for failure in (summary.get("metadata") or {}).get("adapter_failures") or []:
            if not isinstance(failure, dict):
                continue
            add(
                "adapter_failure",
                stage=str(failure.get("stage") or summary_stage),
                reason=str(failure.get("reason") or "adapter_failure"),
                parts=[failure.get("source_id"), failure.get("domain"), failure.get("reason")],
                extra={"failure": failure},
            )
    # Stage-level failures carried only by a stage.failed event (OOM/timeout
    # kills with no summary failure) get one incident each, deduped against
    # the summary failures by the same canonical rule as the rollup — so
    # the incident set reconciles with failures.count by reason.
    for record in _stage_failed_failure_records(summaries, events or []):
        add(
            "stage_failure",
            stage=str(record.get("stage") or "unknown"),
            reason=str(record.get("reason") or "child_nonzero"),
            parts=[
                record.get("stage"),
                record.get("index"),
                record.get("reason"),
                record.get("recorded_reason"),
            ],
            extra={"failure": record},
        )
    # One incident per verifier-rejected claim (DB verification outcomes in
    # the run window), sha-stamped from the claims→snapshots join so the
    # exact bytes resolve offline; the verification notes (coded reason,
    # rationale, prompt/policy versions) travel with the incident.
    for record in verifier_rejected or []:
        if not isinstance(record, dict):
            continue
        notes = record.get("verification_notes") or record.get("notes") or {}
        if not isinstance(notes, Mapping):
            notes = {}
        sha = record.get("sha256") or record.get("snapshot_sha256")
        if not sha:
            sha = sha_for(record)
        context, _reason = _context_for(
            document_context, record.get("snapshot_id"), record.get("document_id")
        )
        extraction_id = record.get("extraction_id")
        add(
            "verifier_rejected",
            stage="verify",
            reason=str(notes.get("reason") or record.get("reason") or "verification_rejected"),
            parts=[record.get("claim_id"), record.get("snapshot_id")],
            extra={
                "claim_id": record.get("claim_id"),
                "predicate": record.get("predicate"),
                "value": record.get("value"),
                "quote": record.get("quote"),
                "snapshot_id": record.get("snapshot_id"),
                "document_id": record.get("document_id")
                or (context.get("document_id") if context else None),
                "extraction_id": extraction_id,
                "sha256": sha,
                "url": record.get("url"),
                "verified_by": record.get("verified_by"),
                "verified_at": record.get("verified_at"),
                "verification_notes": dict(notes),
                "detail": notes.get("reason"),
                "rationale": notes.get("rationale"),
            },
            artifact_refs=(
                {
                    "extraction_structure_ref": (
                        f"extractions/{extraction_id}/structure_json.outcomes"
                    )
                }
                if extraction_id is not None
                else None
            ),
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


def _run_window(events: list[dict[str, Any]]) -> tuple[datetime, datetime] | None:
    """``[earliest, latest]`` event timestamp of a scoped run, or None.

    The window the DB verifier-rejection lookup is scoped to: a run whose
    events carry no parseable ``ts`` has no honest window, and the lookup is
    skipped rather than sweeping the whole claims table into one run's QS.
    """
    stamps: list[datetime] = []
    for event in events:
        ts = event.get("ts")
        if not isinstance(ts, str) or not ts:
            continue
        try:
            stamps.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
        except ValueError:
            continue
    if not stamps:
        return None
    return min(stamps), max(stamps)


def compute_run_stats(
    run_dir: str | Path,
    *,
    run_id: str | None = None,
    document_context: Mapping[int, Mapping[str, Any]]
    | Callable[..., Mapping[str, Any]]
    | None = None,
    token_counter: Callable[[str], int] | None = None,
    db_rejections: Any = None,
    db_verifier_rejections: Any = None,
) -> dict[str, Any]:
    """Compute the complete per-run quality-stats report from durable stores.

    Pure and offline: reads ``events.ndjson``, ``raw/<run_id>/*.stdout.log`` and
    (when present) compute-metrics. A value never recorded is ``None`` (UNKNOWN).

    ``run_id`` selects the run to report on. It defaults to the latest run in
    the dir (the last ``run.start``; a rewritten ``summary.json`` wins), so a
    drain's final cycle is reported as itself and never relabels earlier
    events with cycle 1's id.

    ``document_context`` optionally supplies each document's INPUT context
    (``content_type``, ``text``/``context_tokens``, ``pages``): a mapping keyed
    by snapshot id (then document id) or a lazy callable. ``token_counter``
    turns text into tokens when available; without it the char/4 estimate is
    used and labelled ``token_source: estimated``. ``db_rejections``
    optionally resolves an extraction id to its stored
    ``structure_json.rejections`` tuples (authoritative for QS rejection
    records) — a callable or a mapping keyed by extraction id.
    ``db_verifier_rejections`` optionally resolves the run window
    ``(start, end)`` to verifier-rejected claim records (DB verification
    outcomes), one sha-stamped ``verifier_rejected`` incident per claim.
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise LogsManagerError(f"no run directory at {root}")
    events = _read_events_or_synthesise(root)
    run_starts = [event for event in events if event.get("event") == "run.start"]
    latest_run_id = run_starts[-1].get("run_id") if run_starts else None
    if latest_run_id is None and events:
        latest_run_id = events[-1].get("run_id")
    summary_payload = _summary_json(root)
    if summary_payload is not None and summary_payload.get("run_id"):
        # summary.json is rewritten by the latest capture: it is the newest run.
        latest_run_id = str(summary_payload["run_id"])
    selected_run_id = run_id or latest_run_id or None
    scoped_events = events_for_run(events, selected_run_id)
    summaries = _stage_summaries(root, run_id=selected_run_id, latest_run_id=latest_run_id)

    not_cached = _aggregate_not_cached(summaries)
    t3 = _aggregate_t3(summaries)
    unknown = _aggregate_unknown(summaries, document_context=document_context)
    flags = _aggregate_flags(summaries)
    rejections = _aggregate_rejections(
        summaries, document_context=document_context, db_rejections=db_rejections
    )
    failures = _aggregate_failures(summaries, scoped_events)
    pages = _aggregate_pages(summaries)
    tiers = _aggregate_tiers(summaries)
    page_quarantine = _aggregate_page_quarantine(summaries)
    vram_conversion_peak, vram_server_peak, vram_restart_peak = _vram_peaks(scoped_events)
    # Conversion windows nested in a batched stage self-report their peak
    # (sampled while their child ran); that is measured conversion evidence
    # the stage-level sampler cannot attribute. Acquire semantics unchanged:
    # event-derived acquire peaks still count exactly as before.
    declared_conversion_peak = _declared_conversion_peak(summaries)
    if declared_conversion_peak is not None and (
        vram_conversion_peak is None or declared_conversion_peak > vram_conversion_peak
    ):
        vram_conversion_peak = declared_conversion_peak
    vram_peak = _vram_peak(scoped_events)
    rss_peak, rss_peak_by_stage = _rss_peak(scoped_events)
    (
        rss_tree_peak,
        rss_tree_by_stage,
        rss_tree_source,
        rss_tree_cgroup,
        rss_conversion_tree_peak,
        rss_conversion_tree_by_stage,
        rss_unit_peak,
        rss_unit_by_stage,
        rss_unit_source,
        rss_unit_cgroup,
    ) = _rss_tree_peak(scoped_events)
    crawl_insights = _crawl_insights(summaries, scoped_events)
    verifier_rejected_records: list[dict[str, Any]] = []
    verifier_observed = False
    if callable(db_verifier_rejections):
        window = _run_window(scoped_events)
        if window is not None:
            verifier_observed = True
            resolved = db_verifier_rejections(window[0], window[1])
            if isinstance(resolved, list):
                verifier_rejected_records = [item for item in resolved if isinstance(item, dict)]
    incidents = _build_incidents(
        selected_run_id,
        root,
        summaries,
        not_cached,
        t3,
        unknown,
        failures,
        flags,
        rejections,
        document_context=document_context,
        verifier_rejected=verifier_rejected_records,
        events=scoped_events,
    )
    context_failures = _aggregate_context_failures(
        _per_document_records(
            summaries,
            document_context=document_context,
            token_counter=token_counter,
        )
    )

    def _finding(observed: bool, count: Any) -> bool | None:
        """Tri-state finding (ARCH-24): True/False only when measured.

        An unobserved stage (or an UNKNOWN count) is ``None`` — never
        ``False``, which would read as "measured clean" for a stage that
        simply never ran.
        """
        if not observed or count is None:
            return None
        return bool(count) and count > 0

    findings = {
        "not_cached": _finding(bool(not_cached.get("observed")), not_cached.get("count")),
        "t3": _finding(bool(t3.get("observed")), t3.get("count")),
        "page_quarantine": _finding(
            bool(page_quarantine.get("observed")), page_quarantine.get("documents")
        ),
        # unknown.count is itself None when extract was unobserved.
        "unknown": _finding(True, unknown.get("count")),
        "abstain_flags": _finding(bool(flags.get("observed")), flags.get("count")),
        "rejected_claims": _finding(bool(rejections.get("observed")), rejections.get("count")),
        "stage_rejected_claims": _finding(
            bool(rejections.get("observed")), rejections.get("count")
        ),
        "verification_rejected": _finding(verifier_observed, len(verifier_rejected_records)),
        "failure": failures["count"] > 0,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": selected_run_id,
        "not_cached": not_cached,
        "t3": t3,
        "page_quarantine": page_quarantine,
        "unknown": unknown,
        "abstain_flags": flags,
        # QS v7: the extract-stage rejection section is named explicitly so
        # it cannot be conflated with the verify stage's
        # ``verification_rejected`` counter. ``rejected_claims`` is the
        # same section under its pre-v7 name (same object, same counts)
        # for stored-report consumers; new readers use the explicit name.
        "stage_rejected_claims": rejections,
        "rejected_claims": rejections,
        "failures": failures,
        "tiers": tiers,
        "pages": pages,
        "vram_peak_mib": vram_peak,
        # Conversion vs server vs post-exit (restart) peaks, held apart and
        # labelled by the stage that produced the samples: the conversion
        # peak comes from acquire-stage samples or from conversion windows
        # that self-report a sampled peak (batched phase-B/cycle windows).
        # An extract/LLM run with no conversion reports its server peak
        # instead, with the conversion peak UNKNOWN (None) — never the
        # server's VRAM wearing a conversion label.
        "vram_conversion_peak_mib": vram_conversion_peak,
        "field_semantics": {
            "unknown": (
                "count is the value-level UNKNOWN total for the extract "
                "stage: every attempted field that produced no claim — "
                "abstained, ambiguous, unresolved AND parse-rejected "
                "outcomes (downstream-UNKNOWN, included in the total). "
                "by_outcome decomposes the total as abstained + ambiguous "
                "+ unresolved + rejected_outcome and sums to it whenever "
                "the per-document records carried the split; None = the "
                "split was not recorded, never a fabricated decomposition."
            ),
            "stage_rejected_claims": (
                "claims rejected by the extract stage's deterministic "
                "validation (count/by_reason/by_field/records); distinct "
                "from verification_rejected, the verify stage's counter. "
                "QS v7 name for the section formerly only 'rejected_claims' "
                "(kept as a same-count alias)."
            ),
            "vram_conversion_peak_mib": (
                "peak VRAM used while converting: acquire-stage in-window "
                "samples, or the maximum peak conversion windows "
                "self-reported while their child ran; None = never measured"
            ),
            "vram_server_peak_mib": (
                "peak VRAM used by the model server during non-conversion stages"
            ),
            "rss_conversion_tree_peak_mib": (
                "stage-cumulative whole-tree RSS peak sampled while the "
                "stage child ran (not scoped to conversion windows inside "
                "a batched stage); despite the historical name it is the "
                "stage's cumulative in-window peak, read beside "
                "rss_tree_peak_mib which additionally includes stage-end "
                "readings"
            ),
        },
        "vram_server_peak_mib": vram_server_peak,
        "vram_restart_peak_mib": vram_restart_peak,
        "rss_peak_mib": rss_peak,
        "rss_peak_mib_by_stage": rss_peak_by_stage,
        "rss_tree_peak_mib": rss_tree_peak,
        "rss_tree_peak_mib_by_stage": rss_tree_by_stage,
        "rss_tree_peak_source_by_stage": rss_tree_source,
        "rss_tree_cgroup_by_stage": rss_tree_cgroup,
        "rss_conversion_tree_peak_mib": rss_conversion_tree_peak,
        "rss_conversion_tree_peak_mib_by_stage": rss_conversion_tree_by_stage,
        "rss_unit_peak_mib": rss_unit_peak,
        "rss_unit_peak_mib_by_stage": rss_unit_by_stage,
        "rss_unit_peak_source_by_stage": rss_unit_source,
        "rss_unit_cgroup_by_stage": rss_unit_cgroup,
        "crawl_insights": crawl_insights,
        "incidents": incidents,
        "context_failures": context_failures,
        "findings": findings,
        "source": {
            "run_dir": str(root),
            "run_id": selected_run_id,
            "stage_summaries": sorted(summaries),
            "event_count": len(scoped_events),
            "events_total": len(events),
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
    "programmes": ("db",),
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
    "programmes": "programmes",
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


def _standalone_failure_reason(summary: dict[str, Any]) -> str:
    """Recorded failure reason for a synthesised ``stage.failed`` event.

    The summary's first recorded failure reason when present (so the
    logs-manager dedupe can merge this event with that summary failure),
    else the generic standalone marker.
    """
    for failure in summary.get("failures") or []:
        if isinstance(failure, dict) and failure.get("reason"):
            return str(failure["reason"])
    return "standalone_stage_failed"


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

    A failed standalone run emits ``stage.failed`` (never a synthesised
    green ``stage.end``): ``run.end`` is failed iff ``summary['ok']`` is
    truthy-false, and the stage failure carries the summary's recorded
    reason so insights/logs-manager count the same failure once (ARCH-24).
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
    # Crawl throughput is attempted-based (see pipeline._stage_throughputs):
    # items_out for crawl is the planned/discovery count, not fetches tried.
    attempted = counts.get("attempted")
    attempted_rate = (
        round(float(attempted) / duration_s, 3)
        if isinstance(attempted, (int, float)) and not isinstance(attempted, bool) and duration_s
        else None
    )
    if stage == "crawl":
        throughput = attempted_rate
    else:
        throughput = (
            round(items_out / duration_s, 3) if items_out is not None and duration_s else None
        )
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
            "event": "stage.end" if ok else "stage.failed",
            "index": 1,
            "stage": stage,
            "counts": dict(counts),
            "duration_s": duration_s,
            "items_in": items_in,
            "items_out": items_out,
            "throughput_per_s": throughput,
            "attempted_throughput_per_s": attempted_rate,
            "progress_events": 0,
            "returncode": 0 if ok else 1,
            **(
                {}
                if ok
                else {
                    "reason": _standalone_failure_reason(summary),
                    "detail": "standalone_stage_failed",
                }
            ),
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

        return store_run_stats(root, run_id=summary.get("run_id"), database=database)
    except Exception as exc:  # never mask the run verdict
        logger.warning("could not write run artifacts under %s: %s", root, exc)
        return {}


def _db_document_context(
    database: Any,
) -> Callable[..., Mapping[str, Any]] | None:
    """Lazy per-snapshot INPUT context from the DB, or None without a database.

    For one snapshot this is its ``content_type`` plus the text of its latest
    extraction (the token footprint the extractor actually read). Looked up on
    demand so a run dir without a DB mirror still computes everything else. A
    failing lookup is surfaced per document (``context_source:
    unavailable:<reason>``), never as 0 tokens.
    """
    if database is None:
        return None
    from fmd.db.repositories import ExtractionsRepo, SnapshotsRepo

    snapshots = SnapshotsRepo(database)
    extractions = ExtractionsRepo(database)

    def lookup(*, snapshot_id: int | None, document_id: int | None) -> Mapping[str, Any]:
        if snapshot_id is None:
            return {}
        context: dict[str, Any] = {}
        snapshot = snapshots.get(int(snapshot_id))
        if snapshot is not None:
            # The snapshot's document id joins every record built from
            # this lookup (verifier_rejected incidents included), so a
            # record that carried no document_id still names its document.
            context["document_id"] = snapshot.document_id
            if snapshot.content_type:
                context["content_type"] = snapshot.content_type
            # The snapshot sha joins every QS/incident record built from
            # this lookup, so artifact_refs resolve the exact bytes.
            if snapshot.sha256:
                context["sha256"] = snapshot.sha256
                context["snapshot_sha256"] = snapshot.sha256
        rows = extractions.list_for_snapshot(int(snapshot_id))
        if rows:
            context["text"] = rows[-1].text
        return context

    return lookup


def _db_rejection_tuples(
    database: Any,
) -> Callable[[int], list[dict[str, Any]] | None] | None:
    """Lazy DB rejection-tuple resolver for QS records, or None without a DB.

    Returns the extraction row's stored ``structure_json.rejections``
    (authoritative, window-carrying) or ``None`` when the row is missing
    or carries no rejections key — the caller then falls back to the
    summary records. A failing lookup is logged and degrades the same
    way, never silently counted as zero rejections.
    """
    if database is None:
        return None
    from fmd.db.repositories import ExtractionsRepo

    extractions = ExtractionsRepo(database)

    def lookup(extraction_id: int) -> list[dict[str, Any]] | None:
        try:
            row = extractions.get(int(extraction_id))
        except Exception as exc:  # observability must not fail the report
            logger.warning("db rejection lookup failed for %s: %s", extraction_id, exc)
            return None
        structure = getattr(row, "structure", None)
        if not isinstance(structure, Mapping):
            return None
        rejections = structure.get("rejections")
        if not isinstance(rejections, list):
            return None
        return [dict(item) for item in rejections if isinstance(item, Mapping)]

    return lookup


def _db_verifier_rejections(
    database: Any,
) -> Callable[[Any, Any], list[dict[str, Any]]] | None:
    """DB verifier-rejection records in a run window, or None without a DB.

    One record per claim the verifier rejected with ``verified_at`` inside
    the window, sha-stamped via the claims→extractions→snapshots join, so
    each becomes a ``verifier_rejected`` QS incident. A failing lookup is
    logged and yields no records (never a fabricated empty certainty split
    from real failures — the log line carries the reason).
    """
    if database is None:
        return None
    from fmd.db.repositories import ClaimsRepo

    claims = ClaimsRepo(database)

    def lookup(start: Any, end: Any) -> list[dict[str, Any]]:
        try:
            rows = claims.list_verification_rejected_between(start, end)
        except Exception as exc:  # observability must not fail the report
            logger.warning("db verifier-rejection lookup failed: %s", exc)
            return []
        records: list[dict[str, Any]] = []
        for row in rows:
            records.append(
                {
                    "claim_id": row.id,
                    "predicate": row.predicate,
                    "value": row.value,
                    "quote": row.quote,
                    "extraction_id": row.extraction_id,
                    "snapshot_id": row.snapshot_id,
                    # From the claims→snapshots→documents join, so the
                    # verifier_rejected incident names its document.
                    "document_id": row.document_id,
                    "sha256": row.sha256,
                    "snapshot_sha256": row.sha256,
                    "url": row.url,
                    "verified_by": row.verified_by,
                    "verified_at": (
                        row.verified_at.isoformat() if row.verified_at is not None else None
                    ),
                    "verification_notes": row.verification_notes,
                }
            )
        return records

    return lookup


def store_run_stats(
    run_dir: str | Path,
    stats: dict[str, Any] | None = None,
    *,
    database: Any = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Persist quality stats + incident artifacts; mirror to DB when supplied.

    Writes the latest report to ``<run_dir>/logs/quality-stats.json`` and the
    per-run, never-overwritten ``<run_dir>/logs/<run_id>/quality-stats.json``
    (plus ``context-failures.jsonl`` in both places) and one
    ``<run_dir>/incidents/<incident_id>.json`` per incident (always), then
    upserts the ``pipeline_run_quality`` row for that ``run_id`` when
    ``database`` is given (one row per run, so every cycle of a drain keeps its
    own). ``run_id`` selects the run to compute; it defaults to the latest one
    in the run dir. With a database the per-document INPUT context (content
    type, extraction text for token counting) is looked up on demand. Returns
    the stats.
    """
    root = Path(run_dir)
    if stats is not None:
        report = stats
    else:
        report = compute_run_stats(
            root,
            run_id=run_id,
            document_context=_db_document_context(database),
            token_counter=_served_gguf_token_counter(),
            db_rejections=_db_rejection_tuples(database),
            db_verifier_rejections=_db_verifier_rejections(database),
        )

    context_documents = (report.get("context_failures") or {}).get("documents") or []
    context_body = "".join(
        json.dumps(record, sort_keys=True, default=str) + "\n" for record in context_documents
    )
    _atomic_write_json(root / LOGS_DIRNAME / QUALITY_STATS_FILENAME, report)
    _atomic_write_text(root / LOGS_DIRNAME / CONTEXT_FAILURES_FILENAME, context_body)

    report_run_id = str(report.get("run_id") or "")
    if report_run_id:
        per_run = root / LOGS_DIRNAME / report_run_id
        _atomic_write_json(per_run / QUALITY_STATS_FILENAME, report)
        _atomic_write_text(per_run / CONTEXT_FAILURES_FILENAME, context_body)

    incidents_dir = root / INCIDENTS_DIRNAME
    # The incidents directory exists on every run artifact set, empty when
    # the run recorded no incidents — a missing directory must never be
    # ambiguous with "not looked".
    incidents_dir.mkdir(parents=True, exist_ok=True)
    for incident in report.get("incidents") or []:
        _atomic_write_json(incidents_dir / f"{incident['incident_id']}.json", incident)

    if database is not None and report_run_id:
        from fmd.db.repositories import PipelineRunQualityRepo

        PipelineRunQualityRepo(database).record(
            run_id=report_run_id,
            schema_version=int(report.get("schema_version") or SCHEMA_VERSION),
            stats=report,
            insights=report.get("crawl_insights") or [],
            incidents=report.get("incidents") or [],
        )
    return report


def load_run_stats(run_dir: str | Path, run_id: str | None = None) -> dict[str, Any] | None:
    """Read stored quality stats, or ``None`` when never stored.

    ``run_id`` reads that run's own report (``logs/<run_id>/quality-stats.json``);
    without it the latest report at ``logs/quality-stats.json`` is returned.
    """
    logs = Path(run_dir) / LOGS_DIRNAME
    path = logs / run_id / QUALITY_STATS_FILENAME if run_id else logs / QUALITY_STATS_FILENAME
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
    "CONTEXT_BUCKETS",
    "CONTEXT_FAILURES_FILENAME",
    "DEFAULT_CHARS_PER_TOKEN",
    "INCIDENTS_DIRNAME",
    "LOGS_DIRNAME",
    "QUALITY_STATS_FILENAME",
    "RAW_DIRNAME",
    "SCHEMA_VERSION",
    "SUMMARY_FILENAME",
    "TIER_ORDER",
    "UNKNOWN_CONTEXT_BUCKET",
    "UNKNOWN_OUTCOMES",
    "LogsManagerError",
    "capture_standalone_run",
    "compute_run_stats",
    "events_from_summary",
    "load_incidents",
    "load_run_stats",
    "store_run_stats",
]
