"""Measured per-page conversion rate for the pre-conversion budget check.

Why this exists: the acquire pre-check used to compare a PDF's page count
against ``max_seconds`` with a hardcoded 2 s/page guess. In the drained8c run
that guess refused a 1052- and a 1136-page annual report while documents in the
same run converted at 0.21-0.26 s/page (662 pages in 172 s), i.e. the guess was
~8x the measured cost and the refusal discarded documents that fit easily.

The estimate is therefore *measured*, not guessed. The acquire stage already
records one compute-metrics row per converted document (``stage=acquire``,
``phase=convert``, ``pages``, ``duration_ms``, ``device``, ``ocr_engine``) under
``data/compute-metrics/*.jsonl``. This module groups those rows by engine and
device family, computes each document's seconds/page and returns a conservative
high percentile. The registry value (``acquire.yaml:backends.T2.seconds_per_page``)
remains the fallback for a host with no recorded conversions, and is documented
there with the measurement it was derived from.

The estimate is a planning bound only: it decides whether a document is
*started*, never what a completed parse contains.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fmd.obs.metrics import default_metrics_root, load_records, percentile

logger = logging.getLogger(__name__)

#: Documents shorter than this are excluded from the measurement: model load
#: and fixed per-document costs dominate a handful of pages and would inflate
#: the per-page rate (a 1-page document at 0.9 s is not 0.9 s/page of work).
MIN_SAMPLE_PAGES = 20

#: Conservative percentile of the recorded per-document rates: a document is
#: refused only when 90% of the recorded conversions were cheaper per page.
SAMPLE_PERCENTILE = 90.0


@dataclass(frozen=True)
class PageRateEstimate:
    """One per-page estimate with the basis that produced it."""

    seconds_per_page: float
    #: Human-readable source: the measured sample or the configured fallback.
    basis: str
    #: Recorded documents the measurement used (0 ⇒ configured fallback).
    samples: int
    source: str  # "measured" | "configured"

    def describe(self) -> str:
        """Compact form for a refusal reason: estimate + where it came from."""
        return f"{self.seconds_per_page:.2f}s/page ({self.basis})"


def _device_family(value: Any) -> str:
    """``cuda`` / ``cuda:1`` / ``auto`` → the base device name."""
    return str(value or "").strip().lower().split(":", 1)[0]


def _engine_name(value: Any) -> str:
    """Metric ``ocr_engine`` (``rapidocr/T2``) → the engine (``rapidocr``).

    Rows written before the engine was named carry only a tier (``T2``); they
    are deliberately not counted: the measurement must know which engine ran.
    """
    return str(value or "").split("/", 1)[0].strip().lower()


#: One measurement per process is enough: the metrics directory only grows
#: between conversions of this run, and re-reading every JSONL per document is
#: pure I/O. Keyed by the inputs so tests with different roots stay isolated.
_CACHE: dict[tuple[Any, ...], PageRateEstimate] = {}


def clear_measurement_cache() -> None:
    """Forget cached measurements (tests, or after the metrics are rotated)."""
    _CACHE.clear()


def measure_page_rate(
    *,
    engine: str,
    device: str,
    configured: float,
    metrics_root: str | Path | None = None,
    min_pages: int = MIN_SAMPLE_PAGES,
    q: float = SAMPLE_PERCENTILE,
) -> PageRateEstimate:
    """Estimate seconds/page for ``engine`` on ``device`` from recorded runs.

    Reads the append-only compute metrics (never the network), keeps successful
    full conversions of at least ``min_pages`` pages on the same device family,
    and returns the ``q`` percentile of their per-document seconds/page. With
    no recorded sample the configured registry value is returned, with a basis
    that says exactly that (never a silent guess).
    """
    root = Path(metrics_root) if metrics_root is not None else default_metrics_root()
    family = _device_family(device)
    wanted_engine = _engine_name(engine)
    key = (str(root), wanted_engine, family, float(configured), int(min_pages), float(q))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    rows: list[tuple[float, int, float]] = []  # (s/page, pages, seconds)
    try:
        records = load_records(root)
    except Exception as exc:  # measurement is advisory: never fail a conversion
        logger.warning("page-rate measurement unavailable under %s: %s", root, exc)
        records = []
    for record in records:
        if str(record.get("stage") or "") != "acquire":
            continue
        if str(record.get("phase") or "") != "convert":
            continue
        if str(record.get("status") or "") != "ok" or record.get("cache_hit"):
            continue
        if _device_family(record.get("device")) != family:
            continue
        if _engine_name(record.get("ocr_engine")) != wanted_engine:
            continue
        try:
            pages = int(record.get("pages") or 0)
            duration_ms = float(record.get("duration_ms") or 0.0)
        except (TypeError, ValueError):  # a malformed row is not a measurement
            continue
        if pages < min_pages or duration_ms <= 0:
            continue
        seconds = duration_ms / 1000.0
        rows.append((seconds / pages, pages, seconds))
    if not rows:
        estimate = PageRateEstimate(
            seconds_per_page=float(configured),
            basis=(
                f"configured fallback {float(configured):g}s/page; no recorded "
                f"{wanted_engine}/{family} conversions with >= {min_pages} pages to measure"
            ),
            samples=0,
            source="configured",
        )
        _CACHE[key] = estimate
        return estimate
    rates = [row[0] for row in rows]
    pages_total = sum(row[1] for row in rows)
    seconds_total = sum(row[2] for row in rows)
    measured = float(percentile(rates, q) or 0.0)
    median = float(percentile(rates, 50) or 0.0)
    estimate = PageRateEstimate(
        seconds_per_page=measured,
        basis=(
            f"p{q:g} of {len(rates)} recorded {wanted_engine}/{family} conversions "
            f">= {min_pages} pages: median {median:.2f}, pages-weighted "
            f"{seconds_total / pages_total:.2f} s/page"
        ),
        samples=len(rates),
        source="measured",
    )
    _CACHE[key] = estimate
    return estimate


__all__ = [
    "MIN_SAMPLE_PAGES",
    "SAMPLE_PERCENTILE",
    "PageRateEstimate",
    "clear_measurement_cache",
    "measure_page_rate",
]
