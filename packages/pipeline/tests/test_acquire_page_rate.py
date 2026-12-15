"""Measured per-page conversion estimate (``fmd.acquire.page_rate``).

Offline: the measurement reads append-only compute-metrics JSONL written here
to ``tmp_path``; no GPU, no model, no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fmd.acquire.page_rate import (
    MIN_SAMPLE_PAGES,
    clear_measurement_cache,
    measure_page_rate,
)


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    clear_measurement_cache()
    yield
    clear_measurement_cache()


def _record(
    *,
    pages: int,
    duration_ms: int,
    device: str = "cuda",
    engine: str = "rapidocr/T2",
    status: str = "ok",
    cache_hit: bool = False,
    stage: str = "acquire",
    phase: str = "convert",
) -> dict[str, Any]:
    return {
        "stage": stage,
        "phase": phase,
        "status": status,
        "cache_hit": cache_hit,
        "device": device,
        "ocr_engine": engine,
        "pages": pages,
        "duration_ms": duration_ms,
    }


def _write(root: Path, records: list[dict[str, Any]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "run.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_estimate_is_the_p90_of_recorded_seconds_per_page(tmp_path: Path) -> None:
    """Ten recorded conversions at 0.1..1.0 s/page: the estimate is their p90."""
    rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    _write(
        tmp_path,
        [_record(pages=100, duration_ms=int(rate * 100 * 1000)) for rate in rates],
    )

    estimate = measure_page_rate(
        engine="rapidocr", device="cuda", configured=2.0, metrics_root=tmp_path
    )

    assert estimate.source == "measured"
    assert estimate.samples == 10
    assert estimate.seconds_per_page == pytest.approx(0.9)
    assert "p90 of 10 recorded rapidocr/cuda conversions" in estimate.basis
    assert "median 0.50" in estimate.basis
    assert "pages-weighted 0.55" in estimate.basis
    assert estimate.describe().startswith("0.90s/page (")


def test_non_convert_rows_and_short_documents_are_not_samples(tmp_path: Path) -> None:
    """Only successful, full, same-engine/device conversions count."""
    good = [_record(pages=100, duration_ms=30000) for _ in range(3)]
    decoys = [
        # Model load dominates short documents: not a per-page sample.
        _record(pages=MIN_SAMPLE_PAGES - 1, duration_ms=60000),
        # A cache hit converted no pages.
        _record(pages=100, duration_ms=1000, cache_hit=True),
        # A failed conversion has no honest per-page rate.
        _record(
            pages=100,
            duration_ms=1000,
            status="acquisition_failed:acquisition_budget_exceeded",
        ),
        # Another device family or engine is a different measurement.
        _record(pages=100, duration_ms=1000, device="auto"),
        _record(pages=100, duration_ms=1000, engine="docling/T1"),
        # Not an acquire conversion row at all.
        _record(pages=100, duration_ms=1000, stage="extract"),
        _record(pages=100, duration_ms=1000, phase="cache_hit"),
    ]
    _write(tmp_path, good + decoys)

    estimate = measure_page_rate(
        engine="rapidocr", device="cuda", configured=2.0, metrics_root=tmp_path
    )

    assert estimate.samples == 3
    assert estimate.seconds_per_page == pytest.approx(0.3)


def test_no_recorded_conversion_uses_the_configured_fallback(tmp_path: Path) -> None:
    """A fresh host has no history: the registry value is used, and says so."""
    estimate = measure_page_rate(
        engine="rapidocr", device="cuda", configured=1.0, metrics_root=tmp_path / "empty"
    )

    assert estimate.source == "configured"
    assert estimate.samples == 0
    assert estimate.seconds_per_page == 1.0
    assert "configured fallback 1s/page" in estimate.basis
    assert "no recorded rapidocr/cuda conversions" in estimate.basis


def test_measurement_is_cached_per_process(tmp_path: Path) -> None:
    """The metrics directory is read once; new rows need an explicit refresh."""
    _write(tmp_path, [_record(pages=100, duration_ms=30000)])
    first = measure_page_rate(
        engine="rapidocr", device="cuda", configured=1.0, metrics_root=tmp_path
    )

    _write(tmp_path, [_record(pages=100, duration_ms=90000)])
    second = measure_page_rate(
        engine="rapidocr", device="cuda", configured=1.0, metrics_root=tmp_path
    )
    assert second == first

    clear_measurement_cache()
    third = measure_page_rate(
        engine="rapidocr", device="cuda", configured=1.0, metrics_root=tmp_path
    )
    assert third.seconds_per_page == pytest.approx(0.9)


def test_unreadable_metrics_root_never_fails_the_estimate(tmp_path: Path) -> None:
    """A broken metrics store degrades to the configured value, not an error."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")

    estimate = measure_page_rate(
        engine="rapidocr", device="cuda", configured=1.0, metrics_root=blocker / "metrics"
    )

    assert estimate.source == "configured"
    assert estimate.seconds_per_page == 1.0
