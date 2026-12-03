"""Offline tests for the logs manager quality-stats + insights + incidents layer.

No network, DB or GPU: the run directory is a committed fixture (events +
raw stage summaries). The DB test lives in ``test_logs_manager_db.py`` and is
skipped without ``DATABASE_URL``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fmd.orchestrate.logs_manager import (
    LogsManagerError,
    compute_run_stats,
    load_incidents,
    load_run_stats,
    store_run_stats,
)
from fmd.orchestrate.pipeline_insights import analyse_run, render_insights

FIXTURE_QUALITY = Path(__file__).resolve().parent / "fixtures" / "pipeline_run_quality"


# ------------------------------------------------------------------ compute


def test_not_cached_count_and_exact_reasons():
    stats = compute_run_stats(FIXTURE_QUALITY)
    not_cached = stats["not_cached"]
    assert not_cached["count"] == 3
    assert not_cached["by_reason"] == {
        "engine_unpinned": 1,
        "is_empty": 1,
        "not_pdf": 1,
    }
    assert not_cached["by_tier"] == {"T0": 1, "T1": 1, "T2": 1}
    # The exact structured record is preserved per document, never collapsed.
    reasons = {r["reason"] for r in not_cached["records"]}
    assert reasons == {"engine_unpinned", "is_empty", "not_pdf"}
    engine = next(r for r in not_cached["records"] if r["reason"] == "engine_unpinned")
    assert engine["outcome"]["not_cached"]["store_refusal"] == "t2_engine_fingerprint_unavailable"


def test_t3_count_and_anomaly_reasons():
    stats = compute_run_stats(FIXTURE_QUALITY)
    t3 = stats["t3"]
    assert t3["count"] == 2
    assert t3["by_reason"] == {"decoder_loop": 1, "tier_escalation": 1}
    assert stats["findings"]["t3"] is True


def test_unknown_count_is_value_level_not_zero():
    stats = compute_run_stats(FIXTURE_QUALITY)
    # 7 from extract.counts.unknown — a first-class value, never 0/50.
    assert stats["unknown"]["count"] == 7
    assert stats["findings"]["unknown"] is True


def test_per_tier_pages_vram_and_pages_per_s():
    stats = compute_run_stats(FIXTURE_QUALITY)
    # T0/T1 from acquire not-cached + T1 stored; T2 engine_unpinned; T3 from extract.
    assert stats["tiers"] == {"T0": 1, "T1": 2, "T2": 1, "T3": 2}
    assert stats["pages"]["pages"] == 120
    # 120 pages / 400 s acquire.
    assert stats["pages"]["pages_per_s"] == 0.3
    # Peak vram_used_mib across resource.sample events = 5500.
    assert stats["vram_peak_mib"] == 5500.0


def test_crawl_phase1_insights_are_stored():
    stats = compute_run_stats(FIXTURE_QUALITY)
    kinds = {insight["kind"] for insight in stats["crawl_insights"]}
    assert "frontier" in kinds
    assert "stale_skipped" in kinds
    assert "rejected" in kinds
    frontier = next(i for i in stats["crawl_insights"] if i["kind"] == "frontier")
    assert frontier["done"] == 400 and frontier["failed"] == 5


def test_incidents_cover_every_negative_event():
    stats = compute_run_stats(FIXTURE_QUALITY)
    kinds = {incident["kind"] for incident in stats["incidents"]}
    assert "not_cached" in kinds
    assert "t3" in kinds
    assert "unknown" in kinds
    # 3 not-cached + 2 T3 + 1 unknown aggregate = 6 incidents.
    assert len(stats["incidents"]) == 6
    for incident in stats["incidents"]:
        assert incident["incident_id"]
        assert "artifact_refs" in incident
        # Offline: snapshot bytes are UNKNOWN with an explicit reason, never a lie.
        assert incident["artifact_refs"]["snapshot_bytes_reason"] in {
            "snapshot_store_unavailable_offline",
            "snapshot_bytes_not_found",
            "no_snapshot_sha256",
        }


def test_missing_run_dir_raises():
    with pytest.raises(LogsManagerError):
        compute_run_stats("/nonexistent/run/dir")


def test_unknown_is_none_when_no_outcomes(tmp_path: Path):
    # A run with events but no raw summaries: UNKNOWN stays None, never 0.
    (tmp_path / "events.ndjson").write_text(
        json.dumps(
            {
                "event": "run.start",
                "run_id": "bare",
                "chain": ["crawl"],
                "ts": "2026-11-30T00:00:00+00:00",
            }
        )
        + "\n"
        + json.dumps(
            {
                "event": "run.end",
                "run_id": "bare",
                "status": "ok",
                "exit_code": 0,
                "duration_s": 1.0,
                "ts": "2026-11-30T00:00:01+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stats = compute_run_stats(tmp_path)
    assert stats["unknown"]["count"] is None
    assert stats["not_cached"]["count"] == 0
    assert stats["findings"]["unknown"] is False


# ------------------------------------------------------------------ persist


def test_store_run_stats_copies_into_tmp(tmp_path: Path):
    # Copy the fixture so the test does not write into the committed tree.
    import shutil

    run_dir = tmp_path / "run"
    shutil.copytree(FIXTURE_QUALITY, run_dir)
    report = store_run_stats(run_dir)
    assert (run_dir / "logs" / "quality-stats.json").is_file()
    assert (run_dir / "incidents").is_dir()
    assert load_run_stats(run_dir)["run_id"] == "quality-run"
    assert len(load_incidents(run_dir)) == len(report["incidents"])


def test_load_run_stats_none_when_absent(tmp_path: Path):
    assert load_run_stats(tmp_path) is None
    assert load_incidents(tmp_path) == []


# ------------------------------------------------------------------ insights


def test_insights_includes_quality_block():
    report = analyse_run(FIXTURE_QUALITY)
    quality = report["quality"]
    assert quality["available"] is True
    assert quality["not_cached"]["count"] == 3
    assert quality["t3"]["count"] == 2
    assert quality["unknown"]["count"] == 7
    assert quality["vram_peak_mib"] == 5500.0
    # Existing event-derived findings are unchanged (no quality keys folded in).
    assert set(report["findings"]) == {
        "failure",
        "idle",
        "timeout",
        "bottleneck",
        "zero_work",
    }


def test_render_insights_shows_quality_section():
    report = analyse_run(FIXTURE_QUALITY)
    text = render_insights(report)
    assert "Quality stats" in text
    assert "not_cached=3" in text
    assert "t3=2" in text
    assert "unknown=7" in text
    assert "incidents=6" in text
    markdown = render_insights(report, markdown=True)
    assert "## Quality stats" in markdown
