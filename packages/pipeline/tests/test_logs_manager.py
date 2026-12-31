"""Offline tests for the logs manager quality-stats + insights + incidents layer.

No network, DB or GPU: the run directory is a committed fixture (events +
raw stage summaries). The DB test lives in ``test_logs_manager_db.py`` and is
skipped without ``DATABASE_URL``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
    assert not_cached["observed"] is True
    assert stats["findings"]["not_cached"] is True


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


def test_peak_rss_is_recorded_overall_and_per_stage():
    """Host-RAM peak is a durable stat, attributable to its stage on an OOM."""
    stats = compute_run_stats(FIXTURE_QUALITY)
    assert stats["rss_peak_mib"] == 720.0
    assert stats["rss_peak_mib_by_stage"] == {"acquire": 720.0}
    # The fixture sampled no tree RSS: tree peak stays UNKNOWN, never 0.
    assert stats["rss_tree_peak_mib"] is None
    assert stats["rss_tree_peak_mib_by_stage"] == {}
    assert stats["rss_tree_peak_source_by_stage"] == {}


def test_tree_rss_peak_recorded_distinctly_from_pid_peak(tmp_path: Path):
    """A grandchild-heavy stage peaks in the tree, not in its own pid RSS."""
    run_id = "crawl-tree-run"
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "stage": "crawl",
        "counts": {"planned": 1},
        "failures": [],
    }
    (raw / "01-crawl.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {"event": "run.start", "run_id": run_id, "chain": ["crawl"], "ts": "2026-12-29T00:00:00Z"},
        {
            "event": "resource.sample",
            "run_id": run_id,
            "stage": "crawl",
            "rss_mib": 408.0,
            "rss_tree_mib": 900.0,
            "rss_tree_source": "descendant_rss",
            "ts": "2026-12-29T00:01:00Z",
        },
        {
            "event": "resource.sample",
            "run_id": run_id,
            "stage": "crawl",
            "rss_mib": 300.0,
            "rss_tree_mib": 1400.0,
            "rss_tree_source": "cgroup_memory.peak",
            "rss_tree_cgroup": "/unit.slice/fmd.scope",
            "ts": "2026-12-29T00:02:00Z",
        },
        {
            "event": "stage.end",
            "run_id": run_id,
            "stage": "crawl",
            "rss_tree_peak_mib": 1400.0,
            "rss_tree_peak_source": "cgroup_memory.peak",
            "rss_tree_cgroup": "/unit.slice/fmd.scope",
            "ts": "2026-12-29T00:03:00Z",
        },
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "duration_s": 1.0,
            "ts": "2026-12-29T00:03:00Z",
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    stats = compute_run_stats(run_dir, run_id=run_id)

    assert stats["rss_peak_mib"] == 408.0
    assert stats["rss_tree_peak_mib"] == 1400.0
    assert stats["rss_tree_peak_mib"] >= stats["rss_peak_mib"]
    assert stats["rss_tree_peak_mib_by_stage"] == {"crawl": 1400.0}
    assert stats["rss_tree_peak_source_by_stage"] == {"crawl": "cgroup_memory.peak"}
    assert stats["rss_tree_cgroup_by_stage"] == {"crawl": "/unit.slice/fmd.scope"}


def test_post_exit_spike_is_restart_peak_not_conversion_peak(tmp_path: Path):
    """The sampler's final sample reads the restarted server, not the conversion.

    Measured defect (phase-acquire-1): ``vram_peak_mib=14772`` was the final
    post-stop sample of the restarted text server; the true conversion peak
    was 1916 MiB. Post-exit samples are the restart peak, held apart, and the
    stage-end unit cgroup peak (read directly, incl. the restart) is its own
    field beside the conversion-phase tree peak.
    """
    run_id = "acquire-peak-run"
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "stage": "acquire",
        "counts": {"selected": 1, "parsed": 1},
        "failures": [],
    }
    (raw / "01-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["acquire"],
            "ts": "2026-12-29T00:00:00Z",
        },
        {
            "event": "resource.sample",
            "run_id": run_id,
            "stage": "acquire",
            "vram_used_mib": 1200.0,
            "rss_tree_mib": 3000.0,
            "rss_tree_source": "cgroup_memory.peak",
            "post_exit": False,
            "ts": "2026-12-29T00:01:00Z",
        },
        {
            "event": "resource.sample",
            "run_id": run_id,
            "stage": "acquire",
            "vram_used_mib": 1916.0,
            "rss_tree_mib": 4399.0,
            "rss_tree_source": "cgroup_memory.peak",
            "post_exit": False,
            "ts": "2026-12-29T00:02:00Z",
        },
        {
            "event": "resource.sample",
            "run_id": run_id,
            "stage": "acquire",
            "vram_used_mib": 14772.0,
            "rss_tree_mib": 12800.0,
            "rss_tree_source": "cgroup_memory.peak",
            "post_exit": True,
            "ts": "2026-12-29T00:03:00Z",
        },
        {
            "event": "stage.end",
            "run_id": run_id,
            "stage": "acquire",
            "rss_tree_peak_mib": 4399.0,
            "rss_conversion_tree_peak_mib": 4399.0,
            "rss_unit_peak_mib": 12800.0,
            "rss_unit_peak_source": "cgroup_memory.peak",
            "rss_unit_cgroup": "/user.slice/fmd-acquire.scope",
            "ts": "2026-12-29T00:03:00Z",
        },
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "duration_s": 1.0,
            "ts": "2026-12-29T00:03:00Z",
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    stats = compute_run_stats(run_dir, run_id=run_id)

    assert stats["vram_peak_mib"] == 1916.0
    assert stats["vram_conversion_peak_mib"] == 1916.0
    assert stats["vram_restart_peak_mib"] == 14772.0
    assert stats["rss_conversion_tree_peak_mib"] == 4399.0
    assert stats["rss_conversion_tree_peak_mib_by_stage"] == {"acquire": 4399.0}
    assert stats["rss_unit_peak_mib"] == 12800.0
    assert stats["rss_unit_peak_mib_by_stage"] == {"acquire": 12800.0}
    assert stats["rss_unit_peak_source_by_stage"] == {"acquire": "cgroup_memory.peak"}
    assert stats["rss_unit_cgroup_by_stage"] == {"acquire": "/user.slice/fmd-acquire.scope"}
    # The overall tree peak still dominates both phase peaks.
    assert stats["rss_tree_peak_mib"] == 12800.0


def test_store_run_stats_creates_the_incidents_dir_even_when_empty(tmp_path: Path):
    """Every run artifact set carries incidents/ — empty means no incidents,
    never "not looked" (a missing directory is ambiguous)."""
    from fmd.orchestrate.logs_manager import store_run_stats

    run_id = "clean-run"
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "stage": "acquire",
        "counts": {"selected": 1, "parsed": 1},
        "failures": [],
        "outcomes": [],
    }
    (raw / "01-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["acquire"],
            "ts": "2026-12-29T00:00:00Z",
        },
        {"event": "stage.end", "run_id": run_id, "stage": "acquire", "ts": "2026-12-29T00:01:00Z"},
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "duration_s": 1.0,
            "ts": "2026-12-29T00:01:00Z",
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    store_run_stats(run_dir, run_id=run_id)

    incidents = run_dir / "incidents"
    assert incidents.is_dir()
    assert list(incidents.iterdir()) == []


def test_page_quarantine_counts_and_shares_are_quality_stats(tmp_path: Path):
    """Quarantined pages are counted with their share, never mistaken for none."""
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / "cycle-1"
    raw.mkdir(parents=True)
    outcomes = [
        {
            "snapshot_id": 2765,
            "document_id": 5943,
            "url": "https://college.ac.in/x.pdf",
            "outcome": "converted",
            "tier": "T2",
            "stored": True,
            "quarantine": {
                "pages": [3, 11],
                "count": 2,
                "total_pages": 4,
                "share": 0.5,
                "by_guard": {"page_truncated": 2},
            },
        },
        {
            # Older summary: no structured record, only the T3 review payload.
            "snapshot_id": 7,
            "document_id": 8,
            "outcome": "needs_review",
            "tier": "T3",
            "review": {
                "anomalous_pages": [5],
                "page_count": 10,
                "guard_trips_by_name": {"page_truncated": 1},
            },
        },
    ]
    summary = {
        "run_id": "cycle-1",
        "stage": "acquire",
        "counts": {"converted": 2},
        "outcomes": outcomes,
        "failures": [],
    }
    (raw / "01-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    (run_dir / "events.ndjson").write_text(
        json.dumps(
            {
                "event": "run.start",
                "run_id": "cycle-1",
                "chain": ["acquire"],
                "ts": "2026-12-19T00:00:00Z",
            }
        )
        + "\n"
        + json.dumps(
            {
                "event": "run.end",
                "run_id": "cycle-1",
                "status": "ok",
                "exit_code": 0,
                "duration_s": 1.0,
                "ts": "2026-12-19T00:00:01Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    stats = compute_run_stats(run_dir)

    quarantine = stats["page_quarantine"]
    assert quarantine["documents"] == 2
    assert quarantine["pages"] == 3
    assert quarantine["by_guard"] == {"page_truncated": 3}
    assert quarantine["share"] == {"mean": 0.3, "max": 0.5}
    assert stats["findings"]["page_quarantine"] is True
    assert [record["document_id"] for record in quarantine["records"]] == [5943, 8]

    report = analyse_run(run_dir)
    text = render_insights(report)
    assert "page_quarantine documents=2 pages=3" in text


def test_crawl_phase1_insights_are_stored():
    stats = compute_run_stats(FIXTURE_QUALITY)
    kinds = {insight["kind"] for insight in stats["crawl_insights"]}
    assert "frontier" in kinds
    assert "stale_skipped" in kinds
    assert "rejected" in kinds
    frontier = next(i for i in stats["crawl_insights"] if i["kind"] == "frontier")
    assert frontier["done"] == 400 and frontier["failed"] == 5


def _fetch_progress_event(
    run_id: str,
    seq: int,
    *,
    url: str,
    status: int,
    kind: str,
    nbytes: int,
    elapsed_ms: float,
    elapsed_s: float,
) -> dict[str, Any]:
    """One REAL ``stage.progress`` record carrying a fetch completion.

    Mirrors production exactly: the crawler emits a ``fetch_completed``
    JSON line, the pipeline progress parser folds it into counts and keeps
    ``raw`` truncated to 240 chars, and the runner wraps it all in a
    ``stage.progress`` event. There is no top-level ``fetch_completed``
    event in a real ``events.ndjson``.
    """
    payload = {
        "counts": {"fetch_completed": seq},
        "event": "fetch_completed",
        "source": "crawl_ref",
        "stage": "crawl",
        "url": url,
        "status": status,
        "kind": kind,
        "bytes": nbytes,
        "elapsed_ms": elapsed_ms,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))[:240]
    return {
        "ts": "2026-12-29T10:00:00+00:00",
        "seq": seq,
        "run_id": run_id,
        "event": "stage.progress",
        "stage": "crawl",
        "source": "crawl_ref",
        "counts": payload["counts"],
        "items_done": seq,
        "rate_per_s": 0.01,
        "elapsed_s": elapsed_s,
        "raw": raw,
    }


def test_transfer_timeout_parks_surface_in_quality_stats(tmp_path: Path):
    # A transfer-timeout park is a retryable outcome, never a stage failure:
    # before this surface it left incidents=[] and failures.count=0 despite
    # burning its whole deadline. The park, its numbers, fetch-completion
    # counts by status, and both rollups must now carry it.
    run_id = "crawl-park-run"
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    # Transfer-phase numbers are consistent by construction: 1,000,000 B in
    # 100 s of transfer = 10,000 B/s; projected = 112 + 23,000,000/10,000.
    park_reason = (
        "transfer_timeout: transfer deadline exceeded: bytes=1000000 "
        "elapsed_s=112.000 deadline_s=1309.000 rate_bps=8928.6 "
        "projected_s=2412.000 transfer_elapsed_s=100.000 transfer_rate_bps=10000.0 "
        "content_length=24000000"
    )
    unknown_reason = (
        "transfer_timeout: transfer deadline exceeded: bytes=999000 "
        "elapsed_s=1756.000 deadline_s=1756.000 rate_bps=569.0 "
        "projected_s=None transfer_elapsed_s=1700.000 transfer_rate_bps=587.6 "
        "content_length=None"
    )
    summary = {
        "run_id": run_id,
        "stage": "crawl",
        "started_at": "2026-12-29T10:00:00+00:00",
        "finished_at": "2026-12-29T10:30:00+00:00",
        "duration_ms": 1800000,
        "ok": True,
        "counts": {
            "attempted": 3,
            "fetched": 2,
            "failed": 2,
            "parked_timeout": 1,
            "timeout_deferred": 1,
            "fetch_failed.transfer_timeout": 2,
        },
        "outcomes": [
            {
                "url": "https://rgu.ac.in/cells/Annual-Report.pdf",
                "outcome": "failed",
                "reason": park_reason,
                "retry_state": "failed",
            },
            {
                "url": "https://slow.ac.in/report.pdf",
                "outcome": "failed",
                "reason": unknown_reason,
                "retry_state": "queued",
            },
        ],
        "failures": [],
    }
    (raw / "01-crawl.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["crawl"],
            "ts": "2026-12-29T10:00:00+00:00",
        },
        _fetch_progress_event(
            run_id,
            2,
            url="https://college.ac.in/a.txt",
            status=200,
            kind="ok",
            nbytes=100,
            elapsed_ms=10.0,
            elapsed_s=10.0,
        ),
        _fetch_progress_event(
            run_id,
            3,
            url="https://college.ac.in/b.txt",
            status=200,
            kind="ok",
            nbytes=200,
            elapsed_ms=20.0,
            elapsed_s=20.0,
        ),
        _fetch_progress_event(
            run_id,
            4,
            url="https://rgu.ac.in/cells/Annual-Report.pdf",
            status=0,
            kind="transfer_timeout",
            nbytes=0,
            elapsed_ms=112000.0,
            elapsed_s=112.0,
        ),
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "duration_s": 1800.0,
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    stats = compute_run_stats(run_dir, run_id=run_id)

    completions = next(i for i in stats["crawl_insights"] if i["kind"] == "fetch_completions")
    assert completions["total"] == 3
    assert completions["by_status"] == {"0": 1, "200": 2}
    assert completions["by_kind"] == {"ok": 2, "transfer_timeout": 1}
    assert completions["bytes"] == 300

    parks = next(i for i in stats["crawl_insights"] if i["kind"] == "transfer_timeout_parks")
    # total counts every parsed park record; parked_timeout stays the
    # failed-retry subset (here 1 of 2, the other was deferred).
    assert parks["total"] == 2
    assert parks["parked_timeout"] == 1
    assert parks["timeout_deferred"] == 1
    first, second = parks["records"]
    assert first["url"] == "https://rgu.ac.in/cells/Annual-Report.pdf"
    assert first["retry_state"] == "failed"
    assert first["bytes"] == 1000000
    assert first["rate_bps"] == 8928.6
    assert first["deadline_s"] == 1309.0
    assert first["projected_s"] == 2412.0
    assert first["transfer_elapsed_s"] == 100.0
    assert first["transfer_rate_bps"] == 10000.0
    assert first["content_length"] == 24000000
    # projected_s recomputes exactly from the stored fields.
    recomputed = (
        first["elapsed_s"] + (first["content_length"] - first["bytes"]) / first["transfer_rate_bps"]
    )
    assert abs(recomputed - first["projected_s"]) < 0.01
    assert second["projected_s"] is None
    assert second["transfer_rate_bps"] == 587.6
    assert second["content_length"] is None

    assert stats["failures"]["count"] == 2
    assert stats["failures"]["by_reason"] == {"transfer_timeout": 2}
    assert stats["findings"]["failure"] is True
    incidents = [i for i in stats["incidents"] if i["kind"] == "transfer_timeout"]
    assert len(incidents) == 2
    assert incidents[0]["url"] == "https://rgu.ac.in/cells/Annual-Report.pdf"
    assert incidents[0]["projected_s"] == 2412.0
    assert incidents[0]["transfer_rate_bps"] == 10000.0
    assert incidents[0]["transfer_elapsed_s"] == 100.0


def test_retryable_http_500_outcomes_surface_in_failures_and_incidents(tmp_path: Path):
    # A retryable http_500 (requeue, then park at max attempts) never reaches
    # summary.failures, so the rollup undercounted failed fetches (4 vs 5).
    # Both http_500 outcomes must land in failures.by_reason + incidents,
    # while the non-retryable http_403 already in failures counts once.
    run_id = "crawl-retryable-run"
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "stage": "crawl",
        "started_at": "2026-12-29T10:00:00+00:00",
        "finished_at": "2026-12-29T10:30:00+00:00",
        "duration_ms": 1800000,
        "ok": False,
        "counts": {"attempted": 3, "failed": 3, "fetch_failed.http_500": 2},
        "outcomes": [
            {
                "url": "https://college.ac.in/broken-a",
                "outcome": "failed",
                "reason": "http_500",
                "retry_state": "queued",
            },
            {
                "url": "https://college.ac.in/broken-b",
                "outcome": "failed",
                "reason": "http_500",
                "retry_state": "failed",
            },
            {
                "url": "https://college.ac.in/forbidden",
                "outcome": "failed",
                "reason": "http_403",
                "retry_state": "queued",
            },
        ],
        "failures": [
            {
                "stage": "crawl.fetch",
                "reason": "http_403",
                "url": "https://college.ac.in/forbidden",
            }
        ],
    }
    (raw / "01-crawl.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["crawl"],
            "ts": "2026-12-29T10:00:00+00:00",
        },
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "failed",
            "exit_code": 1,
            "duration_s": 1800.0,
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    stats = compute_run_stats(run_dir, run_id=run_id)

    # Exact reconciliation: 2 retryable http_500 + 1 non-retryable http_403
    # (counted once via failures, not again via its outcome).
    assert stats["failures"]["count"] == 3
    assert stats["failures"]["by_reason"] == {"http_403": 1, "http_500": 2}
    assert stats["findings"]["failure"] is True
    incidents = [i for i in stats["incidents"] if i["kind"] == "fetch_failed"]
    assert {i["url"] for i in incidents} == {
        "https://college.ac.in/broken-a",
        "https://college.ac.in/broken-b",
    }
    assert all(i["reason"] == "http_500" for i in incidents)
    parked = next(i for i in incidents if i["url"].endswith("broken-b"))
    assert parked["retry_state"] == "failed"


def test_fetch_completions_mb_per_s_and_mean_elapsed_from_real_events(tmp_path: Path):
    # Corrected-bar reporting (iii): fetched MB/s over the drain window and
    # E[T] (mean elapsed of ok fetches) with the attempts count, computed
    # from REAL stage.progress envelopes -- including one whose raw line is
    # truncated mid-URL by the 240-char progress cap.
    run_id = "crawl-throughput-run"
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "stage": "crawl",
        "started_at": "2026-12-29T10:00:00+00:00",
        "finished_at": "2026-12-29T10:00:10+00:00",
        "duration_ms": 10_000,
        "ok": True,
        "counts": {"attempted": 3, "fetched": 2},
        "failures": [],
    }
    (raw / "01-crawl.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    long_url = "https://college.ac.in/" + "deep/" * 40 + "annual-report.pdf"
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["crawl"],
            "ts": "2026-12-29T10:00:00+00:00",
        },
        _fetch_progress_event(
            run_id,
            2,
            url=long_url,
            status=200,
            kind="ok",
            nbytes=1_500_000,
            elapsed_ms=2000.0,
            elapsed_s=2.0,
        ),
        _fetch_progress_event(
            run_id,
            3,
            url="https://college.ac.in/b.txt",
            status=200,
            kind="ok",
            nbytes=500_000,
            elapsed_ms=4000.0,
            elapsed_s=6.0,
        ),
        _fetch_progress_event(
            run_id,
            4,
            url="https://slow.ac.in/report.pdf",
            status=0,
            kind="transfer_timeout",
            nbytes=0,
            elapsed_ms=9000.0,
            elapsed_s=9.0,
        ),
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "duration_s": 10.0,
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    stats = compute_run_stats(run_dir, run_id=run_id)

    completions = next(i for i in stats["crawl_insights"] if i["kind"] == "fetch_completions")
    assert completions["total"] == 3
    assert completions["attempts"] == 3
    assert completions["by_status"] == {"0": 1, "200": 2}
    assert completions["by_kind"] == {"ok": 2, "transfer_timeout": 1}
    assert completions["bytes"] == 2_000_000
    assert completions["fetched_ok_bytes"] == 2_000_000
    assert completions["ok_attempts"] == 2
    assert completions["drain_window_s"] == 10.0
    # 2 MB of ok fetches over the 10 s drain window.
    assert completions["mb_per_s"] == 0.2
    # E[T] = mean(2 s, 4 s) over the ok fetches.
    assert completions["mean_ok_elapsed_s"] == 3.0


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


def test_unobserved_stages_are_unknown_not_zero(tmp_path: Path):
    # A run with events but no raw summaries: every stage-bound aggregate
    # stays UNKNOWN (None), never a fabricated 0, and its finding is
    # tri-state None (unobserved), never False ("measured clean").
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
    assert stats["not_cached"]["count"] is None
    assert stats["not_cached"]["observed"] is False
    assert stats["t3"]["count"] is None
    assert stats["t3"]["observed"] is False
    assert stats["pages"]["pages"] is None
    assert stats["findings"]["unknown"] is None
    assert stats["findings"]["not_cached"] is None
    assert stats["findings"]["t3"] is None
    assert stats["findings"]["page_quarantine"] is None
    assert stats["findings"]["abstain_flags"] is None
    assert stats["findings"]["rejected_claims"] is None
    assert stats["findings"]["stage_rejected_claims"] is None


def test_observed_stage_with_no_hits_is_a_measured_zero(tmp_path: Path):
    # Contrast case: the acquire stage DID run (summary present) and simply
    # recorded no not-cached/T3 documents — that is a measured 0 with a
    # False finding, distinct from the unobserved UNKNOWN above.
    raw = tmp_path / "raw"
    raw.mkdir()
    summary = {
        "stage": "acquire",
        "counts": {"selected": 1, "parsed": 1, "pages": 3},
        "outcomes": [
            {
                "snapshot_id": 1,
                "document_id": 1,
                "outcome": "converted",
                "tier": "T1",
                "stored": True,
                "sha256": "aa" * 32,
            }
        ],
        "failures": [],
    }
    (raw / "02-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")

    stats = compute_run_stats(tmp_path)

    assert stats["not_cached"]["count"] == 0
    assert stats["not_cached"]["observed"] is True
    assert stats["t3"]["count"] == 0
    assert stats["t3"]["observed"] is True
    assert stats["findings"]["not_cached"] is False
    assert stats["findings"]["t3"] is False
    assert stats["findings"]["page_quarantine"] is False
    # Extract never ran, so its UNKNOWN aggregate is still unobserved.
    assert stats["unknown"]["count"] is None
    assert stats["findings"]["unknown"] is None
    assert stats["findings"]["abstain_flags"] is None


def test_rejected_claims_are_aggregated_and_persisted_as_incidents(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    summary = {
        "stage": "extract",
        "counts": {"extracted": 1, "rejected_claims": 1},
        "outcomes": [
            {
                "snapshot_id": 68,
                "document_id": 84,
                "extraction_id": 265,
                "outcome": "extracted",
                "claims": 0,
                "rejected": 1,
                "reasons": ["unparseable_unit"],
                "rejections": [
                    {
                        "field": "hostel_amount",
                        "predicate": "fee.hostel",
                        "reason": "unparseable_unit",
                        "detail": "money span prints no currency",
                        "quote": "8500.00",
                        "guard": None,
                        "model_output": {"quote": "8500.00", "disambiguation": "none"},
                    }
                ],
            }
        ],
    }
    (raw / "03-extract.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")

    stats = compute_run_stats(tmp_path)

    rejected = stats["rejected_claims"]
    assert rejected["count"] == 1
    assert rejected["by_reason"] == {"unparseable_unit": 1}
    assert rejected["by_field"] == {"hostel_amount": 1}
    assert stats["findings"]["rejected_claims"] is True
    incident = next(item for item in stats["incidents"] if item["kind"] == "rejected_claim")
    assert incident["field"] == "hostel_amount"
    assert incident["extraction_id"] == 265
    assert incident["input_quote"] == "8500.00"
    assert incident["model_output"]["quote"] == "8500.00"
    assert incident["artifact_refs"]["extraction_structure_ref"] == (
        "extractions/265/structure_json.rejections"
    )


def test_legacy_reason_strings_are_still_counted(tmp_path: Path):
    """A summary written before rejection records existed is never dropped."""
    raw = tmp_path / "raw"
    raw.mkdir()
    summary = {
        "stage": "extract",
        "counts": {"extracted": 1},
        "outcomes": [
            {
                "snapshot_id": 1,
                "document_id": 2,
                "outcome": "extracted",
                "rejected": 2,
                "reasons": ["ambiguous_span", "missing_period"],
            }
        ],
    }
    (raw / "03-extract.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")

    stats = compute_run_stats(tmp_path)

    assert stats["rejected_claims"]["count"] == 2
    assert stats["rejected_claims"]["by_reason"] == {
        "ambiguous_span": 1,
        "missing_period": 1,
    }
    assert len([i for i in stats["incidents"] if i["kind"] == "rejected_claim"]) == 2


def test_rejected_claim_incidents_do_not_collide_across_windows_or_quotes(tmp_path: Path):
    """Incident identity includes quote + window (extract phase-1): the same
    field rejected in two chunk windows produced one incident file for two
    records (103 records -> 96 files, measured). Incidents == records now.
    """
    raw = tmp_path / "raw"
    raw.mkdir()
    rejections = []
    for window, quote in ((1, "Tuition fee 8500"), (2, "Tuition fee 9500")):
        rejections.append(
            {
                "field": "tuition_amount",
                "predicate": "fee.tuition",
                "reason": "ambiguous_span",
                "detail": "quote occurs more than once",
                "quote": quote,
                "window": window,
                "guard": None,
                "model_output": {"quote": quote, "window": window},
            }
        )
    summary = {
        "stage": "extract",
        "counts": {"extracted": 1, "rejected_claims": 2},
        "outcomes": [
            {
                "snapshot_id": 68,
                "document_id": 84,
                "extraction_id": 265,
                "outcome": "extracted",
                "claims": 0,
                "rejected": 2,
                "reasons": ["ambiguous_span", "ambiguous_span"],
                "rejections": rejections,
            },
            {
                "snapshot_id": 69,
                "document_id": 85,
                "url": "https://example.invalid/not-mlt.pdf",
                "outcome": "refused",
                "reason": "no_mlt_programme",
                "signals": {"pages": 2},
                "plan_recorded": True,
            },
        ],
    }
    (raw / "03-extract.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")

    stats = compute_run_stats(tmp_path)

    incidents = [i for i in stats["incidents"] if i["kind"] == "rejected_claim"]
    assert len(incidents) == stats["rejected_claims"]["count"] == 2
    assert len({i["incident_id"] for i in incidents}) == 2
    assert {(i["input_quote"], i["window"]) for i in incidents} == {
        ("Tuition fee 8500", 1),
        ("Tuition fee 9500", 2),
    }
    # A refused document is an incident too, with its gate signals attached.
    refused = [i for i in stats["incidents"] if i["kind"] == "refused_doc"]
    assert len(refused) == 1
    assert refused[0]["reason"] == "no_mlt_programme"
    assert refused[0]["signals"] == {"pages": 2}


def test_extract_stage_vram_is_the_server_peak_never_a_conversion_peak(tmp_path: Path):
    """VRAM labelling (extract phase-1): an extract run converts nothing, so
    its in-window VRAM is the LLM server's. The conversion peak stays
    UNKNOWN (None); the server peak carries the number.
    """
    run_id = "extract-peak-run"
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "stage": "extract",
        "counts": {"extracted": 1},
        "failures": [],
    }
    (raw / "01-extract.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["extract"],
            "ts": "2026-12-29T00:00:00Z",
        },
        {
            "event": "resource.sample",
            "run_id": run_id,
            "stage": "extract",
            "vram_used_mib": 14772.0,
            "post_exit": False,
            "ts": "2026-12-29T00:01:00Z",
        },
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "duration_s": 1.0,
            "ts": "2026-12-29T00:02:00Z",
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    stats = compute_run_stats(run_dir, run_id=run_id)

    assert stats["vram_conversion_peak_mib"] is None
    assert stats["vram_server_peak_mib"] == 14772.0
    assert stats["vram_peak_mib"] == 14772.0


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


# ------------------------------------------------------------ multi-cycle runs
# One log dir can hold several runs (a drain repeats the chain). Each cycle's
# report must be scoped to its own run id and its own raw logs.


def _append_cycle(
    run_dir: Path,
    *,
    run_id: str,
    pages: int,
    vram: float,
    failures: list[dict[str, Any]] | None = None,
) -> None:
    """Append one cycle's events + its own ``raw/<run_id>/`` stage summary."""
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": run_id,
        "stage": "acquire",
        "started_at": "2026-12-16T10:00:00+00:00",
        "finished_at": "2026-12-16T10:00:01+00:00",
        "duration_ms": 1000,
        "ok": True,
        "counts": {"parsed": 1, "pages": pages},
        "outcomes": [],
        "failures": failures or [],
    }
    (raw / "01-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {"event": "run.start", "run_id": run_id, "chain": ["acquire"]},
        {"event": "stage.start", "run_id": run_id, "stage": "acquire", "index": 1},
        {
            "event": "resource.sample",
            "run_id": run_id,
            "stage": "acquire",
            "vram_used_mib": vram,
        },
        {
            "event": "stage.end",
            "run_id": run_id,
            "stage": "acquire",
            "index": 1,
            "counts": {"parsed": 1},
        },
        {"event": "run.end", "run_id": run_id, "status": "ok", "exit_code": 0, "duration_s": 1.0},
    ]
    with (run_dir / "events.ndjson").open("a", encoding="utf-8") as handle:
        for record in events:
            handle.write(json.dumps(record) + "\n")


def test_two_cycles_produce_two_quality_reports_with_their_own_run_ids(tmp_path: Path):
    run_dir = tmp_path / "run"
    _append_cycle(run_dir, run_id="cycle-1", pages=10, vram=100.0)
    _append_cycle(run_dir, run_id="cycle-2", pages=90, vram=900.0)

    first = compute_run_stats(run_dir, run_id="cycle-1")
    second = compute_run_stats(run_dir, run_id="cycle-2")
    assert (first["run_id"], second["run_id"]) == ("cycle-1", "cycle-2")
    assert first["pages"]["pages"] == 10
    assert second["pages"]["pages"] == 90
    assert first["vram_peak_mib"] == 100.0
    assert second["vram_peak_mib"] == 900.0

    # The last cycle's report carries the last cycle's id and events: earlier
    # events are never relabelled or merged into it.
    latest = compute_run_stats(run_dir)
    assert latest["run_id"] == "cycle-2"
    assert latest["vram_peak_mib"] == 900.0
    assert latest["source"]["event_count"] == 5
    assert latest["source"]["events_total"] == 10

    # One durable report per run, plus the latest copy.
    store_run_stats(run_dir, run_id="cycle-1")
    store_run_stats(run_dir, run_id="cycle-2")
    assert load_run_stats(run_dir, "cycle-1")["pages"]["pages"] == 10
    assert load_run_stats(run_dir, "cycle-2")["pages"]["pages"] == 90
    assert load_run_stats(run_dir)["run_id"] == "cycle-2"
    assert (run_dir / "logs" / "cycle-1" / "quality-stats.json").is_file()
    assert (run_dir / "logs" / "cycle-2" / "quality-stats.json").is_file()


def test_an_older_cycle_never_reads_another_cycles_flat_raw(tmp_path: Path):
    import shutil

    run_dir = tmp_path / "run"
    _append_cycle(run_dir, run_id="cycle-1", pages=10, vram=100.0)
    _append_cycle(run_dir, run_id="cycle-2", pages=90, vram=900.0)
    # Legacy layout: every cycle overwrote the flat raw dir; only cycle 2's
    # summary survived there.
    flat = run_dir / "raw"
    (flat / "01-acquire.stdout.log").write_text(
        (flat / "cycle-2" / "01-acquire.stdout.log").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    shutil.rmtree(flat / "cycle-1")
    shutil.rmtree(flat / "cycle-2")

    older = compute_run_stats(run_dir, run_id="cycle-1")
    assert older["run_id"] == "cycle-1"
    assert older["pages"]["pages"] is None  # UNKNOWN, never cycle 2's 90
    latest = compute_run_stats(run_dir, run_id="cycle-2")
    assert latest["pages"]["pages"] == 90  # the flat raw belongs to this run


def test_incident_ids_keep_two_urls_of_one_source_apart(tmp_path: Path):
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / "cycle-1"
    raw.mkdir(parents=True)
    failures = [
        {
            "stage": "crawl.fetch",
            "reason": "blocked",
            "source_id": "cusb",
            "document_id": 7,
            "url": "https://old.cusb.ac.in/notices/anx.pdf",
        },
        {
            "stage": "crawl.fetch",
            "reason": "blocked",
            "source_id": "cusb",
            "document_id": 7,
            "url": "https://old.cusb.ac.in/notices/anx_hindi.pdf",
        },
    ]
    summary = {
        "run_id": "cycle-1",
        "stage": "crawl",
        "counts": {"planned": 2},
        "outcomes": [],
        "failures": failures,
    }
    (raw / "01-crawl.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    (run_dir / "events.ndjson").write_text(
        json.dumps({"event": "run.start", "run_id": "cycle-1", "chain": ["crawl"]})
        + "\n"
        + json.dumps({"event": "run.end", "run_id": "cycle-1", "status": "ok", "exit_code": 0})
        + "\n",
        encoding="utf-8",
    )

    stats = compute_run_stats(run_dir)
    adapter = [item for item in stats["incidents"] if item["kind"] == "adapter_failure"]
    assert len(adapter) == 2
    assert len({item["incident_id"] for item in adapter}) == 2
    # The stage log ref points into this run's own raw dir.
    assert {item["artifact_refs"]["log_ref"] for item in adapter} == {"raw/cycle-1/"}


def test_parked_domain_metadata_keeps_an_adapter_failure_incident(tmp_path: Path):
    """A warning-only domain failure is still an incident artifact, not a failure."""
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / "cycle-1"
    raw.mkdir(parents=True)
    summary = {
        "run_id": "cycle-1",
        "stage": "crawl",
        "counts": {"planned": 1},
        "outcomes": [],
        "failures": [],
        "metadata": {
            "adapter_failures": [
                {
                    "stage": "crawl.enumeration",
                    "source_id": "institution_sites",
                    "domain": "www.cmi.ac.in",
                    "reason": "adapter_no_progress:http_404",
                }
            ],
            "warnings": [
                {
                    "outcome": "warning",
                    "reason": "adapter_failure",
                    "stage": "crawl.enumeration",
                    "by_reason": {"adapter_no_progress:http_404": 1},
                    "domains": ["www.cmi.ac.in"],
                }
            ],
        },
    }
    (raw / "01-crawl.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    (run_dir / "events.ndjson").write_text(
        json.dumps({"event": "run.start", "run_id": "cycle-1", "chain": ["crawl"]})
        + "\n"
        + json.dumps({"event": "run.end", "run_id": "cycle-1", "status": "ok", "exit_code": 0})
        + "\n",
        encoding="utf-8",
    )

    stats = compute_run_stats(run_dir)
    adapter = [item for item in stats["incidents"] if item["kind"] == "adapter_failure"]
    assert len(adapter) == 1
    assert adapter[0]["reason"] == "adapter_no_progress:http_404"
    assert adapter[0]["stage"] == "crawl.enumeration"
    assert adapter[0]["failure"]["domain"] == "www.cmi.ac.in"
    assert adapter[0]["artifact_refs"]["log_ref"] == "raw/cycle-1/"


def test_not_cached_incident_ids_include_the_url(tmp_path: Path):
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / "cycle-1"
    raw.mkdir(parents=True)
    outcomes = [
        {
            "snapshot_id": 5,
            "document_id": 9,
            "outcome": "converted",
            "stored": False,
            "url": "https://a.example/x.pdf",
            "not_cached": {"reason": "not_pdf", "tier": "T0"},
        },
        {
            "snapshot_id": 5,
            "document_id": 9,
            "outcome": "converted",
            "stored": False,
            "url": "https://a.example/x-hindi.pdf",
            "not_cached": {"reason": "not_pdf", "tier": "T0"},
        },
    ]
    summary = {
        "run_id": "cycle-1",
        "stage": "acquire",
        "counts": {"converted": 2},
        "outcomes": outcomes,
        "failures": [],
    }
    (raw / "01-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    (run_dir / "events.ndjson").write_text(
        json.dumps({"event": "run.start", "run_id": "cycle-1", "chain": ["acquire"]}) + "\n",
        encoding="utf-8",
    )

    stats = compute_run_stats(run_dir)
    ids = [item["incident_id"] for item in stats["incidents"] if item["kind"] == "not_cached"]
    assert len(ids) == 2
    assert len(set(ids)) == 2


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


# ------------------------------------------------- standalone phase run capture


def _standalone_summary(*, ok: bool = True, **overrides: Any) -> dict[str, Any]:
    """A summary shaped like ``RunSummary.as_dict()`` for a standalone acquire."""
    payload: dict[str, Any] = {
        "run_id": "standalone-run",
        "stage": "acquire",
        "started_at": "2026-12-03T15:30:20.165119+00:00",
        "finished_at": "2026-12-03T15:37:54.524993+00:00",
        "duration_ms": 454359,
        "dry_run": False,
        "ok": ok,
        "counts": {"selected": 2, "parsed": 2, "pages": 120, "cache_store_skipped": 2},
        "effective": 0,
        "zero_effective_work": True,
        "failures": [] if ok else [{"stage": "acquire", "reason": "docling_cuda_oom"}],
        "outcomes": [
            {
                "snapshot_id": 1,
                "document_id": 10,
                "outcome": "converted",
                "pages": 3,
                "tier": "T0",
                "stored": False,
                "sha256": "aa" * 32,
                "not_cached": {"reason": "not_pdf", "tier": "T0"},
            },
            {
                "snapshot_id": 2,
                "document_id": 11,
                "outcome": "converted",
                "pages": 117,
                "tier": "T3",
                "stored": False,
                "needs_review": True,
                "sha256": "bb" * 32,
                "not_cached": {"reason": "needs_review", "tier": "T3", "needs_review": True},
            },
        ],
        "metadata": {"device": "cuda", "zero_llm_calls": True, "phased": True},
    }
    payload.update(overrides)
    return payload


def test_capture_standalone_run_creates_all_artifacts(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    report = capture_standalone_run(tmp_path, _standalone_summary())

    # events.ndjson synthesised; raw/ + incidents/ + logs/ always created.
    assert (tmp_path / "events.ndjson").is_file()
    assert (tmp_path / "raw").is_dir()
    assert (tmp_path / "incidents").is_dir()
    assert (tmp_path / "logs" / "quality-stats.json").is_file()
    # The summary is the authoritative stage summary the logs manager reads.
    assert (tmp_path / "raw" / "01-acquire.stdout.log").is_file()
    # T3 from the acquire stage is counted (no extract stage in a standalone run).
    assert report["t3"]["count"] == 1
    assert report["not_cached"]["count"] == 2
    assert report["tiers"] == {"T0": 1, "T3": 1}
    assert report["pages"]["pages"] == 120
    # 120 pages / 454.359 s.
    assert report["pages"]["pages_per_s"] == 0.264
    # One incident per negative outcome: 2 not-cached + 1 T3.
    kinds = {incident["kind"] for incident in report["incidents"]}
    assert kinds == {"not_cached", "t3"}
    assert len(report["incidents"]) == 3
    # Every incident carries resolvable artifact refs (offline: explicit reason).
    for incident in report["incidents"]:
        assert incident["artifact_refs"]["snapshot_bytes_reason"] in {
            "snapshot_store_unavailable_offline",
            "snapshot_bytes_not_found",
            "no_snapshot_sha256",
        }


def test_capture_standalone_run_writes_raw_child_logs(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    capture_standalone_run(
        tmp_path,
        _standalone_summary(),
        raw_logs={"child.stderr.log": "[acquire] doc=10 status=converted\n"},
    )
    assert (tmp_path / "raw" / "child.stderr.log").is_file()
    assert "status=converted" in (tmp_path / "raw" / "child.stderr.log").read_text()


def test_capture_standalone_t3_keeps_the_specific_review_reason(tmp_path: Path):
    """A parked T3 outcome is counted, and its review reason reaches the incident.

    The old aggregate collapsed every refusal to a bare ``needs_review``; the
    queue is only actionable when the cause (artifacts unavailable, Indic
    fallback, legacy font, sparse scan) and its detail survive.
    """
    from fmd.orchestrate.logs_manager import capture_standalone_run

    payload = _standalone_summary()
    payload["counts"] = {
        "selected": 1,
        "converted": 1,
        "cache_store_skipped": 1,
        "needs_review": 1,
        "needs_review_reason:artifacts_unavailable_offline": 1,
        "pages": 126,
    }
    detail = "T2 artifacts missing under /models/t2; prefetch them first"
    payload["outcomes"] = [
        {
            "snapshot_id": 2,
            "document_id": 11,
            "outcome": "needs_review",
            "pages": 126,
            "tier": "T3",
            "stored": False,
            "sha256": "bb" * 32,
            "reasons": ["artifacts_unavailable_offline"],
            "detail": detail,
            "review": {
                "reasons": ["artifacts_unavailable_offline"],
                "review_detail": detail,
                "tier": "T3",
            },
            "not_cached": {
                "reason": "needs_review",
                "tier": "T3",
                "needs_review": True,
                "review_reason": "artifacts_unavailable_offline",
                "review_detail": detail,
            },
        }
    ]

    report = capture_standalone_run(tmp_path, payload)

    assert report["t3"]["count"] == 1
    assert report["t3"]["by_reason"] == {"artifacts_unavailable_offline": 1}
    assert report["not_cached"]["count"] == 1
    incident = next(row for row in report["incidents"] if row["kind"] == "t3")
    assert incident["reason"] == "artifacts_unavailable_offline"
    assert incident["outcome"]["review"]["review_detail"] == detail


def test_events_from_summary_synthesises_minimal_stream():
    from fmd.orchestrate.logs_manager import events_from_summary

    events = events_from_summary(_standalone_summary(), run_dir="/tmp/run")
    kinds = [event["event"] for event in events]
    assert kinds == ["run.start", "stage.start", "stage.end", "run.end"]
    # seq is assigned 1..N by the writer; here we assert the run.end is honest.
    run_end = events[-1]
    assert run_end["status"] == "ok"
    assert run_end["exit_code"] == 0
    stage_end = events[2]
    assert stage_end["stage"] == "acquire"
    assert stage_end["items_out"] == 2  # parsed
    assert stage_end["counts"]["pages"] == 120


def test_events_from_summary_failed_run_is_not_green():
    from fmd.orchestrate.logs_manager import events_from_summary

    events = events_from_summary(_standalone_summary(ok=False))
    run_end = events[-1]
    assert run_end["status"] == "failed"
    assert run_end["exit_code"] == 1
    assert events[2]["returncode"] == 1


def test_failed_standalone_run_emits_stage_failed_not_stage_end():
    # ARCH-24: a failed standalone run must not synthesise a green-looking
    # stage.end; it emits stage.failed carrying the recorded reason.
    from fmd.orchestrate.logs_manager import events_from_summary

    events = events_from_summary(_standalone_summary(ok=False))
    kinds = [event["event"] for event in events]
    assert kinds == ["run.start", "stage.start", "stage.failed", "run.end"]
    failed = events[2]
    assert failed["returncode"] == 1
    assert failed["reason"] == "docling_cuda_oom"
    assert events[-1]["status"] == "failed"


def test_insights_failed_standalone_stage_is_not_ok(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    capture_standalone_run(tmp_path, _standalone_summary(ok=False))
    report = analyse_run(tmp_path)
    assert report["stages"][0]["stage"] == "acquire"
    assert report["stages"][0]["ok"] is False
    assert report["failures"]["count"] >= 1
    assert report["findings"]["failure"] is True


def test_insights_stage_end_with_nonzero_returncode_is_not_ok(tmp_path: Path):
    # Legacy/hand-written streams: ok derives from returncode, never from
    # the event kind alone.
    run_id = "legacy-failed-run"
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["acquire"],
            "ts": "2026-12-29T00:00:00Z",
        },
        {
            "event": "stage.start",
            "run_id": run_id,
            "stage": "acquire",
            "index": 1,
            "ts": "2026-12-29T00:00:01Z",
        },
        {
            "event": "stage.end",
            "run_id": run_id,
            "stage": "acquire",
            "index": 1,
            "returncode": 1,
            "duration_s": 2.0,
            "ts": "2026-12-29T00:00:03Z",
        },
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "failed",
            "exit_code": 1,
            "duration_s": 3.0,
            "ts": "2026-12-29T00:00:03Z",
        },
    ]
    (tmp_path / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    report = analyse_run(tmp_path)
    assert report["stages"][0]["ok"] is False
    assert report["failures"]["count"] == 1


def test_insights_stage_end_without_returncode_ok_is_unknown(tmp_path: Path):
    # A stage.end with no recorded returncode proves nothing about success:
    # ok stays UNKNOWN (None), never a fabricated True, and never a failure.
    run_id = "legacy-unknown-run"
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["acquire"],
            "ts": "2026-12-29T00:00:00Z",
        },
        {
            "event": "stage.start",
            "run_id": run_id,
            "stage": "acquire",
            "index": 1,
            "ts": "2026-12-29T00:00:01Z",
        },
        {
            "event": "stage.end",
            "run_id": run_id,
            "stage": "acquire",
            "index": 1,
            "duration_s": 2.0,
            "ts": "2026-12-29T00:00:03Z",
        },
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "ok",
            "exit_code": 0,
            "duration_s": 3.0,
            "ts": "2026-12-29T00:00:03Z",
        },
    ]
    (tmp_path / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    report = analyse_run(tmp_path)
    assert report["stages"][0]["ok"] is None
    assert report["failures"]["count"] == 0


def _failure_run_dir(tmp_path: Path, run_id: str, summary: dict, extra_events: list[dict]) -> Path:
    run_dir = tmp_path / "run"
    raw = run_dir / "raw" / run_id
    raw.mkdir(parents=True)
    (raw / "01-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {
            "event": "run.start",
            "run_id": run_id,
            "chain": ["acquire"],
            "ts": "2026-12-29T00:00:00Z",
        },
        *extra_events,
        {
            "event": "run.end",
            "run_id": run_id,
            "status": "failed",
            "exit_code": 1,
            "duration_s": 3.0,
            "ts": "2026-12-29T00:00:03Z",
        },
    ]
    (run_dir / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return run_dir


def _acquire_summary(run_id: str, failures: list[dict]) -> dict:
    return {
        "run_id": run_id,
        "stage": "acquire",
        "started_at": "2026-12-29T00:00:00+00:00",
        "finished_at": "2026-12-29T00:00:03+00:00",
        "duration_ms": 3000,
        "ok": not failures,
        "counts": {"selected": 1, "parsed": 0},
        "outcomes": [],
        "failures": failures,
    }


def test_same_failure_in_summary_and_event_counts_once(tmp_path: Path):
    # ARCH-24: the summary failures[] and the stage.failed event carrying
    # the same recorded reason are ONE failure, not two.
    run_id = "dup-failure-run"
    failure = {"stage": "acquire", "reason": "docling_cuda_oom", "snapshot_id": 7}
    run_dir = _failure_run_dir(
        tmp_path,
        run_id,
        _acquire_summary(run_id, [failure]),
        [
            {
                "event": "stage.failed",
                "run_id": run_id,
                "stage": "acquire",
                "index": 1,
                "reason": "vram_oom",
                "recorded_reason": "docling_cuda_oom",
                "returncode": 1,
                "ts": "2026-12-29T00:00:03Z",
            }
        ],
    )
    stats = compute_run_stats(run_dir)
    assert stats["failures"]["count"] == 1
    failed_doc = [i for i in stats["incidents"] if i["kind"] == "failed_doc"]
    assert len(failed_doc) == 1


def test_duplicated_summary_failure_counts_once_and_yields_one_incident(tmp_path: Path):
    # The rollup dedupes identical summary failures by identity, so the
    # incident loop must too: count 1 but two incidents (same id) is a lie.
    run_id = "dup-summary-failure-run"
    failure = {
        "stage": "acquire",
        "reason": "docling_cuda_oom",
        "url": "https://example.invalid/doc.pdf",
        "snapshot_id": 7,
        "document_id": 11,
        "source_id": 3,
    }
    run_dir = _failure_run_dir(
        tmp_path, run_id, _acquire_summary(run_id, [failure, dict(failure)]), []
    )
    stats = compute_run_stats(run_dir)
    assert stats["failures"]["count"] == 1
    failed_doc = [i for i in stats["incidents"] if i["kind"] == "failed_doc"]
    assert len(failed_doc) == 1


def test_recorded_reason_is_authoritative_over_generic_event_reason(tmp_path: Path):
    # recorded_reason present but naming no summary failure: the generic
    # event reason (child_nonzero) matching a summary failure must not
    # false-merge the distinct stage.failed event away.
    run_id = "recorded-mismatch-run"
    failure = {"stage": "acquire", "reason": "child_nonzero", "snapshot_id": 7}
    run_dir = _failure_run_dir(
        tmp_path,
        run_id,
        _acquire_summary(run_id, [failure]),
        [
            {
                "event": "stage.failed",
                "run_id": run_id,
                "stage": "acquire",
                "index": 1,
                "reason": "child_nonzero",
                "recorded_reason": "docling_cuda_oom",
                "returncode": 1,
                "ts": "2026-12-29T00:00:03Z",
            }
        ],
    )
    stats = compute_run_stats(run_dir)
    assert stats["failures"]["count"] == 2
    assert len([i for i in stats["incidents"] if i["kind"] == "failed_doc"]) == 1
    assert len([i for i in stats["incidents"] if i["kind"] == "stage_failure"]) == 1


def test_event_only_timeout_failure_counts_and_yields_incident(tmp_path: Path):
    # A child killed by timeout before writing any summary failure: the
    # stage.failed event is the only carrier — it must count AND produce
    # an incident artifact (previously count without incident).
    run_id = "timeout-run"
    run_dir = _failure_run_dir(
        tmp_path,
        run_id,
        _acquire_summary(run_id, []),
        [
            {
                "event": "stage.failed",
                "run_id": run_id,
                "stage": "acquire",
                "index": 1,
                "reason": "timeout",
                "detail": "timeout at stage 'acquire'",
                "returncode": 124,
                "ts": "2026-12-29T00:00:03Z",
            }
        ],
    )
    stats = compute_run_stats(run_dir)
    assert stats["failures"]["count"] == 1
    assert stats["failures"]["by_reason"] == {"timeout": 1}
    stage_failures = [i for i in stats["incidents"] if i["kind"] == "stage_failure"]
    assert len(stage_failures) == 1
    assert stage_failures[0]["reason"] == "timeout"
    assert stage_failures[0]["stage"] == "acquire"


def test_snapshot_bytes_resolve_via_default_snapshot_dir(tmp_path: Path, monkeypatch):
    # ARCH-24: incident snapshot bytes resolve through
    # resolve_snapshot_dir() (env -> walk-up -> ~/fmd-snap2), not only via
    # an explicit FMD_SNAPSHOT_DIR.
    from fmd.orchestrate.logs_manager import capture_standalone_run

    monkeypatch.delenv("FMD_SNAPSHOT_DIR", raising=False)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    sha = "aa" * 32
    blob = home / "fmd-snap2" / "objects" / "aa" / sha
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"snapshot-bytes")

    report = capture_standalone_run(tmp_path, _standalone_summary())
    incident = next(i for i in report["incidents"] if i["kind"] == "not_cached")
    assert incident["artifact_refs"]["snapshot_sha256"] == sha
    assert incident["artifact_refs"]["snapshot_bytes_path"] == str(blob)
    assert incident["artifact_refs"]["snapshot_bytes_reason"] is None


def test_insights_reads_summary_only_standalone_dir(tmp_path: Path):
    # A standalone run dir with only summary.json (never captured) still renders.
    import json as _json

    (tmp_path / "summary.json").write_text(_json.dumps(_standalone_summary()), encoding="utf-8")
    report = analyse_run(tmp_path)
    assert report["source"]["events_synthesised"] is True
    quality = report["quality"]
    assert quality["available"] is True
    assert quality["stored"] is False  # computed on demand
    assert quality["not_cached"]["count"] == 2
    assert quality["t3"]["count"] == 1
    assert quality["pages"]["pages"] == 120
    text = render_insights(report)
    assert "Quality stats (computed)" in text
    assert "not_cached=2" in text
    assert "t3=1" in text


def test_insights_reads_captured_standalone_dir(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    capture_standalone_run(tmp_path, _standalone_summary())
    report = analyse_run(tmp_path)
    assert report["source"]["events_synthesised"] is False  # events.ndjson written
    quality = report["quality"]
    assert quality["stored"] is True
    assert quality["not_cached"]["count"] == 2
    assert quality["t3"]["count"] == 1


# ------------------------------------------- extract_batched standalone capture
# A batched extract owns its acquisition window, so its summary carries the
# acquire outcomes (not-cached by reason, tiers) and its own run-local pages.
# Capturing it must make `fmd pipeline insights --run <id|dir>` work and the
# quality row must read the same numbers the summary reports.


def _batched_summary() -> dict[str, Any]:
    return {
        "run_id": "batched-run",
        "stage": "extract_batched",
        "started_at": "2026-12-04T10:00:00+00:00",
        "finished_at": "2026-12-04T10:01:00+00:00",
        "duration_ms": 60000,
        "dry_run": False,
        "ok": True,
        "counts": {
            "selected": 2,
            "parsed": 2,
            "cache_hits": 1,
            "converted": 1,
            "pages": 7,
            "pages_converted": 3,
            "extracted": 2,
            "llm_calls": 4,
            "unknown": 2,
        },
        "failures": [],
        "outcomes": [
            {
                "snapshot_id": 1,
                "document_id": 10,
                "outcome": "converted",
                "pages": 3,
                "tier": "T0",
                "device": "cpu",
                "stored": False,
                "sha256": "aa" * 32,
                "not_cached": {
                    "reason": "tier_uncached",
                    "tier": "T0",
                    "tier_uncached": True,
                },
            },
            {"snapshot_id": 2, "document_id": 11, "outcome": "extracted", "unknown": 2},
        ],
        "metadata": {
            "device": "cuda",
            "device_requested": "cuda",
            "converter_devices": {"cpu": 1},
            "conversion_seconds": 30.0,
        },
    }


def test_capture_extract_batched_run_creates_all_artifacts(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    report = capture_standalone_run(tmp_path, _batched_summary())

    # The run dir is a first-class run: summary at the root, events, raw stage
    # summary, incidents/ and the persisted quality report.
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "events.ndjson").is_file()
    assert (tmp_path / "raw" / "01-extract_batched.stdout.log").is_file()
    assert (tmp_path / "incidents").is_dir()
    assert (tmp_path / "logs" / "quality-stats.json").is_file()
    # The acquire outcomes embedded in the batched run are aggregated too.
    assert report["not_cached"]["count"] == 1
    assert report["not_cached"]["by_reason"] == {"tier_uncached": 1}
    assert report["not_cached"]["by_tier"] == {"T0": 1}
    assert report["tiers"] == {"T0": 1}
    assert report["unknown"]["count"] == 2
    # Run-local pages vs conversion-only throughput (3 pages / 30 s).
    assert report["pages"]["pages"] == 7
    assert report["pages"]["pages_converted"] == 3
    assert report["pages"]["pages_converted_per_s"] == 0.1


def test_insights_reads_captured_extract_batched_dir(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    capture_standalone_run(tmp_path, _batched_summary())

    report = analyse_run(tmp_path)

    assert report["run_id"] == "batched-run"
    assert report["chain"] == ["extract_batched"]
    assert report["source"]["events_synthesised"] is False
    assert report["stages"][0]["stage"] == "extract_batched"
    assert report["stages"][0]["items_out"] == 2  # extracted
    quality = report["quality"]
    assert quality["available"] is True
    assert quality["stored"] is True
    assert quality["not_cached"]["by_reason"] == {"tier_uncached": 1}
    text = render_insights(report)
    assert "not_cached=1" in text


# ------------------------------------------ structured abstain flags (extract)
# A null field's reason decides the next action: source (not_in_source),
# conversion/window (not_visible), document kind (not_requested) or prompt/model
# (extraction_failed). The logs manager aggregates them per run and routes each
# one into an incident with the quote, pages examined and the model output.


def _flagged_extract_summary() -> dict[str, Any]:
    def flag(
        field: str,
        predicate: str,
        reason: str,
        reason_text: str,
        pages: list[int] | None = None,
        *,
        quote: str | None = None,
        window: int | None = None,
    ) -> dict[str, Any]:
        return {
            "field": field,
            "predicate": predicate,
            "reason_code": reason,
            "reason_text": reason_text,
            "pages_examined": pages,
            "quote": quote,
            "window": window,
            "outcome_detail": reason_text,
        }

    return {
        "run_id": "flags-run",
        "stage": "extract",
        "started_at": "2026-12-05T10:00:00+00:00",
        "finished_at": "2026-12-05T10:01:00+00:00",
        "duration_ms": 60000,
        "dry_run": False,
        "ok": True,
        "counts": {
            "extracted": 2,
            "unknown": 6,
            "abstain_reason:not_in_source": 1,
            "abstain_reason:not_visible": 1,
            "abstain_reason:not_requested": 1,
            "abstain_reason:extraction_failed": 1,
            "abstain_unflagged": 2,
        },
        "failures": [],
        "outcomes": [
            {
                "snapshot_id": 11,
                "document_id": 110,
                "extraction_id": 4,
                "outcome": "extracted",
                "unknown": 4,
                "abstain_unflagged": 2,
                "flags_by_reason": {
                    "not_in_source": 1,
                    "not_visible": 1,
                    "not_requested": 1,
                    "extraction_failed": 1,
                },
                "flags": [
                    flag(
                        "hostel_amount",
                        "fee.hostel",
                        "not_in_source",
                        "no hostel fee row appears in the table",
                        [1, 2],
                    ),
                    flag(
                        "mess_amount",
                        "fee.mess",
                        "not_visible",
                        "the mess column is OCR garbage",
                        [3],
                        window=2,
                    ),
                    flag(
                        "transport_amount",
                        "fee.other",
                        "not_requested",
                        "a transport fee is not part of this document kind",
                    ),
                    flag(
                        "placement_rate",
                        "placement.rate",
                        "extraction_failed",
                        "the printed percentage appears twice under different columns",
                        [4],
                        quote="50%",
                    ),
                ],
            }
        ],
        "metadata": {},
    }


# ---------------------------------- context size vs extraction failures


def _write_extract_run(run_dir: Path, outcomes: list[dict[str, Any]]) -> None:
    """A minimal captured extract run dir with the given per-document outcomes."""
    summary = {
        "run_id": "context-run",
        "stage": "extract",
        "started_at": "2026-12-09T00:00:00+00:00",
        "finished_at": "2026-12-09T00:01:00+00:00",
        "duration_ms": 60000,
        "dry_run": False,
        "ok": True,
        "counts": {"extracted": sum(1 for o in outcomes if o.get("outcome") == "extracted")},
        "failures": [],
        "outcomes": outcomes,
        "metadata": {},
    }
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "01-extract.stdout.log").write_text(json.dumps(summary), encoding="utf-8")


def test_context_failures_per_document_record():
    stats = compute_run_stats(FIXTURE_QUALITY)
    context = stats["context_failures"]
    # 4 acquire docs + 3 extract docs, one snapshot (101) seen by both stages.
    assert context["document_count"] == 6
    # None of the fixture outcomes records an input footprint: UNKNOWN, never 0.
    assert context["token_source"] == {"measured": 0, "estimated": 0, "unknown": 6}
    document = next(d for d in context["documents"] if d["snapshot_id"] == 101)
    assert document["document_id"] == 1
    assert document["pages"] == 3
    assert document["claims"] == 3
    assert document["unknown_count"] == 2
    assert document["windows"] == 1  # single-pass extraction
    assert document["extracted"] is True
    assert document["context_tokens"] is None
    assert document["token_source"] is None
    assert document["context_bucket"] == "unknown"
    assert document["failures_per_1k_tokens"] is None  # no denominator, not 0
    t3 = next(d for d in context["documents"] if d["snapshot_id"] == 105)
    assert t3["t3_flags"] == {"count": 1, "by_reason": {"decoder_loop": 1}}
    # A T3 anomaly reason is not a rejected claim.
    assert t3["rejected_claims"]["count"] == 0
    assert t3["document_failed"] is True
    # Every record is persisted inside the quality report (and the JSONL below).
    assert len(context["documents"]) == context["document_count"]


def test_context_token_source_estimated_from_run_dir_chars(tmp_path: Path):
    _write_extract_run(
        tmp_path,
        [
            {
                "snapshot_id": 1,
                "document_id": 10,
                "outcome": "extracted",
                "claims": 2,
                "rejected": 0,
                "unknown": 1,
                "input_chars": 4000,
            }
        ],
    )
    document = compute_run_stats(tmp_path)["context_failures"]["documents"][0]
    assert document["context_tokens"] == 1000  # 4000 chars / 4
    assert document["token_source"] == "estimated"
    assert document["context_source"] == "run_dir.input_chars"
    assert document["context_bucket"] == "<8k"


def test_context_token_source_measured_with_tokenizer(tmp_path: Path):
    _write_extract_run(
        tmp_path,
        [{"snapshot_id": 1, "document_id": 10, "outcome": "extracted", "claims": 1}],
    )
    stats = compute_run_stats(
        tmp_path,
        document_context={1: {"text": "x" * 4000, "content_type": "application/pdf"}},
        token_counter=lambda text: 7,
    )
    document = stats["context_failures"]["documents"][0]
    assert document["context_tokens"] == 7
    assert document["token_source"] == "measured"
    assert document["context_source"] == "document_context.text"
    assert document["content_type"] == "application/pdf"


def test_context_unknown_is_none_never_zero(tmp_path: Path):
    _write_extract_run(
        tmp_path,
        [{"snapshot_id": 1, "document_id": 10, "outcome": "extracted", "claims": 1}],
    )
    stats = compute_run_stats(tmp_path)
    document = stats["context_failures"]["documents"][0]
    assert document["context_tokens"] is None
    assert document["token_source"] is None
    assert document["failures_per_1k_tokens"] is None
    assert document["claims_per_1k_tokens"] is None
    bucket = stats["context_failures"]["buckets"]["unknown"]
    assert bucket["documents"] == 1
    assert bucket["failures_per_1k_tokens"] is None


def test_context_buckets_aggregate_by_context_size(tmp_path: Path):
    _write_extract_run(
        tmp_path,
        [
            {
                "snapshot_id": 1,
                "document_id": 10,
                "outcome": "extracted",
                "claims": 10,
                "rejected": 2,
                "reasons": ["quote_not_found", "quote_not_found"],
                "unknown": 1,
                "verified": 5,
                "unverified": 2,
                "verification_rejected": 1,
                "input_chars": 4_000,  # 1k tokens
            },
            {
                "snapshot_id": 2,
                "document_id": 11,
                "outcome": "extracted",
                "claims": 4,
                "rejected": 0,
                "unknown": 0,
                "input_chars": 40_000,  # 10k
            },
            {
                "snapshot_id": 3,
                "document_id": 12,
                "outcome": "extracted",
                "claims": 2,
                "rejected": 1,
                "reasons": ["unit_mismatch"],
                "unknown": 0,
                "input_chars": 200_000,  # 50k
            },
            {
                "snapshot_id": 4,
                "document_id": 13,
                "outcome": "extracted",
                "claims": 8,
                "rejected": 0,
                "unknown": 3,
                "input_chars": 400_000,  # 100k
            },
            {
                "snapshot_id": 5,
                "document_id": 14,
                "outcome": "extracted",
                "claims": 30,
                "rejected": 6,
                "reasons": ["quote_not_found"] * 6,
                "unknown": 5,
                "input_chars": 800_000,  # 200k
            },
            {
                "snapshot_id": 6,
                "document_id": 15,
                "outcome": "abstained",
                "reason": "context_exceeded",
            },
        ],
    )
    context = compute_run_stats(tmp_path)["context_failures"]
    buckets = context["buckets"]
    assert buckets["<8k"]["documents"] == 1
    assert buckets["8-32k"]["documents"] == 1
    assert buckets["32-64k"]["documents"] == 1
    assert buckets["64-128k"]["documents"] == 1
    assert buckets["128k+"]["documents"] == 1
    assert buckets["unknown"]["documents"] == 1

    small = buckets["<8k"]
    assert small["context_tokens"] == 1_000
    assert small["mean_unknown"] == 1.0
    assert small["rejection_rate"] == round(2 / 12, 3)
    assert small["claims_per_doc"] == 10.0
    assert small["verified_rate"] == round(5 / 8, 3)
    # 2 rejected + 1 UNKNOWN over 1k tokens.
    assert small["failures_per_1k_tokens"] == 3.0

    largest = buckets["128k+"]
    assert largest["documents_with_extraction"] == 1
    assert largest["rejection_rate"] == round(6 / 36, 3)

    # The unknown bucket keeps the abstained doc out of every rate it cannot feed.
    unknown = buckets["unknown"]
    assert unknown["claims_per_doc"] is None
    assert unknown["rejection_rate"] is None
    assert unknown["documents_with_extraction"] == 0


def test_context_bucket_boundaries_are_half_open(tmp_path: Path):
    _write_extract_run(
        tmp_path,
        [
            {"snapshot_id": 1, "document_id": 10, "outcome": "extracted", "input_chars": 8_191 * 4},
            {"snapshot_id": 2, "document_id": 11, "outcome": "extracted", "input_chars": 8_192 * 4},
            {
                "snapshot_id": 3,
                "document_id": 12,
                "outcome": "extracted",
                "input_chars": 65_536 * 4,
            },
        ],
    )
    documents = {
        d["snapshot_id"]: d for d in compute_run_stats(tmp_path)["context_failures"]["documents"]
    }
    assert documents[1]["context_bucket"] == "<8k"
    assert documents[2]["context_bucket"] == "8-32k"  # lower edge is inclusive
    assert documents[3]["context_bucket"] == "64-128k"  # exact 64k is not 32-64k


def test_context_failures_rendered_in_insights(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    summary = {
        "run_id": "context-render-run",
        "stage": "extract",
        "started_at": "2026-12-09T00:00:00+00:00",
        "finished_at": "2026-12-09T00:01:00+00:00",
        "duration_ms": 60000,
        "dry_run": False,
        "ok": True,
        "counts": {"extracted": 1},
        "failures": [],
        "outcomes": [
            {
                "snapshot_id": 1,
                "document_id": 10,
                "outcome": "extracted",
                "claims": 10,
                "rejected": 2,
                "reasons": ["quote_not_found", "quote_not_found"],
                "unknown": 1,
                "input_chars": 4_000,
            }
        ],
        "metadata": {},
    }

    capture_standalone_run(tmp_path, summary)
    report = analyse_run(tmp_path)
    text = render_insights(report)
    assert "context_failures: documents=1" in text
    assert "measured=0 estimated=1 unknown=0" in text
    assert "<8k: docs=1" in text
    assert "failures/1k_tok=3.0" in text
    # The same block is in the machine-readable report's quality payload.
    assert report["quality"]["context_failures"]["buckets"]["<8k"]["documents"] == 1


def test_abstain_flags_are_aggregated_by_reason(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    report = capture_standalone_run(tmp_path, _flagged_extract_summary())

    flags = report["abstain_flags"]
    assert flags["count"] == 4
    # Fixed order: source fault, conversion/window fault, scope, prompt/model.
    assert list(flags["by_reason"]) == [
        "not_in_source",
        "not_visible",
        "not_requested",
        "extraction_failed",
    ]
    assert flags["by_field"] == {
        "hostel_amount": 1,
        "mess_amount": 1,
        "placement_rate": 1,
        "transport_amount": 1,
    }
    # Silent nulls stay countable: a prompt that stopped flagging is visible.
    assert flags["unflagged"] == 2
    assert flags["stages"] == ["extract"]
    assert report["findings"]["abstain_flags"] is True


def test_abstain_flag_incidents_carry_quote_pages_and_model_output(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    report = capture_standalone_run(tmp_path, _flagged_extract_summary())

    incidents = [item for item in report["incidents"] if item["kind"] == "abstain_flag"]
    assert len(incidents) == 4
    by_reason = {item["reason"]: item for item in incidents}

    visible = by_reason["not_visible"]
    assert visible["field"] == "mess_amount"
    assert visible["predicate"] == "fee.mess"
    assert visible["input_quote"] is None
    assert visible["pages_examined"] == [3]
    assert visible["window"] == 2
    assert visible["model_output"] == {
        "reason_code": "not_visible",
        "reason_text": "the mess column is OCR garbage",
        "pages_examined": [3],
    }
    assert visible["artifact_refs"]["log_ref"] == "raw/"
    assert (
        visible["artifact_refs"]["extraction_structure_ref"] == "extractions/4/structure_json.flags"
    )
    failed = by_reason["extraction_failed"]
    assert failed["input_quote"] == "50%"
    assert failed["pages_examined"] == [4]

    # The incidents are durable artifacts on disk, not only in the report.
    stored = load_incidents(tmp_path)
    assert len([item for item in stored if item["kind"] == "abstain_flag"]) == 4


def test_insights_renders_abstain_flag_split(tmp_path: Path):
    from fmd.orchestrate.logs_manager import capture_standalone_run

    capture_standalone_run(tmp_path, _flagged_extract_summary())
    report = analyse_run(tmp_path)

    assert report["quality"]["abstain_flags"]["count"] == 4
    text = render_insights(report)
    assert "abstain_flags=4" in text
    assert "not_in_source" in text
    assert "unflagged=2" in text


def test_no_flags_renders_zero_not_a_missing_key():
    stats = compute_run_stats(FIXTURE_QUALITY)
    assert stats["abstain_flags"]["count"] == 0
    assert stats["abstain_flags"]["by_reason"] == {}
    assert stats["abstain_flags"]["unflagged"] == 0
    assert stats["findings"]["abstain_flags"] is False


def test_context_failures_jsonl_persisted(tmp_path: Path):
    import shutil

    from fmd.orchestrate.logs_manager import CONTEXT_FAILURES_FILENAME

    run_dir = tmp_path / "run"
    shutil.copytree(FIXTURE_QUALITY, run_dir)
    report = store_run_stats(run_dir)
    lines = (run_dir / "logs" / CONTEXT_FAILURES_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(lines) == report["context_failures"]["document_count"] == 6
    first = json.loads(lines[0])
    assert first["snapshot_id"] == 101
    assert first["context_tokens"] is None


def test_capture_standalone_run_records_a_failure(tmp_path, monkeypatch, caplog) -> None:
    """Observability stays best-effort, but a lost quality-stats write is recorded."""
    import logging

    import fmd.orchestrate.logs_manager as logs_manager

    def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("stats store exploded")

    monkeypatch.setattr(logs_manager, "store_run_stats", broken)
    with caplog.at_level(logging.WARNING):
        assert logs_manager.capture_standalone_run(tmp_path, {"stage": "acquire"}) == {}
    assert "could not write run artifacts" in caplog.text
    assert "stats store exploded" in caplog.text
