"""DB test for the logs-manager quality-stats store (migration 0014).

Skipped cleanly without ``DATABASE_URL`` (see ``conftest.pg_database``). Uses a
throwaway schema so it never touches real data.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from fmd.db.repositories import PipelineRunQualityRepo
from fmd.orchestrate.logs_manager import compute_run_stats, store_run_stats

FIXTURE_QUALITY = Path(__file__).resolve().parent / "fixtures" / "pipeline_run_quality"


def test_store_run_stats_persists_quality_row(pg_database, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    shutil.copytree(FIXTURE_QUALITY, run_dir)

    report = store_run_stats(run_dir, database=pg_database)

    repo = PipelineRunQualityRepo(pg_database)
    row = repo.get("quality-run")
    assert row is not None
    assert row.schema_version == report["schema_version"]
    assert row.stats["not_cached"]["count"] == 3
    assert row.stats["t3"]["count"] == 2
    assert row.stats["unknown"]["count"] == 7
    assert len(row.insights) == len(report["crawl_insights"])
    assert len(row.incidents) == len(report["incidents"])
    assert row.computed_at is not None


def test_quality_row_is_idempotent_upsert(pg_database, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    shutil.copytree(FIXTURE_QUALITY, run_dir)
    store_run_stats(run_dir, database=pg_database)
    # Recompute: the same run_id replaces the row, never duplicates it.
    store_run_stats(run_dir, database=pg_database)

    repo = PipelineRunQualityRepo(pg_database)
    rows = [row for row in repo.list(limit=100) if row.run_id == "quality-run"]
    assert len(rows) == 1


def _append_cycle(run_dir: Path, *, run_id: str, pages: int) -> None:
    """One cycle's events + its own raw/<run_id>/ stage summary."""
    import json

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
        "failures": [],
    }
    (raw / "01-acquire.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    events = [
        {"event": "run.start", "run_id": run_id, "chain": ["acquire"]},
        {"event": "stage.start", "run_id": run_id, "stage": "acquire", "index": 1},
        {"event": "stage.end", "run_id": run_id, "stage": "acquire", "index": 1},
        {"event": "run.end", "run_id": run_id, "status": "ok", "exit_code": 0},
    ]
    with (run_dir / "events.ndjson").open("a", encoding="utf-8") as handle:
        for record in events:
            handle.write(json.dumps(record) + "\n")


def test_each_cycle_gets_its_own_quality_row(pg_database, tmp_path: Path) -> None:
    """A multi-cycle drain writes one pipeline_run_quality row per run id."""
    run_dir = tmp_path / "run"
    _append_cycle(run_dir, run_id="cycle-db-1", pages=10)
    _append_cycle(run_dir, run_id="cycle-db-2", pages=90)

    store_run_stats(run_dir, run_id="cycle-db-1", database=pg_database)
    store_run_stats(run_dir, run_id="cycle-db-2", database=pg_database)

    repo = PipelineRunQualityRepo(pg_database)
    assert repo.get("cycle-db-1").stats["pages"]["pages"] == 10
    assert repo.get("cycle-db-2").stats["pages"]["pages"] == 90
    rows = [row for row in repo.list(limit=100) if row.run_id.startswith("cycle-db-")]
    assert len(rows) == 2


def test_quality_stats_computed_without_db_matches_stored(pg_database, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    shutil.copytree(FIXTURE_QUALITY, run_dir)
    computed = compute_run_stats(run_dir)
    store_run_stats(run_dir, database=pg_database)
    row = PipelineRunQualityRepo(pg_database).get("quality-run")
    assert row is not None
    assert row.stats["pages"]["pages"] == computed["pages"]["pages"]
    assert row.stats["vram_peak_mib"] == computed["vram_peak_mib"]


def test_capture_extract_batched_persists_quality_row(pg_database, tmp_path: Path) -> None:
    """A standalone `extract --batched` run is captured like `acquire`: the
    quality row mirrors the embedded acquire outcomes and run-local pages."""
    from fmd.orchestrate.logs_manager import capture_standalone_run

    summary = {
        "run_id": "batched-db-run",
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
            }
        ],
        "metadata": {"device": "cuda", "conversion_seconds": 30.0},
    }

    report = capture_standalone_run(tmp_path, summary, database=pg_database)

    row = PipelineRunQualityRepo(pg_database).get("batched-db-run")
    assert row is not None
    assert row.stats["not_cached"]["by_reason"] == {"tier_uncached": 1}
    assert row.stats["tiers"] == {"T0": 1}
    assert row.stats["pages"]["pages"] == 7
    assert row.stats["pages"]["pages_converted_per_s"] == report["pages"]["pages_converted_per_s"]
    assert row.computed_at is not None


def test_capture_standalone_run_persists_quality_row(pg_database, tmp_path: Path) -> None:
    from fmd.orchestrate.logs_manager import capture_standalone_run

    summary = {
        "run_id": "standalone-db-run",
        "stage": "acquire",
        "started_at": "2026-12-03T15:30:20.165119+00:00",
        "finished_at": "2026-12-03T15:37:54.524993+00:00",
        "duration_ms": 1000,
        "dry_run": False,
        "ok": True,
        "counts": {"selected": 1, "parsed": 1, "pages": 5},
        "failures": [],
        "outcomes": [
            {
                "snapshot_id": 1,
                "document_id": 10,
                "outcome": "converted",
                "pages": 5,
                "tier": "T0",
                "stored": False,
                "sha256": "aa" * 32,
                "not_cached": {"reason": "not_pdf", "tier": "T0"},
            }
        ],
        "metadata": {"device": "cpu"},
    }

    report = capture_standalone_run(tmp_path, summary, database=pg_database)

    repo = PipelineRunQualityRepo(pg_database)
    row = repo.get("standalone-db-run")
    assert row is not None
    assert row.stats["not_cached"]["count"] == 1
    assert row.stats["tiers"] == {"T0": 1}
    assert len(row.incidents) == len(report["incidents"])
    assert row.computed_at is not None


def test_capture_extract_flags_persists_quality_row(pg_database, tmp_path: Path) -> None:
    """Structured abstain flags land in the durable quality row + incidents."""
    from fmd.orchestrate.logs_manager import capture_standalone_run

    summary = {
        "run_id": "flags-db-run",
        "stage": "extract",
        "started_at": "2026-12-05T10:00:00+00:00",
        "finished_at": "2026-12-05T10:01:00+00:00",
        "duration_ms": 60000,
        "dry_run": False,
        "ok": True,
        "counts": {"extracted": 1, "unknown": 2, "abstain_reason:not_in_source": 1},
        "failures": [],
        "outcomes": [
            {
                "snapshot_id": 1,
                "document_id": 10,
                "extraction_id": 7,
                "outcome": "extracted",
                "unknown": 2,
                "abstain_unflagged": 1,
                "flags_by_reason": {"not_in_source": 1},
                "flags": [
                    {
                        "field": "hostel_amount",
                        "predicate": "fee.hostel",
                        "reason_code": "not_in_source",
                        "reason_text": "no hostel row printed",
                        "pages_examined": [1],
                        "quote": None,
                        "window": None,
                    }
                ],
            }
        ],
        "metadata": {},
    }

    report = capture_standalone_run(tmp_path, summary, database=pg_database)

    row = PipelineRunQualityRepo(pg_database).get("flags-db-run")
    assert row is not None
    assert row.stats["abstain_flags"]["by_reason"] == {"not_in_source": 1}
    assert row.stats["abstain_flags"]["unflagged"] == 1
    flag_incidents = [item for item in row.incidents if item["kind"] == "abstain_flag"]
    assert len(flag_incidents) == 1
    assert flag_incidents[0]["pages_examined"] == [1]
    assert len(row.incidents) == len(report["incidents"])


def test_store_run_stats_enriches_context_from_db(pg_database, tmp_path: Path) -> None:
    """The DB supplies the INPUT context: content type + latest extraction text.

    Without the DB the run dir has no text, so context tokens stay UNKNOWN; with
    it the text is counted (char/4 here, since no GGUF tokenizer is installed)
    and labelled ``estimated``.
    """
    import json
    import math

    from fmd.db.repositories import (
        DocumentsRepo,
        DocumentUpsert,
        EntitiesRepo,
        EntityCreate,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )

    entity = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name="Context DB Institute", country="IN")
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(
            url="https://college.ac.in/annual-report.pdf",
            domain="college.ac.in",
            kind="report",
            extraction_family="placement_report",
            entity_id=entity.id,
            plan_state="linked",
            role="evidence",
        )
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="ab" * 32,
            bytes_path="objects/ab/" + "ab" * 32,
            content_type="application/pdf",
        )
    )
    text = "annual report evidence " * 100
    ExtractionsRepo(pg_database).create(
        ExtractionCreate(snapshot_id=snapshot.id, tool="fmd.extract", text=text)
    )

    run_dir = tmp_path / "run"
    (run_dir / "raw").mkdir(parents=True)
    summary = {
        "run_id": "context-db-run",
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
                "snapshot_id": snapshot.id,
                "document_id": document.id,
                "outcome": "extracted",
                "claims": 1,
                "rejected": 0,
                "unknown": 0,
            }
        ],
        "metadata": {},
    }

    (run_dir / "raw" / "01-extract.stdout.log").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    report = store_run_stats(run_dir, database=pg_database)

    record = report["context_failures"]["documents"][0]
    assert record["content_type"] == "application/pdf"
    assert record["context_tokens"] == math.ceil(len(text) / 4)
    assert record["token_source"] == "estimated"
    assert record["context_source"] == "document_context.text"
    row = PipelineRunQualityRepo(pg_database).get("context-db-run")
    assert row is not None
    assert row.stats["context_failures"]["documents"][0]["context_tokens"] == math.ceil(
        len(text) / 4
    )


def test_store_run_stats_rejection_records_from_db_tuples_and_sha(
    pg_database, tmp_path: Path
) -> None:
    """Fix 4: with a DB, QS rejection records come from the stored
    structure_json tuples (window-true), and incident artifact_refs carry
    the snapshot sha from the DB join — not no_snapshot_sha256."""
    import json

    from fmd.db.repositories import (
        DocumentsRepo,
        DocumentUpsert,
        EntitiesRepo,
        EntityCreate,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )

    sha = "cd" * 32
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name="Rejection DB Institute", country="IN")
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(
            url="https://college.ac.in/rejections.pdf",
            domain="college.ac.in",
            kind="report",
            extraction_family="fee_structure",
            entity_id=entity.id,
            plan_state="linked",
            role="evidence",
        )
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=sha,
            bytes_path=f"objects/cd/{sha}",
            content_type="application/pdf",
        )
    )
    tuples = [
        {
            "field": "tuition_amount",
            "predicate": "fee.tuition",
            "reason": "ambiguous_span",
            "detail": "db w1",
            "quote": "Tuition fee 8500",
            "window": 1,
            "guard": None,
        },
        {
            "field": "tuition_amount",
            "predicate": "fee.tuition",
            "reason": "ambiguous_span",
            "detail": "db w2",
            "quote": "Tuition fee 9500",
            "window": 2,
            "guard": None,
        },
    ]
    extraction = ExtractionsRepo(pg_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            text="Tuition fee 8500\nTuition fee 9500\n",
            structure={"rejections": tuples},
        )
    )

    run_dir = tmp_path / "run"
    (run_dir / "raw").mkdir(parents=True)
    summary = {
        "run_id": "rejection-db-run",
        "stage": "extract_batched",
        "started_at": "2026-12-09T00:00:00+00:00",
        "finished_at": "2026-12-09T00:01:00+00:00",
        "duration_ms": 60000,
        "dry_run": False,
        "ok": True,
        "counts": {"extracted": 1, "rejected_claims": 2},
        "failures": [],
        "outcomes": [
            {
                "snapshot_id": snapshot.id,
                "document_id": document.id,
                "extraction_id": extraction.id,
                "outcome": "extracted",
                "claims": 1,
                "rejected": 2,
                "reasons": ["ambiguous_span", "ambiguous_span"],
                # Window-shifted summary records: DB tuples must win.
                "rejections": [
                    {**tuples[0], "model_output": {"quote": "Tuition fee 8500", "window": 1}},
                    {**tuples[1], "model_output": {"quote": "Tuition fee 8500", "window": 1}},
                ],
            }
        ],
        "metadata": {},
    }
    (run_dir / "raw" / "01-extract_batched.stdout.log").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    report = store_run_stats(run_dir, database=pg_database)

    records = report["rejected_claims"]["records"]
    assert [(r["quote"], r["window"]) for r in records] == [
        ("Tuition fee 8500", 1),
        ("Tuition fee 9500", 2),
    ]
    assert all(r["snapshot_sha256"] == sha for r in records)
    assert records[1]["model_output"]["quote"] == "Tuition fee 9500"
    incidents = [i for i in report["incidents"] if i["kind"] == "rejected_claim"]
    assert len(incidents) == 2
    assert all(i["artifact_refs"]["snapshot_sha256"] == sha for i in incidents)
