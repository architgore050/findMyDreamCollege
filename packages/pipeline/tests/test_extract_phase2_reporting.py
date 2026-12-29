"""Extract phase-2 Fix 4: rejection records from DB truth + honest labels.

Measured defects: chunked rejection records paired by field alone over
ALL outcomes (resolved claims leaked in, windows shifted, ``model_output``
from the wrong window), QS records had no top-level ``quote``, incident
``artifact_refs`` carried ``snapshot_bytes_path=null`` /
``reason=no_snapshot_sha256`` despite the DB holding the sha, and batched
conversion windows reported no conversion VRAM peak. Offline fakes only.
"""

from __future__ import annotations

import json
from pathlib import Path

from fmd.extract.validate import FieldOutcome, Rejection
from fmd.orchestrate.extract import _rejection_records
from fmd.orchestrate.logs_manager import compute_run_stats

SHA = "ab" * 32


def _rejection(window_quote: str, detail: str) -> Rejection:
    return Rejection(
        field="tuition_amount",
        predicate="fee.tuition",
        reason="ambiguous_span",
        detail=detail,
        quote=window_quote,
    )


def test_rejection_records_never_pair_with_a_resolved_outcome() -> None:
    """A resolved outcome for the same field (window 0) must never leak in:
    pairing by field over every outcome shifted each record one window."""
    rejections = [
        _rejection("Tuition fee 8500", "window 1 detail"),
        _rejection("Tuition fee 9500", "window 2 detail"),
    ]
    outcomes = [
        FieldOutcome(
            field="tuition_amount",
            predicate="fee.tuition",
            outcome="resolved",
            quote="Tuition fee 7500",
            window=0,
        ),
        FieldOutcome(
            field="tuition_amount",
            predicate="fee.tuition",
            outcome="ambiguous",
            quote="Tuition fee 8500",
            window=1,
        ),
        FieldOutcome(
            field="tuition_amount",
            predicate="fee.tuition",
            outcome="ambiguous",
            quote="Tuition fee 9500",
            window=2,
        ),
    ]

    records = _rejection_records(rejections, outcomes)

    assert [record["window"] for record in records] == [1, 2]
    assert [record["model_output"]["quote"] for record in records] == [
        "Tuition fee 8500",
        "Tuition fee 9500",
    ]
    assert [record["model_output"]["window"] for record in records] == [1, 2]
    assert all(record["quote"] for record in records)


def test_rejection_records_from_db_tuples_match_exactly() -> None:
    """DB tuples win: records follow (field, quote, window) tuples, and a
    model_output attaches only from an exactly matching outcome."""
    db_tuples = [
        {
            "field": "tuition_amount",
            "predicate": "fee.tuition",
            "reason": "ambiguous_span",
            "detail": "db window 2",
            "quote": "Tuition fee 9500",
            "window": 2,
            "guard": None,
        },
        {
            "field": "tuition_amount",
            "predicate": "fee.tuition",
            "reason": "unresolved_span",
            "detail": "db window 1",
            "quote": "Tuition fee 8500",
            "window": 1,
            "guard": None,
        },
    ]
    outcomes = [
        FieldOutcome(
            field="tuition_amount",
            predicate="fee.tuition",
            outcome="resolved",
            quote="Tuition fee 9500",
            window=2,
        ),
        FieldOutcome(
            field="tuition_amount",
            predicate="fee.tuition",
            outcome="ambiguous",
            quote="Tuition fee 9500",
            window=2,
            disambiguation="unique_page",
        ),
    ]

    records = _rejection_records([], outcomes, db_tuples=db_tuples)

    assert [(r["quote"], r["window"]) for r in records] == [
        ("Tuition fee 9500", 2),
        ("Tuition fee 8500", 1),
    ]
    # Exact outcome attached for window 2; tuple-derived output for window 1.
    assert records[0]["model_output"]["disambiguation"] == "unique_page"
    assert records[1]["model_output"] == {"quote": "Tuition fee 8500", "window": 1}


def _write_summary(tmp_path: Path, summary: dict) -> None:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    (raw / "03-extract_batched.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")


def _chunked_summary() -> dict:
    return {
        "stage": "extract_batched",
        "counts": {"extracted": 1, "rejected_claims": 2},
        "outcomes": [
            {
                "snapshot_id": 68,
                "document_id": 84,
                "extraction_id": 265,
                "sha256": SHA,
                "outcome": "extracted",
                "claims": 3,
                "rejected": 2,
                "reasons": ["ambiguous_span", "ambiguous_span"],
                # Summary records are window-shifted (both model_output
                # point at window 1): the DB tuples must win.
                "rejections": [
                    {
                        "field": "tuition_amount",
                        "predicate": "fee.tuition",
                        "reason": "ambiguous_span",
                        "detail": "summary w1",
                        "quote": "Tuition fee 8500",
                        "window": 1,
                        "guard": None,
                        "model_output": {"quote": "Tuition fee 8500", "window": 1},
                    },
                    {
                        "field": "tuition_amount",
                        "predicate": "fee.tuition",
                        "reason": "ambiguous_span",
                        "detail": "summary shifted",
                        "quote": "Tuition fee 9500",
                        "window": 2,
                        "guard": None,
                        "model_output": {"quote": "Tuition fee 8500", "window": 1},
                    },
                ],
            }
        ],
    }


DB_TUPLES = [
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


def test_qs_records_match_db_tuples_exactly_incl_quote_window_sha(
    tmp_path: Path, monkeypatch
) -> None:
    _write_summary(tmp_path, _chunked_summary())
    snap_root = tmp_path / "snapshots"
    blob = snap_root / "objects" / SHA[:2] / SHA
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"%PDF-fake")
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(snap_root))

    stats = compute_run_stats(tmp_path, db_rejections={265: DB_TUPLES})

    records = stats["rejected_claims"]["records"]
    assert stats["rejected_claims"]["count"] == 2  # resolved claims never leak
    assert [(r["quote"], r["window"]) for r in records] == [
        ("Tuition fee 8500", 1),
        ("Tuition fee 9500", 2),
    ]
    assert [r["input_quote"] for r in records] == [r["quote"] for r in records]
    assert all(r["sha256"] == SHA and r["snapshot_sha256"] == SHA for r in records)
    assert all(r["source"] == "db_structure_json" for r in records)
    # Window-2 model_output must not carry window 1's shifted quote.
    assert records[1]["model_output"]["quote"] == "Tuition fee 9500"
    assert records[1]["model_output"]["window"] == 2
    assert records[0]["model_output"] == {"quote": "Tuition fee 8500", "window": 1}

    incidents = [i for i in stats["incidents"] if i["kind"] == "rejected_claim"]
    assert len(incidents) == 2
    for incident in incidents:
        assert incident["artifact_refs"]["snapshot_sha256"] == SHA
        assert incident["artifact_refs"]["snapshot_bytes_path"] == str(blob)
        assert incident["quote"] == incident["input_quote"]
        assert incident["sha256"] == SHA


def test_qs_records_carry_sha_from_outcome_without_db(tmp_path: Path, monkeypatch) -> None:
    _write_summary(tmp_path, _chunked_summary())
    snap_root = tmp_path / "snapshots"
    blob = snap_root / "objects" / SHA[:2] / SHA
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"%PDF-fake")
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(snap_root))

    stats = compute_run_stats(tmp_path)

    records = stats["rejected_claims"]["records"]
    assert [r["quote"] for r in records] == ["Tuition fee 8500", "Tuition fee 9500"]
    assert all(r["snapshot_sha256"] == SHA for r in records)
    incidents = [i for i in stats["incidents"] if i["kind"] == "rejected_claim"]
    assert len(incidents) == 2
    assert all(i["artifact_refs"]["snapshot_sha256"] == SHA for i in incidents)
    assert all(i["artifact_refs"]["snapshot_bytes_path"] == str(blob) for i in incidents)


def test_qs_and_incident_records_carry_bounded_guard_evidence(tmp_path: Path, monkeypatch) -> None:
    """DB-tuple guard evidence reaches QS records and incidents, excerpt
    re-bounded, token+distance intact."""
    evidence = {
        "tokens": ["Counseling", "Schedule"],
        "excerpt": "y" * 600,
        "distance_chars": 330,
        "span_char_start": 807,
        "span_char_end": 849,
        "token_char_start": 452,
        "token_char_end": 495,
    }
    summary = {
        "stage": "extract_batched",
        "counts": {"extracted": 1, "rejected_claims": 1},
        "outcomes": [
            {
                "snapshot_id": 68,
                "document_id": 84,
                "extraction_id": 265,
                "sha256": SHA,
                "outcome": "extracted",
                "claims": 0,
                "rejected": 1,
                "reasons": ["guard_violation"],
                "rejections": [
                    {
                        "field": "registration_opens",
                        "predicate": "exam.registration_opens",
                        "reason": "guard_violation",
                        "detail": "counselling heading in the document head",
                        "quote": "Online registration opens on 10.10.2026",
                        "window": 0,
                        "guard": "counselling_schedule_without_exam_name",
                        "guard_evidence": evidence,
                        "model_output": {
                            "quote": "Online registration opens on 10.10.2026",
                            "window": 0,
                        },
                    }
                ],
            }
        ],
    }
    _write_summary(tmp_path, summary)
    snap_root = tmp_path / "snapshots"
    blob = snap_root / "objects" / SHA[:2] / SHA
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"%PDF-fake")
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(snap_root))
    db_tuples = [
        {
            "field": "registration_opens",
            "predicate": "exam.registration_opens",
            "reason": "guard_violation",
            "detail": "counselling heading in the document head",
            "quote": "Online registration opens on 10.10.2026",
            "window": 0,
            "guard": "counselling_schedule_without_exam_name",
            "guard_evidence": evidence,
        }
    ]

    stats = compute_run_stats(tmp_path, db_rejections={265: db_tuples})

    records = stats["rejected_claims"]["records"]
    assert len(records) == 1
    carried = records[0]["guard_evidence"]
    assert carried["tokens"] == ["Counseling", "Schedule"]
    assert carried["distance_chars"] == 330
    assert carried["span_char_start"] == 807
    assert len(carried["excerpt"]) == 500

    incidents = [i for i in stats["incidents"] if i["kind"] == "rejected_claim"]
    assert len(incidents) == 1
    assert incidents[0]["guard"] == "counselling_schedule_without_exam_name"
    assert incidents[0]["guard_evidence"] == carried


def test_declared_conversion_peak_and_rss_semantics(tmp_path: Path) -> None:
    summary = _chunked_summary()
    summary["metadata"] = {
        "phase_b_gpu_window": {"vram_conversion_peak_mib": 1916.0},
        "gpu_window_timelines": [{"vram_conversion_peak_mib": 2048.0}],
    }
    _write_summary(tmp_path, summary)

    stats = compute_run_stats(tmp_path)

    assert stats["vram_conversion_peak_mib"] == 2048.0
    assert "stage-cumulative" in stats["field_semantics"]["rss_conversion_tree_peak_mib"]
