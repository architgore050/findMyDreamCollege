"""Extract phase-3 Fix 4: reporting stamps.

Refused-doc and unknown incidents stamp the snapshot sha (outcome stamp or
the document-context DB join) instead of ``no_snapshot_sha256``; the QS
extract-stage rejection section is named ``stage_rejected_claims``
(distinct from ``verification_rejected``) with the same counts as the
pre-v7 ``rejected_claims`` alias. Offline fakes only.
"""

from __future__ import annotations

import json
from pathlib import Path

from fmd.orchestrate.logs_manager import compute_run_stats

SHA = "cd" * 32
SHA2 = "ef" * 32


def _write_summary(tmp_path: Path, summary: dict) -> None:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    (raw / "03-extract.stdout.log").write_text(json.dumps(summary) + "\n", encoding="utf-8")


def _blob(tmp_path: Path, sha: str) -> Path:
    root = tmp_path / "snapshots"
    blob = root / "objects" / sha[:2] / sha
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"%PDF-fake")
    return blob


def test_refused_incident_carries_sha_from_outcome_and_from_db_join(
    tmp_path: Path, monkeypatch
) -> None:
    blob = _blob(tmp_path, SHA)
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    summary = {
        "stage": "extract",
        "counts": {"refused": 2},
        "outcomes": [
            {
                "snapshot_id": 11,
                "document_id": 21,
                "sha256": SHA,
                "outcome": "refused",
                "reason": "no_mlt_programme",
                "signals": {"pages": 2},
                "plan_recorded": True,
            },
            {
                # Pre-stamp outcome: the sha comes from the DB join keyed
                # by snapshot id, never no_snapshot_sha256.
                "snapshot_id": 12,
                "document_id": 22,
                "url": "https://example.invalid/other.pdf",
                "outcome": "refused",
                "reason": "mlt_relevance_ambiguous",
                "signals": {},
                "plan_recorded": True,
            },
        ],
    }
    _write_summary(tmp_path, summary)

    stats = compute_run_stats(tmp_path, document_context={12: {"sha256": SHA2, "document_id": 22}})

    refused = [i for i in stats["incidents"] if i["kind"] == "refused_doc"]
    assert len(refused) == 2
    by_snapshot = {i["snapshot_id"]: i for i in refused}
    assert by_snapshot[11]["sha256"] == SHA
    assert by_snapshot[11]["artifact_refs"]["snapshot_sha256"] == SHA
    assert by_snapshot[11]["artifact_refs"]["snapshot_bytes_path"] == str(blob)
    assert by_snapshot[12]["sha256"] == SHA2
    assert by_snapshot[12]["artifact_refs"]["snapshot_sha256"] == SHA2
    # The DB-joined sha stamps the artifact ref even though its bytes were
    # never planted in this fixture's store.
    assert by_snapshot[12]["artifact_refs"]["snapshot_bytes_reason"] == ("snapshot_bytes_not_found")


def test_unknown_incidents_are_per_document_and_sha_stamped(tmp_path: Path, monkeypatch) -> None:
    blob = _blob(tmp_path, SHA)
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    summary = {
        "stage": "extract",
        "counts": {"unknown": 3, "extracted": 2},
        "outcomes": [
            {
                "snapshot_id": 31,
                "document_id": 41,
                "sha256": SHA,
                "outcome": "extracted",
                "claims": 1,
                "rejected": 0,
                "unknown": 2,
            },
            {
                "snapshot_id": 32,
                "document_id": 42,
                "outcome": "extracted",
                "claims": 0,
                "rejected": 0,
                "unknown": 1,
            },
        ],
    }
    _write_summary(tmp_path, summary)

    stats = compute_run_stats(
        tmp_path, document_context={32: {"snapshot_sha256": SHA2, "document_id": 42}}
    )

    assert stats["unknown"]["count"] == 3
    records = stats["unknown"]["records"]
    assert [(r["snapshot_id"], r["unknown"]) for r in records] == [(31, 2), (32, 1)]
    assert sum(r["unknown"] for r in records) == stats["unknown"]["count"]

    incidents = [i for i in stats["incidents"] if i["kind"] == "unknown"]
    assert len(incidents) == 2
    assert sum(i["count"] for i in incidents) == 3
    by_snapshot = {i["snapshot_id"]: i for i in incidents}
    assert by_snapshot[31]["artifact_refs"]["snapshot_sha256"] == SHA
    assert by_snapshot[31]["artifact_refs"]["snapshot_bytes_path"] == str(blob)
    assert by_snapshot[32]["artifact_refs"]["snapshot_sha256"] == SHA2


def test_qs_stage_rejected_claims_section_present_with_same_counts(
    tmp_path: Path,
) -> None:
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
                        "model_output": {"quote": "8500.00"},
                    }
                ],
            }
        ],
    }
    _write_summary(tmp_path, summary)

    stats = compute_run_stats(tmp_path)

    assert stats["schema_version"] == 7
    section = stats["stage_rejected_claims"]
    assert section["count"] == 1
    assert section["by_reason"] == {"unparseable_unit": 1}
    # Same counts under the pre-v7 alias: nothing was lost in the rename,
    # and the section is labelled apart from verification_rejected.
    assert stats["rejected_claims"] == section
    assert stats["findings"]["stage_rejected_claims"] is True
    assert "stage_rejected_claims" in stats["field_semantics"]
    assert "verification_rejected" in stats["field_semantics"]["stage_rejected_claims"]
