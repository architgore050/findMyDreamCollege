"""Extract phase-3 Fix 4: reporting stamps.

Refused-doc and unknown incidents stamp the snapshot sha (outcome stamp or
the document-context DB join) instead of ``no_snapshot_sha256``; the QS
extract-stage rejection section is named ``stage_rejected_claims``
(distinct from ``verification_rejected``) with the same counts as the
pre-v7 ``rejected_claims`` alias. Offline fakes only.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from fmd.orchestrate.extract import _unknown_breakdown, _unknown_count
from fmd.orchestrate.ledger import RunSummary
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


# ------------------------------------------------- Fix 4 (extract phase-3 #3)
#
# Explicit chunk zeros, an honest UNKNOWN total that includes
# parse-rejected fields (with a decomposition that sums to it), and one
# sha-stamped incident per verifier-rejected claim in the run window.


def test_unknown_breakdown_includes_rejected_outcomes_and_sums_to_total() -> None:
    result = SimpleNamespace(
        outcomes=[
            SimpleNamespace(outcome="resolved"),
            SimpleNamespace(outcome="abstained"),
            SimpleNamespace(outcome="ambiguous"),
            SimpleNamespace(outcome="unresolved"),
            SimpleNamespace(outcome="rejected"),
            SimpleNamespace(outcome="rejected_guard:exam_state_token_missing"),
        ]
    )

    breakdown = _unknown_breakdown(result)

    assert breakdown == {
        "abstained": 1,
        "ambiguous": 1,
        "unresolved": 1,
        "rejected_outcome": 2,
    }
    assert _unknown_count(result) == 5
    assert sum(breakdown.values()) == _unknown_count(result)


def test_qs_unknown_by_outcome_decomposes_the_total(tmp_path: Path) -> None:
    summary = {
        "stage": "extract",
        "counts": {"unknown": 5, "extracted": 1},
        "outcomes": [
            {
                "snapshot_id": 41,
                "document_id": 51,
                "sha256": SHA,
                "outcome": "extracted",
                "claims": 2,
                "rejected": 2,
                "unknown": 5,
                "unknown_by_outcome": {
                    "abstained": 1,
                    "ambiguous": 1,
                    "unresolved": 1,
                    "rejected_outcome": 2,
                },
            }
        ],
    }
    _write_summary(tmp_path, summary)

    stats = compute_run_stats(tmp_path)

    assert stats["unknown"]["count"] == 5
    by_outcome = stats["unknown"]["by_outcome"]
    assert by_outcome == {
        "abstained": 1,
        "ambiguous": 1,
        "unresolved": 1,
        "rejected_outcome": 2,
    }
    assert sum(by_outcome.values()) == stats["unknown"]["count"]
    assert stats["unknown"]["records"][0]["unknown_by_outcome"]["rejected_outcome"] == 2
    assert "rejected" in stats["field_semantics"]["unknown"]


def test_extract_summary_emits_explicit_chunk_zeros() -> None:
    summary = RunSummary(run_id="r1", stage="extract", started_at=datetime.now(UTC))
    counts = summary.as_dict()["counts"]
    assert counts["chunk_windows"] == 0
    assert counts["chunked_documents"] == 0

    batched = RunSummary(run_id="r2", stage="extract_batched", started_at=datetime.now(UTC))
    assert batched.as_dict()["counts"]["chunk_windows"] == 0

    other = RunSummary(run_id="r3", stage="crawl", started_at=datetime.now(UTC))
    assert "chunk_windows" not in other.as_dict()["counts"]


def test_verifier_rejected_claims_become_sha_stamped_incidents(tmp_path: Path, monkeypatch) -> None:
    blob = _blob(tmp_path, SHA)
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    summary = {
        "stage": "extract",
        "counts": {"extracted": 1, "verification_rejected": 2},
        "outcomes": [
            {
                "snapshot_id": 61,
                "document_id": 71,
                "sha256": SHA,
                "outcome": "extracted",
                "claims": 3,
                "verification_rejected": 2,
            }
        ],
    }
    _write_summary(tmp_path, summary)
    events = [
        {"event": "run.start", "run_id": "run-1", "ts": "2026-12-29T00:00:00+00:00"},
        {"event": "run.end", "run_id": "run-1", "ts": "2026-12-29T01:00:00+00:00"},
    ]
    (tmp_path / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    seen_windows: list[tuple] = []

    def fake_verifier_rejections(start, end):
        seen_windows.append((start, end))
        return [
            {
                "claim_id": 901,
                "predicate": "exam.registration_closes",
                "value": "2026-10-10",
                "quote": "10.10.2026 to 18.10.2026",
                "extraction_id": 55,
                "snapshot_id": 61,
                "document_id": 71,
                "sha256": SHA,
                "url": "https://example.invalid/exam.pdf",
                "verified_by": "scripted",
                "verified_at": "2026-12-29T00:30:00+00:00",
                "verification_notes": {
                    "verdict": "wrong_field",
                    "reason": "verifier_wrong_field_after_repair",
                    "rationale": "the quote prints the opening date",
                },
            },
            {
                "claim_id": 902,
                "predicate": "exam.state",
                "value": "Maharashtra",
                "quote": "State Common Entrance Test Cell",
                "extraction_id": 55,
                "snapshot_id": 61,
                "document_id": 71,
                "sha256": SHA,
                "url": "https://example.invalid/exam.pdf",
                "verified_by": "scripted",
                "verified_at": "2026-12-29T00:31:00+00:00",
                "verification_notes": {"verdict": "absent", "reason": "verifier_absent"},
            },
        ]

    stats = compute_run_stats(
        tmp_path, run_id="run-1", db_verifier_rejections=fake_verifier_rejections
    )

    # The lookup is scoped to the run window read from the event stream.
    assert len(seen_windows) == 1
    start, end = seen_windows[0]
    assert start <= end

    incidents = [i for i in stats["incidents"] if i["kind"] == "verifier_rejected"]
    assert len(incidents) == 2
    by_claim = {i["claim_id"]: i for i in incidents}
    first = by_claim[901]
    assert first["stage"] == "verify"
    assert first["reason"] == "verifier_wrong_field_after_repair"
    assert first["rationale"] == "the quote prints the opening date"
    assert first["artifact_refs"]["snapshot_sha256"] == SHA
    assert first["artifact_refs"]["snapshot_bytes_path"] == str(blob)
    assert by_claim[902]["reason"] == "verifier_absent"
    assert stats["findings"]["verification_rejected"] is True


def test_verifier_rejected_incident_carries_document_id_from_context_join(
    tmp_path: Path,
) -> None:
    """The record itself carries no document_id (the DB join stamps it,
    but a summary-derived record may omit it): the incident builder
    resolves it from the snapshot/document context join instead of
    writing null."""
    summary = {
        "stage": "extract",
        "counts": {"extracted": 1, "verification_rejected": 1},
        "outcomes": [
            {
                "snapshot_id": 61,
                "document_id": 71,
                "sha256": SHA,
                "outcome": "extracted",
                "claims": 1,
                "verification_rejected": 1,
            }
        ],
    }
    _write_summary(tmp_path, summary)
    events = [
        {"event": "run.start", "run_id": "run-1", "ts": "2026-12-29T00:00:00+00:00"},
        {"event": "run.end", "run_id": "run-1", "ts": "2026-12-29T01:00:00+00:00"},
    ]
    (tmp_path / "events.ndjson").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    def fake_verifier_rejections(start, end):
        return [
            {
                "claim_id": 903,
                "predicate": "exam.registration_opens",
                "value": "2026-10-10",
                "quote": "10.10.2026",
                "extraction_id": 55,
                "snapshot_id": 61,
                # No document_id on the record: the join must supply it.
                "sha256": SHA,
                "url": "https://example.invalid/exam.pdf",
                "verified_by": "scripted",
                "verified_at": "2026-12-29T00:30:00+00:00",
                "verification_notes": {"verdict": "absent", "reason": "verifier_absent"},
            }
        ]

    stats = compute_run_stats(
        tmp_path,
        run_id="run-1",
        document_context={61: {"document_id": 71, "sha256": SHA}},
        db_verifier_rejections=fake_verifier_rejections,
    )

    incidents = [i for i in stats["incidents"] if i["kind"] == "verifier_rejected"]
    assert len(incidents) == 1
    assert incidents[0]["claim_id"] == 903
    assert incidents[0]["document_id"] == 71
    assert incidents[0]["snapshot_id"] == 61


def test_verifier_rejections_need_a_run_window(tmp_path: Path) -> None:
    """No event timestamps → no honest window → the lookup is never called
    and no verifier incident is fabricated from the whole claims table."""
    summary = {
        "stage": "extract",
        "counts": {"extracted": 1},
        "outcomes": [{"snapshot_id": 61, "document_id": 71, "outcome": "extracted"}],
    }
    _write_summary(tmp_path, summary)
    calls: list[tuple] = []

    def fake_verifier_rejections(start, end):
        calls.append((start, end))
        return [{"claim_id": 1}]

    stats = compute_run_stats(tmp_path, db_verifier_rejections=fake_verifier_rejections)

    assert calls == []
    assert not [i for i in stats["incidents"] if i["kind"] == "verifier_rejected"]
