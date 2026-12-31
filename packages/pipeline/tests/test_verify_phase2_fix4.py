"""Verify-phase2 Fix 4: audit-trail preservation, QS verify mapping, progress.

Measured defects (drained13): 0/829 swept claims kept their
``swept_from_*`` audit keys after re-verification (wholesale notes
overwrite); a verify-only run's QS read claims=0 with 196 null-id
duplicate documents and verified_rate=null despite 227 verified; and a
13-minute verify run emitted no claim-count progress.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.logs_manager import compute_run_stats
from fmd.orchestrate.pipeline_progress import parse_progress_line
from fmd.verify.policy import VerifyPolicy
from fmd.verify.runner import record_summary, verify_pending
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView, VerificationDecision, VerificationRun
from fmd.verify.verifier import Verifier

KEY_RE = re.compile(r'"key":\s*"([^"]+)"')
TEXT = "Intake 20 seats are sanctioned for this programme here"


class _SupportedRouter:
    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": "supported", "reason": "window prints the intake"}
                    for key in keys
                ]
            }
        )


def _policy(**overrides: Any) -> VerifyPolicy:
    base: dict[str, Any] = {"window_chars": 1200, "bundle_fields": 8, "max_claims_per_run": 500}
    base.update(overrides)
    return VerifyPolicy(**base)


# ------------------------------------------------------- swept-notes survival


class _ClaimsWithPriorNotes:
    """Fake claims repo: prior notes carry the sweep audit trail."""

    def __init__(self) -> None:
        self.prior_notes = {
            "verdict": "supported",
            "reason": "old supported verdict",
            "policy_version": "v5",
            "prompt_version": "verify@v9",
            "swept_from_policy_version": "v5",
            "swept_from_status": "supported",
            "swept_from_verdict": "supported",
            "swept_from_reason": "old supported verdict",
            "swept_from_prompt_version": "verify@v9",
            "swept_at": "2026-12-01T00:00:00Z",
        }
        self.writes: list[tuple[int, Any]] = []

    def get(self, claim_id: int) -> Any:
        return SimpleNamespace(id=claim_id, verification_notes=dict(self.prior_notes))

    def record_verification(self, claim_id: int, verification: Any) -> None:
        self.writes.append((claim_id, verification))


def test_swept_notes_survive_reverdict_in_persist() -> None:
    claims = _ClaimsWithPriorNotes()
    verifier = Verifier(_SupportedRouter(), claims=claims, policy=_policy(policy_version="v8"))
    view = ClaimView(
        key="k1",
        predicate="seats.intake",
        quote="Intake 20",
        char_start=0,
        char_end=9,
        claim_id=1,
        value=20,
    )

    run = verifier.verify_claims([view], text=TEXT)

    assert run.decisions[0].status == "supported"
    notes = claims.writes[0][1].notes
    # Sweep audit keys survive the re-verdict merge...
    assert notes["swept_from_policy_version"] == "v5"
    assert notes["swept_from_status"] == "supported"
    assert notes["swept_from_verdict"] == "supported"
    assert notes["swept_from_reason"] == "old supported verdict"
    assert notes["swept_from_prompt_version"] == "verify@v9"
    assert notes["swept_at"] == "2026-12-01T00:00:00Z"
    # ...beside the NEW verdict's own keys (never the prior verdict).
    assert notes["verdict"] == "supported"
    assert notes["policy_version"] == "v8"
    assert notes["prompt_version"] == "verify@v11"


def test_swept_notes_survive_in_repository_and_sweep_stamps_audit(pg_url: str) -> None:
    """Own throwaway schema (the sweep is deliberately global over live
    rows, so the shared session schema's leftovers would pollute the
    reset count — same isolation pattern as test_verify_fix5's sweep DB
    test)."""
    import uuid

    import psycopg

    from fmd.db import Database, run_migrations

    schema = "test_" + uuid.uuid4().hex[:12]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=4)
    run_migrations(database)
    try:
        _swept_preservation_scenario(database)
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _swept_preservation_scenario(pg_database: Any) -> None:
    from fmd.db.repositories import (
        ClaimCreate,
        ClaimsRepo,
        ClaimVerification,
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
        EntityCreate(kind="institution", canonical_name="Sweep Preserve Fixture Institute")
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(
            url="https://sweep-preserve.example.ac.in/r", domain="sweep-preserve.example.ac.in"
        )
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="2" * 64,
            bytes_path="/tmp/does-not-need-to-exist",
            content_type="text/plain",
        )
    )
    extraction = ExtractionsRepo(pg_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            text="Placement rate: 80% ............",
            model="fixture-model",
        )
    )
    claims = ClaimsRepo(pg_database)
    claim = claims.create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity.id,
            predicate="placement.rate",
            value=0.8,
            unit="ratio",
            quote="Placement rate: 80%",
            char_start=0,
            char_end=20,
        )
    )
    claims.record_verification(
        claim.id,
        ClaimVerification(
            status="supported",
            verified_by="seed-verifier",
            notes={
                "verdict": "supported",
                "reason": "seeded support",
                "policy_version": "v5",
                "prompt_version": "verify@v9",
            },
        ),
    )

    assert claims.reset_stale_verifications("v8") == 1
    swept = claims.get(claim.id)
    assert swept is not None and swept.verification_status == "unverified"
    assert swept.verification_notes["swept_from_policy_version"] == "v5"
    assert swept.verification_notes["swept_from_status"] == "supported"
    assert swept.verification_notes["swept_from_verdict"] == "supported"
    assert swept.verification_notes["swept_from_reason"] == "seeded support"
    assert swept.verification_notes["swept_from_prompt_version"] == "verify@v9"
    assert swept.verification_notes["swept_at"]

    claims.record_verification(
        claim.id,
        ClaimVerification(
            status="supported",
            verified_by="phase2-verifier",
            notes={
                "verdict": "supported",
                "reason": "window prints it",
                "policy_version": "v8",
                "prompt_version": "verify@v10",
            },
        ),
    )
    after = claims.get(claim.id)
    assert after is not None
    notes = after.verification_notes
    assert notes["policy_version"] == "v8"
    assert notes["swept_from_policy_version"] == "v5"
    assert notes["swept_from_verdict"] == "supported"
    assert notes["swept_at"] == swept.verification_notes["swept_at"]


# ------------------------------------------------------------------ QS mapping


def _write_verify_run(run_dir: Path, summary: dict[str, Any]) -> Path:
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "01-verify.stdout.log").write_text(json.dumps(summary), encoding="utf-8")
    return run_dir


def _verify_summary(outcomes: list[dict[str, Any]], counts: dict[str, int]) -> dict[str, Any]:
    return {
        "run_id": "verify-only-run",
        "stage": "verify",
        "started_at": "2026-12-01T00:00:00+00:00",
        "finished_at": "2026-12-01T00:05:00+00:00",
        "duration_ms": 300_000,
        "dry_run": False,
        "ok": True,
        "counts": counts,
        "failures": [],
        "outcomes": outcomes,
        "metadata": {},
    }


def test_qs_verify_only_run_groups_claims_by_snapshot(tmp_path: Path) -> None:
    """New-shaped outcomes (runner-stamped linkage): documents are the
    distinct snapshots, claims sum per document, verified_rate computes."""
    outcomes = [
        {
            "outcome": "supported",
            "status": "supported",
            "claim_id": 1,
            "extraction_id": 11,
            "snapshot_id": 101,
            "document_id": 201,
            "claims": 1,
            "verified": 1,
            "unverified": 0,
            "verification_rejected": 0,
        },
        {
            "outcome": "rejected",
            "status": "rejected",
            "claim_id": 2,
            "extraction_id": 11,
            "snapshot_id": 101,
            "document_id": 201,
            "claims": 1,
            "verified": 0,
            "unverified": 0,
            "verification_rejected": 1,
            "reason": "verifier_absent",
        },
        {
            "outcome": "unverified",
            "status": "unverified",
            "claim_id": 3,
            "extraction_id": 12,
            "snapshot_id": 102,
            "document_id": 202,
            "claims": 1,
            "verified": 0,
            "unverified": 1,
            "verification_rejected": 0,
        },
    ]
    counts = {"considered": 3, "verified": 1, "verification_rejected": 1, "unverified": 1}
    run_dir = _write_verify_run(tmp_path, _verify_summary(outcomes, counts))

    context = compute_run_stats(run_dir)["context_failures"]

    assert context["document_count"] == 2
    by_snapshot = {d["snapshot_id"]: d for d in context["documents"]}
    assert by_snapshot[101]["claims"] == 2
    assert by_snapshot[101]["verified"] == 1
    assert by_snapshot[101]["verification_rejected"] == 1
    assert by_snapshot[102]["claims"] == 1
    assert by_snapshot[102]["unverified"] == 1
    totals = context["totals"]
    assert totals["claims"] == 3
    assert totals["verified"] == 1
    assert totals["verified_rate"] == round(1 / 3, 3)


def test_qs_verify_only_legacy_outcomes_fold_into_one_aggregate(tmp_path: Path) -> None:
    """Legacy shape (rejected-only outcomes, no ids — the drained13 QS):
    ONE aggregate document from the summary counts, never 196 phantoms;
    verified_rate = 227/829 per its definition."""
    outcomes = [
        {"claim_id": i, "status": "rejected", "verdict": "absent", "reason": "verifier_absent"}
        for i in range(1, 197)
    ]
    counts = {
        "considered": 829,
        "verified": 227,
        "verification_rejected": 196,
        "unverified": 406,
    }
    run_dir = _write_verify_run(tmp_path, _verify_summary(outcomes, counts))

    context = compute_run_stats(run_dir)["context_failures"]

    assert context["document_count"] == 1
    document = context["documents"][0]
    assert document["snapshot_id"] is None and document["document_id"] is None
    assert document["claims"] == 829
    assert document["verified"] == 227
    assert document["verification_rejected"] == 196
    assert document["unverified"] == 406
    assert context["totals"]["verified_rate"] == round(227 / 829, 3)


def test_record_summary_outcomes_carry_linkage_and_increments() -> None:
    summary = RunSummary(run_id="verify-run", stage="verify", started_at=utcnow())
    run = VerificationRun(
        decisions=[
            VerificationDecision(
                key="claim-1",
                claim_id=1,
                status="supported",
                reason="ok",
                extraction_id=11,
                snapshot_id=101,
                document_id=201,
            ),
            VerificationDecision(
                key="claim-2",
                claim_id=2,
                status="rejected",
                reason="verifier_absent",
                extraction_id=11,
                snapshot_id=101,
                document_id=201,
            ),
        ]
    )

    record_summary(summary, run)

    assert summary.counts["considered"] == 2
    assert summary.counts["verified"] == 1
    assert len(summary.outcomes) == 2
    first, second = summary.outcomes
    assert first["snapshot_id"] == 101 and first["document_id"] == 201
    assert first["extraction_id"] == 11
    assert first["claims"] == 1 and first["verified"] == 1
    assert second["verification_rejected"] == 1 and second["verified"] == 0


# ------------------------------------------------------------------ progress


class _PendingClaims:
    def __init__(self, rows: list[SimpleNamespace]) -> None:
        self.rows = rows
        self.writes: list[tuple[int, Any]] = []

    def list_unverified(self, limit: int = 500) -> list[Any]:
        return [r for r in self.rows if r.verification_status == "unverified"]

    def record_verification(self, claim_id: int, verification: Any) -> None:
        self.writes.append((claim_id, verification))
        for row in self.rows:
            if row.id == claim_id:
                row.verification_status = verification.status


class _Extractions:
    def get(self, extraction_id: int) -> Any:
        return SimpleNamespace(text=TEXT, snapshot_id=101, document_id=201)


def test_progress_lines_emitted_at_configured_cadence(capsys, caplog) -> None:
    rows = [
        SimpleNamespace(
            id=i,
            extraction_id=11,
            predicate="seats.intake",
            quote=TEXT,
            char_start=0,
            char_end=len(TEXT),
            value=20,
            qualifier={},
            verification_status="unverified",
        )
        for i in range(1, 6)
    ]
    claims = _PendingClaims(rows)
    verifier = Verifier(_SupportedRouter(), claims=claims, policy=_policy(progress_every_claims=50))

    with caplog.at_level(logging.INFO, logger="fmd.verify.runner"):
        run = verify_pending(
            claims=claims, extractions=_Extractions(), verifier=verifier, progress_every=2
        )

    assert run.counts()["supported"] == 5
    # Linkage stamped on every decision for the QS mapping above.
    assert all(d.snapshot_id == 101 and d.document_id == 201 for d in run.decisions)
    assert all(d.extraction_id == 11 for d in run.decisions)

    progress_logs = [r for r in caplog.records if "verify progress" in r.getMessage()]
    assert len(progress_logs) == 2  # at 2 and 4 decided claims, not 5

    parsed = [
        parse_progress_line(line)
        for line in capsys.readouterr().out.splitlines()
        if parse_progress_line(line) is not None
    ]
    assert [p.counts["considered"] for p in parsed] == [2, 4]
    assert parsed[-1].counts["verified"] == 4


def test_progress_disabled_at_zero_cadence(capsys, caplog) -> None:
    rows = [
        SimpleNamespace(
            id=1,
            extraction_id=11,
            predicate="seats.intake",
            quote=TEXT,
            char_start=0,
            char_end=len(TEXT),
            value=20,
            qualifier={},
            verification_status="unverified",
        )
    ]
    claims = _PendingClaims(rows)
    verifier = Verifier(_SupportedRouter(), claims=claims, policy=_policy())

    with caplog.at_level(logging.INFO, logger="fmd.verify.runner"):
        verify_pending(
            claims=claims, extractions=_Extractions(), verifier=verifier, progress_every=0
        )

    assert not [r for r in caplog.records if "verify progress" in r.getMessage()]
    assert capsys.readouterr().out.strip() == ""
