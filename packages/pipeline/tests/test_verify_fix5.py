"""Verify-phase1 Fix 5 (offline + DB): re-verification sweep, repair audit
rows, and standalone pipeline_runs capture.

Sweep semantics: live claims with policy_version older than the configured
threshold (plus unstamped non-structured verdicts) reset to unverified and
drain in the same run; structured/superseded/review rows never move. The
SQL reset itself is proven by the DB test at the bottom.
"""

from __future__ import annotations

import argparse
import json
import re
from types import SimpleNamespace
from typing import Any

import pytest

from fmd.llm import LLMError
from fmd.verify.policy import VerifyPolicy, policy_version_number
from fmd.verify.runner import record_summary, verify_pending
from fmd.verify.schemas import VerdictBundle
from fmd.verify.types import ClaimView, VerificationDecision, VerificationRun
from fmd.verify.verifier import Verifier

KEY_RE = re.compile(r'"key":\s*"([^"]+)"')
TEXT = "Intake 20"


class ScriptedRouter:
    def __init__(self, verdict: str = "supported") -> None:
        self.verdict = verdict
        self.calls: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        keys = KEY_RE.findall(user)
        self.calls.append({"user": user, "keys": keys, "input_ref": input_ref})
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": self.verdict, "reason": "scripted"} for key in keys
                ]
            }
        )


def _row(claim_id: int, predicate: str = "seats.intake") -> SimpleNamespace:
    return SimpleNamespace(
        id=claim_id,
        extraction_id=5,
        predicate=predicate,
        quote=TEXT,
        char_start=0,
        char_end=len(TEXT),
        value=20,
        qualifier={},
        verification_status="supported",
    )


class FakeSweepClaims:
    """Two stale rows (reset by the sweep), one current row (untouched)."""

    def __init__(self) -> None:
        self.rows = [_row(1), _row(2), _row(3)]
        self.writes: list[tuple[int, Any]] = []
        self.reset_calls: list[str] = []

    def reset_stale_verifications(self, before_version: str) -> int:
        self.reset_calls.append(before_version)
        reset = 0
        for row in self.rows[:2]:
            row.verification_status = "unverified"
            reset += 1
        return reset

    def list_unverified(self, limit: int = 500) -> list[Any]:
        return [row for row in self.rows if row.verification_status == "unverified"]

    def record_verification(self, claim_id: int, verification: Any) -> None:
        self.writes.append((claim_id, verification))
        for row in self.rows:
            if row.id == claim_id:
                row.verification_status = verification.status


class FakeExtractions:
    def get(self, extraction_id: int) -> Any:
        return SimpleNamespace(text=TEXT)


def _policy(**overrides: Any) -> VerifyPolicy:
    base: dict[str, Any] = {
        "window_chars": 1200,
        "bundle_fields": 8,
        "max_claims_per_run": 500,
        "sweep_before_policy_version": "v7",
    }
    base.update(overrides)
    return VerifyPolicy(**base)


def test_sweep_resets_then_drains_in_one_run() -> None:
    claims = FakeSweepClaims()
    verifier = Verifier(ScriptedRouter(), claims=claims, policy=_policy())

    run = verify_pending(claims=claims, extractions=FakeExtractions(), verifier=verifier)

    assert claims.reset_calls == ["v7"]
    assert run.swept == 2
    assert run.counts()["swept"] == 2
    assert run.counts()["supported"] == 2
    assert claims.rows[2].verification_status == "supported"  # current row untouched


def test_sweep_off_by_default_never_resets() -> None:
    claims = FakeSweepClaims()
    verifier = Verifier(
        ScriptedRouter(), claims=claims, policy=_policy(sweep_before_policy_version=None)
    )

    run = verify_pending(claims=claims, extractions=FakeExtractions(), verifier=verifier)

    assert claims.reset_calls == []
    assert run.swept == 0
    assert run.decisions == []


def test_policy_version_number_parsing() -> None:
    assert policy_version_number("v7") == 7
    assert policy_version_number("2026-12-28.2") == 2
    assert policy_version_number("unstamped") is None
    with pytest.raises(ValueError):
        VerifyPolicy(sweep_before_policy_version="unstamped")


def test_record_summary_counts_swept() -> None:
    from fmd.orchestrate.ledger import RunSummary, utcnow

    summary = RunSummary(run_id="sweep-run", stage="verify", started_at=utcnow())
    run = VerificationRun(
        decisions=[VerificationDecision(key="k1", claim_id=1, status="supported", reason="ok")],
        swept=3,
    )

    record_summary(summary, run)

    assert summary.counts["verifier_swept"] == 3
    assert summary.metadata["verifier"]["swept"] == 3


# ------------------------------------------------------------ repair audit rows


class FailingRepairRouter:
    """First pass contradicts; the repair call raises; audits are recorded."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.audits: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        self.calls.append({"user": user, "input_ref": input_ref})
        if "PREVIOUS VERDICT" in user:
            raise LLMError("repair endpoint gone")
        keys = KEY_RE.findall(user)
        return VerdictBundle.model_validate(
            {
                "judgements": [
                    {"key": key, "verdict": "contradicted", "reason": "first-pass no"}
                    for key in keys
                ]
            }
        )

    def audit_failed_call(self, purpose, schema, system, user, input_ref, *, error):
        self.audits.append(
            {"purpose": purpose, "input_ref": input_ref, "error": error, "user": user}
        )


def _claim() -> ClaimView:
    return ClaimView(
        key="k1",
        predicate="seats.intake",
        quote=TEXT,
        char_start=0,
        char_end=len(TEXT),
        claim_id=1,
        value=20,
    )


def test_failed_repair_attempt_writes_an_audit_row() -> None:
    router = FailingRepairRouter()
    verifier = Verifier(router, policy=_policy(sweep_before_policy_version=None))

    run = verifier.verify_claims([_claim()], text=TEXT)

    assert run.decisions[0].status == "unverified"
    assert len(router.audits) == 1
    assert router.audits[0]["input_ref"].startswith("repair:k1:")
    assert "repair endpoint gone" in router.audits[0]["error"]


class FailingBundleRouter:
    def __init__(self) -> None:
        self.audits: list[dict[str, Any]] = []

    def call(self, purpose, schema, system, user, input_ref):
        raise LLMError("bundle endpoint gone")

    def audit_failed_call(self, purpose, schema, system, user, input_ref, *, error):
        self.audits.append({"input_ref": input_ref, "error": error})


def test_failed_bundle_attempt_writes_an_audit_row() -> None:
    router = FailingBundleRouter()
    verifier = Verifier(router, policy=_policy(sweep_before_policy_version=None))

    run = verifier.verify_claims([_claim()], text=TEXT)

    assert run.decisions[0].status == "unverified"
    assert len(router.audits) == 1
    assert "bundle endpoint gone" in router.audits[0]["error"]


def test_router_audit_failed_call_records_llm_call_row(registry) -> None:
    from fmd.llm.router import ModelRouter

    class Sink:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def record(self, call: Any) -> None:
            self.calls.append(call)

    sink = Sink()
    router = ModelRouter(registry.models, sink=sink)

    router.audit_failed_call(
        "verify", VerdictBundle, "sys", "user", "repair:k1:contradicted", error="boom"
    )

    assert len(sink.calls) == 1
    call = sink.calls[0]
    assert call.purpose == "verify"
    assert json.loads(call.raw_response) == {"error": "boom"}
    assert call.params["input_ref"] == "repair:k1:contradicted"
    assert call.tokens_in == 0 and call.cost_usd == 0.0
    assert call.cache_hit is False


# ------------------------------------------------------- standalone capture


def test_standalone_verify_writes_pipeline_runs_row(monkeypatch, registry, capsys) -> None:
    recorded: list[Any] = []
    sink_seen: list[Any] = []

    class FakeLedger:
        def __init__(self, database: Any) -> None:
            pass

        def record(self, summary: Any) -> None:
            recorded.append(summary)

    run = VerificationRun(
        decisions=[
            VerificationDecision(
                key="claim-1", claim_id=1, status="supported", reason="ok", verdict="supported"
            )
        ],
        calls=1,
    )

    class FakeDatabase:
        def close(self) -> None:
            pass

    def fake_build_router(models, mock=False, fixtures_dir=None, sink=None):
        sink_seen.append(sink)
        return object()

    class FakeClaims:
        def count_unverified(self) -> int:
            return 2

    monkeypatch.setattr("fmd.cli.load_registry", lambda config_dir: registry)
    monkeypatch.setattr("fmd.cli._database", lambda args: FakeDatabase())
    monkeypatch.setattr("fmd.db.repositories.ClaimsRepo", lambda database: FakeClaims())
    monkeypatch.setattr("fmd.db.repositories.ExtractionsRepo", lambda database: object())
    monkeypatch.setattr("fmd.extract.pipeline.build_router", fake_build_router)
    monkeypatch.setattr("fmd.verify.Verifier", lambda **kwargs: object())
    monkeypatch.setattr("fmd.verify.runner.verify_pending", lambda **kwargs: run)
    monkeypatch.setattr("fmd.orchestrate.ledger.SqlLedger", FakeLedger)

    from fmd.cli import _cmd_verify

    code = _cmd_verify(argparse.Namespace(config_dir="cfg", mock=True, fixtures=None, limit=5))

    assert code == 0
    assert len(recorded) == 1
    assert recorded[0].stage == "verify"
    assert recorded[0].counts["verified"] == 1
    assert recorded[0].counts["remaining"] == 2
    assert recorded[0].metadata["verifier"]["remaining"] == 2
    # The router was built with an audit sink: standalone calls are audited.
    from fmd.db.repositories import LLMCallsRepo

    assert isinstance(sink_seen[0], LLMCallsRepo)
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(out)["ok"] is True


# ------------------------------------------------------------------ DB sweep


def _seed_claim(claims, extraction_id, entity_id, notes, *, status="supported"):
    from fmd.db.repositories import ClaimCreate, ClaimVerification

    claim = claims.create(
        ClaimCreate(
            extraction_id=extraction_id,
            entity_id=entity_id,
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
        ClaimVerification(status=status, verified_by="seed-verifier", notes=notes),
    )
    return claim


def test_sweep_sql_resets_only_stale_live_unstructured(pg_url) -> None:
    # Own throwaway schema: the sweep is deliberately global over live
    # rows, so the shared session schema's leftovers would pollute the
    # reset count. Same isolation pattern as conftest's pg_database.
    import uuid

    import psycopg

    from fmd.db import Database, run_migrations

    schema = "test_" + uuid.uuid4().hex[:12]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=4)
    run_migrations(database)
    try:
        _run_sweep_scenario(database)
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _run_sweep_scenario(pg_database: Any) -> None:
    from fmd.db.repositories import (
        ClaimsRepo,
        DocumentsRepo,
        DocumentUpsert,
        EntitiesRepo,
        EntityCreate,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )

    entities = EntitiesRepo(pg_database)
    entity = entities.create(
        EntityCreate(kind="institution", canonical_name="Sweep Fixture Institute")
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(url="https://sweep.example.ac.in/r", domain="sweep.example.ac.in")
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="1" * 64,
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
    stale = _seed_claim(claims, extraction.id, entity.id, {"policy_version": "v5"})
    current = _seed_claim(claims, extraction.id, entity.id, {"policy_version": "v7"})
    unstamped = _seed_claim(claims, extraction.id, entity.id, {"verdict": "supported"})
    structured = _seed_claim(
        claims,
        extraction.id,
        entity.id,
        {"verifier": "structured_inventory", "structured_version": "ugc_inventory_v1"},
    )
    review = _seed_claim(
        claims,
        extraction.id,
        entity.id,
        {
            "policy_version": "v5",
            "recognition_reconcile": {"decision": "needs_review"},
        },
    )
    superseded_old = _seed_claim(claims, extraction.id, entity.id, {"policy_version": "v5"})
    successor = _seed_claim(claims, extraction.id, entity.id, {"policy_version": "v7"})
    claims.supersede(superseded_old.id, successor.id)

    reset = claims.reset_stale_verifications("v7")

    assert reset == 2
    by_id = {row.id: row for row in claims.list_for_extraction(extraction.id)}
    assert by_id[stale.id].verification_status == "unverified"
    assert by_id[stale.id].verification_notes["swept_from_policy_version"] == "v5"
    assert by_id[stale.id].verification_notes["swept_from_status"] == "supported"
    assert by_id[unstamped.id].verification_status == "unverified"
    assert by_id[unstamped.id].verification_notes["swept_from_policy_version"] == "unstamped"
    assert by_id[current.id].verification_status == "supported"
    assert by_id[structured.id].verification_status == "supported"
    assert by_id[review.id].verification_status == "supported"
    # Superseded rows are never resurrected by the sweep.
    assert by_id[superseded_old.id].verification_status == "supported"
    assert by_id[superseded_old.id].superseded_by == successor.id
    pending = {row.id for row in claims.list_unverified(limit=10_000)}
    assert {stale.id, unstamped.id} <= pending
    assert current.id not in pending and structured.id not in pending
