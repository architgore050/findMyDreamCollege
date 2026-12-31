from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest

from fmd.cli import main
from fmd.db import Database, run_migrations
from fmd.eval.golden import DEFAULT_GOLDEN_DIR
from fmd.eval.run import (
    apply_gate,
    fetch_published_claim_rows,
    published_scan_failures,
    run_evaluation,
    scan_published_provenance,
    verification_gate_failures,
)


def test_full_offline_eval_run_is_deterministic() -> None:
    # Requirement assertions, not fixture-count pins (ARCH-09): exact counts
    # (entries==5, measured==1, total==4, ...) only rewarded shrinking the
    # golden set to whatever the code happened to produce. What must hold
    # for ANY golden set: the run is deterministic, it measures at least
    # one verified row, provenance is non-vacuous and fully resolved, the
    # gate passes on that evidence, and interval coverage is either
    # measured or explicitly not_measured — never a silent pass.
    first = run_evaluation(DEFAULT_GOLDEN_DIR)
    second = run_evaluation(DEFAULT_GOLDEN_DIR)

    assert first.report == second.report
    report = first.report
    golden = report["golden"]
    assert golden["measured_entries"] >= 1
    assert golden["entries"] >= golden["measured_entries"]
    assert golden["verified_rows"] >= 1

    extraction = report["extraction"]
    assert extraction["evaluated"] >= 1
    assert extraction["precision"] is not None
    assert extraction["recall"] is not None
    assert extraction["f1"] is not None
    assert extraction["unverified_excluded"] == golden["unverified_rows"]

    provenance = report["provenance"]
    assert provenance["total"] >= 1, "zero measured claims must fail, not pass vacuously"
    assert provenance["vacuous"] is False
    assert provenance["resolved"] == provenance["total"]
    assert provenance["coverage"] == 1.0
    assert report["gates"]["provenance_coverage"]["passed"] is True
    assert report["ok"] is True
    assert first.ok is True
    assert first.failures == []

    intervals = report["interval_coverage"]
    assert intervals["status"] in {"measured", "not_measured"}
    assert intervals["measurable"] is (intervals["n"] > 0)
    assert (intervals["coverage"] is None) is (intervals["n"] == 0)


def test_zero_measured_claims_fail_the_eval_gate(tmp_path: Path) -> None:
    # ARCH-09 acceptance (empty corpus): a golden set with no measured
    # extraction entry produces zero published claims — the gate must
    # fail (non-vacuously) and the CLI must exit non-zero.
    golden_dir = tmp_path / "golden"
    golden_dir.mkdir()
    (golden_dir / "zero.yaml").write_text(
        "schema_version: 1\n"
        "id: zero-measured-entry\n"
        "institution: Example University\n"
        "programme: B.Sc. MLT\n"
        "source_url: https://example.edu/fees.pdf\n"
        "retrieved_at: '2026-01-01'\n"
        "expected:\n"
        "  fee.tuition:\n"
        "    value: 100\n"
        "    unit: INR\n"
        "    quote: 'fee 100'\n"
        "    status: verified\n"
        "    expectation: value\n",
        encoding="utf-8",
    )
    outcome = run_evaluation(golden_dir)
    assert outcome.report["golden"]["measured_entries"] == 0
    assert outcome.report["provenance"]["total"] == 0
    assert outcome.report["provenance"]["vacuous"] is True
    assert outcome.report["provenance"]["coverage"] is None
    assert outcome.report["gates"]["provenance_coverage"]["passed"] is False
    assert outcome.report["ok"] is False
    assert outcome.ok is False
    assert outcome.failures

    assert main(["eval", "--golden", str(golden_dir)]) == 1


def test_provenance_gate_controls_exit_code(tmp_path: Path, capsys) -> None:
    report_path = tmp_path / "eval.json"
    argv = [
        "eval",
        "--golden",
        str(DEFAULT_GOLDEN_DIR),
        "--report-out",
        str(report_path),
    ]
    assert main(argv) == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["gates"]["provenance_coverage"]["passed"] is True

    assert main([*argv, "--fail-under", "1.01"]) == 1
    captured = capsys.readouterr()
    assert "below --fail-under" in captured.err
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["ok"] is False


def test_provenance_gate_failure_exits_nonzero(monkeypatch, tmp_path: Path) -> None:
    import fmd.eval as eval_package
    from fmd.eval.run import EvalOutcome

    report = {
        "extraction": {},
        "provenance": {"coverage": 0.5, "resolved": 1, "total": 2},
        "golden": {"entries": 1, "verified_rows": 2, "unverified_rows": 0},
        "interval_coverage": {"n": 0, "coverage": None},
        "gates": {},
    }
    monkeypatch.setattr(
        eval_package, "run_evaluation", lambda *args, **kwargs: EvalOutcome(report=report)
    )
    assert main(["eval", "--golden", str(tmp_path)]) == 1


def test_baseline_report_produces_drift_block(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps({"extraction": {"f1": 0.5}, "canaries": {}, "versions": {}}),
        encoding="utf-8",
    )
    outcome = run_evaluation(DEFAULT_GOLDEN_DIR, baseline_path=baseline_path)
    assert outcome.report["drift"] is not None
    assert outcome.report["drift"]["metric_changes"]


def test_gate_reports_failure_for_low_coverage() -> None:
    report = {"provenance": {"coverage": 0.5}}
    failures = apply_gate(report, 1.0)
    assert failures
    assert report["gates"]["provenance_coverage"]["passed"] is False


def test_apply_gate_fails_when_total_is_missing() -> None:
    # Legacy bypass: coverage=1.0 with no measured total measured nothing.
    report = {"provenance": {"coverage": 1.0}}
    failures = apply_gate(report, 1.0)
    assert failures and "vacuous" in failures[0]
    assert report["gates"]["provenance_coverage"]["passed"] is False


def test_eval_outcome_ok_derives_from_report_and_failures() -> None:
    from fmd.eval.run import EvalOutcome

    assert EvalOutcome(report={"ok": True}).ok is True
    assert EvalOutcome(report={"ok": False}).ok is False
    # Failures omitted must never default to True against an ok-less report.
    assert EvalOutcome(report={}).ok is False
    assert EvalOutcome(report={"ok": True}, failures=["boom"]).ok is False


def test_apply_gate_fails_on_vacuous_provenance() -> None:
    # ARCH-09: zero measured claims fails even when a legacy report carries
    # a vacuous coverage of 1.0.
    for provenance in (
        {"coverage": None, "total": 0, "vacuous": True},
        {"coverage": 1.0, "total": 0, "vacuous": True},
        {"coverage": 1.0, "total": 0},
    ):
        report = {"provenance": provenance}
        failures = apply_gate(report, 1.0)
        assert failures and "vacuous" in failures[0]
        assert report["gates"]["provenance_coverage"]["passed"] is False


_SCAN_TEXT = "Eligible students: 120. Students placed: 96."


def _join_row(**overrides):  # type: ignore[no-untyped-def]
    """One fabricated row with the REAL join columns (claims.value_json etc.)."""
    start = _SCAN_TEXT.index("Eligible students: 120")
    row = {
        "claim_id": 1,
        "predicate": "placement.eligible_count",
        "value_json": 120,
        "unit": "count",
        "qualifier_json": {},
        "quote": "Eligible students: 120",
        "char_start": start,
        "char_end": start + len("Eligible students: 120"),
        "method": "extracted",
        "extraction_text": _SCAN_TEXT,
        "url": "https://example.edu/placement.pdf",
        "fetched_at": "2026-01-01T00:00:00Z",
        "snapshot_sha256": "a" * 64,
    }
    row.update(overrides)
    return row


def test_prediction_from_claim_reads_canonical_quantile_interval() -> None:
    # Through _prediction_from_claim: a claim qualifier carrying the canonical
    # QuantileEstimate.as_dict() shape {lo, hi} yields Prediction bounds.
    from types import SimpleNamespace

    from fmd.eval.run import _prediction_from_claim
    from fmd.score.quantiles import QuantileEstimate

    estimate = QuantileEstimate(q25=400000.0, lo=350000.0, hi=450000.0, n=10, method="test")
    claim = SimpleNamespace(
        predicate="placement.median_salary",
        value=420000,
        unit="INR",
        quote="Median salary INR 420000",
        char_start=0,
        char_end=24,
        method="extracted",
        qualifier={"interval": estimate.as_dict()},
    )

    prediction = _prediction_from_claim(claim)

    assert prediction.interval_lo == 350000.0
    assert prediction.interval_hi == 450000.0


def test_scan_published_provenance_clean_join_row_passes() -> None:
    report = scan_published_provenance([_join_row()])
    assert report.total == 1 and report.resolved == 1
    assert report.coverage == 1.0 and report.gate_failed(1.0) is False
    assert published_scan_failures(report) == []


def test_scan_published_provenance_broken_span_fails() -> None:
    report = scan_published_provenance([_join_row(char_start=0, char_end=4)])
    assert report.resolved == 0 and report.gate_failed(1.0) is True
    assert report.unresolved[0]["reason"] == "span_does_not_resolve"
    assert published_scan_failures(report)


def test_scan_published_provenance_missing_snapshot_chain_fails() -> None:
    report = scan_published_provenance([_join_row(url=None, fetched_at=None, snapshot_sha256=None)])
    assert report.resolved == 0 and report.gate_failed(1.0) is True
    assert report.unresolved[0]["reason"] == "missing_source_url"
    assert published_scan_failures(report)


def test_scan_published_provenance_empty_is_vacuous_fail() -> None:
    report = scan_published_provenance([])
    assert report.vacuous is True and report.gate_failed(1.0) is True
    assert published_scan_failures(report)


class _FakeCursor:
    def __init__(self, rows) -> None:  # type: ignore[no-untyped-def]
        self._rows = rows

    def fetchall(self):  # type: ignore[no-untyped-def]
        return list(self._rows)


class _FakeConnection:
    def __init__(self, rows) -> None:  # type: ignore[no-untyped-def]
        self._rows = rows
        self.sql = ""

    def execute(self, sql: str) -> _FakeCursor:
        self.sql = sql
        return _FakeCursor(self._rows)


def test_fetch_published_claim_rows_runs_the_real_join() -> None:
    connection = _FakeConnection([_join_row()])

    rows = fetch_published_claim_rows(connection)

    assert rows == [_join_row()]
    for fragment in (
        "FROM claims c",
        "JOIN extractions e ON e.id = c.extraction_id",
        "JOIN snapshots s ON s.id = e.snapshot_id",
        "JOIN documents d ON d.id = s.document_id",
        "c.verification_status = 'supported'",
        "c.superseded_by IS NULL",
        "c.retired_at IS NULL",
        "c.value_json",
        "e.text AS extraction_text",
        "s.sha256 AS snapshot_sha256",
    ):
        assert fragment in connection.sql


def _install_fake_database(monkeypatch, rows) -> None:  # type: ignore[no-untyped-def]
    """Stand in for fmd.db.connection.Database returning fabricated join rows."""
    import contextlib

    import fmd.db.connection as connection_module

    class FakeDatabase:
        def __init__(self, url=None) -> None:
            self._connection = _FakeConnection(rows)

        @contextlib.contextmanager
        def connection(self):  # type: ignore[no-untyped-def]
            yield self._connection

        def close(self) -> None:
            return None

    monkeypatch.setattr(connection_module, "Database", FakeDatabase)


def test_cli_published_scan_clean_exits_zero(monkeypatch, capsys) -> None:
    _install_fake_database(monkeypatch, [_join_row()])
    assert main(["eval", "--published-scan"]) == 0
    out = capsys.readouterr().out
    assert "1/1" in out


def test_cli_published_scan_broken_span_exits_one(monkeypatch, capsys) -> None:
    _install_fake_database(monkeypatch, [_join_row(char_start=0, char_end=4)])
    assert main(["eval", "--published-scan"]) == 1
    captured = capsys.readouterr()
    assert "unresolved" in captured.out
    assert "FAIL" in captured.err


def test_cli_published_scan_empty_exits_one(monkeypatch) -> None:
    _install_fake_database(monkeypatch, [])
    assert main(["eval", "--published-scan"]) == 1


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema so append-only test claims never pollute shared state."""
    schema = "test_evalscan_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=3)
    run_migrations(database)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


def test_published_scan_against_real_database(isolated_database: Any) -> None:
    """DB-backed: empty -> vacuous fail; clean row -> pass; broken -> fail."""
    from psycopg.types.json import Jsonb

    quote = "Eligible students: 120"
    start = _SCAN_TEXT.index(quote)
    own_claim_ids: set[int] = set()

    def scan():  # type: ignore[no-untyped-def]
        rows = [
            row
            for row in fetch_published_claim_rows(isolated_database)
            if row["claim_id"] in own_claim_ids
        ]
        report = scan_published_provenance(rows)
        return report, published_scan_failures(report)

    # Claims are append-only (0038): no table DELETEs. Scope the scan to this
    # test's own claim ids in the shared session schema.
    report, failures = scan()
    assert report.vacuous is True and failures  # empty DB fails, never vacuous-pass

    with isolated_database.connection() as conn:
        document_id = conn.execute(
            "INSERT INTO documents (url, domain) VALUES (%s, %s) RETURNING id",
            ("https://example.edu/placement.pdf", "example.edu"),
        ).fetchone()["id"]
        snapshot_id = conn.execute(
            "INSERT INTO snapshots (document_id, sha256, bytes_path) VALUES (%s, %s, %s) "
            "RETURNING id",
            (document_id, "a" * 64, "snapshots/a.pdf"),
        ).fetchone()["id"]
        extraction_id = conn.execute(
            "INSERT INTO extractions (snapshot_id, tool, text) VALUES (%s, %s, %s) RETURNING id",
            (snapshot_id, "test-tool", _SCAN_TEXT),
        ).fetchone()["id"]
        entity_id = conn.execute(
            "INSERT INTO entities (kind, canonical_name) VALUES (%s, %s) RETURNING id",
            ("institution", "Example University"),
        ).fetchone()["id"]
        clean_id = conn.execute(
            "INSERT INTO claims (extraction_id, entity_id, predicate, value_json, unit, "
            "qualifier_json, quote, char_start, char_end, method, verification_status) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                extraction_id,
                entity_id,
                "placement.eligible_count",
                Jsonb(120),
                "count",
                Jsonb({}),
                quote,
                start,
                start + len(quote),
                "extracted",
                "supported",
            ),
        ).fetchone()["id"]
        own_claim_ids.add(clean_id)

    report, failures = scan()
    assert report.total == 1 and report.resolved == 1 and failures == []

    # A broken span must be a new claim (append-only), never an in-place UPDATE.
    with isolated_database.connection() as conn:
        broken_id = conn.execute(
            "INSERT INTO claims (extraction_id, entity_id, predicate, value_json, unit, "
            "qualifier_json, quote, char_start, char_end, method, verification_status) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, 0, 4, %s, %s) RETURNING id",
            (
                extraction_id,
                entity_id,
                "placement.eligible_count",
                Jsonb(120),
                "count",
                Jsonb({}),
                quote,
                "extracted",
                "supported",
            ),
        ).fetchone()["id"]
        own_claim_ids.add(broken_id)

    report, failures = scan()
    assert report.total == 2 and report.resolved == 1 and failures
    assert [u["reason"] for u in report.unresolved] == ["span_does_not_resolve"]
    assert report.unresolved[0]["quote"] == quote


def test_run_evaluation_interval_coverage_is_explicitly_not_measured_when_absent() -> None:
    # CR-71: replayed claims carry no intervals, so coverage is UNKNOWN —
    # explicitly not_measured, not a silent pass and not a hardcoded result.
    outcome = run_evaluation(DEFAULT_GOLDEN_DIR)
    intervals = outcome.report["interval_coverage"]
    assert intervals["n"] == 0
    assert intervals["coverage"] is None
    assert intervals["measurable"] is False
    assert intervals["status"] == "not_measured"


def test_run_evaluation_require_snapshot_fails_replayed_claims() -> None:
    # Fixture replay claims carry no snapshot chain, so requiring one fails
    # the gate honestly instead of passing silently (plumbing check).
    outcome = run_evaluation(DEFAULT_GOLDEN_DIR, require_snapshot=True)
    assert outcome.report["provenance"]["require_snapshot"] is True
    assert outcome.report["gates"]["provenance_coverage"]["passed"] is False
    assert outcome.report["ok"] is False
    assert outcome.ok is False
    assert outcome.failures


def test_verification_gate_failures() -> None:
    # CR-08: the verify-fixtures stream gates on its own result.
    perfect = {
        "total": 9,
        "verified_rate": 1.0,
        "fabrication_caught": 7,
        "fabricated_total": 7,
        "correct_rejected": 0,
        "false_accepts": 0,
        "unverified": 0,
        "error": None,
        "budget_exhausted": False,
    }
    assert verification_gate_failures(perfect) == []
    assert verification_gate_failures({**perfect, "total": 0})
    assert any(
        "correct claim" in failure
        for failure in verification_gate_failures({**perfect, "correct_rejected": 1})
    )
    assert any(
        "caught 3/7" in failure
        for failure in verification_gate_failures({**perfect, "fabrication_caught": 3})
    )
    assert any(
        "false-accepted" in failure
        for failure in verification_gate_failures({**perfect, "false_accepts": 1})
    )
    assert any(
        "unverified" in failure
        for failure in verification_gate_failures({**perfect, "unverified": 2})
    )


def test_verify_fixtures_failure_exits_nonzero_despite_provenance_pass(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    import fmd.verify.casefile as casefile_module

    def fake_evaluate(directory, registry):  # type: ignore[no-untyped-def]
        return {
            "total": 9,
            "verified_rate": 1.0,
            "fabrication_caught": 7,
            "fabricated_total": 7,
            "correct_rejected": 1,
            "false_accepts": 0,
            "unverified": 0,
            "error": None,
            "budget_exhausted": False,
        }

    monkeypatch.setattr(casefile_module, "evaluate_fixture_dir", fake_evaluate)
    report_path = tmp_path / "eval.json"
    code = main(
        [
            "eval",
            "--golden",
            str(DEFAULT_GOLDEN_DIR),
            "--verify-fixtures",
            str(tmp_path),
            "--report-out",
            str(report_path),
        ]
    )
    assert code == 1
    assert "correct claim" in capsys.readouterr().err
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["gates"]["verification_fixtures"]["passed"] is False
    assert payload["gates"]["provenance_coverage"]["passed"] is True


def test_eval_without_golden_is_still_a_stub(capsys) -> None:
    assert main(["eval"]) == 2
    captured = capsys.readouterr()
    assert "not implemented (WS-F," in captured.err
