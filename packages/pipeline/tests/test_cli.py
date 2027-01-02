from __future__ import annotations

import json
import uuid
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest

from fmd.cli import main
from fmd.db import Database, run_migrations

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


@pytest.fixture
def empty_database(pg_url: str):
    """A migrated, row-free schema so "empty DB" cannot inherit sibling-test rows."""
    schema = "test_cli_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=2)
    run_migrations(database)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


def test_unimplemented_commands_exit_non_zero(capsys) -> None:
    expected = {
        "eval": "WS-F",
    }
    for command, workstream in expected.items():
        assert main([command]) == 2
        captured = capsys.readouterr()
        assert f"not implemented ({workstream}," in captured.err
        assert "see brief §" in captured.err


def _dsn_with_schema(database) -> str:
    """Point the CLI at the fixture's throw-away schema via a conninfo option."""
    option = quote(f"-c search_path={database.search_path}")
    separator = "&" if "?" in database.url else "?"
    return f"{database.url}{separator}options={option}"


def test_score_dry_run_on_empty_database(empty_database, capsys) -> None:
    # The pg_url fixture skips loudly when DATABASE_URL is unset or unreachable.
    argv = [
        "--database-url",
        _dsn_with_schema(empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "score",
        "--dry-run",
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "fmd score: would write 0" in out
    assert "programmes 0" in out


def test_llm_doctor_reports_resolution(capsys) -> None:
    assert main(["--config-dir", str(CONFIG_DIR), "llm", "doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    profiles = {row["profile"]: row for row in payload["profiles"]}
    assert profiles["bulk_extract"]["usable"] is True
    assert profiles["bulk_extract"]["model"] == "gemma-4-26b-a4b-gguf"
    assert "key_present" in profiles["bulk_extract"]
    assert payload["budgets"]["hard_stop"] is True
    assert payload["required_ok"] is True
    # Only the env-var name is published, never a key value.
    assert '"api_key":' not in json.dumps(payload)
    assert "secret" not in json.dumps(payload).lower()


def test_llm_doctor_table_never_prints_key_values(capsys) -> None:
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("FMD_API_LLM_KEY", "sk-must-not-appear")
    try:
        assert main(["--config-dir", str(CONFIG_DIR), "llm", "doctor"]) == 0
    finally:
        monkeypatch.undo()
    out = capsys.readouterr().out
    assert "model profiles in" in out
    assert "BASE_URL" in out and "MODEL" in out
    assert "key_present" not in out
    assert "sk-must-not-appear" not in out
    assert "hard_stop=True" in out


def test_llm_doctor_exits_non_zero_when_required_profile_is_unusable(capsys, monkeypatch) -> None:
    monkeypatch.setenv("FMD_EXTRACT_MODEL", "")
    assert main(["--config-dir", str(CONFIG_DIR), "llm", "doctor"]) == 1
    out = capsys.readouterr().out
    assert "FMD_EXTRACT_MODEL is empty" in out


def test_dead_llm_ping_aliases_are_removed() -> None:
    """CR-24: `fmd llm-ping` and `fmd llm ping` are dead aliases."""

    for argv in (
        ["--config-dir", str(CONFIG_DIR), "llm-ping", "--json"],
        ["--config-dir", str(CONFIG_DIR), "llm", "ping", "--json"],
    ):
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2


def test_device_choices_pin_cuda_only() -> None:
    """CR-24/73: help and choices never promise cpu/auto where code rejects."""

    from fmd.cli import _build_parser

    parser = _build_parser()
    for command in ("acquire", "extract"):
        action = next(
            action
            for action in parser._subparsers._group_actions[0].choices[command]._actions
            if action.option_strings == ["--device"]
        )
        assert action.choices == ["cuda"]
        assert "cpu" not in (action.help or "")
        assert "auto" not in (action.help or "")


def test_eval_with_verify_fixtures_surfaces_verification_metrics(capsys) -> None:
    repo_root = CONFIG_DIR.parent
    argv = [
        "--config-dir",
        str(CONFIG_DIR),
        "eval",
        "--golden",
        str(repo_root / "data" / "golden"),
        "--verify-fixtures",
        str(Path(__file__).parent / "fixtures" / "verify" / "fabrication_v1"),
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "verification: verified_rate 1.0" in out
    assert "fabrication_caught 7/7" in out
    assert "correct_rejected 0" in out
    # The provenance gate is unchanged by the verification block.
    assert "gate provenance>=1.0: PASS" in out


def test_extract_run_dir_defaults_to_the_summary_json_parent(tmp_path, monkeypatch) -> None:
    """`extract` accepts the same standalone-capture flags as `acquire`."""
    from fmd.cli import _build_parser, _standalone_run_dir

    monkeypatch.delenv("FMD_ACQUIRE_CHILD", raising=False)
    parser = _build_parser()

    explicit = parser.parse_args(
        ["--config-dir", str(CONFIG_DIR), "extract", "--batched", "--run-dir", str(tmp_path)]
    )
    assert _standalone_run_dir(explicit) == tmp_path

    from_summary = parser.parse_args(
        [
            "--config-dir",
            str(CONFIG_DIR),
            "extract",
            "--summary-json",
            str(tmp_path / "summary.json"),
        ]
    )
    assert _standalone_run_dir(from_summary) == tmp_path

    neither = parser.parse_args(["--config-dir", str(CONFIG_DIR), "extract"])
    assert _standalone_run_dir(neither) is None


def test_gapfill_failures_are_named_on_stderr(capsys, monkeypatch) -> None:
    """A failed gapfill stage never leaves an empty log: every failure is printed."""
    import argparse

    from fmd.orchestrate.ledger import RunSummary, utcnow

    summary = RunSummary(run_id="run", stage="gapfill", started_at=utcnow())
    summary.fail("gapfill", "ServerControlError: no GGUF weights", code="gapfill.server")
    summary.finish()

    class FakeOrchestrator:
        def gapfill(self, **kwargs):
            return summary

    class FakeDatabase:
        def close(self) -> None:
            pass

    monkeypatch.setattr("fmd.cli._orchestrator", lambda args: (FakeOrchestrator(), FakeDatabase()))
    from fmd.cli import _cmd_gapfill

    code = _cmd_gapfill(
        argparse.Namespace(limit=None, run_dir=None, dry_run=False, summary_json=None)
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "fmd gapfill: gapfill.server: ServerControlError: no GGUF weights" in captured.err
    assert '"stage":"gapfill"' in captured.out


def test_programmes_materialise_records_a_server_start_failure(capsys, monkeypatch) -> None:
    """A server that cannot start is recorded and named, never an empty log."""
    import argparse
    from types import SimpleNamespace

    from fmd.orchestrate.gpu_phases import ServerControlError

    class FakeDatabase:
        def close(self) -> None:
            pass

    registry = SimpleNamespace(
        programmes=SimpleNamespace(classifier=SimpleNamespace(purpose="programme_equivalence")),
        models=SimpleNamespace(profiles={}),
    )
    monkeypatch.setattr("fmd.cli.load_registry", lambda config_dir: registry)
    monkeypatch.setattr("fmd.cli._database", lambda args: FakeDatabase())
    monkeypatch.setattr("fmd.cli._programme_router", lambda reg, db: object())

    def explode(*args, **kwargs):
        raise ServerControlError("server script start exited 1: no GGUF weights")

    monkeypatch.setattr("fmd.ingest.materialise.materialise_from_database", explode)
    from fmd.cli import _cmd_programmes_materialise

    code = _cmd_programmes_materialise(
        argparse.Namespace(
            config_dir=CONFIG_DIR, dry_run=False, no_classifier=False, force=False, json=False
        )
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "fmd programmes materialise: programmes.server: ServerControlError" in captured.err
    assert "no GGUF weights" in captured.err
    summary = json.loads(captured.out.strip().splitlines()[-1])
    assert summary["ok"] is False
    assert summary["failures"][0]["stage"] == "programmes.server"
    assert "no GGUF weights" in summary["failures"][0]["reason"]


def test_verify_records_a_server_start_failure(capsys, monkeypatch) -> None:
    """The verify stage records the real start error and names it on stderr."""
    import argparse

    from fmd.config import load_registry
    from fmd.orchestrate.gpu_phases import ServerControlError

    registry = load_registry(CONFIG_DIR, env={})

    class FakeDatabase:
        def close(self) -> None:
            pass

    monkeypatch.setattr("fmd.cli.load_registry", lambda config_dir: registry)
    monkeypatch.setattr("fmd.cli._database", lambda args: FakeDatabase())
    monkeypatch.setattr("fmd.db.repositories.ClaimsRepo", lambda database: object())
    monkeypatch.setattr("fmd.db.repositories.ExtractionsRepo", lambda database: object())
    monkeypatch.setattr(
        "fmd.extract.pipeline.build_router",
        lambda models, mock=False, fixtures_dir=None, sink=None: object(),
    )
    monkeypatch.setattr("fmd.verify.Verifier", lambda **kwargs: object())

    def explode(**kwargs):
        raise ServerControlError("server script start exited 1: no GGUF weights")

    monkeypatch.setattr("fmd.verify.runner.verify_pending", explode)
    from fmd.cli import _cmd_verify

    code = _cmd_verify(argparse.Namespace(config_dir=CONFIG_DIR, mock=True, fixtures=None, limit=5))

    captured = capsys.readouterr()
    assert code == 1
    assert "fmd verify: verify.server: ServerControlError" in captured.err
    assert "no GGUF weights" in captured.err
    summary = json.loads(captured.out.strip().splitlines()[-1])
    assert summary["ok"] is False
    assert summary["failures"][0]["stage"] == "verify.server"
    assert "no GGUF weights" in summary["failures"][0]["reason"]


def test_verify_cli_default_drains_a_600_claim_backlog_and_reports_remaining(
    capsys, monkeypatch, empty_database
) -> None:
    """Without --limit the CLI drains to the verify policy cap and prints remaining."""
    import re

    from fmd.cli import _build_parser, _cmd_verify
    from fmd.config import load_registry
    from fmd.db.repositories import (
        ClaimCreate,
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
    from fmd.verify.policy import VerifyPolicy

    args = _build_parser().parse_args(["verify", "--mock"])
    assert args.limit is None
    policy = VerifyPolicy.load(load_registry(CONFIG_DIR, env={}).models)
    assert policy is not None
    assert policy.max_claims_per_run >= 10_000

    entity = EntitiesRepo(empty_database).create(
        EntityCreate(kind="institution", canonical_name="Verify CLI Backlog Institute")
    )
    document = DocumentsRepo(empty_database).upsert(
        DocumentUpsert(
            url="https://cli-backlog.example.ac.in/fees", domain="cli-backlog.example.ac.in"
        )
    )
    snapshot = SnapshotsRepo(empty_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256="0" * 64,
            bytes_path="/tmp/does-not-need-to-exist",
            content_type="text/plain",
        )
    )
    text = "Tuition fee 85000"
    extraction = ExtractionsRepo(empty_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            text=text,
            model="fixture-model",
            prompt_version="curriculum@v11",
        )
    )
    claims = ClaimsRepo(empty_database)
    for index in range(600):
        claims.create(
            ClaimCreate(
                extraction_id=extraction.id,
                entity_id=entity.id,
                predicate=f"backlog.field_{index}",
                value=index,
                quote=text,
                char_start=0,
                char_end=len(text),
            )
        )
    assert claims.count_unverified() == 600

    class _AllSupportedRouter:
        def call(self, purpose, schema, system, user, input_ref):
            keys = re.findall(r'"key":\s*"([^"]+)"', user)
            return schema.model_validate(
                {
                    "judgements": [
                        {"key": key, "verdict": "supported", "reason": "scripted"} for key in keys
                    ]
                }
            )

    monkeypatch.setattr("fmd.cli._database", lambda _args: empty_database)
    monkeypatch.setattr(
        "fmd.extract.pipeline.build_router", lambda *_a, **_kw: _AllSupportedRouter()
    )

    code = _cmd_verify(args)
    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["counts"]["considered"] == 600
    assert summary["counts"]["verified"] == 600
    assert summary["counts"]["unverified"] == 0
    assert summary["counts"]["remaining"] == 0
    assert summary["metadata"]["verifier"]["remaining"] == 0
