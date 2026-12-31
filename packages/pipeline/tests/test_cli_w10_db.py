"""W10 CLI commands against a real (throw-away) schema: ``fmd acquire`` and
``fmd extract --batched/--from-cache/--no-acquire`` exit codes and summaries.

Skipped loudly without DATABASE_URL (same contract as test_cli.py).
"""

from __future__ import annotations

import json
import uuid

import psycopg
import pytest
from test_cli import CONFIG_DIR, _dsn_with_schema  # noqa: F401

from fmd.cli import main
from fmd.db import Database, run_migrations


@pytest.fixture
def cli_empty_database(pg_url):
    """A migrated, row-free schema (same contract as test_cli.empty_database).

    Defined here rather than imported: pytest registers an imported fixture
    under its source name, so the alias would never resolve — and ruff
    (rightly) flags parameter shadowing of an imported name.
    """
    schema = "test_cli_w10_" + uuid.uuid4().hex[:10]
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


@pytest.fixture
def snapshot_root(tmp_path, monkeypatch):
    """A throw-away snapshot root (FMD_SNAPSHOT_DIR) for the run under test."""
    root = tmp_path / "snapshots"
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(root))
    return root


def _snapshot_with_document(database, snapshot_root) -> str:
    """One planned evidence snapshot with stored bytes; returns its sha256."""
    from test_w10_support import PDF_BYTES

    from fmd.db.repositories import (
        DocumentsRepo,
        DocumentUpsert,
        EntitiesRepo,
        EntityCreate,
        SnapshotCreate,
        SnapshotsRepo,
    )
    from fmd.store import SnapshotStore

    store = SnapshotStore(snapshot_root)
    digest = store.put(PDF_BYTES)
    entity = EntitiesRepo(database).create(
        EntityCreate(kind="institution", canonical_name="CLI Test Institute", country="IN")
    )
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url="https://college.ac.in/report.pdf",
            domain="college.ac.in",
            kind="report",
            source_id="fixture",
            extraction_family="placement_report",
            entity_id=entity.id,
            plan_state="linked",
            role="evidence",
        )
    )
    SnapshotsRepo(database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="application/pdf",
        )
    )
    return digest


def test_cli_acquire_dry_run_on_empty_schema(cli_empty_database, capsys, snapshot_root) -> None:
    argv = [
        "--database-url",
        _dsn_with_schema(cli_empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "acquire",
        "--dry-run",
        "--limit",
        "5",
    ]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["stage"] == "acquire"
    assert summary["dry_run"] is True
    assert summary["ok"] is True
    assert summary["counts"]["selected"] == 0


def test_cli_acquire_phase_b_child_writes_its_summary(
    cli_empty_database, capsys, snapshot_root, tmp_path
) -> None:
    """The Phase-B child entry point: one summary file, no ledger row, no server.

    This is the exact argv shape the batched extract's conversion child runs
    (``acquire --no-phased --device cuda --phase-b --limit N --summary-json``):
    it resolves deferrals and exits so its CUDA context dies before the
    parent restarts the text model.
    """
    summary_path = tmp_path / "child-summary.json"
    argv = [
        "--database-url",
        _dsn_with_schema(cli_empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "acquire",
        "--no-phased",
        "--device",
        "cuda",
        "--phase-b",
        "--limit",
        "5",
        "--summary-json",
        str(summary_path),
    ]
    assert main(argv) == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "extract"
    assert summary["ok"] is True
    assert summary["counts"].get("plan.deferred", 0) == 0
    assert capsys.readouterr().out == ""  # the summary file is the only output


def test_cli_acquire_phase_b_refuses_acquire_scope(
    cli_empty_database, capsys, snapshot_root
) -> None:
    """--pages/--snapshot-ids scope an acquisition; --phase-b must not ignore them."""
    argv = [
        "--database-url",
        _dsn_with_schema(cli_empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "acquire",
        "--phase-b",
        "--pages",
        "5",
    ]
    with pytest.raises(SystemExit, match="do not apply"):
        main(argv)


def test_cli_extract_dry_run_on_empty_schema(cli_empty_database, capsys, snapshot_root) -> None:
    argv = [
        "--database-url",
        _dsn_with_schema(cli_empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "extract",
        "--dry-run",
        "--limit",
        "5",
    ]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["stage"] == "extract"
    assert summary["dry_run"] is True
    assert summary["ok"] is True


def test_cli_extract_batched_dry_run_prints_cycle_plan(
    cli_empty_database, capsys, monkeypatch, snapshot_root
) -> None:
    """The batched dry run plans cycles with an unreachable model URL and
    writes nothing (exit 0)."""
    monkeypatch.setenv("FMD_LOCAL_LLM_URL", "http://127.0.0.1:9/v1")
    argv = [
        "--database-url",
        _dsn_with_schema(cli_empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "extract",
        "--batched",
        "--dry-run",
        "--limit",
        "5",
        "--batch-pages",
        "100",
    ]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    # Phase-B child / batched extract summaries emit the canonical stage id
    # "extract" (config/pipeline.yaml:215, BatchedRunner, logs_manager);
    # "extract_batched" is no longer emitted as a stage id (W2-C fixback 7).
    assert summary["stage"] == "extract"
    assert summary["dry_run"] is True
    assert summary["ok"] is True
    assert summary["metadata"]["batch_pages"] == 100
    assert summary["metadata"]["server_control"] == "scripted"


def test_cli_extract_from_cache_with_no_cache_defers(
    cli_empty_database, capsys, snapshot_root
) -> None:
    """--from-cache with a queued snapshot but nothing cached: the missing
    parse is a deferral to acquire (retry row, exit 0), never a silent clean
    pass and never a failed stage."""
    _snapshot_with_document(cli_empty_database, snapshot_root)
    argv = [
        "--database-url",
        _dsn_with_schema(cli_empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "extract",
        "--from-cache",
        "--limit",
        "5",
    ]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["metadata"]["mode"] == "from_cache"
    assert summary["counts"]["missing_parse_cache"] == 1
    assert summary["counts"]["deferred"] == 1
    assert summary["ok"] is True


def test_cli_extract_batched_from_cache_with_no_cache_defers(
    cli_empty_database, capsys, snapshot_root
) -> None:
    """``--batched --from-cache`` with a queued but uncached snapshot: the
    flags are honoured (no Docling) and the document is deferred (retry row,
    exit 0) — never a silent clean pass, never a stage failure (P0b G-BATCH)."""
    _snapshot_with_document(cli_empty_database, snapshot_root)
    argv = [
        "--database-url",
        _dsn_with_schema(cli_empty_database),
        "--config-dir",
        str(CONFIG_DIR),
        "extract",
        "--batched",
        "--from-cache",
        "--limit",
        "5",
        "--batch-pages",
        "100",
    ]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["metadata"]["mode"] == "from_cache"
    assert summary["counts"]["missing_parse_cache"] == 1
    assert summary["counts"]["deferred"] == 1
    assert summary["counts"].get("converted", 0) == 0
    assert summary["ok"] is True
