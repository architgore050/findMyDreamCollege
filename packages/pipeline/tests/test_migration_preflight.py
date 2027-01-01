"""Migration drift check, run preflight and sync targets.

The shared database being behind the code used to fail late and cryptically
(``retry_state`` UndefinedTable at plan time, a stage-check rejection of
``gapfill``), and a stale checkout ran old code. These tests pin the fail-fast
messages and the read-only behaviour of ``fmd migrate --check``.

Offline tests run without a database; the Postgres tests are skipped cleanly
when ``DATABASE_URL`` is unset or unreachable (``pg_url``). No network, no
model calls.
"""

from __future__ import annotations

import subprocess
import uuid
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest

from fmd.cli import main
from fmd.db import Database, discover_migrations, run_migrations
from fmd.db.migrations import (
    LEGACY_NUMERIC_COLLISIONS,
    Migration,
    MigrationError,
    MigrationStatus,
    compare_migrations,
)
from fmd.db.preflight import (
    MODE_ENV,
    MigrationDriftError,
    ensure_schema_current,
    preflight_mode,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _migration(version: str, checksum: str = "a" * 64) -> Migration:
    return Migration(version=version, path=Path(f"{version}.sql"), checksum=checksum)


def test_compare_migrations_reports_missing_modified_and_unknown() -> None:
    status = compare_migrations(
        [_migration("0001_init"), _migration("0002_next", "b" * 64), _migration("0003_later")],
        {"0001_init": "a" * 64, "0002_next": "c" * 64, "0004_from_the_future": "d" * 64},
    )
    assert not status.ok
    assert status.missing == ("0003_later",)
    assert status.modified == ("0002_next",)
    assert status.unknown_to_code == ("0004_from_the_future",)


def test_compare_migrations_ok_when_sets_match() -> None:
    status = compare_migrations([_migration("0001_init")], {"0001_init": "a" * 64})
    assert status.ok
    assert status.discovered == ("0001_init",)


def test_duplicate_numeric_prefix_is_rejected_by_discovery_and_preflight(
    tmp_path: Path,
) -> None:
    """CR-58: collision detection keys on the number, not the full stem."""

    (tmp_path / "0099_first.sql").write_text("SELECT 1;\n", encoding="utf-8")
    (tmp_path / "0099_second.sql").write_text("SELECT 1;\n", encoding="utf-8")
    with pytest.raises(MigrationError, match="duplicate migration number '0099'"):
        discover_migrations(tmp_path)
    with pytest.raises(MigrationError, match="duplicate migration number '0099'"):
        compare_migrations(
            [_migration("0099_first"), _migration("0099_second")],
            {"0099_first": "a" * 64},
        )


def test_legacy_0017_collision_is_grandfathered_and_0019_is_a_noop() -> None:
    """The two applied 0017 files stay; renaming one would break preflight."""

    assert frozenset({("0017_aishe_join_index", "0017_frontier_document_role")}) == (
        LEGACY_NUMERIC_COLLISIONS
    )
    migrations = discover_migrations(REPO_ROOT / "db" / "migrations")
    assert [m.version for m in migrations if m.version.startswith("0017_")] == [
        "0017_aishe_join_index",
        "0017_frontier_document_role",
    ]
    index_0001 = (REPO_ROOT / "db" / "migrations" / "0001_init.sql").read_text(encoding="utf-8")
    index_0019 = (REPO_ROOT / "db" / "migrations" / "0019_snapshot_sha_index.sql").read_text(
        encoding="utf-8"
    )
    assert "CREATE INDEX IF NOT EXISTS snapshots_sha256_idx" in index_0001
    assert "CREATE INDEX IF NOT EXISTS snapshots_sha256_idx" in index_0019


def test_describe_names_the_fix_for_each_drift() -> None:
    missing = MigrationStatus(
        discovered=("0001_init",),
        missing=("0001_init",),
        modified=(),
        unknown_to_code=(),
    )
    assert "run: fmd migrate" in missing.describe()
    ahead = MigrationStatus(
        discovered=(),
        missing=(),
        modified=(),
        unknown_to_code=("0099_future",),
    )
    assert "run: make sync" in ahead.describe()
    assert "0099_future" in ahead.describe()


def test_preflight_mode_defaults_to_fail_and_rejects_unknown_values() -> None:
    assert preflight_mode({}) == "fail"
    assert preflight_mode({MODE_ENV: "warn"}) == "warn"
    assert preflight_mode({MODE_ENV: "FAIL"}) == "fail"
    with pytest.raises(MigrationDriftError, match="must be one of fail, warn"):
        preflight_mode({MODE_ENV: "ignore"})


def test_ensure_schema_current_fails_fast_on_drift(monkeypatch, capsys) -> None:
    drift = MigrationStatus(
        discovered=("0001_init", "0002_next"),
        missing=("0002_next",),
        modified=(),
        unknown_to_code=(),
    )
    monkeypatch.setattr("fmd.db.preflight.migration_status", lambda database, _dir=None: drift)
    with pytest.raises(MigrationDriftError) as excinfo:
        ensure_schema_current(object())
    assert "0002_next" in str(excinfo.value)
    assert "run: fmd migrate" in str(excinfo.value)
    assert capsys.readouterr().err == ""


def test_ensure_schema_current_warn_mode_reports_and_continues(monkeypatch, capsys) -> None:
    drift = MigrationStatus(
        discovered=("0001_init",),
        missing=("0001_init",),
        modified=(),
        unknown_to_code=(),
    )
    monkeypatch.setattr("fmd.db.preflight.migration_status", lambda database, _dir=None: drift)
    status = ensure_schema_current(object(), mode="warn")
    assert status is drift
    err = capsys.readouterr().err
    assert "WARNING" in err and "run: fmd migrate" in err


@pytest.mark.parametrize("target", ["sync", "sync-check"])
def test_make_sync_targets_parse(target: str) -> None:
    result = subprocess.run(
        ["make", "-n", target],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "git fetch origin" in result.stdout
    if target == "sync":
        assert "merge --ff-only origin/main" in result.stdout
    else:
        assert "rev-list --left-right --count main...origin/main" in result.stdout


# ---- Postgres-backed: the check and the preflight against real schemas ----


@pytest.fixture
def schema_url(pg_url: str):
    """An empty schema URL; yields (dsn, schema) and drops the schema after."""
    schema = "test_preflight_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    option = quote(f"-c search_path={schema}")
    separator = "&" if "?" in pg_url else "?"
    dsn = f"{pg_url}{separator}options={option}"
    try:
        yield dsn, schema
    finally:
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def migrated_schema_url(schema_url):
    dsn, schema = schema_url
    database = Database(dsn, search_path=schema, min_size=1, max_size=2)
    try:
        run_migrations(database)
    finally:
        database.close()
    return dsn, schema


def test_migrate_check_ok_on_a_migrated_schema(migrated_schema_url, capsys) -> None:
    dsn, _schema = migrated_schema_url
    assert main(["--database-url", dsn, "migrate", "--check"]) == 0
    out = capsys.readouterr().out
    assert "up to date" in out
    assert str(len(discover_migrations())) in out


def test_migrate_check_lists_missing_and_never_applies(schema_url, capsys) -> None:
    dsn, _schema = schema_url
    assert main(["--database-url", dsn, "migrate", "--check"]) == 1
    err = capsys.readouterr().err
    first = discover_migrations()[0].version
    assert first in err
    assert "run: fmd migrate" in err
    # Check mode is read-only: it did not create schema_migrations, let alone apply.
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT to_regclass('schema_migrations')").fetchone()[0] is None


def test_preflight_fails_against_an_empty_schema(schema_url) -> None:
    dsn, schema = schema_url
    database = Database(dsn, search_path=schema, min_size=1, max_size=2)
    try:
        with pytest.raises(MigrationDriftError, match="run: fmd migrate"):
            ensure_schema_current(database, mode="fail")
        status = ensure_schema_current(database, mode="warn")
        assert not status.ok
        assert status.missing
    finally:
        database.close()


def test_check_reports_a_database_ahead_of_the_checkout(migrated_schema_url, capsys) -> None:
    dsn, _schema = migrated_schema_url
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
            ("9999_from_the_future", "f" * 64),
        )
    assert main(["--database-url", dsn, "migrate", "--check"]) == 1
    err = capsys.readouterr().err
    assert "9999_from_the_future" in err
    assert "run: make sync" in err
