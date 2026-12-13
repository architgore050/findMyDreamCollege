"""Migration preflight for run entrypoints.

A run against a database whose schema is behind the code fails late and
cryptically: a missing table at plan time (``retry_state`` -> UndefinedTable) or
a stage-check rejection of a stage the database does not know yet. This module
compares the code's migration set with ``schema_migrations`` before any work
starts and halts with the exact drift (invariant 11: fail fast, visibly).

``FMD_MIGRATION_PREFLIGHT`` selects the behaviour: ``fail`` (default) raises,
``warn`` prints the same message and lets the run continue. It is an
operational escape hatch for debugging, never a silent fallback.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

from fmd.db.connection import Database
from fmd.db.migrations import MigrationError, MigrationStatus, migration_status

MODE_ENV = "FMD_MIGRATION_PREFLIGHT"
MODES = ("fail", "warn")


class MigrationDriftError(MigrationError):
    """The database schema is not the schema this checkout expects."""


def preflight_mode(env: Mapping[str, str] | None = None) -> str:
    """Resolve ``fail``|``warn`` from the environment (default ``fail``)."""
    source = os.environ if env is None else env
    value = source.get(MODE_ENV, "fail").strip().lower()
    if value not in MODES:
        raise MigrationDriftError(f"{MODE_ENV} must be one of {', '.join(MODES)}; got {value!r}")
    return value


def ensure_schema_current(
    database: Database,
    mode: str | None = None,
    migrations_dir: str | Path | None = None,
) -> MigrationStatus:
    """Read-only preflight: raise (or warn) when the DB migration set drifts.

    ``mode`` overrides the environment; it is never silently ignored when
    invalid.
    """
    resolved = preflight_mode() if mode is None else mode.strip().lower()
    if resolved not in MODES:
        raise MigrationDriftError(f"migration preflight mode must be one of {', '.join(MODES)}")
    status = migration_status(database, migrations_dir)
    if status.ok:
        return status
    message = status.describe()
    if resolved == "warn":
        print(f"fmd preflight: WARNING: {message}", file=sys.stderr, flush=True)
        return status
    raise MigrationDriftError(message)
