"""Forward-only SQL migration runner.

Migrations are ``db/migrations/NNNN_name.sql`` applied in filename order inside a
single transaction guarded by an advisory lock. Applied checksums are verified;
editing an applied migration is a hard error (AGENTS.md, schema changes).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from fmd.db.connection import Database, DatabaseError
from fmd.paths import resolve_migrations_dir

# Stable arbitrary key for pg_advisory_xact_lock.
_MIGRATION_LOCK_KEY = 0x464D4400


class MigrationError(DatabaseError):
    pass


# Historical collision (CR-58): both 0017_* files were applied under their full
# stems and are recorded in schema_migrations by stem. Renaming either one would
# break preflight on every existing database (modified/unknown migration), so the
# collision is documented in docs/product-development-cycle/05-gaps-... and
# grandfathered here. Any NEW duplicate numeric prefix is a hard error.
LEGACY_NUMERIC_COLLISIONS: frozenset[tuple[str, ...]] = frozenset(
    {("0017_aishe_join_index", "0017_frontier_document_role")}
)

_NUMBER_PREFIX = re.compile(r"^(\d+)")


def numeric_prefix(version: str) -> str:
    """The migration number a stem starts with (e.g. ``0017``)."""

    match = _NUMBER_PREFIX.match(version)
    if match is None:
        raise MigrationError(f"migration {version!r} must start with a number")
    return match.group(1)


def check_duplicate_numbers(migrations: Iterable[Migration]) -> None:
    """Reject any reused numeric prefix (except the documented legacy pair).

    Migrations are ordered and keyed by their number; two files sharing a number
    make the applied order ambiguous even when their full stems differ.
    """

    by_number: dict[str, list[str]] = {}
    for migration in migrations:
        by_number.setdefault(numeric_prefix(migration.version), []).append(migration.version)
    for number, versions in sorted(by_number.items()):
        if len(versions) > 1 and tuple(sorted(versions)) not in LEGACY_NUMERIC_COLLISIONS:
            raise MigrationError(
                f"duplicate migration number {number!r} in "
                f"{', '.join(sorted(versions))}; migrations must have unique numeric "
                "prefixes (add one new forward migration, never reuse a number)"
            )


@dataclass(frozen=True)
class Migration:
    version: str
    path: Path
    checksum: str


def discover_migrations(migrations_dir: str | Path | None = None) -> list[Migration]:
    directory = Path(migrations_dir) if migrations_dir is not None else resolve_migrations_dir()
    if not directory.is_dir():
        raise MigrationError(f"migrations directory does not exist: {directory}")
    files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix == ".sql"),
        key=lambda p: p.name,
    )
    if not files:
        raise MigrationError(f"no *.sql migrations found in {directory}")
    migrations: list[Migration] = []
    for path in files:
        if not path.name[:1].isdigit():
            raise MigrationError(
                f"migration {path.name!r} must start with a number (e.g. 0002_add_x.sql)"
            )
        migrations.append(
            Migration(
                version=path.stem,
                path=path,
                checksum=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    check_duplicate_numbers(migrations)
    return migrations


def applied_migrations(database: Database) -> dict[str, str]:
    with database.connection() as conn:
        exists = conn.execute("SELECT to_regclass('schema_migrations') AS table_name").fetchone()
        if not exists or exists["table_name"] is None:
            return {}
        rows = conn.execute(
            "SELECT version, checksum FROM schema_migrations ORDER BY version"
        ).fetchall()
    return {row["version"]: row["checksum"] for row in rows}


@dataclass(frozen=True)
class MigrationStatus:
    """Drift between the migrations on disk and the ones applied to the database.

    ``missing`` are on disk but not applied (the DB is behind the code),
    ``modified`` were applied and then edited, and ``unknown_to_code`` are
    applied but absent from this checkout (the checkout is older than the DB).
    """

    discovered: tuple[str, ...]
    missing: tuple[str, ...]
    modified: tuple[str, ...]
    unknown_to_code: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.modified or self.unknown_to_code)

    def describe(self) -> str:
        """The exact drift, with the command that fixes each case."""
        lines = ["database schema does not match this checkout's migrations:"]
        if self.missing:
            lines.append("  missing (on disk, not applied): " + ", ".join(self.missing))
            lines.append("  run: fmd migrate")
        if self.modified:
            lines.append("  modified after being applied: " + ", ".join(self.modified))
            lines.append(
                "  migrations are forward-only: add a new numbered migration instead "
                "of editing an applied one"
            )
        if self.unknown_to_code:
            lines.append("  applied but not in this checkout: " + ", ".join(self.unknown_to_code))
            lines.append("  this checkout is older than the database: run: make sync")
        return "\n".join(lines)


def compare_migrations(
    discovered: Iterable[Migration], applied: Mapping[str, str]
) -> MigrationStatus:
    """Pure drift comparison; never touches the database or the filesystem."""
    discovered = list(discovered)
    check_duplicate_numbers(discovered)
    on_disk = {migration.version: migration.checksum for migration in discovered}
    return MigrationStatus(
        discovered=tuple(sorted(on_disk)),
        missing=tuple(version for version in sorted(on_disk) if version not in applied),
        modified=tuple(
            version
            for version in sorted(on_disk)
            if version in applied and applied[version] != on_disk[version]
        ),
        unknown_to_code=tuple(version for version in sorted(applied) if version not in on_disk),
    )


def migration_status(
    database: Database, migrations_dir: str | Path | None = None
) -> MigrationStatus:
    """Compare ``db/migrations/*.sql`` with ``schema_migrations`` (read-only)."""
    return compare_migrations(discover_migrations(migrations_dir), applied_migrations(database))


def run_migrations(database: Database, migrations_dir: str | Path | None = None) -> list[str]:
    """Apply pending migrations atomically; return the versions applied now."""
    migrations = discover_migrations(migrations_dir)
    applied_now: list[str] = []

    with database.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_KEY,))
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version     text PRIMARY KEY,
                checksum    text NOT NULL,
                applied_at  timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        rows = conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
        applied = {row["version"]: row["checksum"] for row in rows}

        for migration in migrations:
            if migration.version in applied:
                if applied[migration.version] != migration.checksum:
                    raise MigrationError(
                        f"migration {migration.version} was modified after it was applied "
                        f"({migration.path}). Migrations are forward-only: add a new "
                        "numbered migration instead of editing this file."
                    )
                continue
            sql = migration.path.read_text(encoding="utf-8")
            try:
                conn.execute(sql)
            except Exception as exc:
                raise MigrationError(
                    f"migration {migration.version} failed: {exc}. The whole run was "
                    "rolled back; fix the migration and re-run."
                ) from exc
            conn.execute(
                "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                (migration.version, migration.checksum),
            )
            applied_now.append(migration.version)

    return applied_now
