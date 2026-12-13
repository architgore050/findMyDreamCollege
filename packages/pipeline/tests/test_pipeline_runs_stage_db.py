"""pipeline_runs stage CHECK constraint vs the Pydantic Literal (doc 21).

The offline tests parse the stage migrations (``0013`` and every later widening
such as ``0021``) and compare the final allowed stage set to
``PipelineRunCreate.stage`` so the SQL and the model can never drift apart. The
DB test (skipped without ``DATABASE_URL``) proves the live constraint accepts
every stage the platform records, including ``gapfill``.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from fmd.db.migrations import discover_migrations
from fmd.db.repositories import PipelineRunCreate

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS = REPO_ROOT / "db" / "migrations"
#: Every migration that (re)defines the stage set, in application order. The
#: last one wins: later migrations only widen the constraint.
STAGE_MIGRATIONS = (
    "0013_pipeline_runs_full_stage_set",
    "0021_gapfill_pipeline_stage",
)

#: The full set of stages the platform can record in the run ledger: every
#: stage in ``config/pipeline.yaml`` plus the worker / ingest / batched stages.
EXPECTED_STAGES = {
    "crawl",
    "acquire",
    "extract",
    "verify",
    "score",
    "programmes",
    "coverage",
    "golden",
    "failures",
    "metrics",
    "worker",
    "ingest",
    "extract_batched",
    "gapfill",
}


def _literal_stages() -> set[str]:
    annotation = PipelineRunCreate.model_fields["stage"].annotation
    return {str(value) for value in get_args(annotation)}


def _migration_stage_set() -> set[str]:
    final: set[str] | None = None
    for name in STAGE_MIGRATIONS:
        path = MIGRATIONS / f"{name}.sql"
        text = path.read_text(encoding="utf-8")
        match = re.search(r"CHECK\s*\(\s*stage\s+IN\s*\((.*?)\)\s*\)", text, re.DOTALL)
        assert match is not None, f"no `stage IN (...)` CHECK found in {path.name}"
        final = set(re.findall(r"'([^']+)'", match.group(1)))
    assert final is not None
    return final


def test_stage_migration_is_discovered() -> None:
    versions = [migration.version for migration in discover_migrations(MIGRATIONS)]
    for name in STAGE_MIGRATIONS:
        assert name in versions


def test_stage_migration_matches_pydantic_literal() -> None:
    """The SQL constraint and the Pydantic Literal allow exactly the same set."""
    assert _migration_stage_set() == _literal_stages()


def test_stage_set_is_the_full_platform_set() -> None:
    assert _literal_stages() == EXPECTED_STAGES
    assert _migration_stage_set() == EXPECTED_STAGES


def test_pipeline_runs_constraint_accepts_every_stage(pg_database: Any) -> None:
    """A live insert of each stage must satisfy the CHECK constraint."""
    stages = sorted(_migration_stage_set())
    assert stages == sorted(EXPECTED_STAGES)
    now = datetime.now(UTC)
    with pg_database.connection() as conn:
        for index, stage in enumerate(stages):
            conn.execute(
                "INSERT INTO pipeline_runs (run_id, stage, started_at, status) "
                "VALUES (%s, %s, %s, %s)",
                (f"stage-check-{index:02d}", stage, now, "succeeded"),
            )
        rows = conn.execute(
            "SELECT stage FROM pipeline_runs WHERE run_id LIKE 'stage-check-%' ORDER BY stage"
        ).fetchall()
    assert {row["stage"] for row in rows} == set(stages)


def test_pipeline_runs_constraint_rejects_unknown_stage(pg_database: Any) -> None:
    """An unknown stage is still rejected (the constraint is a closed set)."""
    import psycopg

    with pg_database.connection() as conn:
        try:
            conn.execute(
                "INSERT INTO pipeline_runs (run_id, stage, started_at, status) "
                "VALUES (%s, %s, %s, %s)",
                ("stage-check-bogus", "not_a_stage", datetime.now(UTC), "succeeded"),
            )
        except psycopg.errors.CheckViolation:
            return
    raise AssertionError("an unknown stage should violate pipeline_runs_stage_check")
