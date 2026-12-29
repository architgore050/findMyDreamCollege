"""`fmd programmes` CLI: materialise / list / inspect against Postgres.

Skipped cleanly without DATABASE_URL (see ``pg_database`` in conftest). The
handlers open their own database connection, so each test points the CLI at
the fixture's throw-away schema via a conninfo option (same trick as
``test_cli.py``).
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest

from fmd.cli import main
from fmd.db import (
    ClaimCreate,
    ClaimsRepo,
    CountriesRepo,
    CountrySeed,
    Database,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExamSeed,
    ExamsRepo,
    ExtractionCreate,
    ExtractionsRepo,
    SnapshotCreate,
    SnapshotsRepo,
    run_migrations,
)
from fmd.db.repositories import ClaimVerification

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"

pytestmark = pytest.mark.usefixtures("pg_url")


@pytest.fixture
def cli_database(pg_url: str):
    schema = "test_cli_prg_" + uuid.uuid4().hex[:10]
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


def _dsn(database) -> str:
    option = quote(f"-c search_path={database.search_path}")
    separator = "&" if "?" in database.url else "?"
    return f"{database.url}{separator}options={option}"


def _seed_claim(database, entity_id: int, predicate: str, value, *, unit=None, quote="q"):
    suffix = uuid.uuid4().hex[:8]
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/{suffix}.pdf",
            domain="example.ac.in",
            kind="curriculum",
            role="evidence",
        )
    )
    text = f"evidence text for {predicate} {suffix}"
    digest = hashlib.sha256(text.encode()).hexdigest()
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(document_id=document.id, sha256=digest, bytes_path=f"o/{digest}")
    )
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text, page_range="2-3")
    )
    claim = ClaimsRepo(database).create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity_id,
            predicate=predicate,
            value=value,
            unit=unit,
            quote=quote,
            char_start=0,
            char_end=len(text),
            confidence=0.9,
        )
    )
    ClaimsRepo(database).record_verification(
        claim.id, ClaimVerification(status="supported", verified_by="cli-test")
    )
    return claim


def _seed_claims_together(database, entity_id: int, rows: list[tuple[str, object, str]]):
    """Several supported claims from ONE extraction (one exam notification)."""
    suffix = uuid.uuid4().hex[:8]
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/exam-{suffix}.pdf",
            domain="example.ac.in",
            kind="exam_notification",
            role="evidence",
        )
    )
    text = f"exam notification {suffix}"
    digest = hashlib.sha256(text.encode()).hexdigest()
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(document_id=document.id, sha256=digest, bytes_path=f"o/{digest}")
    )
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text, page_range="1")
    )
    claims = []
    for predicate, value, printed in rows:
        claim = ClaimsRepo(database).create(
            ClaimCreate(
                extraction_id=extraction.id,
                entity_id=entity_id,
                predicate=predicate,
                value=value,
                quote=printed,
                char_start=0,
                char_end=len(text),
                confidence=0.9,
            )
        )
        ClaimsRepo(database).record_verification(
            claim.id, ClaimVerification(status="supported", verified_by="cli-test")
        )
        claims.append(claim)
    return claims


@pytest.fixture
def seeded(cli_database):
    entity = EntitiesRepo(cli_database).create(
        EntityCreate(
            kind="institution",
            canonical_name="Stanley College of Engineering",
            country="IN",
            state="Telangana",
        )
    )
    name_claim = _seed_claim(cli_database, entity.id, "seats.programme_name", "B.Sc. MLT")
    intake_claim = _seed_claim(
        cli_database, entity.id, "seats.intake", 20, unit="count", quote="B.Sc. MLT | 20"
    )
    total_claim = _seed_claim(
        cli_database, entity.id, "seats.total", 195, unit="count", quote="Total | 195"
    )
    return {
        "database": cli_database,
        "entity": entity,
        "name_claim": name_claim,
        "intake_claim": intake_claim,
        "total_claim": total_claim,
    }


def test_materialise_dry_run_on_empty_database(cli_database, capsys) -> None:
    argv = [
        "--database-url",
        _dsn(cli_database),
        "--config-dir",
        str(CONFIG_DIR),
        "programmes",
        "materialise",
        "--dry-run",
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "claims=0" in out
    assert "dry run: nothing written" in out


def test_materialise_writes_rows_and_rerun_is_unchanged(seeded, capsys) -> None:
    database = seeded["database"]
    base = ["--database-url", _dsn(database), "--config-dir", str(CONFIG_DIR)]

    assert main([*base, "programmes", "materialise"]) == 0
    out = capsys.readouterr().out
    assert "wrote=1 (create=1 update=0" in out
    assert "B.Sc. Medical Laboratory Technology" in out
    # The aggregate guard is visible in the output, with its reason.
    assert "[refused] seats.total claim" in out
    assert str(seeded["total_claim"].id) in out
    assert "seats_total_aggregate_not_programme_intake" in out

    assert main([*base, "programmes", "materialise"]) == 0
    out = capsys.readouterr().out
    assert "wrote=0 (create=0 update=0 unchanged=1)" in out

    assert main([*base, "programmes", "materialise", "--json"]) == 0
    import json

    payload = json.loads(capsys.readouterr().out)
    assert payload["created"] == 0 and payload["unchanged"] == 1
    assert payload["aggregates_refused"][0]["value"] == 195


def test_materialise_prints_the_pipeline_counts_line(seeded, capsys) -> None:
    """The final stdout line is the RunSummary the pipeline parses for items_out."""
    import json

    database = seeded["database"]
    base = ["--database-url", _dsn(database), "--config-dir", str(CONFIG_DIR)]

    assert main([*base, "programmes", "materialise"]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out.strip().splitlines()[-1])
    assert summary["stage"] == "programmes"
    assert summary["counts"]["programmes"] == 1
    assert summary["counts"]["written"] == 1
    assert summary["effective"] == 1

    # --json stays strict machine output: the whole stdout is one JSON document.
    assert main([*base, "programmes", "materialise", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["unchanged"] == 1


def test_materialise_projects_exam_windows_from_supported_claims(cli_database, capsys) -> None:
    """The materialisation stage fills exam_windows from verified exam claims."""
    from datetime import UTC

    CountriesRepo(cli_database).upsert(
        CountrySeed(
            code="IN",
            name="India",
            enabled=True,
            currency="INR",
            tier="v1",
            languages=["en"],
        )
    )
    ExamsRepo(cli_database).upsert(
        ExamSeed(
            id="mht_cet_pcb",
            name="MHT CET (PCB)",
            country="IN",
            scope="state",
            provider="State CET Cell, Maharashtra",
        )
    )
    entity = EntitiesRepo(cli_database).create(
        EntityCreate(
            kind="institution",
            canonical_name="Stanley College of Engineering",
            country="IN",
            state="Telangana",
        )
    )
    claims = _seed_claims_together(
        cli_database,
        entity.id,
        [
            ("exam.name", "MHT CET (PCB) 2027", "MHT CET (PCB) 2027"),
            ("exam.cycle_year", "MHT CET (PCB) 2027", "MHT CET (PCB) 2027"),
            ("exam.registration_opens", "2027-01-12", "12 January 2027"),
            ("exam.registration_closes", "2027-03-12", "12 March 2027"),
            ("exam.sitting_dates", "22 April 2027", "22 April 2027"),
        ],
    )
    closes_claim = claims[3]
    base = ["--database-url", _dsn(cli_database), "--config-dir", str(CONFIG_DIR)]

    assert main([*base, "programmes", "materialise"]) == 0
    out = capsys.readouterr().out
    assert "fmd exams materialise: claims=5 accounted=5 windows=1 wrote=1" in out

    rows = ExamsRepo(cli_database).list_windows("mht_cet_pcb")
    assert len(rows) == 1
    row = rows[0]
    assert row.cycle_year == 2027
    assert row.registration_opens.astimezone(UTC).isoformat() == ("2027-01-11T18:30:00+00:00")
    # A date-only close is the printed day at 00:00 IST.
    assert row.registration_closes.astimezone(UTC).isoformat() == ("2027-03-11T18:30:00+00:00")
    assert row.sitting_dates == ["22 April 2027"]
    assert row.source_claim_id == closes_claim.id

    # Idempotent: a rerun plans the same window and writes nothing.
    assert main([*base, "programmes", "materialise"]) == 0
    out = capsys.readouterr().out
    assert "fmd exams materialise: claims=5 accounted=5 windows=1 wrote=0" in out


def test_materialise_counts_uncatalogued_exam_skips_by_reason(cli_database, capsys) -> None:
    """A verified notification outside the catalogue is refused and counted.

    A zero window count must carry its reason on the summary line, and a
    Devanagari exam name must be reported with its normalised form instead of
    silently collapsing to an "empty" name.
    """
    import json

    CountriesRepo(cli_database).upsert(
        CountrySeed(
            code="IN",
            name="India",
            enabled=True,
            currency="INR",
            tier="v1",
            languages=["en"],
        )
    )
    ExamsRepo(cli_database).upsert(
        ExamSeed(
            id="mht_cet_pcb",
            name="MHT CET (PCB)",
            country="IN",
            scope="state",
            provider="State CET Cell, Maharashtra",
        )
    )
    entity = EntitiesRepo(cli_database).create(
        EntityCreate(
            kind="institution",
            canonical_name="Stanley College of Engineering",
            country="IN",
            state="Telangana",
        )
    )
    _seed_claims_together(
        cli_database,
        entity.id,
        [
            ("exam.name", "MHT CET (PCB) 2027", "MHT CET (PCB) 2027"),
            ("exam.cycle_year", "MHT CET (PCB) 2027", "MHT CET (PCB) 2027"),
            ("exam.registration_closes", "2027-03-12", "12 March 2027"),
        ],
    )
    hindi = "फिजियोथेरेपी पाठ्यक्रम (बी.पी.टी.) में रिक्त सीट्स"
    _seed_claims_together(
        cli_database,
        entity.id,
        [
            ("exam.name", hindi, hindi),
            ("exam.cycle_year", "2026", "2026"),
            ("exam.registration_closes", "2026-07-31", "31 July 2026"),
        ],
    )
    base = ["--database-url", _dsn(cli_database), "--config-dir", str(CONFIG_DIR)]

    assert main([*base, "programmes", "materialise"]) == 0
    out = capsys.readouterr().out
    assert "fmd exams materialise: claims=6 accounted=6 windows=1 wrote=1" in out
    assert "skipped=1 (exam_not_in_catalogue=1)" in out
    assert "[exam skipped]" in out
    # The detailed skip line is JSON (non-ASCII escaped) and keeps the name.
    assert json.dumps(hindi)[1:-1] in out


def test_materialise_matches_the_registry_catalogue_not_just_db_rows(cli_database, capsys) -> None:
    """The pipeline catalogue is the registry, so an alias identifies the exam.

    ``ruhs_cuet`` is seeded for the exam_windows foreign key, but the exams row
    carries only the primary name: the printed expanded name matches through
    the registry alias, which the DB projection does not store.
    """
    CountriesRepo(cli_database).upsert(
        CountrySeed(
            code="IN",
            name="India",
            enabled=True,
            currency="INR",
            tier="v1",
            languages=["en"],
        )
    )
    ExamsRepo(cli_database).upsert(
        ExamSeed(
            id="ruhs_cuet",
            name="RUHS CUET",
            country="IN",
            scope="state",
            provider="Rajasthan University of Health Sciences",
        )
    )
    entity = EntitiesRepo(cli_database).create(
        EntityCreate(
            kind="institution",
            canonical_name="Rajasthan University of Health Sciences",
            country="IN",
            state="Rajasthan",
        )
    )
    printed = "RUHS Common University Entrance Test 2026"
    _seed_claims_together(
        cli_database,
        entity.id,
        [
            ("exam.name", printed, printed),
            ("exam.cycle_year", "2026", "2026"),
            ("exam.registration_closes", "2026-07-31", "31 July 2026"),
        ],
    )
    base = ["--database-url", _dsn(cli_database), "--config-dir", str(CONFIG_DIR)]

    assert main([*base, "programmes", "materialise"]) == 0
    out = capsys.readouterr().out
    assert "fmd exams materialise: claims=3 accounted=3 windows=1 wrote=1" in out
    assert "skipped=0" in out
    rows = ExamsRepo(cli_database).list_windows("ruhs_cuet")
    assert len(rows) == 1
    assert rows[0].cycle_year == 2026


def test_list_prints_seats_claim_and_completeness(seeded, capsys) -> None:
    database = seeded["database"]
    base = ["--database-url", _dsn(database), "--config-dir", str(CONFIG_DIR)]
    assert main([*base, "programmes", "materialise"]) == 0
    capsys.readouterr()

    assert main([*base, "programmes", "list"]) == 0
    out = capsys.readouterr().out
    assert "Stanley College of Engineering" in out
    assert "B.Sc. Medical Laboratory Technology" in out
    assert f"seats 20 (claim {seeded['intake_claim'].id})" in out
    assert "fields 4/6" in out  # name, credential, seats, aggregate evidence
    assert "components 1/7 (admission_realism)" in out
    assert "needs_review=false" in out

    assert main([*base, "programmes", "list", "--json"]) == 0
    import json

    payload = json.loads(capsys.readouterr().out)
    row = payload["programmes"][0]
    assert row["seats_source_claim_id"] == str(seeded["intake_claim"].id)
    assert row["completeness"]["components_total"] == 7
    assert row["completeness"]["backed_fields"] == [
        "name",
        "credential_level",
        "seats",
        "seats_total_aggregate",
    ]


def test_inspect_cites_every_field_with_claim_quote_and_page(seeded, capsys) -> None:
    database = seeded["database"]
    base = ["--database-url", _dsn(database), "--config-dir", str(CONFIG_DIR)]
    assert main([*base, "programmes", "materialise"]) == 0
    capsys.readouterr()

    assert main([*base, "programmes", "list", "--json"]) == 0
    import json

    programme_id = json.loads(capsys.readouterr().out)["programmes"][0]["id"]

    assert main([*base, "programmes", "inspect", str(programme_id)]) == 0
    out = capsys.readouterr().out
    # Every field line cites its claim; a reviewer can audit end to end.
    assert "[claim " in out and "· seats.intake]" in out
    assert "· seats.programme_name]" in out
    assert "(derived from the name claim)" in out
    assert "duration_months        = NULL   [no claim]" in out
    assert "seats_total_aggregate" in out and "never a per-programme intake" in out
    # The claim block: id, quote, page.
    assert f"#{seeded['intake_claim'].id} seats.intake" in out
    assert "quote: B.Sc. MLT | 20" in out
    assert "page=2-3" in out
    assert "sha256" in out

    assert main([*base, "programmes", "inspect", str(programme_id), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["programme"]["id"] == programme_id
    predicates = {row["predicate"] for row in payload["claims"]}
    assert predicates == {"seats.programme_name", "seats.intake"}


def test_inspect_unknown_programme_exits_non_zero(cli_database, capsys) -> None:
    argv = [
        "--database-url",
        _dsn(cli_database),
        "--config-dir",
        str(CONFIG_DIR),
        "programmes",
        "inspect",
        "9999",
    ]
    assert main(argv) == 1
    assert "no programme with id 9999" in capsys.readouterr().err


def test_materialise_dry_run_does_not_create_rows(seeded, capsys) -> None:
    """A fresh schema: --dry-run plans the row but the table stays empty."""
    database = seeded["database"]
    argv = [
        "--database-url",
        _dsn(database),
        "--config-dir",
        str(CONFIG_DIR),
        "programmes",
        "materialise",
        "--dry-run",
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "would_write=1 (create=1" in out
    assert "dry run: nothing written" in out
    from fmd.db.repositories import ProgrammesRepo

    assert ProgrammesRepo(database).counts()["total"] == 0


def test_dry_run_succeeds_with_an_unreachable_model_url(seeded, capsys, monkeypatch) -> None:
    """A dry run must never dial the model: it reports what it would do.

    The endpoint is a closed port, so any real router call would fail. Both
    commands still exit 0 and print the scope tallies, with ``would_classify``
    standing in for the semantic names the real run would send.
    """
    monkeypatch.setenv("FMD_LOCAL_LLM_URL", "http://127.0.0.1:9/v1")
    database = seeded["database"]
    base = ["--database-url", _dsn(database), "--config-dir", str(CONFIG_DIR)]

    assert main([*base, "programmes", "materialise", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry-run scope: would_admit=1 would_reject=0" in out
    assert "would_classify=0" in out
    from fmd.db.repositories import ProgrammesRepo

    assert ProgrammesRepo(database).counts()["total"] == 0

    assert main([*base, "programmes", "requalify", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry-run scope: would_admit=" in out
    assert "would_reject=" in out and "would_defer=" in out and "would_classify=" in out


def test_forced_rewrite_is_labelled_updated_not_unchanged_forced() -> None:
    """Stdout label pinned: forced entries print [updated]; counters unchanged."""
    from types import SimpleNamespace

    from fmd.cli import _programme_entry_label

    assert _programme_entry_label(SimpleNamespace(action="unchanged", forced=True)) == "[updated]"
    unchanged = SimpleNamespace(action="unchanged", forced=False)
    assert _programme_entry_label(unchanged) == "[unchanged]"
    assert _programme_entry_label(SimpleNamespace(action="create", forced=False)) == "[create]"
    assert _programme_entry_label(SimpleNamespace(action="update", forced=False)) == "[update]"
