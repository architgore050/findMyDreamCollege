"""Programme repository + materialisation query against Postgres.

Skipped cleanly without DATABASE_URL (see ``pg_database`` in conftest).
"""

from __future__ import annotations

import hashlib
import uuid
from decimal import Decimal
from pathlib import Path

import pytest

from fmd.config import load_registry
from fmd.db import (
    ClaimCreate,
    ClaimsRepo,
    CostItemCreate,
    CostItemsRepo,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    ProgrammeCreate,
    ProgrammesRepo,
    SnapshotCreate,
    SnapshotsRepo,
)
from fmd.db.repositories import ClaimVerification
from fmd.ingest.materialise import materialise_from_database
from fmd.ingest.programmes import (
    DOCUMENT_TITLE_REFUSED,
    DUPLICATE_PROGRAMME_MERGED,
    ProgrammeMapping,
)
from fmd.orchestrate.ingest import ProgrammeStage
from fmd.orchestrate.ledger import RunSummary, utcnow

pytestmark = pytest.mark.usefixtures("pg_database")

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def _institution(database, suffix: str, *, country: str | None = "IN") -> int:
    from fmd.db.repositories import EntityCreate

    entity = EntitiesRepo(database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Test University {suffix}",
            country=country,
        )
    )
    return entity.id


def _suffix() -> str:
    return uuid.uuid4().hex[:8]


def _evidence(
    database, suffix: str, *, role: str = "evidence", page_range: str | None = None
) -> tuple[int, int]:
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/{suffix}.pdf",
            domain="example.ac.in",
            kind="curriculum",
            role=role,
        )
    )
    text = f"B.Sc. MLT is a four-year programme. {suffix}"
    digest = hashlib.sha256(text.encode()).hexdigest()
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(document_id=document.id, sha256=digest, bytes_path=f"o/{digest}")
    )
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text, page_range=page_range)
    )
    return extraction.id, len(text)


def _claim(
    database,
    entity_id: int,
    extraction_id: int,
    text_len: int,
    predicate: str,
    value,
    *,
    unit: str | None = None,
    status: str = "supported",
    quote: str = "B.Sc. MLT",
    char_end: int | None = None,
    qualifier: dict | None = None,
    confidence: float = 0.9,
):
    claim = ClaimsRepo(database).create(
        ClaimCreate(
            extraction_id=extraction_id,
            entity_id=entity_id,
            predicate=predicate,
            value=value,
            unit=unit,
            qualifier=qualifier,
            quote=quote,
            char_start=0,
            char_end=min(char_end if char_end is not None else 9, text_len),
            confidence=confidence,
        )
    )
    if status != "unverified":
        ClaimsRepo(database).record_verification(
            claim.id,
            ClaimVerification(status=status, verified_by="test"),
        )
    return claim


def test_upsert_is_idempotent_and_replaces_materialised_fields(pg_database) -> None:
    institution = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name=f"One {_suffix()}", country="IN")
    )
    programmes = ProgrammesRepo(pg_database)
    first, created = programmes.upsert(
        ProgrammeCreate(
            institution_id=institution.id,
            name="B.Sc. Medical Laboratory Technology",
            credential_level="degree",
            normalised_name="bsc mlt",
            seats=40,
            field_sources={"curriculum.programme_name": "1", "seats.intake": "2"},
        )
    )
    assert created is True

    second, created_again = programmes.upsert(
        ProgrammeCreate(
            institution_id=institution.id,
            name="B.Sc. Medical Laboratory Technology",
            credential_level="degree",
            normalised_name="bsc mlt",
            field_sources={"curriculum.programme_name": "1"},
            needs_review=True,
            review_reasons=["credential_level_defaulted"],
        )
    )
    assert created_again is False
    assert second.id == first.id
    assert second.seats is None  # vanished claim must not linger
    assert second.needs_review is True
    assert second.field_sources == {"curriculum.programme_name": "1"}
    assert len(programmes.list_for_institution(institution.id)) == 1


def test_materialisation_claims_only_evidence_and_supported(pg_database) -> None:
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Two {suffix}", country="IN")
    )
    evidence_extraction, evidence_len = _evidence(pg_database, f"ev-{suffix}")
    nav_extraction, nav_len = _evidence(pg_database, f"nav-{suffix}", role="navigation")

    kept = _claim(
        pg_database,
        institution.id,
        evidence_extraction,
        evidence_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    _claim(
        pg_database,
        institution.id,
        evidence_extraction,
        evidence_len,
        "seats.intake",
        10,
        unit="count",
        status="rejected",
    )
    _claim(
        pg_database,
        institution.id,
        nav_extraction,
        nav_len,
        "seats.programme_name",
        "B.Sc. MLT",
    )

    rows = ProgrammesRepo(pg_database).materialisation_claims()
    ids = {row["id"] for row in rows}
    assert kept.id in ids
    assert all(row["document_role"] == "evidence" for row in rows)
    assert all(row["verification_status"] == "supported" for row in rows)


def test_every_registry_name_predicate_materialises_a_programme(pg_database) -> None:
    """All three ``name_predicates`` reach materialisation with their predicate.

    The planner gate bootstraps from the first name claim, so the vocabulary the
    extractors emit (curriculum / seats / accreditation ``programme_name``) must
    be exactly the mapping's name predicates, and the claim must stay attached
    to the institution's entity.
    """
    entities = EntitiesRepo(pg_database)
    predicates = (
        "curriculum.programme_name",
        "seats.programme_name",
        "accreditation.programme_name",
    )
    expected: dict[int, str] = {}
    for predicate in predicates:
        suffix = _suffix()
        institution = entities.create(
            EntityCreate(
                kind="institution", canonical_name=f"Name Predicate {suffix}", country="IN"
            )
        )
        extraction_id, text_len = _evidence(pg_database, f"name-{suffix}")
        _claim(pg_database, institution.id, extraction_id, text_len, predicate, "B.Sc. MLT")
        expected[institution.id] = predicate

    result = materialise_from_database(pg_database, registry=None)

    entries = {
        entry.institution_id: entry for entry in result.entries if entry.institution_id in expected
    }
    assert set(entries) == set(expected)
    for institution_id, predicate in expected.items():
        entry = entries[institution_id]
        assert entry.written is True
        assert predicate in entry.field_sources


def test_institution_recognition_materialises_into_the_programme_row(pg_database) -> None:
    """Institution recognition is inherited with its claim id, not left UNKNOWN."""
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Recognition {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"rec-{suffix}")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    recognition = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "accreditation.institution_recognition_status",
        "2(f) & 12B",
    )

    result = materialise_from_database(pg_database, registry=None)

    entry = next(item for item in result.entries if item.institution_id == institution.id)
    assert entry.field_sources["accreditation.institution_recognition_status"] == str(
        recognition.id
    )
    stored = ProgrammesRepo(pg_database).get_by_key(institution.id, "bsc mlt")
    assert stored is not None
    assert stored.recognition_status == "recognised"
    assert stored.field_sources["accreditation.institution_recognition_status"] == str(
        recognition.id
    )


def test_inventory_recognition_materialises_into_the_programme_row(pg_database) -> None:
    """A regulator directory is inventory, yet recognition from it is inherited.

    The UGC/NAAC directory row is the authoritative statement of an
    institution's recognition; refusing it because the document role is
    inventory is what left 23 of 24 programmes UNKNOWN.
    """
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(
            kind="institution", canonical_name=f"Inventory Recognition {suffix}", country="IN"
        )
    )
    evidence_id, evidence_len = _evidence(pg_database, f"inv-rec-ev-{suffix}")
    _claim(
        pg_database,
        institution.id,
        evidence_id,
        evidence_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    inventory_id, inventory_len = _evidence(pg_database, f"inv-rec-{suffix}", role="inventory")
    recognition = _claim(
        pg_database,
        institution.id,
        inventory_id,
        inventory_len,
        "accreditation.institution_recognition_status",
        "2(f) & 12B",
    )

    repo = ProgrammesRepo(pg_database)
    mapping = ProgrammeMapping.from_params(None)
    # The role gate is what dropped the claim: without the exemption the
    # inventory claim is not even a materialisation candidate.
    assert recognition.id not in {row["id"] for row in repo.materialisation_claims()}
    assert recognition.id in {
        row["id"]
        for row in repo.materialisation_claims(
            inventory_evidence_predicates=mapping.institution_recognition_predicates
        )
    }

    materialise_from_database(pg_database, registry=None)

    stored = repo.get_by_key(institution.id, "bsc mlt")
    assert stored is not None
    assert stored.recognition_status == "recognised"
    assert stored.field_sources["accreditation.institution_recognition_status"] == str(
        recognition.id
    )


def test_inventory_documents_still_cannot_materialise_programme_attributes(
    pg_database,
) -> None:
    """Only institution recognition is exempt from the evidence-role rule."""
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Inventory Only {suffix}", country="IN")
    )
    evidence_id, evidence_len = _evidence(pg_database, f"inv-only-ev-{suffix}")
    _claim(
        pg_database,
        institution.id,
        evidence_id,
        evidence_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    inventory_id, inventory_len = _evidence(pg_database, f"inv-only-{suffix}", role="inventory")
    seats = _claim(
        pg_database,
        institution.id,
        inventory_id,
        inventory_len,
        "seats.intake",
        40,
        unit="count",
    )

    mapping = ProgrammeMapping.from_params(None)
    rows = ProgrammesRepo(pg_database).materialisation_claims(
        inventory_evidence_predicates=mapping.institution_recognition_predicates
    )
    assert seats.id not in {row["id"] for row in rows}

    materialise_from_database(pg_database, registry=None)
    stored = ProgrammesRepo(pg_database).get_by_key(institution.id, "bsc mlt")
    assert stored is not None
    assert stored.seats is None
    assert "seats.intake" not in stored.field_sources


def test_inventory_recognition_must_still_be_supported_and_unsuperseded(
    pg_database,
) -> None:
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Inventory Verify {suffix}", country="IN")
    )
    evidence_id, evidence_len = _evidence(pg_database, f"inv-ver-ev-{suffix}")
    _claim(
        pg_database,
        institution.id,
        evidence_id,
        evidence_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    inventory_id, inventory_len = _evidence(pg_database, f"inv-ver-{suffix}", role="inventory")
    _claim(
        pg_database,
        institution.id,
        inventory_id,
        inventory_len,
        "accreditation.institution_recognition_status",
        "2(f)",
        status="rejected",
    )
    old = _claim(
        pg_database,
        institution.id,
        inventory_id,
        inventory_len,
        "accreditation.institution_recognition_status",
        "2(f)",
    )
    new = _claim(
        pg_database,
        institution.id,
        inventory_id,
        inventory_len,
        "accreditation.institution_recognition_status",
        "2(f) & 12B",
    )
    ClaimsRepo(pg_database).supersede(old.id, new.id)

    mapping = ProgrammeMapping.from_params(None)
    rows = ProgrammesRepo(pg_database).materialisation_claims(
        inventory_evidence_predicates=mapping.institution_recognition_predicates
    )
    recognition_ids = {
        row["id"]
        for row in rows
        if row["predicate"] == "accreditation.institution_recognition_status"
        and row["entity_id"] == institution.id
    }
    assert recognition_ids == {new.id}


def test_regulator_inventory_recognition_lifts_the_unknown_tail(pg_database) -> None:
    """The drained13t shape: 24 programmes, 23 recognition claims on inventory.

    Before the exemption only the one claim on an evidence document reached
    materialisation (1 of 24 programmes had a recognition status). The
    regulator directory claims are just as sourced, so all 24 must land.
    """
    entities = EntitiesRepo(pg_database)
    institutions: list[int] = []
    for index in range(24):
        suffix = _suffix()
        institution = entities.create(
            EntityCreate(kind="institution", canonical_name=f"Tail {index} {suffix}", country="IN")
        )
        institutions.append(institution.id)
        evidence_id, evidence_len = _evidence(pg_database, f"tail-ev-{index}-{suffix}")
        _claim(
            pg_database,
            institution.id,
            evidence_id,
            evidence_len,
            "curriculum.programme_name",
            "B.Sc. MLT",
        )
        if index == 0:
            # The single programme that already had recognition: its claim sat
            # on an evidence document.
            _claim(
                pg_database,
                institution.id,
                evidence_id,
                evidence_len,
                "accreditation.institution_recognition_status",
                "2(f)",
            )
            continue
        inventory_id, inventory_len = _evidence(
            pg_database, f"tail-inv-{index}-{suffix}", role="inventory"
        )
        _claim(
            pg_database,
            institution.id,
            inventory_id,
            inventory_len,
            "accreditation.institution_recognition_status",
            "2(f) & 12B",
        )

    mapping = ProgrammeMapping.from_params(None)
    repo = ProgrammesRepo(pg_database)

    def recognition_claim_count(rows) -> int:
        return sum(
            1
            for row in rows
            if row["predicate"] == "accreditation.institution_recognition_status"
            and row["entity_id"] in institutions
        )

    assert recognition_claim_count(repo.materialisation_claims()) == 1
    assert (
        recognition_claim_count(
            repo.materialisation_claims(
                inventory_evidence_predicates=mapping.institution_recognition_predicates
            )
        )
        == 24
    )

    materialise_from_database(pg_database, registry=None)

    recognised = 0
    for institution_id in institutions:
        rows = repo.list_for_institution(institution_id)
        assert len(rows) == 1
        if rows[0].recognition_status != "unknown":
            recognised += 1
    assert recognised == 24


def test_programme_stage_end_to_end_against_postgres(pg_database) -> None:
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Three {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"stage-{suffix}")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.programme_name",
        "Bachelor of Medical Laboratory Sciences(B.MLS)",
    )
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.duration_months",
        48,
        unit="months",
    )
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.intake",
        50,
        unit="count",
    )

    stage = ProgrammeStage.from_database(pg_database, registry=None)
    summary = RunSummary(run_id="test", stage="ingest", started_at=utcnow())
    written = stage.run(summary=summary)

    mine = [row for row in written if row.institution_id == institution.id]
    assert len(mine) == 1
    row = mine[0]
    assert row.normalised_name == "bsc mls"
    assert row.duration_months == 48
    assert row.seats == 50
    assert set(row.field_sources) == {
        "curriculum.programme_name",
        "curriculum.duration_months",
        "seats.intake",
    }

    again = RunSummary(run_id="test2", stage="ingest", started_at=utcnow())
    stage.run(summary=again)
    assert again.counts.get("programmes_created", 0) == 0
    assert again.counts["programmes_updated"] >= 1


def test_materialised_programme_is_consumed_by_score(pg_database) -> None:
    """The chain contract: materialise writes a row, score reads it.

    Regression for the drained e2e run that verified 944 claims but produced
    0 programmes and 0 scores: `score` selects from `programmes`, so the row
    must exist before scoring can see it.
    """
    from fmd.db.repositories import ClaimsRepo, ProgrammeFilter, ProgrammesRepo
    from fmd.orchestrate.score import score_programmes

    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Score Chain {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"score-chain-{suffix}")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )

    registry = load_registry(CONFIG_DIR, env={})
    result = materialise_from_database(pg_database, registry, force=True)
    assert result.written >= 1
    repo = ProgrammesRepo(pg_database)
    rows = repo.list(ProgrammeFilter(institution_id=institution.id, limit=10))
    assert [row.normalised_name for row in rows] == ["bsc mlt"]

    class _NoScores:
        def latest_for_entity(self, entity_id):
            return None

    # Capture what the loop would persist instead of writing `scores`.
    saved = []
    outcome = score_programmes(
        registry=registry,
        programmes=repo,
        claims=ClaimsRepo(pg_database),
        scores=_NoScores(),
        limit=1000,
        persist=lambda database, result: saved.append(result),
    )
    assert outcome.written >= 1
    # Score rows are keyed by the institution entity, never the programme row:
    # `scores.entity_id` references `entities(id)`.
    assert any(result.entity_id == rows[0].institution_id for result in saved), (
        "score did not record the programme's institution entity"
    )


# ------------------------------------------------------------------- W8: on-demand materialisation


def test_materialise_from_existing_claims_separates_row_from_aggregate(pg_database) -> None:
    """One document with seats.intake=20 (row) and seats.total=195 (printed Total).

    Only 20 lands on the programme. The aggregate is refused with a reason and
    never written into a per-programme row; the claim itself stays in ``claims``.
    """
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Four {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"mat-{suffix}")
    name = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "B.Sc. MLT",
        quote="Programme: B.Sc. MLT",
    )
    intake = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.intake",
        20,
        unit="count",
        quote="B.Sc. MLT | 20",
    )
    total = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.total",
        195,
        unit="count",
        quote="Total | 195",
    )

    result = materialise_from_database(pg_database, registry=None)

    mine = [entry for entry in result.entries if entry.institution_id == institution.id]
    assert len(mine) == 1
    assert mine[0].action == "create"
    row = ProgrammesRepo(pg_database).get_by_key(institution.id, "bsc mlt")
    assert row is not None
    assert row.seats == 20
    assert row.field_sources == {
        "seats.programme_name": str(name.id),
        "seats.intake": str(intake.id),
    }
    assert "seats.total" not in row.field_sources
    refusals = [item for item in result.aggregates_refused if item.value == 195]
    assert len(refusals) == 1
    assert refusals[0].claim_id == str(total.id)
    assert refusals[0].reason == "seats_total_aggregate_not_programme_intake"


def test_synonym_duplicate_folds_and_the_review_queue_shrinks(pg_database) -> None:
    """The drained13t shape: two MLT synonym rows, both queued, one institution.

    Materialisation must keep one programme, fold the stale duplicate row and
    clear the heuristic-only review reasons - otherwise the review queue is a
    dead end no autonomous chain can drain.
    """
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Synonym {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"syn-{suffix}")
    mlt = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    mls = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "BMLS",
    )
    seats = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.intake",
        40,
        unit="count",
        quote="Intake 40",
    )

    repo = ProgrammesRepo(pg_database)
    repo.upsert(
        ProgrammeCreate(
            institution_id=institution.id,
            name="B.Sc. Medical Laboratory Technology",
            credential_level="degree",
            normalised_name="bsc mlt",
            needs_review=True,
            review_reasons=["attribute_programme_ambiguous"],
        )
    )
    repo.upsert(
        ProgrammeCreate(
            institution_id=institution.id,
            name="Bachelor of Medical Laboratory Sciences",
            credential_level="degree",
            normalised_name="bsc mls",
            needs_review=True,
            review_reasons=[
                "attribute_programme_ambiguous",
                "possible_duplicate_programme_name:B.Sc. Medical Laboratory Technology",
            ],
        )
    )
    assert sum(1 for row in repo.list_for_institution(institution.id) if row.needs_review) == 2

    result = materialise_from_database(pg_database, registry=None)

    rows = repo.list_for_institution(institution.id)
    assert len(rows) == 1
    survivor = rows[0]
    assert survivor.normalised_name == "bsc mlt"
    assert survivor.needs_review is False
    assert survivor.review_reasons == []
    assert survivor.seats == 40
    assert survivor.field_sources["seats.intake"] == str(seats.id)
    assert survivor.field_sources["curriculum.programme_name"] == str(mlt.id)
    assert result.merged == 1
    merge = next(
        item for item in result.rejected if item.get("reason") == DUPLICATE_PROGRAMME_MERGED
    )
    assert merge["normalised_name"] == "bsc mls"
    assert merge["merged_into_normalised_name"] == "bsc mlt"
    assert merge["claim_id"] == mls.id
    assert merge["merge"] == "folded"
    assert sum(1 for row in repo.list_for_institution(institution.id) if row.needs_review) == 0


def test_attributes_are_attributed_per_programme_from_best_claims(pg_database) -> None:
    """Qualified claims prove their own programme; entity-level ones resolve best."""
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Attribution {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"attr-{suffix}")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "DMLT",
    )
    shared = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.intake",
        30,
        unit="count",
        quote="Intake 30",
    )
    qualified = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.duration_months",
        24,
        unit="months",
        quote="24 months",
        qualifier={"programme_name": "DMLT"},
    )

    materialise_from_database(pg_database, registry=None)

    repo = ProgrammesRepo(pg_database)
    mlt = repo.get_by_key(institution.id, "bsc mlt")
    diploma = repo.get_by_key(institution.id, "dmlt")
    assert mlt is not None and diploma is not None
    # The entity-level claim is the best one for both rows, and it is recorded.
    for row in (mlt, diploma):
        assert row.seats == 30
        assert row.field_sources["seats.intake"] == str(shared.id)
        assert row.needs_review is False
    # The qualified claim only proves the programme it names.
    assert diploma.duration_months == 24
    assert diploma.field_sources["curriculum.duration_months"] == str(qualified.id)
    assert mlt.duration_months is None
    assert "curriculum.duration_months" not in mlt.field_sources


def test_materialise_rerun_is_idempotent_and_dry_run_writes_nothing(pg_database) -> None:
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Five {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"rerun-{suffix}")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "B.Sc. MLT",
    )
    _claim(pg_database, institution.id, extraction_id, text_len, "seats.intake", 20, unit="count")

    first = materialise_from_database(pg_database, registry=None)
    assert any(entry.action == "create" for entry in first.entries)

    repo = ProgrammesRepo(pg_database)
    before = repo.get_by_key(institution.id, "bsc mlt")

    rerun = materialise_from_database(pg_database, registry=None)
    mine = [entry for entry in rerun.entries if entry.institution_id == institution.id]
    assert mine == [entry for entry in mine if entry.action == "unchanged"]
    assert rerun.created == 0 and rerun.updated == 0
    after = repo.get_by_key(institution.id, "bsc mlt")
    assert after.model_dump() == before.model_dump()
    assert len(repo.list_for_institution(institution.id)) == 1  # no duplicate

    plan = materialise_from_database(pg_database, registry=None, dry_run=True, force=True)
    assert plan.written == rerun.unchanged + 0  # planned writes only
    untouched = repo.get_by_key(institution.id, "bsc mlt")
    assert untouched.model_dump() == before.model_dump()  # dry run wrote nothing


def test_materialise_reconciles_a_stale_programme_row(pg_database) -> None:
    """A stored key the plan no longer produces is folded into its current row.

    The stale row is a rename leftover: the plan has the new key only. Its
    claims are not deleted, its attribute field source is NOT inherited by
    the survivor (Fix 1: folds inherit identity only — the survivor stays
    honestly without that attribute), its cost item is re-pointed (no
    orphan), and a second pass is a no-op.
    """
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Stale {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"stale-{suffix}")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "B.Sc. MLT",
    )
    # A claim that exists but is not materialisation-eligible: only the stale
    # row's field_sources still points at it.
    rejected = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.internship_months",
        6,
        unit="months",
        status="rejected",
    )
    repo = ProgrammesRepo(pg_database)
    stale, _created = repo.upsert(
        ProgrammeCreate(
            institution_id=institution.id,
            name="3. B.Sc. MLT",
            credential_level="degree",
            normalised_name="3 b sc mlt",
            field_sources={"curriculum.internship_months": str(rejected.id)},
        )
    )
    cost = CostItemsRepo(pg_database).create(
        CostItemCreate(
            programme_id=stale.id,
            category="tuition",
            label="Tuition",
            amount=Decimal("1000"),
            currency="INR",
            period="per_year",
        )
    )

    result = materialise_from_database(pg_database, registry=None)

    rows = repo.list_for_institution(institution.id)
    assert len(rows) == 1
    survivor = rows[0]
    assert survivor.normalised_name == "bsc mlt"
    assert result.merged == 1
    audit = next(item for item in result.reconciliations if item["programme_id"] == stale.id)
    assert audit["merge"] == "folded"
    assert audit["merged_into_normalised_name"] == "bsc mlt"
    # Attribute sources never fold: the survivor does not cite the stale
    # row's internship claim (the claim row itself survives, below).
    assert "curriculum.internship_months" not in survivor.field_sources
    assert [item.id for item in CostItemsRepo(pg_database).list_for_programme(survivor.id)] == [
        cost.id
    ]
    # The claim itself was never deleted: the merge only removes the row.
    assert ClaimsRepo(pg_database).get(rejected.id) is not None

    again = materialise_from_database(pg_database, registry=None)
    assert again.merged == 0
    assert again.reconciliations == ()
    assert len(repo.list_for_institution(institution.id)) == 1


def test_document_title_rows_are_retired_and_never_ranked(pg_database) -> None:
    """The drained13ad shape: syllabus-title rows in scope are retired.

    Both rows were materialised from document headings, in scope and
    review-clear, so they were scored every cycle. Retirement parks them
    (``in_scope=false``, reason ``document_title_not_programme_name``), audits
    reason/claim/name, leaves the claims and the real programme alone, and a
    second pass is a no-op.
    """
    from fmd.db.repositories import ProgrammeFilter
    from fmd.score.aggregate import is_scoreable

    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Titles {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"titles-{suffix}")
    titles = ["SYLLABUS FOR DMLT COURSE", "B.Sc(MLT) Syllabus 2018-2019"]
    title_claims = [
        _claim(
            pg_database,
            institution.id,
            extraction_id,
            text_len,
            "curriculum.programme_name",
            name,
            quote=name,
            char_end=min(len(name), text_len),
        )
        for name in titles
    ]
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "curriculum.programme_name",
        "B.Sc. MLT",
    )
    repo = ProgrammesRepo(pg_database)
    title_rows = [
        repo.upsert(
            ProgrammeCreate(
                institution_id=institution.id,
                name=name,
                credential_level="degree",
                normalised_name=f"title {index} {suffix}",
                in_scope=True,
                needs_review=False,
                scope_tier="semantic",
                scope_reason="semantic_yes",
                field_sources={"curriculum.programme_name": str(claim.id)},
            )
        )[0]
        for index, (name, claim) in enumerate(zip(titles, title_claims, strict=True))
    ]

    first = materialise_from_database(pg_database, registry=None)

    assert first.retired == len(title_rows) == 2
    for row, claim, name in zip(title_rows, title_claims, titles, strict=True):
        stored = repo.get(row.id)
        assert stored.in_scope is False
        assert stored.scope_reason == DOCUMENT_TITLE_REFUSED
        assert stored.scope_tier == "rule"
        assert stored.needs_review is False
        audit = next(entry for entry in first.reconciliations if entry["programme_id"] == row.id)
        assert audit["reason"] == DOCUMENT_TITLE_REFUSED
        assert audit["claim_id"] == str(claim.id)
        assert audit["name"] == name
        assert audit["retire"] == "retired"
        # Append-only evidence: the claim that produced the row is still there.
        assert ClaimsRepo(pg_database).get(claim.id) is not None
        assert is_scoreable(stored) is False
    # The genuine MLT row is untouched, and only it enters the score queue.
    genuine = repo.get_by_key(institution.id, "bsc mlt")
    assert genuine is not None and genuine.in_scope is True
    queued = {
        row.id for row in repo.list(ProgrammeFilter(in_scope=True, needs_review=False, limit=10**6))
    }
    assert genuine.id in queued
    assert not ({row.id for row in title_rows} & queued)

    second = materialise_from_database(pg_database, registry=None)
    assert second.retired == 0
    assert not [
        entry for entry in second.reconciliations if entry.get("reason") == DOCUMENT_TITLE_REFUSED
    ]
    assert all(repo.get(row.id).scope_reason == DOCUMENT_TITLE_REFUSED for row in title_rows)


def test_changed_claim_updates_field_sources_on_rerun(pg_database) -> None:
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Six {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"fix-{suffix}")
    old = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "B.Sc. MLT",
    )
    old_intake = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.intake",
        20,
        unit="count",
        quote="Intake 20",
    )
    materialise_from_database(pg_database, registry=None)

    correction = _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.intake",
        45,
        unit="count",
        quote="Intake 45",
    )
    ClaimsRepo(pg_database).supersede(old_intake.id, correction.id)
    result = materialise_from_database(pg_database, registry=None)

    mine = [entry for entry in result.entries if entry.institution_id == institution.id]
    assert len(mine) == 1 and mine[0].action == "update"
    changes = {change.field: change for change in mine[0].changed_fields}
    assert "seats" in changes
    assert changes["seats"].old_claim_id == str(old_intake.id)
    assert changes["seats"].new_claim_id == str(correction.id)
    row = ProgrammesRepo(pg_database).get_by_key(institution.id, "bsc mlt")
    assert row.seats == 45
    assert row.field_sources["seats.intake"] == str(correction.id)
    assert row.field_sources["seats.programme_name"] == str(old.id)  # unchanged claim kept


def test_inspect_evidence_cites_claims_quote_and_page(pg_database) -> None:
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Seven {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"insp-{suffix}", page_range="3-4")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "B.Sc. MLT",
        quote="Programme: B.Sc. MLT",
        char_end=12,
    )
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.intake",
        20,
        unit="count",
        quote="Intake 20",
        char_end=8,
    )
    materialise_from_database(pg_database, registry=None)

    repo = ProgrammesRepo(pg_database)
    row = repo.get_by_key(institution.id, "bsc mlt")
    evidence = repo.evidence_for_programme(row.id)
    by_predicate = {item.predicate: item for item in evidence}
    assert set(by_predicate) == {"seats.programme_name", "seats.intake"}
    intake = by_predicate["seats.intake"]
    assert intake.claim_id > 0
    assert intake.quote == "Intake 20"
    assert intake.page_range == "3-4"
    assert (intake.url or "").endswith(f"insp-{suffix}.pdf")
    assert intake.sha256 and len(intake.sha256) == 64
    assert intake.verification_status == "supported"


def test_get_by_key_and_missing_rows(pg_database) -> None:
    entities = EntitiesRepo(pg_database)
    suffix = _suffix()
    institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Eight {suffix}", country="IN")
    )
    extraction_id, text_len = _evidence(pg_database, f"key-{suffix}")
    _claim(
        pg_database,
        institution.id,
        extraction_id,
        text_len,
        "seats.programme_name",
        "B.Sc. MLT",
    )
    materialise_from_database(pg_database, registry=None)

    repo = ProgrammesRepo(pg_database)
    assert repo.get_by_key(institution.id, "bsc mlt") is not None
    assert repo.get_by_key(institution.id, "bsc mls") is None
    assert repo.get_by_key(institution.id + 1, "bsc mlt") is None


# --------------------------------------------------------- W9 scoping (0010)


def test_0010_scope_columns_and_decision_store(pg_database) -> None:
    from fmd.db.repositories import ProgrammeScopeDecisionCreate

    suffix = _suffix()
    repo = ProgrammesRepo(pg_database)
    institution_id = _institution(pg_database, suffix)
    row = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="MBBS",
            credential_level="degree",
            normalised_name="mbbs",
            in_scope=False,
            scope_reason="rule_exclude:\\bmbbs\\b",
            scope_tier="rule",
            scope_evidence=["\\bmbbs\\b"],
            scope_cached=False,
        )
    )
    assert row.in_scope is False
    fetched = repo.get(row.id)
    assert fetched.scope_reason == "rule_exclude:\\bmbbs\\b"

    create = ProgrammeScopeDecisionCreate(
        cache_key="key-" + suffix,
        normalised_name="mbbs",
        raw_name="MBBS",
        institution_type="institution:IN",
        country="IN",
        decision="out_of_scope",
        tier="rule",
        definition_version="mlt-definition-v1",
    )
    record, created = repo.scope_decision_put(create)
    assert created and record.tier == "rule"
    record2, created2 = repo.scope_decision_put(
        create.model_copy(update={"tier": "manual", "decision": "in_scope", "decided_by": "human"})
    )
    assert not created2 and record2.decision == "in_scope"  # manual overwrite wins
    assert repo.scope_decision_get("key-" + suffix).decided_by == "human"
    counts = repo.scope_counts()
    assert counts["in_scope"] >= 0 and "out_of_scope" in counts
    assert counts["scope_review_queue"] == counts["review_queue"]


def test_scope_counts_review_queue_counts_live_programme_rows(pg_database) -> None:
    """Fix 4 (phase 2): ``review_queue``/``scope_review_queue`` count LIVE
    ``needs_review`` programme rows, not stale decision-cache rows."""
    from fmd.db.repositories import ProgrammeScopeDecisionCreate

    repo = ProgrammesRepo(pg_database)
    suffix = _suffix()
    before = repo.scope_counts()["review_queue"]

    # A needs_review decision-cache row (e.g. a superseded definition
    # version) must NOT move the queue: no programme row awaits review.
    repo.scope_decision_put(
        ProgrammeScopeDecisionCreate(
            cache_key=f"stale-decision-{suffix}",
            normalised_name=f"stale programme {suffix}",
            institution_type="institution:IN",
            decision="uncertain",
            tier="semantic",
            needs_review=True,
            definition_version="mlt-definition-v1",
            prompt_version="v1",
            attempts=1,
        )
    )
    assert repo.scope_counts()["review_queue"] == before

    institution_id = _institution(pg_database, suffix)
    repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="Queued Programme",
            credential_level="degree",
            normalised_name=f"queued programme {suffix}",
            needs_review=True,
            review_reasons=["scope_uncertain"],
        )
    )
    counts = repo.scope_counts()
    assert counts["review_queue"] == before + 1
    assert counts["scope_review_queue"] == counts["review_queue"]

    repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="Clear Programme",
            credential_level="degree",
            normalised_name=f"clear programme {suffix}",
        )
    )
    assert repo.scope_counts()["review_queue"] == before + 1


def test_scope_decision_attempts_and_manual_across_versions(pg_database) -> None:
    """0030: attempts are cross-version and monotonic; manual is found by name."""
    from fmd.db.repositories import ProgrammeScopeDecisionCreate

    suffix = _suffix()
    repo = ProgrammesRepo(pg_database)
    name = f"molecular diagnostics {suffix}"
    first = ProgrammeScopeDecisionCreate(
        cache_key="old-" + suffix,
        normalised_name=name,
        institution_type="institution:IN",
        decision="uncertain",
        tier="semantic",
        needs_review=True,
        definition_version="mlt-definition-v1",
        prompt_version="v1",
        attempts=1,
    )
    repo.scope_decision_put(first)
    assert repo.scope_decision_attempts(name, "institution:IN") == 1
    second = first.model_copy(
        update={"cache_key": "new-" + suffix, "prompt_version": "v2", "attempts": 2}
    )
    repo.scope_decision_put(second)
    assert repo.scope_decision_attempts(name, "institution:IN") == 2
    # A stale re-put never lowers the spent-attempt count.
    repo.scope_decision_put(second.model_copy(update={"attempts": 1}))
    assert repo.scope_decision_get("new-" + suffix).attempts == 2
    # A human decision stored under an older key is still found by name...
    manual = first.model_copy(
        update={
            "cache_key": "manual-" + suffix,
            "tier": "manual",
            "decision": "in_scope",
            "decided_by": "human",
            "needs_review": False,
        }
    )
    repo.scope_decision_put(manual)
    found = repo.scope_decision_get_manual(name, "institution:IN")
    assert found is not None and found.decided_by == "human"
    # ...and it is not a classifier attempt.
    assert repo.scope_decision_attempts(name, "institution:IN") == 2


def test_0010_update_scope_and_merge_into(pg_database) -> None:
    repo = ProgrammesRepo(pg_database)
    institution_id = _institution(pg_database, _suffix())
    survivor = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="B.Sc. MLT",
            credential_level="degree",
            normalised_name="bsc mlt",
            field_sources={"seats.intake": "2"},
        )
    )
    duplicate = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="3. B.Sc. MLT",
            credential_level="degree",
            normalised_name="3 b sc mlt",
            field_sources={
                "seats.intake": "90",  # the survivor's value wins
                # Attribute sources are never inherited by a fold (Fix 1,
                # phase 2): the internship claim was qualified for the
                # folded draft, so the survivor must not cite it.
                "curriculum.internship_months": "91",
                # Identity sources do fold: a name predicate the survivor
                # lacks is inherited.
                "seats.programme_name": "92",
            },
        )
    )
    cost = CostItemsRepo(pg_database).create(
        CostItemCreate(
            programme_id=duplicate.id,
            category="tuition",
            label="Tuition",
            amount=Decimal("1000"),
            currency="INR",
            period="per_year",
        )
    )
    updated = repo.update_scope(
        survivor.id,
        in_scope=True,
        scope_reason="rule_include:mlt",
        scope_tier="rule",
        scope_evidence=["pattern"],
        scope_model=None,
        scope_prompt_version=None,
        scope_cached=False,
        needs_review=False,
        review_reasons=[],
        normalised_name="bsc mlt",
        name="B.Sc. MLT",
    )
    assert updated.scope_tier == "rule"
    stats = repo.merge_into(duplicate.id, survivor.id)
    assert stats["rows_deleted"] == 1
    # Only the identity source (seats.programme_name) folds; the internship
    # attribute source is not inherited.
    assert stats["field_sources_inherited"] == 1
    assert stats["cost_items_moved"] == 1
    assert repo.get(duplicate.id) is None
    merged = repo.get(survivor.id)
    assert merged is not None
    # The survivor's own claim wins; attribute sources never fold.
    assert merged.field_sources["seats.intake"] == "2"
    assert "curriculum.internship_months" not in merged.field_sources
    assert merged.field_sources["seats.programme_name"] == "92"
    # The only programme-keyed reference moved with it: no orphaned cost item.
    assert [item.id for item in CostItemsRepo(pg_database).list_for_programme(survivor.id)] == [
        cost.id
    ]


def test_merge_into_never_inherits_attribute_sources(pg_database) -> None:
    """Fix 1 (phase 2): a fold inherits identity only, never attributes.

    The absorbed row carries a duration source proved by a claim from a
    different extraction (the orphan-pointer shape: the survivor's column
    stays NULL while its ``field_sources`` cited the foreign claim). After
    the fold the survivor must have NO duration entry and a NULL column,
    while programme-name and recognition sources still fold.
    """
    repo = ProgrammesRepo(pg_database)
    institution_id = _institution(pg_database, _suffix())
    survivor = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="B.Sc. MLT",
            credential_level="degree",
            normalised_name="bsc mlt foldfix",
            field_sources={"curriculum.programme_name": "7101"},
        )
    )
    duplicate = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="B.Sc. Medical Laboratory Technology",
            credential_level="degree",
            normalised_name="bsc medical laboratory technology foldfix",
            field_sources={
                "curriculum.duration_months": "7102",  # foreign attribute claim
                "curriculum.internship_months": "7103",
                "seats.intake": "7104",
                "curriculum.medium": "7105",
                "seats.programme_name": "7106",  # identity: folds
                "accreditation.recognition_status": "7107",  # identity: folds
            },
        )
    )
    stats = repo.merge_into(duplicate.id, survivor.id)
    assert stats["rows_deleted"] == 1
    assert stats["field_sources_inherited"] == 2
    merged = repo.get(survivor.id)
    assert merged is not None
    # Honest thin: no attribute pointer, no attribute column.
    assert "curriculum.duration_months" not in merged.field_sources
    assert "curriculum.internship_months" not in merged.field_sources
    assert "seats.intake" not in merged.field_sources
    assert "curriculum.medium" not in merged.field_sources
    assert merged.duration_months is None
    assert merged.internship_months is None
    assert merged.seats is None
    # Identity still folds.
    assert merged.field_sources["seats.programme_name"] == "7106"
    assert merged.field_sources["accreditation.recognition_status"] == "7107"
    assert merged.field_sources["curriculum.programme_name"] == "7101"


def test_0010_in_scope_filter_and_score_skip(pg_database) -> None:
    from fmd.db.repositories import ClaimsRepo, ProgrammeFilter, ScoresRepo
    from fmd.orchestrate.score import score_programmes
    from fmd.score import OutOfScopeProgramme, score_programme

    repo = ProgrammesRepo(pg_database)
    institution_id = _institution(pg_database, _suffix())
    in_scope_row = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="B.Sc. MLT",
            credential_level="degree",
            normalised_name="bsc mlt " + _suffix(),
        )
    )
    out_row = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="MBBS",
            credential_level="degree",
            normalised_name="mbbs " + _suffix(),
            in_scope=False,
            scope_reason="rule_exclude:mbbs",
            scope_tier="rule",
        )
    )
    visible_ids = {row.id for row in repo.list(ProgrammeFilter(in_scope=True, limit=100))}
    hidden_ids = {row.id for row in repo.list(ProgrammeFilter(in_scope=False, limit=100))}
    assert in_scope_row.id in visible_ids and in_scope_row.id not in hidden_ids
    assert out_row.id in hidden_ids and out_row.id not in visible_ids

    # The scorer refuses out-of-scope rows directly...
    from types import SimpleNamespace

    view = SimpleNamespace(
        id=out_row.id, in_scope=False, scope_reason="rule_exclude:mbbs", scope_tier="rule"
    )
    with pytest.raises(OutOfScopeProgramme):
        score_programme(out_row.institution_id, view, {}, [], config=None)
    # ...and the orchestration queue excludes them at the query level, so a
    # gated row can never consume the scoring budget.
    registry = load_registry(CONFIG_DIR, env={})
    outcome = score_programmes(
        registry=registry,
        programmes=repo,
        claims=ClaimsRepo(pg_database),
        scores=ScoresRepo(pg_database),
        limit=100,
        dry_run=True,
    )
    assert outcome.out_of_scope == 0


def test_score_queue_filters_scope_and_review_and_pages_by_keyset(pg_database) -> None:
    """The queue query never hands a gated row to the budgeted loop."""
    from fmd.db.repositories import ProgrammeFilter

    repo = ProgrammesRepo(pg_database)
    suffix = _suffix()
    clean = repo.create(
        ProgrammeCreate(
            institution_id=_institution(pg_database, f"{suffix}-clean"),
            name="B.Sc. MLT",
            credential_level="degree",
            normalised_name=f"bsc mlt clean {suffix}",
        )
    )
    gated_out = repo.create(
        ProgrammeCreate(
            institution_id=_institution(pg_database, f"{suffix}-out"),
            name="MBBS",
            credential_level="degree",
            normalised_name=f"mbbs {suffix}",
            in_scope=False,
            scope_reason="rule_exclude:mbbs",
            scope_tier="rule",
        )
    )
    gated_review = repo.create(
        ProgrammeCreate(
            institution_id=_institution(pg_database, f"{suffix}-review"),
            name="Medical Laboratory Science",
            credential_level="unknown",
            normalised_name=f"medical laboratory science {suffix}",
            needs_review=True,
            review_reasons=["credential_level_defaulted"],
        )
    )

    queued = repo.list(ProgrammeFilter(in_scope=True, needs_review=False, limit=10**6))
    queued_ids = {row.id for row in queued}
    assert clean.id in queued_ids
    assert gated_out.id not in queued_ids
    assert gated_review.id not in queued_ids

    # Keyset pagination: a bounded pass continues strictly after the cursor,
    # so a consumer can walk the whole table without OFFSET drift.
    page = repo.list(ProgrammeFilter(after_id=clean.id, limit=10**6))
    assert page and all(row.id > clean.id for row in page)


def test_score_rescores_a_changed_claims_hash_only(pg_database) -> None:
    """Unchanged evidence is skipped; new claims change the hash and rescore."""
    from fmd.db.repositories import ClaimsRepo, ScoresRepo
    from fmd.orchestrate.score import score_programmes

    repo = ProgrammesRepo(pg_database)
    suffix = _suffix()
    institution_id = _institution(pg_database, suffix)
    repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="B.Sc. MLT",
            credential_level="degree",
            normalised_name=f"bsc mlt {suffix}",
        )
    )
    extraction_id, text_len = _evidence(pg_database, suffix)
    _claim(
        pg_database,
        institution_id,
        extraction_id,
        text_len,
        "curriculum.duration_months",
        24,
        unit="months",
    )

    class _ScopedProgrammes:
        """One institution's queue, so the shared test schema cannot fill the budget."""

        def list(self, filters):
            return repo.list(filters.model_copy(update={"institution_id": institution_id}))

    scores = ScoresRepo(pg_database)
    kwargs = {
        "registry": load_registry(CONFIG_DIR, env={}),
        "programmes": _ScopedProgrammes(),
        "claims": ClaimsRepo(pg_database),
        "scores": scores,
    }

    first = score_programmes(**kwargs)
    assert first.written == 1
    second = score_programmes(**kwargs)
    assert second.written == 0
    assert second.skipped == 1
    assert len(scores.list_for_entity(institution_id)) == 1

    _claim(pg_database, institution_id, extraction_id, text_len, "seats.intake", 50)
    third = score_programmes(**kwargs)
    assert third.written == 1
    assert len(scores.list_for_entity(institution_id)) == 2


def test_0026_credential_vocabulary_accepts_postgraduate_and_unknown(pg_database) -> None:
    """The widened CHECK keeps postgraduate/unknown rows instead of failing."""
    repo = ProgrammesRepo(pg_database)
    institution_id = _institution(pg_database, _suffix())
    suffix = _suffix()
    for index, level in enumerate(("postgraduate", "unknown")):
        row = repo.create(
            ProgrammeCreate(
                institution_id=institution_id,
                name=f"{level.title()} MLT {index}",
                credential_level=level,
                normalised_name=f"{level} mlt {index} {suffix}",
            )
        )
        assert repo.get(row.id).credential_level == level


def test_needs_review_programme_is_kept_but_not_scored(pg_database) -> None:
    from fmd.db.repositories import ClaimsRepo, ScoresRepo
    from fmd.orchestrate.score import score_programmes

    repo = ProgrammesRepo(pg_database)
    institution_id = _institution(pg_database, _suffix())
    row = repo.create(
        ProgrammeCreate(
            institution_id=institution_id,
            name="Medical Laboratory Science",
            credential_level="unknown",
            normalised_name="medical laboratory science " + _suffix(),
            needs_review=True,
            review_reasons=["credential_level_defaulted"],
        )
    )
    registry = load_registry(CONFIG_DIR, env={})
    outcome = score_programmes(
        registry=registry,
        programmes=repo,
        claims=ClaimsRepo(pg_database),
        scores=ScoresRepo(pg_database),
        limit=100,
        dry_run=True,
    )
    # Excluded by the queue query, so it never even reaches the loop counter.
    assert outcome.needs_review == 0
    # Held out of scoring, not deleted: the review queue still owns the row.
    stored = repo.get(row.id)
    assert stored is not None and stored.needs_review is True
