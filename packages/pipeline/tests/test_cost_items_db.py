"""Cost-item materialisation against Postgres: complete tuples only.

The pure planner is pinned offline in ``test_cost_items.py``; this file checks
the repo query and the write path end to end: one complete fee tuple becomes a
row, a partial tuple and a rejected claim are counted by reason, and a rerun
writes nothing.
"""

from __future__ import annotations

import hashlib
import uuid

import pytest

from fmd.db import (
    ClaimCreate,
    ClaimsRepo,
    CostItemsRepo,
    CountriesRepo,
    CountrySeed,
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
from fmd.ingest.cost_items import materialise_cost_items_from_database, skip_counts

pytestmark = pytest.mark.usefixtures("pg_database")


def _suffix() -> str:
    return uuid.uuid4().hex[:12]


def _country(database) -> None:
    CountriesRepo(database).upsert(
        CountrySeed(
            code="IN",
            name="India",
            enabled=True,
            currency="INR",
            tier="A",
            languages=["en", "hi"],
            capabilities={"programme_inventory": True},
        )
    )


def _extraction(database, suffix: str) -> tuple[int, str]:
    url = f"https://fee.example.ac.in/{suffix}.pdf"
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(url=url, domain="fee.example.ac.in", kind="fee_schedule")
    )
    text = "Tuition fee: INR 85000 per year. Hostel fee: INR 30000."
    digest = hashlib.sha256(text.encode()).hexdigest()
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(document_id=document.id, sha256=digest, bytes_path=f"o/{digest}")
    )
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text)
    )
    return extraction.id, text


def test_complete_fee_tuple_materialises_and_partial_tuple_is_counted(pg_database) -> None:
    suffix = _suffix()
    _country(pg_database)
    institution = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Fee Institute {suffix}",
            country="IN",
            state="MH",
            city="Pune",
        )
    )
    programme, _ = ProgrammesRepo(pg_database).upsert(
        ProgrammeCreate(
            institution_id=institution.id,
            name="B.Sc. MLT",
            credential_level="degree",
            normalised_name="b.sc. mlt",
        )
    )
    extraction_id, text = _extraction(pg_database, suffix)
    claims = ClaimsRepo(pg_database)

    def add(predicate: str, value, *, unit=None, qualifier=None, status="supported"):
        start = text.index("INR") if "INR" in text else 0
        record = claims.create(
            ClaimCreate(
                extraction_id=extraction_id,
                entity_id=institution.id,
                predicate=predicate,
                value=value,
                unit=unit,
                qualifier=qualifier or {},
                quote=text[start : start + 10],
                char_start=start,
                char_end=start + 10,
            )
        )
        claims.record_verification(
            record.id,
            ClaimVerification(
                status=status,
                notes={"reason": "verifier_contradicted"} if status == "rejected" else None,
            ),
        )
        return record

    complete = add(
        "fee.tuition",
        85000,
        unit="INR",
        qualifier={"period": "per_year", "academic_year": "2024-25"},
    )
    add("fee.hostel", 30000, unit="INR", qualifier={})  # no printed period
    add(
        "fee.mess",
        20000,
        unit="INR",
        qualifier={"period": "per_year"},
        status="rejected",
    )

    # A fee field refused before it became a claim: the extraction outcome is
    # still a reason no cost item exists. A field resolved in another window of
    # the same extraction is excluded (it did produce a claim).
    outcome_document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(
            url=f"https://fee.example.ac.in/{suffix}-outcomes.pdf",
            domain="fee.example.ac.in",
            kind="fee_schedule",
        )
    )
    outcome_snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=outcome_document.id,
            sha256=hashlib.sha256(suffix.encode()).hexdigest(),
            bytes_path=f"o/{suffix}-outcomes",
        )
    )
    ExtractionsRepo(pg_database).create(
        ExtractionCreate(
            snapshot_id=outcome_snapshot.id,
            tool="test",
            text="Tuition fee: 85000",
            structure={
                "family": "fee_structure",
                "outcomes": [
                    {
                        "field": "tuition_amount",
                        "predicate": "fee.tuition",
                        "outcome": "rejected",
                        "detail": "missing_period: no period anywhere",
                    },
                    {
                        "field": "hostel_amount",
                        "predicate": "fee.hostel",
                        "outcome": "resolved",
                    },
                ],
            },
        )
    )

    result = materialise_cost_items_from_database(pg_database)

    assert len(result.entries) == 1
    assert result.written == 1
    reasons = skip_counts(result.skipped)
    assert reasons["missing_period"] == 1
    assert reasons["claim_rejected"] == 1
    assert [(item["predicate"], item["count"]) for item in result.extraction_skipped] == [
        ("fee.tuition", 1)
    ]
    rows = CostItemsRepo(pg_database).list_for_programme(programme.id)
    assert len(rows) == 1
    assert (rows[0].category, rows[0].amount, rows[0].currency, rows[0].period) == (
        "tuition",
        85000,
        "INR",
        "per_year",
    )
    assert rows[0].source_claim_id == complete.id
    # Method round-trips through replace_for_source: the materialised row
    # carries its source claim's method (default "extracted" here), never NULL.
    assert rows[0].method == "extracted"
    assert "academic_year=2024-25" in (rows[0].basis or "")

    rerun = materialise_cost_items_from_database(pg_database)

    assert rerun.written == 0
    assert rerun.unchanged == 1
    assert len(CostItemsRepo(pg_database).list_for_programme(programme.id)) == 1


def test_institution_scoped_fee_without_a_programme_writes_an_institution_row(
    pg_database,
) -> None:
    """No programme to price, but the document says the fee is institution-wide."""
    suffix = _suffix()
    _country(pg_database)
    institution = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Institution Only {suffix}",
            country="IN",
            state="MH",
            city="Pune",
        )
    )
    extraction_id, text = _extraction(pg_database, suffix)
    claims = ClaimsRepo(pg_database)
    start = text.index("INR")

    def add(predicate: str, value, *, unit=None, quote=None, qualifier=None):
        record = claims.create(
            ClaimCreate(
                extraction_id=extraction_id,
                entity_id=institution.id,
                predicate=predicate,
                value=value,
                unit=unit,
                qualifier=qualifier or {},
                quote=quote or text[start : start + 10],
                char_start=start,
                char_end=start + 10,
            )
        )
        claims.record_verification(record.id, ClaimVerification(status="supported", notes=None))
        return record

    add(
        "fee.tuition",
        85000,
        unit="INR",
        quote="Tuition fee for all programmes: INR 85000 per year",
        qualifier={"period": "per_year"},
    )

    result = materialise_cost_items_from_database(pg_database)

    assert result.written == 1
    rows = CostItemsRepo(pg_database).list_for_entity(institution.id)
    assert len(rows) == 1
    assert rows[0].programme_id is None
    assert rows[0].entity_id == institution.id
    assert (rows[0].category, rows[0].amount, rows[0].period) == ("tuition", 85000, "per_year")


def test_cost_item_scope_is_exactly_one_of_programme_or_institution() -> None:
    from pydantic import ValidationError

    from fmd.db.repositories import CostItemCreate

    base = {
        "category": "tuition",
        "label": "Tuition fee",
        "amount": 85000,
        "currency": "INR",
        "period": "per_year",
    }
    with pytest.raises(ValidationError):
        CostItemCreate(**base)
    with pytest.raises(ValidationError):
        CostItemCreate(**base, programme_id=1, entity_id=2)
    assert CostItemCreate(**base, programme_id=1).programme_id == 1
    assert CostItemCreate(**base, entity_id=2).entity_id == 2
