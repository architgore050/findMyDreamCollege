"""Seatless programmes are visibly thin, never silently backed.

A programme materialised without a ``seats.intake`` claim is an evidence
shell: its ``seats`` stays UNKNOWN (never 0/50), the score carries a
mandatory thin/no-seats insight, the API programme view names the reason,
the programmes stage counts ``programmes_without_seats``, and exactly one
bounded gapfill request is queued through the existing request queue
(pending/cooldown/attempt bounds all honoured). Seated programmes are
unaffected on every surface.
"""

from __future__ import annotations

import hashlib
import uuid
from types import SimpleNamespace

import pytest

from fmd.db.repositories import ProgrammeRecord
from fmd.ingest.materialise import materialise_programmes
from fmd.ingest.programmes import ProgrammeMapping
from fmd.score import score_programme
from fmd.score.insights import SEATS_THIN_REASON, has_seats_evidence

PROFILE = {"nationality": "IN", "target_intake_year": 2027}


def _seatless_insights(result) -> list:
    assert result.insights is not None
    return [item for item in result.insights.mandatory if item.id == "seats_intake"]


# --------------------------------------------------------------------- score


def test_seatless_programme_gets_thin_insight_and_unknown_stays_unknown() -> None:
    programme = {"name": "B.Sc. MLT", "recognition_status": "recognised"}
    result = score_programme(101, programme, PROFILE, [], now=None)

    insights = _seatless_insights(result)
    assert len(insights) == 1
    insight = insights[0]
    assert insight.kind == "seats_thin"
    assert insight.predicate == "seats.intake"
    assert insight.detail == {"status": "unknown", "reason": SEATS_THIN_REASON, "seats": None}
    assert "UNKNOWN" in insight.text
    assert SEATS_THIN_REASON in insight.text
    # UNKNOWN is never scored as a value: no sub-score invents seats evidence.
    assert result.composite.point is None
    assert all(score.point is None for score in result.sub_scores.values())


@pytest.mark.parametrize(
    "claims",
    [
        [
            {
                "predicate": "seats.intake",
                "value": 20,
                "unit": "count",
                "verification_status": "supported",
                "claim_id": 7,
            }
        ],
        [
            {
                "predicate": "seats.sanctioned",
                "value": 20,
                "unit": "count",
                "verification_status": "supported",
                "claim_id": 7,
            }
        ],
        # Legacy bare spelling (the committed score fixture's vocabulary).
        [
            {
                "predicate": "seats",
                "value": 100,
                "unit": "count",
                "verification_status": "supported",
                "claim_id": 7,
            }
        ],
    ],
)
def test_seated_programme_has_no_thin_insight(claims: list) -> None:
    programme = {"name": "B.Sc. MLT", "recognition_status": "recognised"}
    result = score_programme(101, programme, PROFILE, claims)
    assert _seatless_insights(result) == []


def test_programme_row_seats_evidence_decides_over_sibling_claims() -> None:
    # A materialised row carries seats/field_sources: when both say "no seats
    # claim", a sibling programme's seats claim must not back this row.
    row = {"seats": None, "field_sources": {"curriculum.programme_name": "1"}}
    sibling = [{"predicate": "seats.intake", "value": 20, "unit": "count"}]
    assert has_seats_evidence(row, sibling) is False
    assert has_seats_evidence({**row, "seats": 20}, []) is True
    assert has_seats_evidence({**row, "field_sources": {"seats.intake": "9"}}, []) is True
    # A view without row evidence falls back to the supplied claims.
    assert has_seats_evidence({"name": "B.Sc. MLT"}, sibling) is True
    assert has_seats_evidence({"name": "B.Sc. MLT"}, []) is False


# -------------------------------------------------------------- materialise


def _claim(claim_id: int, entity_id: int, predicate: str, value, **extra) -> dict:
    row = {
        "id": claim_id,
        "entity_id": entity_id,
        "predicate": predicate,
        "value": value,
        "unit": extra.pop("unit", None),
        "confidence": 0.9,
        "method": "extracted",
        "verification_status": "supported",
        "document_role": "evidence",
    }
    row.update(extra)
    return row


class _FakeEntities:
    def __init__(self, rows: dict[int, dict]) -> None:
        self.rows = rows

    def get(self, entity_id: int):
        row = self.rows.get(entity_id)
        return SimpleNamespace(id=entity_id, **row) if row else None

    def find(self, kind: str, canonical_name: str):
        return None

    def find_normalised(self, kind: str, normalised_name: str):
        return None


class _FakeProgrammes:
    def __init__(self, claims: list[dict]) -> None:
        self.claims = claims
        self.rows: dict[tuple[int, str], ProgrammeRecord] = {}

    def materialisation_claims(self, *, inventory_evidence_predicates=()) -> list[dict]:
        return [dict(item) for item in self.claims]

    def get_by_key(self, institution_id: int, normalised_name: str):
        return self.rows.get((institution_id, normalised_name))

    def list_for_institution(self, institution_id: int):
        return [row for (iid, _k), row in sorted(self.rows.items()) if iid == institution_id]

    def list_all(self):
        return [row for _k, row in sorted(self.rows.items())]

    def upsert(self, programme):
        key = (programme.institution_id, programme.normalised_name)
        created = key not in self.rows
        record = ProgrammeRecord(id=len(self.rows) + 1, created_at=None, **programme.model_dump())
        self.rows[key] = record
        return record, created


class _FakeGapfillSink:
    """Pending-dedupe semantics of GapfillRequestsRepo.create, in memory."""

    def __init__(self) -> None:
        self.rows: dict[tuple[int, str], dict] = {}
        self.calls = 0

    def create(self, request, *, max_attempts: int = 1):
        self.calls += 1
        key = (request.snapshot_id, request.field)
        if key in self.rows:
            row = self.rows[key]
            return SimpleNamespace(queued_now=False, attempts=row["attempts"], **row["request"])
        self.rows[key] = {"attempts": 1, "request": request.__dict__}
        return SimpleNamespace(queued_now=True, attempts=1, id=len(self.rows))


class _FakeCooldowns:
    def __init__(self, pairs: set[tuple[int, str]] = ()) -> None:
        self.pairs = pairs

    def cooled_pairs(self) -> set[tuple[int, str]]:
        return set(self.pairs)


def _anchor(**extra) -> dict:
    return {
        "snapshot_id": 11,
        "document_id": 21,
        "extraction_id": 31,
        "extraction_family": "curriculum",
        **extra,
    }


def _fake_programmes_and_entities():
    claims = [
        _claim(1, 1, "curriculum.programme_name", "B.Sc. MLT", **_anchor()),
        _claim(2, 2, "curriculum.programme_name", "B.Sc. MLT", **_anchor(snapshot_id=12)),
        _claim(3, 2, "seats.intake", 20, unit="count", **_anchor(snapshot_id=12)),
    ]
    entities = _FakeEntities(
        {
            1: {"kind": "institution", "canonical_name": "Seatless College"},
            2: {"kind": "institution", "canonical_name": "Seated College"},
        }
    )
    return _FakeProgrammes(claims), entities


def test_materialise_counts_seatless_and_queues_one_gapfill_request() -> None:
    repo, entities = _fake_programmes_and_entities()
    sink = _FakeGapfillSink()
    mapping = ProgrammeMapping.from_params(None)

    first = materialise_programmes(
        repo,
        entities,
        mapping,
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns(),
        gapfill_max_attempts=2,
    )
    assert first.programmes_without_seats == 1
    assert first.seats_gapfill_queued == 1
    entry = next(item for item in first.entries if item.institution_id == 1)
    assert entry.seats is None
    assert entry.as_dict()["seats_reason"] == SEATS_THIN_REASON
    seated = next(item for item in first.entries if item.institution_id == 2)
    assert seated.seats == 20
    assert seated.as_dict()["seats_reason"] is None
    # Exactly one seats request, for the seatless programme's anchor snapshot
    # (the medium/affiliation track shares this queue on other fields).
    assert [key for key in sink.rows if key[1] == "intake"] == [(11, "intake")]
    request = sink.rows[(11, "intake")]["request"]
    assert request["predicate"] == "seats.intake"
    assert request["family"] == "curriculum"
    assert request["entity_id"] == 1
    assert request["document_id"] == 21 and request["extraction_id"] == 31
    # The request carries a question naming the programme, never a value.
    assert (
        "Medical Laboratory Technology" in request["question"] and "20" not in request["question"]
    )

    # A second cycle must not queue a second request: the pending row dedupes.
    second = materialise_programmes(
        repo,
        entities,
        mapping,
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns(),
        gapfill_max_attempts=2,
    )
    assert second.programmes_without_seats == 1
    assert second.seats_gapfill_queued == 0
    assert [key for key in sink.rows if key[1] == "intake"] == [(11, "intake")]
    assert sink.rows[(11, "intake")]["attempts"] == 1


def test_materialise_gapfill_honours_cooldown_and_dry_run() -> None:
    repo, entities = _fake_programmes_and_entities()
    sink = _FakeGapfillSink()
    mapping = ProgrammeMapping.from_params(None)

    cooled = materialise_programmes(
        repo,
        entities,
        mapping,
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns({(11, "intake")}),
        gapfill_max_attempts=2,
    )
    assert cooled.programmes_without_seats == 1
    assert cooled.seats_gapfill_queued == 0
    assert cooled.seats_gapfill_skipped == 1
    # The cooled intake pair queued nothing (other tracks' fields aside).
    assert (11, "intake") not in sink.rows

    rows_before_dry = dict(sink.rows)
    dry = materialise_programmes(
        repo,
        entities,
        mapping,
        dry_run=True,
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns(),
        gapfill_max_attempts=2,
    )
    assert dry.programmes_without_seats == 1
    assert dry.seats_gapfill_queued == 0
    assert sink.rows == rows_before_dry


def test_materialise_without_sink_still_counts_thin() -> None:
    repo, entities = _fake_programmes_and_entities()
    result = materialise_programmes(repo, entities, ProgrammeMapping.from_params(None))
    assert result.programmes_without_seats == 1
    assert result.seats_gapfill_queued == 0
    assert result.as_dict()["programmes_without_seats"] == 1


# ------------------------------------------------------------------------ DB


def _db_evidence(database, suffix: str, *, family: str = "curriculum") -> tuple[int, int, int, int]:
    from fmd.db.repositories import (
        DocumentsRepo,
        DocumentUpsert,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )

    domain = f"seats-thin-{suffix}.ac.in"
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url=f"https://{domain}/programme.pdf",
            domain=domain,
            kind="curriculum",
            role="evidence",
            extraction_family=family,
        )
    )
    text = f"B.Sc. MLT is a four-year programme. {suffix} Intake 20"
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=hashlib.sha256(text.encode()).hexdigest(),
            bytes_path=f"o/{suffix}",
        )
    )
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="test",
            text=text,
            structure={"family": family, "outcomes": []},
        )
    )
    return extraction.id, len(text), snapshot.id, document.id


def _db_claim(
    database, entity_id: int, extraction_id: int, text_len: int, predicate: str, value, *, unit=None
):
    from fmd.db.repositories import ClaimCreate, ClaimsRepo, ClaimVerification

    claim = ClaimsRepo(database).create(
        ClaimCreate(
            extraction_id=extraction_id,
            entity_id=entity_id,
            predicate=predicate,
            value=value,
            unit=unit,
            quote="B.Sc. MLT",
            char_start=0,
            char_end=min(9, text_len),
            confidence=0.9,
        )
    )
    ClaimsRepo(database).record_verification(
        claim.id, ClaimVerification(status="supported", verified_by="test")
    )
    return claim


@pytest.mark.usefixtures("pg_database")
def test_db_seatless_gapfill_once_cooldown_and_api_reason(pg_database) -> None:
    from fastapi.testclient import TestClient

    import fmd.api as api_module
    from fmd.api import app
    from fmd.db.repositories import (
        EntitiesRepo,
        EntityCreate,
        GapfillCooldownsRepo,
        GapfillRequestsRepo,
        ProgrammesRepo,
    )
    from fmd.ingest.materialise import materialise_from_database

    suffix = uuid.uuid4().hex[:8]
    entities = EntitiesRepo(pg_database)
    seatless_institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Seatless {suffix}", country="IN")
    )
    seated_institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Seated {suffix}", country="IN")
    )
    ex1, len1, snapshot1, _doc1 = _db_evidence(pg_database, f"thin-{suffix}")
    _db_claim(
        pg_database, seatless_institution.id, ex1, len1, "curriculum.programme_name", "B.Sc. MLT"
    )
    ex2, len2, snapshot2, _doc2 = _db_evidence(pg_database, f"seated-{suffix}")
    _db_claim(
        pg_database, seated_institution.id, ex2, len2, "curriculum.programme_name", "B.Sc. MLT"
    )
    _db_claim(pg_database, seated_institution.id, ex2, len2, "seats.intake", 20, unit="count")

    result = materialise_from_database(pg_database, registry=None)
    mine = [e for e in result.entries if e.institution_id == seatless_institution.id]
    assert len(mine) == 1 and mine[0].seats is None
    assert mine[0].as_dict()["seats_reason"] == SEATS_THIN_REASON
    seated_row = ProgrammesRepo(pg_database).get_by_key(seated_institution.id, "bsc mlt")
    assert seated_row is not None and seated_row.seats == 20

    requests = GapfillRequestsRepo(pg_database)
    rows = [
        r for r in requests.list_pending() if r.snapshot_id == snapshot1 and r.field == "intake"
    ]
    assert len(rows) == 1, "seatless programme queues exactly one bounded seats request"
    assert rows[0].predicate == "seats.intake"
    assert rows[0].family == "curriculum"
    assert rows[0].entity_id == seatless_institution.id
    assert rows[0].attempts == 1
    # The seated programme's snapshot queued no seats request (the
    # medium/affiliation track queues its own fields for it, asserted there).
    assert [
        r for r in requests.list_pending() if r.snapshot_id == snapshot2 and r.field == "intake"
    ] == []

    # Second cycle: pending dedupe — still one row, still attempt 1.
    materialise_from_database(pg_database, registry=None)
    rows = [
        r for r in requests.list_pending() if r.snapshot_id == snapshot1 and r.field == "intake"
    ]
    assert len(rows) == 1 and rows[0].attempts == 1

    # Consumed below the registry bound (2), then parked in the existing
    # cooldown ledger: the next cycle must not re-queue it while cooled.
    requests.consume(rows[0].id, ex1, produced_value=False, max_attempts=2)
    GapfillCooldownsRepo(pg_database).record_stall(
        snapshot1,
        "intake",
        reason="test_cooldown",
        max_attempts=3,
        backoff_s=3600,
        max_backoff_s=86400,
    )
    materialise_from_database(pg_database, registry=None)
    settled = requests.get(rows[0].id)
    assert settled is not None and settled.status == "consumed" and settled.attempts == 1

    # API views: seatless names its reason, seated payload is unchanged.
    seatless_row = ProgrammesRepo(pg_database).get_by_key(seatless_institution.id, "bsc mlt")
    assert seatless_row is not None and seatless_row.seats is None
    app.dependency_overrides[api_module._database_or_503] = lambda: pg_database
    try:
        client = TestClient(app)
        detail = client.get(f"/api/programmes/{seatless_row.id}").json()
        assert detail["programme"]["seats"] is None
        assert detail["programme"]["seats_status"] == "unknown"
        assert detail["programme"]["seats_reason"] == SEATS_THIN_REASON
        listing = client.get(
            "/api/programmes", params={"institution_id": seatless_institution.id}
        ).json()
        assert listing["items"][0]["seats_reason"] == SEATS_THIN_REASON

        seated_detail = client.get(f"/api/programmes/{seated_row.id}").json()
        assert seated_detail["programme"]["seats"] == 20
        assert "seats_reason" not in seated_detail["programme"]
        assert "seats_status" not in seated_detail["programme"]
    finally:
        app.dependency_overrides.pop(api_module._database_or_503, None)
