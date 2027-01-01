"""Medium/affiliation: extracted, materialised, thin when absent — never invented.

A programme materialised without a ``curriculum.medium`` claim keeps
``medium`` UNKNOWN (``None``, never ``""``/0) with the
``thin_no_medium_claim`` reason counted on the result; likewise for
affiliation with ``thin_no_affiliation_claim``. Exactly one bounded gapfill
request per missing field is queued through the existing queue (pending
dedupe, cooldown and attempt bounds honoured). A programme carrying
supported medium/affiliation claims materialises both with their
``field_sources`` claim ids and queues nothing; a present-but-unresolved
affiliation name is not thin (it already carries ``needs_review``).
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from fmd.db.repositories import ProgrammeRecord
from fmd.extract.prompts import load_prompt
from fmd.extract.schemas import Accreditation, Curriculum, ExtractedField, predicate_specs
from fmd.extract.validate import validate_document
from fmd.ingest.materialise import materialise_programmes
from fmd.ingest.programme_gaps import (
    AFFILIATION_THIN_REASON,
    MEDIUM_THIN_REASON,
)
from fmd.ingest.programmes import ProgrammeMapping

REPO_ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------- schema side


def test_medium_and_affiliation_predicates_exist_in_schema_and_registry() -> None:
    specs = predicate_specs()
    assert specs["curriculum.medium"].unit_kind == "text"
    assert specs["curriculum.affiliated_university"].unit_kind == "text"
    assert specs["accreditation.affiliated_university"].unit_kind == "text"
    assert Curriculum.SPECS["medium"].predicate == "curriculum.medium"
    assert Accreditation.SPECS["affiliated_university"].predicate == (
        "accreditation.affiliated_university"
    )

    from fmd.config import load_registry

    rules = load_registry(REPO_ROOT / "config", env={}).predicates.predicates
    for predicate in (
        "curriculum.medium",
        "curriculum.affiliated_university",
        "accreditation.affiliated_university",
    ):
        assert predicate in rules, f"{predicate} needs a predicates.yaml row"
        assert rules[predicate].unit_kind == "text"
        assert rules[predicate].description.strip().endswith(".")


def test_prompts_bumped_and_old_versions_kept() -> None:
    assert load_prompt("curriculum").ref == "curriculum@v11"
    assert load_prompt("curriculum", "v8").version == "v8"
    assert load_prompt("accreditation").ref == "accreditation@v13"
    # The superseded prompts stay loadable for replaying historical runs.
    assert load_prompt("curriculum", "v7").version == "v7"
    assert load_prompt("accreditation", "v11").version == "v11"
    assert load_prompt("accreditation", "v10").version == "v10"
    assert load_prompt("curriculum", "v6").version == "v6"
    assert load_prompt("curriculum", "v5").version == "v5"
    assert load_prompt("accreditation", "v9").version == "v9"
    assert load_prompt("accreditation", "v8").version == "v8"
    curriculum = " ".join(load_prompt("curriculum").text.split()).lower()
    assert "curriculum.medium" in curriculum
    assert "never infer it from the language the document" in curriculum
    # v7 (extract phase-1): affiliation ONLY on explicit affiliation wording;
    # the offering institution's own name/footer/imprint/domain never counts.
    for marker in (
        "affiliated to/by x university",
        "never propose it from",
        "offering institution's own name",
        "publisher imprint",
        "email or web domain",
    ):
        assert marker in curriculum, f"curriculum@v7 is missing {marker!r}"
    accreditation = " ".join(load_prompt("accreditation").text.split()).lower()
    assert "accreditation.affiliated_university" in accreditation
    for marker in (
        "affiliated to/by x university",
        "never propose it from",
        "publisher imprint",
        "email or web domain",
    ):
        assert marker in accreditation, f"accreditation@v10 is missing {marker!r}"


def test_curriculum_quotes_derive_medium_and_affiliation_claims() -> None:
    text = (
        "B.Sc. MLT (Hons) duration four years. Medium of instruction: English. "
        "The college is affiliated to Affiliating University."
    )
    document = Curriculum(
        programme_name=ExtractedField(quote="B.Sc. MLT", confidence=0.9),
        medium=ExtractedField(quote="English", confidence=0.9),
        affiliated_university=ExtractedField(quote="Affiliating University", confidence=0.9),
    )
    result = validate_document(document, text, extraction_id=7, entity_id=11)
    by_predicate = {claim.predicate: claim for claim in result.claims}
    assert by_predicate["curriculum.medium"].value == "English"
    assert by_predicate["curriculum.affiliated_university"].value == "Affiliating University"
    for claim in (
        by_predicate["curriculum.medium"],
        by_predicate["curriculum.affiliated_university"],
    ):
        assert text[claim.char_start : claim.char_end] == claim.quote


# ----------------------------------------------------------- materialisation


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
        for entity_id, row in self.rows.items():
            if row.get("kind") == kind and row.get("canonical_name") == canonical_name:
                return SimpleNamespace(id=entity_id, **row)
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
        _claim(4, 2, "curriculum.medium", "English", **_anchor(snapshot_id=12)),
        _claim(
            5,
            2,
            "curriculum.affiliated_university",
            "Affiliating University",
            **_anchor(snapshot_id=12),
        ),
    ]
    entities = _FakeEntities(
        {
            1: {"kind": "institution", "canonical_name": "Bare College"},
            2: {"kind": "institution", "canonical_name": "Full College"},
            3: {"kind": "institution", "canonical_name": "Affiliating University"},
        }
    )
    return _FakeProgrammes(claims), entities


def test_materialises_medium_and_affiliation_with_field_sources() -> None:
    repo, entities = _fake_programmes_and_entities()
    sink = _FakeGapfillSink()
    result = materialise_programmes(
        repo,
        entities,
        ProgrammeMapping.from_params(None),
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns(),
        gapfill_max_attempts=2,
    )
    full = next(item for item in result.entries if item.institution_id == 2)
    assert full.medium == "English"
    assert full.affiliated_university_id == 3
    assert full.as_dict()["medium_reason"] is None
    assert full.as_dict()["affiliation_reason"] is None
    assert full.field_sources["curriculum.medium"] == "4"
    assert full.field_sources["curriculum.affiliated_university"] == "5"
    assert full.seats == 20
    row = repo.rows[(2, "bsc mlt")]
    assert row.medium == "English"
    assert row.affiliated_university_id == 3
    # The fully-attributed programme queued nothing for its snapshot.
    assert [key for key in sink.rows if key[0] == 12] == []


def test_absent_medium_affiliation_are_thin_unknown_and_queue_once() -> None:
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
    assert first.programmes_without_medium == 1
    assert first.programmes_without_affiliation == 1
    assert first.medium_gapfill_queued == 1
    assert first.affiliation_gapfill_queued == 1
    bare = next(item for item in first.entries if item.institution_id == 1)
    # UNKNOWN is a value: absent stays None, never 0 or "".
    assert bare.medium is None
    assert bare.affiliated_university_name is None
    assert bare.affiliated_university_id is None
    assert bare.as_dict()["medium_reason"] == MEDIUM_THIN_REASON
    assert bare.as_dict()["affiliation_reason"] == AFFILIATION_THIN_REASON
    assert bare.needs_review is False
    assert repo.rows[(1, "bsc mlt")].medium is None
    assert repo.rows[(1, "bsc mlt")].affiliated_university_id is None

    # Exactly one request per missing field, for the bare programme's anchor.
    # (The seats track shares this sink queue; filter to this track's fields.)
    own_rows = {
        key: row for key, row in sink.rows.items() if key[1] in ("medium", "affiliated_university")
    }
    assert sorted(own_rows) == [(11, "affiliated_university"), (11, "medium")]
    medium_request = sink.rows[(11, "medium")]["request"]
    assert medium_request["predicate"] == "curriculum.medium"
    assert medium_request["family"] == "curriculum"
    assert medium_request["entity_id"] == 1
    affiliation_request = sink.rows[(11, "affiliated_university")]["request"]
    assert affiliation_request["predicate"] == "curriculum.affiliated_university"
    # Requests carry questions naming the programme, never a guessed value.
    assert "Medical Laboratory Technology" in medium_request["question"]
    assert "English" not in medium_request["question"]

    # A second cycle must not queue a second request: pending dedupes.
    second = materialise_programmes(
        repo,
        entities,
        mapping,
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns(),
        gapfill_max_attempts=2,
    )
    assert second.programmes_without_medium == 1
    assert second.medium_gapfill_queued == 0
    assert second.affiliation_gapfill_queued == 0
    own_rows = {
        key: row for key, row in sink.rows.items() if key[1] in ("medium", "affiliated_university")
    }
    assert sorted(own_rows) == [(11, "affiliated_university"), (11, "medium")]
    assert all(row["attempts"] == 1 for row in own_rows.values())


def test_gapfill_honours_cooldown_and_dry_run() -> None:
    repo, entities = _fake_programmes_and_entities()
    sink = _FakeGapfillSink()
    mapping = ProgrammeMapping.from_params(None)
    cooled_pairs = {(11, "medium"), (11, "affiliated_university")}

    cooled = materialise_programmes(
        repo,
        entities,
        mapping,
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns(cooled_pairs),
        gapfill_max_attempts=2,
    )
    assert cooled.programmes_without_medium == 1
    assert cooled.programmes_without_affiliation == 1
    assert cooled.medium_gapfill_queued == 0 and cooled.medium_gapfill_skipped == 1
    assert cooled.affiliation_gapfill_queued == 0 and cooled.affiliation_gapfill_skipped == 1
    # Cooled pairs queued nothing on this track (the seats track's intake
    # request for the same snapshot is a different field and may queue).
    assert [key for key in sink.rows if key[1] in ("medium", "affiliated_university")] == []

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
    assert dry.programmes_without_medium == 1
    assert dry.medium_gapfill_queued == 0
    assert sink.rows == rows_before_dry


def test_materialise_without_sink_still_counts_thin() -> None:
    repo, entities = _fake_programmes_and_entities()
    result = materialise_programmes(repo, entities, ProgrammeMapping.from_params(None))
    assert result.programmes_without_medium == 1
    assert result.programmes_without_affiliation == 1
    assert result.medium_gapfill_queued == 0
    assert result.as_dict()["programmes_without_medium"] == 1
    assert result.as_dict()["programmes_without_affiliation"] == 1


def test_unresolved_affiliation_is_not_thin_and_queues_nothing() -> None:
    claims = [
        _claim(1, 1, "curriculum.programme_name", "B.Sc. MLT", **_anchor()),
        _claim(2, 1, "curriculum.medium", "English", **_anchor()),
        _claim(3, 1, "curriculum.affiliated_university", "Unknown University", **_anchor()),
    ]
    entities = _FakeEntities({1: {"kind": "institution", "canonical_name": "Lone College"}})
    repo = _FakeProgrammes(claims)
    sink = _FakeGapfillSink()
    result = materialise_programmes(
        repo,
        entities,
        ProgrammeMapping.from_params(None),
        gapfill_requests=sink,
        gapfill_cooldowns=_FakeCooldowns(),
        gapfill_max_attempts=2,
    )
    entry = result.entries[0]
    assert entry.affiliated_university_name == "Unknown University"
    assert entry.affiliated_university_id is None
    assert entry.as_dict()["affiliation_reason"] is None
    assert "affiliated_university_unresolved" in entry.review_reasons
    assert result.programmes_without_affiliation == 0
    assert result.affiliation_gapfill_queued == 0
    # No medium/affiliation request (the seatless row's seats request is the
    # seats track's field and is not asserted here).
    assert [key for key in sink.rows if key[1] in ("medium", "affiliated_university")] == []


# ------------------------------------------------------------------------ DB


def _db_evidence(database, suffix: str) -> tuple[int, int, int, int]:
    from fmd.db.repositories import (
        DocumentsRepo,
        DocumentUpsert,
        ExtractionCreate,
        ExtractionsRepo,
        SnapshotCreate,
        SnapshotsRepo,
    )

    domain = f"medium-affiliation-{suffix}.ac.in"
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(
            url=f"https://{domain}/programme.pdf",
            domain=domain,
            kind="curriculum",
            role="evidence",
            extraction_family="curriculum",
        )
    )
    text = f"B.Sc. MLT is a four-year programme taught in English. {suffix}"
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
            structure={"family": "curriculum", "outcomes": []},
        )
    )
    return extraction.id, len(text), snapshot.id, document.id


def _db_claim(database, entity_id: int, extraction_id: int, text_len: int, predicate, value):
    from fmd.db.repositories import ClaimCreate, ClaimsRepo, ClaimVerification

    claim = ClaimsRepo(database).create(
        ClaimCreate(
            extraction_id=extraction_id,
            entity_id=entity_id,
            predicate=predicate,
            value=value,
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
def test_db_thin_medium_affiliation_once_and_attributed_row(pg_database) -> None:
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
    bare_institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Bare {suffix}", country="IN")
    )
    full_institution = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Full {suffix}", country="IN")
    )
    university = entities.create(
        EntityCreate(
            kind="institution", canonical_name=f"Affiliating University {suffix}", country="IN"
        )
    )
    ex1, len1, snapshot1, _doc1 = _db_evidence(pg_database, f"bare-{suffix}")
    _db_claim(pg_database, bare_institution.id, ex1, len1, "curriculum.programme_name", "B.Sc. MLT")
    ex2, len2, snapshot2, _doc2 = _db_evidence(pg_database, f"full-{suffix}")
    _db_claim(pg_database, full_institution.id, ex2, len2, "curriculum.programme_name", "B.Sc. MLT")
    _db_claim(pg_database, full_institution.id, ex2, len2, "curriculum.medium", "English")
    _db_claim(
        pg_database,
        full_institution.id,
        ex2,
        len2,
        "curriculum.affiliated_university",
        f"Affiliating University {suffix}",
    )

    result = materialise_from_database(pg_database, registry=None)
    mine = [e for e in result.entries if e.institution_id == bare_institution.id]
    assert len(mine) == 1 and mine[0].medium is None
    assert mine[0].as_dict()["medium_reason"] == MEDIUM_THIN_REASON
    assert mine[0].as_dict()["affiliation_reason"] == AFFILIATION_THIN_REASON

    full_row = ProgrammesRepo(pg_database).get_by_key(full_institution.id, "bsc mlt")
    assert full_row is not None and full_row.medium == "English"
    assert full_row.affiliated_university_id == university.id
    assert full_row.field_sources["curriculum.medium"]

    requests = GapfillRequestsRepo(pg_database)
    # The seats track shares this queue (its intake field aside, filter here).
    own_fields = ("affiliated_university", "medium")
    pending = [
        r for r in requests.list_pending() if r.snapshot_id == snapshot1 and r.field in own_fields
    ]
    assert sorted(r.field for r in pending) == ["affiliated_university", "medium"]
    by_field = {r.field: r for r in pending}
    assert by_field["medium"].predicate == "curriculum.medium"
    assert by_field["affiliated_university"].predicate == "curriculum.affiliated_university"
    assert all(r.attempts == 1 for r in pending)
    # The attributed programme's snapshot queued nothing on this track.
    assert [
        r for r in requests.list_pending() if r.snapshot_id == snapshot2 and r.field in own_fields
    ] == []

    # Second cycle: pending dedupe — still one row per field, still attempt 1.
    materialise_from_database(pg_database, registry=None)
    pending = [
        r for r in requests.list_pending() if r.snapshot_id == snapshot1 and r.field in own_fields
    ]
    assert sorted(r.field for r in pending) == ["affiliated_university", "medium"]
    assert all(r.attempts == 1 for r in pending)

    # Consumed below the bound, then parked in the cooldown ledger: the next
    # cycle must not re-queue the medium request while cooled.
    requests.consume(by_field["medium"].id, ex1, produced_value=False, max_attempts=2)
    GapfillCooldownsRepo(pg_database).record_stall(
        snapshot1,
        "medium",
        reason="test_cooldown",
        max_attempts=3,
        backoff_s=3600,
        max_backoff_s=86400,
    )
    materialise_from_database(pg_database, registry=None)
    settled = requests.get(by_field["medium"].id)
    assert settled is not None and settled.status == "consumed" and settled.attempts == 1
