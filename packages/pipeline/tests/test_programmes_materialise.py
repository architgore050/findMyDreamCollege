"""``fmd programmes materialise`` — the reusable, on-demand materialisation.

The crawl-path stage was the only writer before W8, so claims verified after a
crawl never became programme rows. These tests pin the extracted function in
``fmd/ingest/materialise.py``: same contract as the stage (offline, fake repos),
plus the plan/idempotency/aggregate-guard behaviour the CLI exposes.
"""

from __future__ import annotations

import json
from pathlib import Path

from fmd.db.repositories import ProgrammeCreate, ProgrammeRecord
from fmd.ingest.materialise import (
    STALE_BELOW_FOLD_THRESHOLD,
    STALE_NO_CURRENT_ENTRY,
    STALE_PROGRAMME_MERGED,
    materialise_programmes,
)
from fmd.ingest.programmes import (
    AGGREGATE_SEATS_REFUSED,
    ATTRIBUTE_FIELDS,
    DOCUMENT_TITLE_REFUSED,
    DUPLICATE_PROGRAMME_MERGED,
    ProgrammeMapping,
    field_for_predicate_map,
    programme_drafts,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "programmes"
REGISTRY_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def claim(
    claim_id: int,
    entity_id: int,
    predicate: str,
    value,
    *,
    unit: str | None = None,
    status: str = "supported",
    method: str = "extracted",
    confidence: float = 0.9,
    document_role: str = "evidence",
    superseded_by: int | None = None,
) -> dict:
    return {
        "id": claim_id,
        "entity_id": entity_id,
        "predicate": predicate,
        "value": value,
        "unit": unit,
        "confidence": confidence,
        "method": method,
        "verification_status": status,
        "document_role": document_role,
        "superseded_by": superseded_by,
    }


class FakeEntities:
    """Duck-typed EntitiesRepo (get / find / find_normalised)."""

    def __init__(self, rows: dict[int, dict]) -> None:
        self.rows = rows

    def get(self, entity_id: int):
        row = self.rows.get(entity_id)
        from types import SimpleNamespace

        return SimpleNamespace(id=entity_id, **row) if row else None

    def find(self, kind: str, canonical_name: str):
        from types import SimpleNamespace

        for entity_id, row in self.rows.items():
            if row["kind"] == kind and row["canonical_name"] == canonical_name:
                return SimpleNamespace(id=entity_id, **row)
        return None

    def find_normalised(self, kind: str, normalised_name: str):
        from types import SimpleNamespace

        for entity_id, row in self.rows.items():
            if row["kind"] == kind and row.get("normalised_name") == normalised_name:
                return SimpleNamespace(id=entity_id, **row)
        return None


class FakeProgrammes:
    """Duck-typed ProgrammesRepo with a key lookup and an upsert spy."""

    def __init__(self, claims: list[dict]) -> None:
        self.claims = claims
        self.rows: dict[tuple[int, str], ProgrammeRecord] = {}
        self.upsert_calls = 0
        self.scope_updates: list[dict] = []

    def materialisation_claims(self, *, inventory_evidence_predicates=()) -> list[dict]:
        return [dict(item) for item in self.claims]

    def get_by_key(self, institution_id: int, normalised_name: str) -> ProgrammeRecord | None:
        return self.rows.get((institution_id, normalised_name))

    def list_for_institution(self, institution_id: int) -> list[ProgrammeRecord]:
        return [row for (iid, _key), row in sorted(self.rows.items()) if iid == institution_id]

    def list_all(self) -> list[ProgrammeRecord]:
        return [row for _key, row in sorted(self.rows.items())]

    def update_scope(self, programme_id: int, **kwargs):
        row = next(row for row in self.rows.values() if row.id == programme_id)
        self.scope_updates.append({"programme_id": programme_id, **kwargs})
        for key, value in kwargs.items():
            setattr(row, key, value)
        return row

    def upsert(self, programme) -> tuple[ProgrammeRecord, bool]:
        self.upsert_calls += 1
        key = (programme.institution_id, programme.normalised_name)
        created = key not in self.rows
        record = ProgrammeRecord(id=len(self.rows) + 1, created_at=None, **programme.model_dump())
        self.rows[key] = record
        return record, created

    def merge_into(
        self, source_id: int, target_id: int, *, inheritable_predicates=None
    ) -> dict[str, int]:
        source_key = next((key for key, row in self.rows.items() if row.id == source_id), None)
        target_key = next((key for key, row in self.rows.items() if row.id == target_id), None)
        if source_key is None:
            return {"cost_items_moved": 0, "field_sources_inherited": 0, "rows_deleted": 0}
        assert target_key is not None
        source = self.rows[source_key]
        target = self.rows[target_key]
        # Mirror the real repo: only identity (name/recognition) sources fold.
        if inheritable_predicates is None:
            from fmd.ingest.programmes import (
                ProgrammeMapping,
                merge_inheritable_predicates,
            )

            allowed = merge_inheritable_predicates(ProgrammeMapping.from_params(None))
        else:
            allowed = frozenset(inheritable_predicates)
        inherited = {
            key: value
            for key, value in source.field_sources.items()
            if key not in target.field_sources and key in allowed
        }
        self.rows[target_key] = target.model_copy(
            update={"field_sources": {**target.field_sources, **inherited}}
        )
        del self.rows[source_key]
        return {
            "cost_items_moved": 0,
            "field_sources_inherited": len(inherited),
            "rows_deleted": 1,
        }


INSTITUTIONS = {
    1: {
        "kind": "institution",
        "canonical_name": "Stanley College",
        "normalised_name": "stanley college",
    },
    2: {
        "kind": "institution",
        "canonical_name": "Adesh University",
        "normalised_name": "adesh university",
    },
    3: {
        "kind": "institution",
        "canonical_name": "Affiliating University",
        "normalised_name": "affiliating university",
    },
}


def _programmes(claims: list[dict]) -> FakeProgrammes:
    return FakeProgrammes(claims)


def _entities() -> FakeEntities:
    return FakeEntities(INSTITUTIONS)


# ----------------------------------------------------------------- creation


def test_materialise_creates_rows_with_field_sources() -> None:
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "seats.intake", 20, unit="count"),
            claim(3, 1, "curriculum.duration_months", 48, unit="months"),
            claim(4, 1, "curriculum.internship_months", 6, unit="months"),
        ]
    )
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.claims == 4
    assert result.created == 1 and result.updated == 0 and result.unchanged == 0
    assert len(result.entries) == 1
    entry = result.entries[0]
    assert entry.action == "create" and entry.written
    assert entry.field_sources == {
        "seats.programme_name": "1",
        "seats.intake": "2",
        "curriculum.duration_months": "3",
        "curriculum.internship_months": "4",
    }
    stored = repo.rows[(1, "bsc mlt")]
    assert stored.seats == 20 and stored.duration_months == 48
    assert stored.internship_months == 6.0


def test_missing_fields_stay_null_and_nothing_is_invented() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    stored = repo.rows[(1, "bsc mlt")]
    assert stored.seats is None
    assert stored.duration_months is None
    assert stored.internship_months is None
    assert stored.medium is None
    assert stored.recognition_status == "unknown"
    assert stored.field_sources == {"seats.programme_name": "1"}


# --------------------------------------------------------------- idempotency


def test_rerun_is_idempotent_and_skips_unchanged_rows() -> None:
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "seats.intake", 20, unit="count"),
        ]
    )
    first = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))
    assert first.created == 1

    again = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))
    assert again.created == 0
    assert again.updated == 0
    assert again.unchanged == 1
    assert again.written == 0
    assert repo.upsert_calls == 1  # the unchanged row was not rewritten
    assert len(repo.rows) == 1  # no duplicates


def test_force_rewrites_unchanged_rows() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    forced = materialise_programmes(
        repo, _entities(), ProgrammeMapping.from_params(None), force=True
    )
    assert forced.unchanged == 0
    assert forced.written == 1 and forced.updated == 1
    # Counters count the forced rewrite as an update; the entry keeps its
    # unchanged action + forced flag (the CLI labels that combination
    # [updated], never [unchanged][forced]).
    assert forced.entries[0].forced is True
    assert forced.entries[0].action == "unchanged"
    assert repo.upsert_calls == 2
    assert len(repo.rows) == 1


def test_changed_claim_updates_field_sources_and_reports_the_field() -> None:
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "seats.intake", 20, unit="count"),
        ]
    )
    materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    # A correction lands: the old claim is superseded, a new one replaces it.
    repo.claims = [
        claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
        claim(2, 1, "seats.intake", 20, unit="count", superseded_by=9),
        claim(9, 1, "seats.intake", 60, unit="count"),
    ]
    again = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert again.updated == 1 and again.unchanged == 0
    entry = again.entries[0]
    changes = {change.field: change for change in entry.changed_fields}
    assert set(changes) == {"seats"}
    assert changes["seats"].old_claim_id == "2"
    assert changes["seats"].new_claim_id == "9"
    stored = repo.rows[(1, "bsc mlt")]
    assert stored.seats == 60
    assert stored.field_sources["seats.intake"] == "9"


def test_dry_run_writes_nothing_and_reports_the_plan() -> None:
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "seats.intake", 20, unit="count"),
        ]
    )
    result = materialise_programmes(
        repo, _entities(), ProgrammeMapping.from_params(None), dry_run=True
    )

    assert repo.upsert_calls == 0
    assert result.dry_run is True
    assert result.written == 1 and result.created == 1  # the plan, not the write
    assert result.entries[0].written is False
    assert result.entries[0].record_id is None
    assert not repo.rows  # nothing landed


# --------------------------------------------- the aggregate-vs-row guard (W8)


def _fixture_claims() -> list[dict]:
    payload = json.loads((FIXTURES / "seat_matrix_row_plus_total.json").read_text())
    return payload["claims"]


def test_row_intake_lands_and_aggregate_total_is_refused_with_a_reason() -> None:
    """Acceptance 5: one document, seats.intake=20 (row) and seats.total=195.

    Only 20 may land on the programme; 195 is an institution-level aggregate
    (a printed Total row). It is discarded with an explicit reason — the claim
    itself stays in ``claims`` (append-only evidence is never lost).
    """
    repo = _programmes(_fixture_claims())
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    entry = result.entries[0]
    assert entry.normalised_name == "bsc mlt"
    assert entry.seats == 20
    assert entry.field_sources == {"seats.programme_name": "1", "seats.intake": "2"}
    stored = repo.rows[(1, "bsc mlt")]
    assert stored.seats == 20
    assert stored.field_sources.get("seats.total") is None

    assert len(result.aggregates_refused) == 1
    refusal = result.aggregates_refused[0]
    assert refusal.claim_id == "3"
    assert refusal.value == 195
    assert refusal.reason == AGGREGATE_SEATS_REFUSED
    assert refusal.institution_id == 1
    # The refusal is also visible in the plan's rejection list.
    reasons = [item["reason"] for item in result.rejected]
    assert AGGREGATE_SEATS_REFUSED in reasons


def test_document_with_only_an_aggregate_leaves_seats_null() -> None:
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "seats.total", 195, unit="count"),
        ]
    )
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    stored = repo.rows[(1, "bsc mlt")]
    assert stored.seats is None  # UNKNOWN is a value; a wrong number is worse
    assert len(result.aggregates_refused) == 1


def test_pure_layer_reports_the_aggregate_refusal() -> None:
    drafts, rejected = programme_drafts(_fixture_claims(), ProgrammeMapping.from_params(None))
    assert drafts[0].seats == 20
    assert any(item.get("reason") == AGGREGATE_SEATS_REFUSED for item in rejected)


# ------------------------------------------------------- ER name grouping (W8)


def test_alias_confirmed_names_collapse_into_one_programme() -> None:
    """`B.Sc. MLT` and `Bachelor of Medical Laboratory Technology (BMLT)` are
    registry-confirmed aliases: one row, no duplicate, no review flag."""
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(
                2,
                1,
                "curriculum.programme_name",
                "Bachelor of Medical Laboratory Technology (BMLT)",
            ),
            claim(3, 1, "seats.intake", 20, unit="count"),
        ]
    )
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert len(result.entries) == 1
    assert result.entries[0].normalised_name == "bsc mlt"
    assert result.entries[0].needs_review is False
    assert len(repo.rows) == 1


def test_unconfirmed_similar_names_stay_separate_and_flagged() -> None:
    """Similar but undeclared: still two rows, both needs_review.

    (The singular/plural pair is now a declared synonym group; the honours
    variant at the 0.5 distinctive floor is the undeclared leftover.)
    """
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "curriculum.programme_name", "B.Sc. MLT (Hons)"),
        ]
    )
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert len(result.entries) == 2
    assert all(entry.needs_review for entry in result.entries)
    assert all(
        any("possible_duplicate_programme_name" in reason for reason in entry.review_reasons)
        for entry in result.entries
    )
    assert len(repo.rows) == 2


def test_declared_synonyms_fold_an_existing_duplicate_row() -> None:
    """A row materialised before the synonym group existed is folded, audited."""
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "curriculum.programme_name", "Bachelor of Medical Laboratory Sciences"),
            claim(3, 1, "seats.intake", 40, unit="count"),
        ]
    )
    stale, _created = repo.upsert(
        ProgrammeCreate(
            institution_id=1,
            name="Bachelor of Medical Laboratory Sciences",
            credential_level="degree",
            normalised_name="bsc mls",
            needs_review=True,
            review_reasons=["attribute_programme_ambiguous"],
        )
    )
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.merged == 1
    assert [(key, row.id) for key, row in repo.rows.items()] == [((1, "bsc mlt"), 2)]
    assert stale.id not in {row.id for row in repo.rows.values()}
    survivor = repo.rows[(1, "bsc mlt")]
    assert survivor.needs_review is False
    merge = next(item for item in result.rejected if item.get("merge") == "folded")
    assert merge["merged_rows"] == {
        "cost_items_moved": 0,
        "field_sources_inherited": 0,
        "rows_deleted": 1,
    }


def test_nothing_to_fold_suppressed_when_no_stored_duplicate_exists() -> None:
    """Fix 4 (phase 2): with no stored row for the folded pair, the pass
    emits no ``nothing_to_fold`` audit line — a second pass is silent, and
    the merged counter is unchanged (the echo was never counted)."""
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "curriculum.programme_name", "Bachelor of Medical Laboratory Sciences"),
            claim(3, 1, "seats.intake", 40, unit="count"),
        ]
    )
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.merged == 0
    assert not any(item.get("merge") == "nothing_to_fold" for item in result.rejected)
    assert not any(item.get("reason") == DUPLICATE_PROGRAMME_MERGED for item in result.rejected)


def test_nothing_to_fold_kept_when_row_exists_but_fold_declined() -> None:
    """When the stored row exists but the fold is declined (here the stored
    row IS the recorded survivor), ``nothing_to_fold`` stays audited."""
    from types import SimpleNamespace

    from fmd.ingest.materialise import _fold_existing_duplicates

    class StubProgrammes:
        def get_by_key(self, institution_id, normalised_name):
            return SimpleNamespace(id=5)

    rejected = [
        {
            "reason": DUPLICATE_PROGRAMME_MERGED,
            "entity_id": 1,
            "normalised_name": "bsc mls",
            "merged_into_normalised_name": "bsc mlt",
        }
    ]
    merged = _fold_existing_duplicates(
        StubProgrammes(),
        rejected,
        {(1, "bsc mlt"): 5},
        lookup_available=True,
        dry_run=False,
    )
    assert merged == 0
    assert rejected[0]["merge"] == "nothing_to_fold"


def test_synonym_fold_is_planned_only_in_a_dry_run() -> None:
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "curriculum.programme_name", "Bachelor of Medical Laboratory Sciences"),
        ]
    )
    repo.upsert(
        ProgrammeCreate(
            institution_id=1,
            name="Bachelor of Medical Laboratory Sciences",
            credential_level="degree",
            normalised_name="bsc mls",
            needs_review=True,
        )
    )
    result = materialise_programmes(
        repo, _entities(), ProgrammeMapping.from_params(None), dry_run=True
    )

    assert result.merged == 1
    assert len(repo.rows) == 1  # unchanged: nothing written, nothing folded
    assert any(item.get("merge") == "planned" for item in result.rejected)


# ------------------------------------- stale-key reconciliation (rename drift)


def _stale_row(repo: FakeProgrammes, **overrides) -> ProgrammeRecord:
    payload = {
        "institution_id": 1,
        "name": "3. B.Sc. MLT",
        "credential_level": "degree",
        "normalised_name": "3 b sc mlt",
        "needs_review": True,
        "review_reasons": ["possible_duplicate_programme_name"],
        **overrides,
    }
    record, _created = repo.upsert(ProgrammeCreate(**payload))
    return record


def test_renamed_programme_row_is_folded_into_its_current_row() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    stale = _stale_row(repo)

    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.merged == 1
    assert [(key, row.id) for key, row in repo.rows.items()] == [((1, "bsc mlt"), 2)]
    assert stale.id not in {row.id for row in repo.rows.values()}
    audit = result.reconciliations[0]
    assert audit["reason"] == STALE_PROGRAMME_MERGED
    assert audit["merge"] == "folded"
    assert audit["programme_id"] == stale.id
    assert audit["merged_into_normalised_name"] == "bsc mlt"
    assert audit["merged_rows"]["rows_deleted"] == 1
    # The audit is part of the reported result, not a side channel.
    payload = result.as_dict()
    assert payload["merged"] == 1
    assert payload["reconciliations"][0]["merge"] == "folded"


def test_two_current_rows_are_never_merged() -> None:
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "seats.programme_name", "B.Sc. Nursing"),
        ]
    )
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.merged == 0
    assert result.reconciliations == ()
    assert len(repo.rows) == 2


def test_stale_reconciliation_is_idempotent() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    _stale_row(repo)

    first = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))
    second = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert first.merged == 1
    assert second.merged == 0
    assert second.reconciliations == ()
    assert len(repo.rows) == 1


def _orphan_row(repo: FakeProgrammes) -> ProgrammeRecord:
    """A scoreable-looking row whose institution produces no draft this run."""
    record, _created = repo.upsert(
        ProgrammeCreate(
            institution_id=2,
            name="B.Sc. Medical Laboratory Technology",
            credential_level="degree",
            normalised_name="bsc mlt",
            in_scope=True,
            needs_review=False,
            review_reasons=[],
            field_sources={"curriculum.programme_name": "1301", "seats.intake": "1302"},
        )
    )
    return record


def test_orphan_row_with_no_current_entry_is_parked_not_folded_or_deleted() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    orphan = _orphan_row(repo)

    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.merged == 0
    assert result.parked == 1
    stored = repo.get_by_key(2, "bsc mlt")
    assert stored is not None and stored.id == orphan.id  # kept, never deleted
    assert stored.needs_review is True
    assert STALE_NO_CURRENT_ENTRY in stored.review_reasons
    assert stored.in_scope is True  # scope preserved; review alone gates scoring
    audit = next(entry for entry in result.reconciliations if entry["programme_id"] == orphan.id)
    assert audit["reason"] == STALE_NO_CURRENT_ENTRY
    assert audit["park"] == "parked"


def test_orphan_parking_is_idempotent() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    _orphan_row(repo)

    first = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))
    updates_after_first = len(repo.scope_updates)
    second = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert first.parked == 1
    assert second.parked == 0
    assert second.merged == 0
    assert all(entry["programme_id"] != 1 for entry in second.reconciliations)
    assert len(repo.scope_updates) == updates_after_first
    stored = repo.get_by_key(2, "bsc mlt")
    assert stored is not None and stored.needs_review is True
    assert stored.review_reasons.count(STALE_NO_CURRENT_ENTRY) == 1


def test_orphan_parking_is_planned_only_in_a_dry_run() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    _orphan_row(repo)

    result = materialise_programmes(
        repo, _entities(), ProgrammeMapping.from_params(None), dry_run=True
    )

    assert result.parked == 1
    assert result.reconciliations[-1]["park"] == "planned"
    stored = repo.get_by_key(2, "bsc mlt")
    assert stored is not None and stored.needs_review is False
    assert repo.scope_updates == []


def test_below_fold_threshold_stale_row_is_parked_never_folded() -> None:
    """B.Sc. Fabric & Apparel (stale) must not fold into an unrelated current
    row: ratio below the 0.75 floor parks it with the stale reason."""
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    stale, _created = repo.upsert(
        ProgrammeCreate(
            institution_id=1,
            name="B.Sc. Fabric & Apparel",
            credential_level="degree",
            normalised_name="b sc fabric apparel",
            in_scope=True,
            needs_review=False,
            review_reasons=[],
        )
    )

    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.merged == 0
    assert result.parked == 1
    stored = repo.get_by_key(1, "b sc fabric apparel")
    assert stored is not None and stored.id == stale.id  # kept, never folded
    assert stored.needs_review is True
    assert STALE_BELOW_FOLD_THRESHOLD in stored.review_reasons
    audit = next(entry for entry in result.reconciliations if entry["programme_id"] == stale.id)
    assert audit["reason"] == STALE_BELOW_FOLD_THRESHOLD
    assert audit["fold_ratio"] < 0.75
    assert audit["fold_threshold"] == 0.75
    assert audit["candidate_merged_into_normalised_name"] == "bsc mlt"

    second = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))
    assert second.parked == 0
    assert second.merged == 0


def test_genuine_bsc_mlt_to_bsc_mls_stale_fold_still_folds() -> None:
    """Ratio 0.857 ("bsc mlt" -> "bsc mls") clears the 0.75 floor."""
    repo = _programmes(
        [claim(1, 1, "seats.programme_name", "Bachelor of Medical Laboratory Sciences")]
    )
    stale, _created = repo.upsert(
        ProgrammeCreate(
            institution_id=1,
            name="B.Sc. MLT",
            credential_level="degree",
            normalised_name="bsc mlt",
            needs_review=True,
            review_reasons=["possible_duplicate_programme_name"],
        )
    )

    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.merged == 1
    assert result.parked == 0
    assert repo.get_by_key(1, "bsc mls") is not None
    assert repo.get_by_key(1, "bsc mlt") is None
    audit = result.reconciliations[0]
    assert audit["programme_id"] == stale.id
    assert audit["fold_ratio"] >= 0.75


def test_stale_row_attribute_sources_do_not_survive_on_the_survivor() -> None:
    """Fix 1 (phase 2): a stale fold inherits identity only, never attributes.

    The stale row's internship source was qualified for the stale draft;
    copying it onto the survivor would cite a claim that does not prove the
    survivor. Name/recognition identity sources still fold.
    """
    repo = _programmes(
        [
            claim(1, 1, "seats.programme_name", "B.Sc. MLT"),
            claim(2, 1, "seats.intake", 20, unit="count"),
        ]
    )
    _stale_row(
        repo,
        field_sources={
            "seats.intake": "90",  # the survivor's current claim wins
            "curriculum.internship_months": "91",  # attribute: never inherited
            "curriculum.programme_name": "93",  # identity: folds
        },
    )

    materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    survivor = repo.rows[(1, "bsc mlt")]
    assert survivor.field_sources["seats.intake"] == "2"
    assert "curriculum.internship_months" not in survivor.field_sources
    assert survivor.field_sources["curriculum.programme_name"] == "93"


def test_stale_reconciliation_is_planned_only_in_a_dry_run() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    _stale_row(repo)

    result = materialise_programmes(
        repo, _entities(), ProgrammeMapping.from_params(None), dry_run=True
    )

    assert result.merged == 1
    assert result.reconciliations[0]["merge"] == "planned"
    assert len(repo.rows) == 1  # nothing folded in a dry run


# ---------------------------------- document-title retirement (drained13ad)


def _title_row(repo: FakeProgrammes, name: str, **overrides) -> ProgrammeRecord:
    payload = {
        "institution_id": 1,
        "name": name,
        "credential_level": "degree",
        "normalised_name": name.casefold(),
        "in_scope": True,
        "needs_review": False,
        **overrides,
    }
    record, _created = repo.upsert(ProgrammeCreate(**payload))
    return record


def test_document_title_row_is_retired_with_an_audit_entry() -> None:
    """A stored syllabus row is parked, audited; a real programme is untouched."""
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    title = _title_row(
        repo,
        "SYLLABUS FOR DMLT COURSE",
        field_sources={"curriculum.programme_name": "90"},
    )

    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    stored = repo.get_by_key(1, title.normalised_name)
    assert stored is not None
    assert stored.in_scope is False
    assert stored.scope_reason == DOCUMENT_TITLE_REFUSED
    assert stored.scope_tier == "rule"
    assert stored.needs_review is False
    assert result.retired == 1
    audit = next(entry for entry in result.reconciliations if entry["programme_id"] == title.id)
    assert audit["reason"] == DOCUMENT_TITLE_REFUSED
    assert audit["claim_id"] == "90"
    assert audit["name"] == "SYLLABUS FOR DMLT COURSE"
    assert audit["retire"] == "retired"
    # A genuine programme is neither retired nor merged into the title row.
    genuine = repo.get_by_key(1, "bsc mlt")
    assert genuine is not None and genuine.in_scope is True
    assert result.merged == 0


def test_document_title_retirement_is_idempotent() -> None:
    repo = _programmes([claim(1, 1, "seats.programme_name", "B.Sc. MLT")])
    _title_row(repo, "B.Sc(MLT) Syllabus 2018-2019")

    first = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))
    second = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert first.retired == 1
    assert second.retired == 0
    assert second.reconciliations == ()
    assert len(repo.scope_updates) == 1  # the second pass wrote nothing


def test_document_title_retirement_is_planned_only_in_a_dry_run() -> None:
    repo = _programmes([])
    title = _title_row(repo, "REGULATIONS 2019")

    result = materialise_programmes(
        repo, _entities(), ProgrammeMapping.from_params(None), dry_run=True
    )

    assert result.retired == 1
    assert result.reconciliations[0]["retire"] == "planned"
    assert repo.get_by_key(1, title.normalised_name).in_scope is True
    assert repo.scope_updates == []


def test_document_title_claim_never_creates_a_row() -> None:
    repo = _programmes([claim(1, 1, "curriculum.programme_name", "SYLLABUS FOR DMLT COURSE")])

    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert repo.rows == {}
    assert result.entries == ()
    assert any(entry.get("reason") == DOCUMENT_TITLE_REFUSED for entry in result.rejected)


# ------------------------------------------------- evidence completeness (W8)


def test_evidence_completeness_counts_fields_and_registry_components(registry) -> None:
    """The list view's completeness: 6 materialisation fields, registry components."""
    from fmd.ingest.materialise import evidence_completeness

    mapping = ProgrammeMapping.from_params(None)
    institution_claims = [
        claim(1, 2, "curriculum.programme_name", "BMLS"),
        claim(2, 2, "curriculum.internship_months", 6, unit="months"),
        claim(3, 2, "accreditation.naac_grade", "A+"),
        claim(4, 2, "seats.total", 195, unit="count"),
        claim(5, 2, "fee.tuition", 95000, unit="INR"),  # no component; not a materialised field
        claim(6, 2, "seats.intake", 60, unit="count"),
    ]
    completeness = evidence_completeness(institution_claims, mapping, registry.predicates)

    assert completeness.fields_total == len(ATTRIBUTE_FIELDS) == 6
    assert completeness.fields_backed == 5  # name, credential_level, seats, aggregate, internship
    assert set(completeness.backed_fields) == {
        "name",
        "credential_level",
        "seats",
        "seats_total_aggregate",
        "internship_months",
    }
    # credential_level rides on the name claim, never on a claim of its own.
    assert completeness.backed_fields[0] == "name"
    assert "academic_quality" in completeness.components_backed
    assert "clinical_training" in completeness.components_backed
    # admission_realism is backed by the row-scoped seats.intake only: the
    # aggregate seats.total is counted as an attribute but is never scored, so
    # an institution-wide total cannot become a programme value.
    assert "admission_realism" in completeness.components_backed
    without_row_intake = evidence_completeness(
        [item for item in institution_claims if item["predicate"] != "seats.intake"],
        mapping,
        registry.predicates,
    )
    assert "admission_realism" not in without_row_intake.components_backed
    assert completeness.components_total == 7  # the committed weights.yaml sub-scores


def test_field_for_predicate_map_covers_every_consumed_predicate() -> None:
    mapping = ProgrammeMapping.from_params(None)
    bridge = field_for_predicate_map(mapping)
    assert bridge["seats.intake"] == "seats"
    assert bridge["seats.sanctioned"] == "seats"
    assert bridge["seats.total"] == "seats_total_aggregate"
    assert bridge["seats.duration_months"] == "duration_months"
    assert bridge["curriculum.duration_months"] == "duration_months"
    assert bridge["curriculum.internship_months"] == "internship_months"
    for predicate in mapping.name_predicates:
        assert bridge[predicate] == "name"


# ------------------------------------------- unresolvable entities still refused


def test_unresolvable_institution_is_refused_by_the_reusable_function() -> None:
    repo = _programmes([claim(1, 99, "seats.programme_name", "B.Sc. MLT")])
    result = materialise_programmes(repo, _entities(), ProgrammeMapping.from_params(None))

    assert result.entries == ()
    assert any(item["reason"] == "entity_unresolvable" for item in result.rejected)
    assert not repo.rows
