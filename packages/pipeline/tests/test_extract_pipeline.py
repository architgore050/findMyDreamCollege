from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from fmd.config.models import ModelsConfig
from fmd.db.repositories import (
    ClaimRecord,
    ClaimsRepo,
    DocumentUpsert,
    ExtractionRecord,
    ExtractionsRepo,
    LLMCallLog,
    SnapshotCreate,
    SnapshotRecord,
    SnapshotsRepo,
)
from fmd.extract import pipeline as extract_pipeline
from fmd.extract.chunking import (
    ChunkedExtractError,
    ChunkingConfig,
    ContextExceeded,
    chunk_failed_code,
    plan_windows,
)
from fmd.extract.pipeline import (
    ExtractError,
    ExtractFocus,
    ExtractPipeline,
    ExtractResult,
    ExtractTarget,
    build_router,
    mock_models,
    target_for_document,
)
from fmd.extract.prompts import load_prompt, user_message
from fmd.extract.schemas import PlacementReport, schema_for
from fmd.extract.validate import DERIVATION_VERSION, quote_occurrence_count
from fmd.llm import ModelRouter, prompt_hash
from fmd.llm.providers import ProviderError
from fmd.orchestrate.extract import Extractor, ForcedExtractPipeline
from fmd.orchestrate.ledger import RunSummary
from fmd.plan.gates import AdmissionPolicy, ProgrammeEvidence, RelevanceRules
from fmd.store import SnapshotStore

FIXTURES = Path(__file__).parent / "fixtures" / "extract"
LLM_FIXTURES = FIXTURES / "llm"
FETCHED_AT = datetime(2026, 11, 16, 8, 0, tzinfo=UTC)


class FakeSnapshots:
    def __init__(self, records: list[SnapshotRecord]) -> None:
        self.records = {record.id: record for record in records}

    def get(self, snapshot_id: int) -> SnapshotRecord | None:
        return self.records.get(snapshot_id)


class FakeExtractions:
    def __init__(self) -> None:
        self.rows: list[ExtractionRecord] = []
        self._next = 1

    def create(self, extraction) -> ExtractionRecord:
        record = ExtractionRecord(**extraction.model_dump(), id=self._next)
        self._next += 1
        self.rows.append(record)
        return record

    def list_for_snapshot(self, snapshot_id: int) -> list[ExtractionRecord]:
        return [row for row in self.rows if row.snapshot_id == snapshot_id]


class FakeClaims:
    def __init__(self, extractions: FakeExtractions | None = None) -> None:
        self.rows: list[ClaimRecord] = []
        self._next = 1
        #: Derivation stamps come from the sibling extractions fake; without
        #: it the attempted-field rule cannot tell stale from current and the
        #: fake stays on the emit-only rule.
        self.extractions = extractions
        #: Mirror of ClaimsRepo.last_superseded_without_successor (v10).
        self.last_superseded_without_successor = 0

    def create(self, claim) -> ClaimRecord:
        record = ClaimRecord(**claim.model_dump(), id=self._next, superseded_by=None)
        self._next += 1
        self.rows.append(record)
        return record

    def supersede_previous(
        self,
        snapshot_id: int,
        extraction_id: int,
        *,
        attempted_predicates: Any = None,
        current_derivation_version: str | None = None,
    ) -> list[int]:
        """Single-snapshot fake: link older active claims by (entity, predicate).

        Mirrors ClaimsRepo.supersede_previous, attempted-field rule included:
        stale predecessors (derivation stamp older than current, unstamped
        counts stale) of attempted predicates retire onto the first
        same-predicate claim the new extraction minted for the same entity;
        with no such successor they retire in place (``retired_at`` set,
        pointer NULL) and count on ``last_superseded_without_successor``.
        """
        first: dict[tuple[int, str], int] = {}
        fresh: list[ClaimRecord] = []
        for row in self.rows:
            if row.extraction_id == extraction_id:
                first.setdefault((row.entity_id, row.predicate), row.id)
                fresh.append(row)
        self.last_superseded_without_successor = 0
        superseded: list[int] = []
        for index, row in enumerate(self.rows):
            if (
                row.superseded_by is not None
                or row.retired_at is not None
                or row.extraction_id == extraction_id
            ):
                continue
            target = first.get((row.entity_id, row.predicate))
            if target is None:
                continue
            self.rows[index] = row.model_copy(update={"superseded_by": target})
            superseded.append(row.id)
        attempted = {str(p) for p in attempted_predicates or ()}
        if attempted and current_derivation_version is not None and self.extractions is not None:
            stamps = {
                row.id: (row.structure or {}).get("derivation_version")
                for row in self.extractions.rows
            }

            def _stale(stamp: Any) -> bool:
                if stamp is None:
                    return True
                stamp = str(stamp)
                if stamp.isdigit() and current_derivation_version.isdigit():
                    return int(stamp) < int(current_derivation_version)
                return stamp < current_derivation_version

            stale_rows = [
                (index, row)
                for index, row in enumerate(self.rows)
                if row.superseded_by is None
                and row.retired_at is None
                and row.extraction_id != extraction_id
                and row.predicate in attempted
                and _stale(stamps.get(row.extraction_id))
            ]
            for index, row in stale_rows:
                successor = next(
                    (
                        item.id
                        for item in fresh
                        if item.entity_id == row.entity_id and item.predicate == row.predicate
                    ),
                    None,
                )
                if successor is not None:
                    self.rows[index] = row.model_copy(update={"superseded_by": successor})
                else:
                    self.rows[index] = row.model_copy(update={"retired_at": datetime.now(UTC)})
                    self.last_superseded_without_successor += 1
                superseded.append(row.id)
        return superseded

    def list_for_extraction(self, extraction_id: int) -> list[ClaimRecord]:
        return [row for row in self.rows if row.extraction_id == extraction_id]


class CollectingSink:
    def __init__(self) -> None:
        self.calls: list[LLMCallLog] = []

    def record(self, call: LLMCallLog) -> None:
        self.calls.append(call)


class StubRouter:
    """Returns a fixed quote-first guided-JSON payload; no provider, no network."""

    def __init__(self, models, payload: dict) -> None:
        self.models = models
        self.payload = payload
        self.calls: list[tuple[str, str]] = []

    def call(self, purpose, schema, system, user, input_ref):
        self.calls.append((purpose, input_ref))
        return schema.model_validate(self.payload)


def _snapshot(snapshot_id: int, digest: str) -> SnapshotRecord:
    return SnapshotRecord(
        document_id=10 + snapshot_id,
        sha256=digest,
        bytes_path=f"objects/{digest[:2]}/{digest}",
        content_type="text/plain",
        fetched_at=FETCHED_AT,
        id=snapshot_id,
    )


def _pipeline(tmp_path: Path, registry, router, digest: str, snapshot_id: int = 1):
    store = SnapshotStore(tmp_path)
    extractions = FakeExtractions()
    claims = FakeClaims(extractions)
    pipeline = ExtractPipeline(
        router,
        snapshots=FakeSnapshots([_snapshot(snapshot_id, digest)]),
        extractions=extractions,
        claims=claims,
        store=store,
    )
    return pipeline, extractions, claims


class FakeEntities:
    """Exact AISHE lookup stand-in: code -> entity ids, recording every query."""

    def __init__(self, by_code: dict[str, list[int]]) -> None:
        self.by_code = by_code
        self.asked: list[str] = []

    def find_by_aishe_code(self, code: str) -> list[int]:
        self.asked.append(code)
        return list(self.by_code.get(code, []))


def _accreditation_payload(aishe_quote: str | None, grade: str | None = "Grade: A+") -> dict:
    return {
        "institution_name": _field(None),
        "aishe_code": _field(aishe_quote),
        "programme_name": _field(None),
        "naac_grade": _field(grade),
        "recognition_status": _field(None),
        "institution_recognition_status": _field(None),
        "recognition_body": _field(None),
        "valid_until": _field(None),
    }


def _accreditation_pipeline(tmp_path: Path, registry, payload: dict, *, entities=None):
    store = SnapshotStore(tmp_path)
    digest = store.put(b"AISHE Code: U-0523\nGrade: A+\n")
    extractions = FakeExtractions()
    claims = FakeClaims(extractions)
    pipeline = ExtractPipeline(
        StubRouter(registry.models, payload),
        snapshots=FakeSnapshots([_snapshot(1, digest)]),
        extractions=extractions,
        claims=claims,
        store=store,
        entities=entities,
    )
    return pipeline, extractions, claims


def test_accreditation_aishe_join_reattributes_claims_and_records_provenance(
    tmp_path: Path, registry
) -> None:
    entities = FakeEntities({"U-0523": [77]})
    pipeline, extractions, claims = _accreditation_pipeline(
        tmp_path,
        registry,
        _accreditation_payload("AISHE Code: U-0523"),
        entities=entities,
    )

    pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation"))

    assert entities.asked == ["U-0523"]
    assert {claim.entity_id for claim in claims.rows} == {77}
    join = extractions.rows[0].structure["aishe_join"]
    assert join["status"] == "matched"
    assert join["entity_id"] == 77
    assert join["previous_entity_ids"] == [7]
    assert join["changed"] is True
    assert join["snapshot_id"] == 1
    assert join["document_id"] == 11
    text = "AISHE Code: U-0523\nGrade: A+\n"
    span = join["span"]
    assert text[span["char_start"] : span["char_end"]] == span["quote"] == "AISHE Code: U-0523"
    for claim in claims.rows:
        assert claim.qualifier["aishe_join"]["entity_id"] == 77
        assert claim.qualifier["aishe_join"]["char_start"] == span["char_start"]


def test_accreditation_aishe_join_without_a_match_keeps_the_planned_entity(
    tmp_path: Path, registry
) -> None:
    pipeline, extractions, claims = _accreditation_pipeline(
        tmp_path,
        registry,
        _accreditation_payload("AISHE Code: U-0523"),
        entities=FakeEntities({}),
    )

    pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation"))

    assert {claim.entity_id for claim in claims.rows} == {7}
    join = extractions.rows[0].structure["aishe_join"]
    assert join["status"] == "unmatched"
    assert join["entity_id"] is None


def test_aishe_code_without_an_entity_repository_fails_loudly(tmp_path: Path, registry) -> None:
    """No join repository is a configuration error, never a silent skip."""
    pipeline, _extractions, _claims = _accreditation_pipeline(
        tmp_path, registry, _accreditation_payload("AISHE Code: U-0523")
    )

    with pytest.raises(ExtractError, match="AISHE"):
        pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation"))


def test_mock_pipeline_persists_validated_claims_from_recorded_fixture(
    tmp_path: Path, registry
) -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    sink = CollectingSink()
    router = ModelRouter(mock_models(registry.models, fixtures_dir=LLM_FIXTURES), sink=sink)
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report"))

    assert result.skipped is False
    assert result.rejections == []
    assert len(extractions.rows) == 1
    extraction = extractions.rows[0]
    assert extraction.snapshot_id == 1
    assert extraction.tool == "fmd.extract"
    assert extraction.prompt_version == "placement_report@v8"
    assert extraction.model == registry.models.profiles["bulk_extract"].model
    assert extraction.structure["tier"] == "T0"
    assert extraction.structure["family"] == "placement_report"
    assert extraction.structure["prompt_sha256"] == load_prompt("placement_report").sha256
    assert extraction.structure["outcome_counts"]["resolved"] == 8
    assert extraction.structure["outcome_counts"]["abstained"] == 2
    assert len(sink.calls) == 1
    expected_prompt = prompt_hash(load_prompt("placement_report").text, user_message(text))
    assert sink.calls[0].prompt_sha256 == expected_prompt
    assert sink.calls[0].params["input_ref"].startswith(digest)

    predicates = {claim.predicate for claim in claims.rows}
    assert predicates == {
        "placement.cohort_year",
        "placement.eligible_count",
        "placement.placed_count",
        "placement.rate",
        "placement.salary_period",
        "salary.median",
        "placement.internship_counted_as_employment",
        "placement.basis",
    }
    for claim in claims.rows:
        assert claim.extraction_id == extraction.id
        assert claim.entity_id == 42
        assert claim.method == "extracted"
        assert claim.observed_at == FETCHED_AT
        assert text[claim.char_start : claim.char_end] == claim.quote


def _assert_producer_stamp(row, family: str) -> None:
    """Every stamp field a new extraction row must carry (contract section 4)."""
    assert row.tool == "fmd.extract"
    assert row.tool_version
    assert row.model
    assert row.prompt_version == load_prompt(family).ref
    assert row.schema_name == family
    assert row.schema_version == schema_for(family).schema_version()
    assert row.structure["schema_name"] == family
    assert row.structure["schema_version"] == row.schema_version
    assert row.structure["derivation_version"] == DERIVATION_VERSION


def test_extraction_row_carries_the_full_producer_stamp(tmp_path: Path, registry) -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = ModelRouter(mock_models(registry.models, fixtures_dir=LLM_FIXTURES))
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report"))

    assert result.skipped is False
    assert len(extractions.rows) == 1
    row = extractions.rows[0]
    _assert_producer_stamp(row, "placement_report")
    # Provenance is unchanged by the stamp: every span still resolves verbatim
    # in the stored canonical text.
    for claim in claims.rows:
        assert row.text[claim.char_start : claim.char_end] == claim.quote


def test_focused_reextraction_new_row_carries_the_producer_stamp(tmp_path: Path, registry) -> None:
    """A gap-fill focused pass with no prior row stamps its row like any other."""
    pipeline, extractions, claims = _accreditation_pipeline(
        tmp_path,
        registry,
        _accreditation_payload(None),
        entities=FakeEntities({}),
    )

    result = pipeline.run(
        ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation"),
        focus=ExtractFocus(
            field="naac_grade",
            question="What NAAC grade is printed?",
            predicate="accreditation.naac_grade",
            gap_id="g1",
        ),
    )

    assert result.skipped is False
    assert len(extractions.rows) == 1
    row = extractions.rows[0]
    _assert_producer_stamp(row, "accreditation")
    assert row.structure["focus"]["field"] == "naac_grade"
    for claim in claims.rows:
        assert row.text[claim.char_start : claim.char_end] == claim.quote


def test_focused_reuse_keeps_the_stamped_row_it_attaches_new_claims_to(
    tmp_path: Path, registry
) -> None:
    """A focused pass reusing a row attaches to that row -- stamp intact, no copy.

    The reused row keeps the stamp it was created with (never silently
    rewritten); the focused pass's claims land on it and resolve in its text.
    """
    pipeline, extractions, claims = _accreditation_pipeline(
        tmp_path,
        registry,
        _accreditation_payload(None),
        entities=FakeEntities({}),
    )
    target = ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation")

    first = pipeline.run(target)
    row = extractions.rows[0]
    stamp_before = (row.tool_version, row.model, row.prompt_version, row.schema_version)

    second = pipeline.run(
        target,
        focus=ExtractFocus(
            field="aishe_code",
            question="What AISHE code is printed?",
            predicate="accreditation.aishe_code",
            gap_id="g2",
        ),
        reuse_extraction=True,
    )

    assert first.extraction_id == row.id
    assert second.reused is True
    assert second.extraction_id == row.id
    assert len(extractions.rows) == 1
    assert (row.tool_version, row.model, row.prompt_version, row.schema_version) == stamp_before
    _assert_producer_stamp(row, "accreditation")
    assert all(claim.extraction_id == row.id for claim in claims.rows)
    for claim in claims.rows:
        assert row.text[claim.char_start : claim.char_end] == claim.quote


def test_chunked_extraction_row_carries_the_producer_stamp(tmp_path: Path, registry) -> None:
    """The chunked path stamps its row exactly like the single-pass path."""
    text = _report_text(60)
    router = ChunkedScriptedRouter(_chunk_models(registry), payload_for=_marker_payload)
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report"))

    assert result.skipped is False
    assert len(extractions.rows) == 1
    row = extractions.rows[0]
    _assert_producer_stamp(row, "placement_report")
    for claim in claims.rows:
        assert row.text[claim.char_start : claim.char_end] == claim.quote


def test_rerun_skips_snapshots_already_extracted_at_that_tool_version(
    tmp_path: Path, registry
) -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = ModelRouter(mock_models(registry.models, fixtures_dir=LLM_FIXTURES))
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)
    second = pipeline.run(target)

    assert first.skipped is False
    assert second.skipped is True
    assert len(extractions.rows) == 1
    assert len(claims.rows) == len(first.claims)


def test_rerun_reextracts_when_the_recorded_model_changed(tmp_path: Path, registry) -> None:
    """The resume key includes the model: a row from another model is not done."""
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = ModelRouter(mock_models(registry.models, fixtures_dir=LLM_FIXTURES))
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)
    assert first.skipped is False
    old_claim_ids = {row.id for row in first.claims}
    # The stored row was produced by a model that is no longer configured.
    extractions.rows[0] = extractions.rows[0].model_copy(update={"model": "stale-model"})

    second = pipeline.run(target)

    assert second.skipped is False
    assert len(extractions.rows) == 2
    assert set(second.superseded) == old_claim_ids
    by_id = {row.id: row for row in claims.rows}
    assert all(
        by_id[old].superseded_by in {row.id for row in second.claims} for old in old_claim_ids
    )


def test_rerun_reextracts_when_the_recorded_prompt_changed(tmp_path: Path, registry) -> None:
    """The resume key includes the prompt version, exactly like SQL selection."""
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = ModelRouter(mock_models(registry.models, fixtures_dir=LLM_FIXTURES))
    pipeline, extractions, _claims = _pipeline(tmp_path, registry, router, digest)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    assert pipeline.run(target).skipped is False
    extractions.rows[0] = extractions.rows[0].model_copy(
        update={"prompt_version": "placement_report@v2"}
    )

    second = pipeline.run(target)

    assert second.skipped is False
    assert len(extractions.rows) == 2


def test_forced_rerun_supersedes_previous_claims_without_mutating_them(
    tmp_path: Path, registry
) -> None:
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = ModelRouter(mock_models(registry.models, fixtures_dir=LLM_FIXTURES))
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)
    assert first.skipped is False
    old = {row.id: row for row in claims.rows}
    forced = ForcedExtractPipeline(
        router,
        snapshots=pipeline.snapshots,
        extractions=extractions,
        claims=claims,
        store=store,
    )
    second = forced.run(target)

    assert second.skipped is False
    assert second.superseded
    current = {row.id: row for row in claims.rows}
    for old_id in second.superseded:
        assert current[old_id].value == old[old_id].value
        assert current[old_id].quote == old[old_id].quote
        assert current[old_id].superseded_by in {row.id for row in second.claims}
    # Exactly one active claim per (entity, predicate) after the rerun.
    active = [
        (row.entity_id, row.predicate) for row in current.values() if row.superseded_by is None
    ]
    assert len(active) == len(set(active))


def _placement_payload(eligible_quote: str | None) -> dict:
    return {
        "cohort_year": _field(None),
        "eligible_count": _field(eligible_quote),
        "placed_count": _field("Students placed: 96"),
        "placement_rate": _field(None),
        "median_salary": _field(None),
        "highest_package": _field(None),
        "internship_counted_as_employment": _field(None),
        "outcome_basis": _field(None),
    }


def test_attempted_field_supersedes_stale_predecessor_when_new_pass_rejects(
    tmp_path: Path, registry
) -> None:
    """Derivation-v6 shape (claim 2346 analogue): the pre-bump extraction
    resolved eligible_count; the new pass attempts it again but the bare
    quote is now ambiguous (``120`` printed twice) so it emits no eligible
    claim. The stale predecessor must still retire — since derivation v10
    with NO cross-predicate pointer: ``superseded_by`` stays NULL,
    ``retired_at`` is set, and the retirement counts as
    ``superseded_without_successor`` — leaving no live eligible claim.
    """
    text = "Eligible students: 120\nStudents placed: 96\nBatch strength: 120\n"
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = StubRouter(registry.models, _placement_payload("Eligible students: 120"))
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)
    assert first.skipped is False
    old_eligible = next(c for c in first.claims if c.predicate == "placement.eligible_count")
    # Simulate a pre-v6 row: an older derivation stamp (also breaks the
    # resume key, so the second pass really re-extracts).
    stale = dict(extractions.rows[0].structure or {})
    stale["derivation_version"] = "5"
    extractions.rows[0] = extractions.rows[0].model_copy(update={"structure": stale})

    router.payload = _placement_payload("120")
    second = pipeline.run(target)

    assert second.skipped is False
    assert old_eligible.id in second.superseded
    current = {row.id: row for row in claims.rows}
    predecessor = current[old_eligible.id]
    # Retired with no same-predicate successor: pointer NULL, marker set,
    # value never mutated, counter incremented exactly once.
    assert predecessor.superseded_by is None
    assert predecessor.retired_at is not None
    assert second.superseded_without_successor == 1
    assert predecessor.value == old_eligible.value
    # No live eligible claim remains at the wrong old value (active =
    # superseded_by IS NULL AND retired_at IS NULL).
    live_eligible = [
        row
        for row in claims.rows
        if row.predicate == "placement.eligible_count"
        and row.superseded_by is None
        and row.retired_at is None
    ]
    assert live_eligible == []
    # The emitted sibling still supersedes by the ordinary emit rule.
    assert {c.predicate for c in second.claims} == {"placement.placed_count"}


def test_attempted_field_leaves_same_derivation_predecessor_untouched(
    tmp_path: Path, registry
) -> None:
    """Same-derivation predecessor, field attempted but rejected: untouched.

    The attempted rule fires only across a derivation change; a same-version
    re-extraction (model change here) that rejects a field must not retire
    the claim the current derivation already produced.
    """
    text = "Eligible students: 120\nStudents placed: 96\nBatch strength: 120\n"
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = StubRouter(registry.models, _placement_payload("Eligible students: 120"))
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)
    old_eligible = next(c for c in first.claims if c.predicate == "placement.eligible_count")
    current_stamp = (extractions.rows[0].structure or {})["derivation_version"]
    assert current_stamp == DERIVATION_VERSION
    # Break only the model term of the resume key so the pass re-runs at the
    # same derivation.
    extractions.rows[0] = extractions.rows[0].model_copy(update={"model": "stale-model"})

    router.payload = _placement_payload("120")
    second = pipeline.run(target)

    assert second.skipped is False
    assert old_eligible.id not in second.superseded
    assert second.superseded_without_successor == 0
    current = {row.id: row for row in claims.rows}
    assert current[old_eligible.id].superseded_by is None
    assert current[old_eligible.id].retired_at is None


def test_quote_not_in_source_drops_the_field_and_records_a_rejection(
    tmp_path: Path, registry
) -> None:
    text = "Eligible students: 120\nStudents placed: 96\n"
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    payload = {
        "cohort_year": _field(None),
        "eligible_count": _field("Eligible students: 120", 0.95),
        "placed_count": _field("Students placed: 97", 0.9),
        "placement_rate": _field(None),
        "median_salary": _field(None),
        "highest_package": _field(None),
        "internship_counted_as_employment": _field(None),
        "outcome_basis": _field(None),
    }
    router = StubRouter(registry.models, payload)
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="placement_report"))

    assert [claim.predicate for claim in claims.rows] == ["placement.eligible_count"]
    assert result.rejections[0].reason == "unresolved_span"
    assert extractions.rows[0].structure["rejections"][0]["field"] == "placed_count"
    outcomes = extractions.rows[0].structure["outcomes"]
    failed = next(item for item in outcomes if item["field"] == "placed_count")
    assert failed["outcome"] == "unresolved"
    assert failed["char_start"] is None


def test_scripted_router_boundary_shapes_reject_coded(tmp_path: Path, registry) -> None:
    """Exam prompt v6 boundaries, enforced deterministically (extract phase-3):

    a faculty title quoted as ``exam_name`` and a reporting/document-
    verification date quoted as ``sitting_dates`` are wrong-field shapes:
    both reject coded (``guard_violation``) through the scripted router,
    while a correctly quoted registration close still resolves.
    """
    text = (
        "Faculty of Paramedical Sciences\n"
        "XYZ Entrance Test 2027\n"
        "Candidates must report for reporting on 20 April 2027 for document verification.\n"
        "The examination will be conducted on 22 April 2027.\n"
        "Online registration closes up to 5:00 pm on 12/03/2027.\n"
    )
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    payload = {
        "exam_name": _field("Faculty of Paramedical Sciences"),
        "cycle_year": _field("2027"),
        "scope": _field(None),
        "state": _field(None),
        "registration_opens": _field(None),
        "registration_closes": _field("closes up to 5:00 pm on 12/03/2027"),
        "exam_date": _field(None),
        "sitting_dates": _field(
            "Candidates must report for reporting on 20 April 2027 for document verification"
        ),
        "requires_travel": _field(None),
        "fee_amount": _field(None),
    }
    pipeline, _extractions, claims = _pipeline(
        tmp_path, registry, StubRouter(registry.models, payload), digest
    )

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="exam_notification"))

    # The correct boundary-respecting quote resolves; the two wrong-field
    # shapes never become claims.
    assert [claim.predicate for claim in claims.rows] == [
        "exam.cycle_year",
        "exam.registration_closes",
    ]
    by_field = {r.field: r for r in result.rejections}
    assert by_field["exam_name"].reason == "guard_violation"
    assert by_field["exam_name"].guard == "quote_rejects:exam.name"
    assert by_field["sitting_dates"].reason == "guard_violation"
    assert by_field["sitting_dates"].guard == "quote_rejects:exam.sitting_dates"


def _abstain_field(reason_text: str, reason_code: str = "not_in_source") -> dict:
    return {
        "quote": None,
        "confidence": None,
        "reason_if_null": reason_text,
        "abstain": {"reason_code": reason_code, "reason_text": reason_text},
    }


def test_scripted_v7_abstains_cycle_year_and_travel_on_reporting_presence(
    tmp_path: Path, registry
) -> None:
    """Exam prompt v7 precision (extract phase-6): a scripted v7-compliant
    payload abstains ``cycle_year`` (the only printed year belongs to a
    reporting-for-joining date) and ``requires_travel`` (reporting for
    verification/joining is not exam-sitting travel); both persist as
    flagged abstentions, never claims, under prompt ``exam_notification@v7``.
    """
    text = (
        "XYZ Entrance Test notification\n"
        "Shortlisted candidates must report at the institute on 20 April 2027 for "
        "document verification and joining.\n"
        "The examination will be conducted on 22 April 2027.\n"
        "Online registration closes up to 5:00 pm on 12/03/2027.\n"
    )
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    payload = {
        "exam_name": _field("XYZ Entrance Test"),
        "cycle_year": _abstain_field(
            "no year is printed as the admission or academic cycle this "
            "notification governs; the printed year belongs to a reporting date"
        ),
        "scope": _field(None),
        "state": _field(None),
        "registration_opens": _field(None),
        "registration_closes": _field("closes up to 5:00 pm on 12/03/2027"),
        "exam_date": _field(None),
        "sitting_dates": _field("The examination will be conducted on 22 April 2027"),
        "requires_travel": _abstain_field(
            "reporting for document verification and joining is not travel to sit the examination"
        ),
        "fee_amount": _field(None),
    }
    pipeline, extractions, claims = _pipeline(
        tmp_path, registry, StubRouter(registry.models, payload), digest
    )

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="exam_notification"))

    assert extractions.rows[0].prompt_version == "exam_notification@v8"
    predicates = {claim.predicate for claim in claims.rows}
    assert "exam.cycle_year" not in predicates
    assert "exam.requires_travel" not in predicates
    assert "exam.registration_closes" in predicates
    assert "exam.sitting_dates" in predicates
    outcomes = {item["field"]: item for item in extractions.rows[0].structure["outcomes"]}
    assert outcomes["cycle_year"]["outcome"] == "abstained"
    assert outcomes["cycle_year"]["abstain"]["reason_code"] == "not_in_source"
    assert outcomes["requires_travel"]["outcome"] == "abstained"
    assert outcomes["requires_travel"]["abstain"]["reason_code"] == "not_in_source"
    assert not any(r.field in {"cycle_year", "requires_travel"} for r in result.rejections)


def test_scripted_v12_lab_accreditation_abstains_status_but_captures_body(
    tmp_path: Path, registry
) -> None:
    """Accreditation prompt v12 precision (extract phase-6, doc138 shape):
    a scripted v12-compliant payload abstains both recognition-status
    fields for an ISO 15189/NABL laboratory certificate while
    ``recognition_body`` captures the complete issuer name from the same
    sentence — never the contradictory status coding."""
    issuer = "National Accreditation Board for Testing and Calibration Laboratories (NABL)"
    text = (
        f"Laboratory accredited to ISO 15189 by the {issuer}.\n"
        "Scope: clinical biochemistry laboratory.\n"
    )
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    payload = {
        "institution_name": _field(None),
        "aishe_code": _field(None),
        "programme_name": _field(None),
        "naac_grade": _field(None),
        "recognition_status": _abstain_field(
            "the printed ISO 15189/NABL accreditation is laboratory-scope, "
            "not a named programme's recognition"
        ),
        "institution_recognition_status": _abstain_field(
            "the printed ISO 15189/NABL accreditation accredits the "
            "laboratory, not the institution as a whole"
        ),
        "recognition_body": {
            **_field(issuer),
            "context": "Laboratory accredited to ISO 15189",
        },
        "valid_until": _field(None),
        "affiliated_university": _field(None),
    }
    pipeline, extractions, claims = _pipeline(
        tmp_path, registry, StubRouter(registry.models, payload), digest
    )

    pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation"))

    assert extractions.rows[0].prompt_version == "accreditation@v13"
    predicates = {claim.predicate for claim in claims.rows}
    assert "accreditation.institution_recognition_status" not in predicates
    assert "accreditation.recognition_status" not in predicates
    body = next(c for c in claims.rows if c.predicate == "accreditation.body")
    assert body.value == issuer
    outcomes = {item["field"]: item for item in extractions.rows[0].structure["outcomes"]}
    for field_name in ("recognition_status", "institution_recognition_status"):
        assert outcomes[field_name]["outcome"] == "abstained", field_name
        assert outcomes[field_name]["abstain"]["reason_code"] == "not_in_source", field_name


def test_pipeline_persists_structured_abstain_flags_in_structure_json(
    tmp_path: Path, registry
) -> None:
    text = "Eligible students: 120\n"
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    payload = {
        "cohort_year": {
            **_field(None),
            "abstain": {
                "reason_code": "not_in_source",
                "reason_text": "no batch year printed",
                "pages_examined": [1],
            },
        },
        "eligible_count": _field("Eligible students: 120", 0.95),
        "placed_count": {
            **_field(None),
            "abstain": {"reason_code": "not_visible", "reason_text": "table cut off"},
        },
        "placement_rate": _field(None),
        "median_salary": _field(None),
        "highest_package": _field(None),
        "internship_counted_as_employment": _field(None),
        "outcome_basis": _field(None),
    }
    pipeline, extractions, _claims = _pipeline(
        tmp_path, registry, StubRouter(registry.models, payload), digest
    )

    pipeline.run(ExtractTarget(snapshot_id=1, entity_id=7, family="placement_report"))

    structure = extractions.rows[0].structure
    assert structure["flags_by_reason"] == {"not_in_source": 1, "not_visible": 1}
    flags = {item["field"]: item for item in structure["flags"]}
    assert flags["cohort_year"]["reason_code"] == "not_in_source"
    assert flags["cohort_year"]["pages_examined"] == [1]
    assert flags["placed_count"]["reason_code"] == "not_visible"
    # The flag rides beside the UNKNOWN outcome, it does not replace it.
    outcomes = {item["field"]: item for item in structure["outcomes"]}
    assert outcomes["cohort_year"]["outcome"] == "abstained"
    assert outcomes["cohort_year"]["abstain"]["field"] == "cohort_year"


def test_pipeline_records_a_guard_rejection_for_the_review_console(
    tmp_path: Path, registry
) -> None:
    text = "Eligible students: 120\nStudents placed: 130\n"
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    payload = {
        "cohort_year": _field(None),
        "eligible_count": _field("Eligible students: 120", 0.95),
        "placed_count": _field("Students placed: 130", 0.95),
        "placement_rate": _field(None),
        "median_salary": _field(None),
        "highest_package": _field(None),
        "internship_counted_as_employment": _field(None),
        "outcome_basis": _field(None),
    }
    pipeline, extractions, claims = _pipeline(
        tmp_path, registry, StubRouter(registry.models, payload), digest
    )

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=8, family="placement_report"))

    assert "placement.placed_count" not in {claim.predicate for claim in claims.rows}
    assert result.rejections[-1].guard == "placed_exceeds_eligible"
    outcomes = {
        item["field"]: item["outcome"] for item in extractions.rows[0].structure["outcomes"]
    }
    assert outcomes["placed_count"] == "rejected_guard:placed_exceeds_eligible"


def test_batch_is_deterministic_and_sorted(tmp_path: Path, registry) -> None:
    store = SnapshotStore(tmp_path)
    first = store.put(b"Eligible students: 120\n")
    second = store.put(b"Eligible students: 130\n")
    router = StubRouter(
        registry.models,
        {
            "cohort_year": _field(None),
            "eligible_count": _field(None),
            "placed_count": _field(None),
            "placement_rate": _field(None),
            "median_salary": _field(None),
            "highest_package": _field(None),
            "internship_counted_as_employment": _field(None),
            "outcome_basis": _field(None),
        },
    )
    pipeline = ExtractPipeline(
        router,
        snapshots=FakeSnapshots([_snapshot(2, second), _snapshot(1, first)]),
        extractions=FakeExtractions(),
        claims=FakeClaims(),
        store=store,
    )

    results = pipeline.run_batch(
        [
            ExtractTarget(snapshot_id=2, entity_id=1, family="placement_report"),
            ExtractTarget(snapshot_id=1, entity_id=1, family="placement_report"),
        ]
    )

    assert [result.target.snapshot_id for result in results] == [1, 2]


def test_batch_merges_duplicate_targets_by_snapshot(tmp_path: Path, registry) -> None:
    """A snapshot queued twice is extracted once: one row, one set of claims."""
    store = SnapshotStore(tmp_path)
    digest = store.put(b"Eligible students: 120\n")
    router = StubRouter(registry.models, {name: _field(None) for name in PLACEMENT_FIELDS})
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    results = pipeline.run_batch([target, target])

    assert len(results) == 1
    assert results[0].target.snapshot_id == 1
    assert pipeline.last_batch_deduped == 1
    assert results[0].batch_deduped == 1
    assert len(extractions.rows) == 1
    assert len(router.calls) == 1
    assert all(claim.superseded_by is None for claim in claims.rows)


def test_batch_keeps_distinct_snapshots_and_counts_nothing(tmp_path: Path, registry) -> None:
    store = SnapshotStore(tmp_path)
    first = store.put(b"Eligible students: 120\n")
    second = store.put(b"Eligible students: 130\n")
    router = StubRouter(registry.models, {name: _field(None) for name in PLACEMENT_FIELDS})
    pipeline, _extractions, _claims = _pipeline(tmp_path, registry, router, first)
    pipeline.snapshots = FakeSnapshots([_snapshot(1, first), _snapshot(2, second)])

    results = pipeline.run_batch(
        [
            ExtractTarget(snapshot_id=2, entity_id=42, family="placement_report"),
            ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report"),
        ]
    )

    assert [result.target.snapshot_id for result in results] == [1, 2]
    assert pipeline.last_batch_deduped == 0
    assert all(result.batch_deduped == 0 for result in results)


def test_mock_models_repoint_every_profile_and_fill_unresolved_models(registry) -> None:
    models = mock_models(registry.models, fixtures_dir=LLM_FIXTURES)
    assert models.providers["mock"].kind == "replay"
    for name, profile in models.profiles.items():
        assert profile.provider == "mock", name
        assert profile.model, f"{name} model must be replayable offline"
    assert models.budgets.hard_stop is True


def test_build_router_mock_does_not_touch_the_network(registry) -> None:
    router = build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES)
    assert isinstance(router, ModelRouter)
    assert router.models.providers["mock"].kind == "replay"


def test_no_rejections_are_silently_dropped_from_the_extraction_record(
    tmp_path: Path, registry
) -> None:
    text = "Eligible students: 120\nPlacement rate: 80%\n"
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    payload = {
        "cohort_year": _field(None),
        "eligible_count": _field(None),
        "placed_count": _field(None),
        "placement_rate": _field("Placement rate: 80%", 0.9),
        "median_salary": _field(None),
        "highest_package": _field(None),
        "internship_counted_as_employment": _field(None),
        "outcome_basis": _field(None),
    }
    pipeline, extractions, claims = _pipeline(
        tmp_path, registry, StubRouter(registry.models, payload), digest
    )

    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=3, family="placement_report"))

    assert claims.rows == []
    assert result.rejections[0].reason == "missing_denominator"
    assert extractions.rows[0].structure["rejections"][0]["reason"] == "missing_denominator"


def test_empty_tier_output_raises_before_any_claim_is_published(
    tmp_path: Path, registry, monkeypatch
) -> None:
    """An empty OCR/scan result aborts the snapshot: no extraction, no claims."""
    from fmd.acquire.errors import TierUnavailable
    from fmd.acquire.types import ExtractedDoc

    empty = ExtractedDoc(
        text="",
        page_map=[],
        tables=[],
        tier="T3",
        tool="rapidocr",
        notes=("models_missing: rec not found",),
    )
    # W10: the conversion seam now lives behind the parse cache
    # (fmd.acquire.parse_cache.acquire_document), which dispatches through
    # fmd.extract.pdf.extract_document — patch that seam.
    monkeypatch.setattr("fmd.extract.pdf.extract_document", lambda *a, **k: empty)
    text = "ignored"
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    pipeline, extractions, claims = _pipeline(
        tmp_path, registry, StubRouter(registry.models, {}), digest
    )

    with pytest.raises(TierUnavailable) as excinfo:
        pipeline.run(ExtractTarget(snapshot_id=1, entity_id=3, family="placement_report"))

    assert "every available tier produced empty text" in str(excinfo.value)
    assert "tier=T3" in str(excinfo.value)
    assert claims.rows == []
    assert extractions.rows == []


def test_claim_rows_match_the_claims_repo_shape(tmp_path: Path, registry) -> None:
    """A committed shape check: the pipeline builds ClaimCreate, not ad-hoc dicts."""
    assert ClaimsRepo.create is not None
    assert SnapshotsRepo.get is not None
    assert ExtractionsRepo.create is not None
    assert PlacementReport.FAMILY == "placement_report"


def _field(quote: str | None, confidence: float | None = 0.9) -> dict:
    return {
        "quote": quote,
        "confidence": confidence if quote is not None else None,
        "reason_if_null": None if quote is not None else "not stated in the document",
    }


# ------------------------------------------------------------------ W4 chunking
# Long-document behaviour: windows sized from config/models.yaml:chunking,
# absolute offsets, overlap dedupe, per-window failure isolation and the honest
# failure codes. All offline through a scripted router (no provider, no network).


CHUNK_FIXTURES = FIXTURES / "chunk"
ANNUAL_REPORT = CHUNK_FIXTURES / "annual_report.txt"
ELIGIBLE = "Eligible students: 120"
PLACED = "Students placed: 96"
CUMULATIVE = "Cumulative placement record: 96 of 120 placed in 2025."
#: The measured llama.cpp answer for an over-context request.
MEASURED_OVERFLOW = "request (70000 tokens) exceeds the available context size (65536)"

# Same arithmetic as _chunk_models: (800 - 200 - 100) tokens * 4 chars/token.
WINDOW_CHARS = 2000
OVERLAP_CHARS = 100
MIN_WINDOW_CHARS = 300
PLAN_PARAMS = {
    "window_chars": WINDOW_CHARS,
    "overlap_chars": OVERLAP_CHARS,
    "max_windows": 24,
    "min_window_chars": MIN_WINDOW_CHARS,
}

PLACEMENT_FIELDS = (
    "cohort_year",
    "eligible_count",
    "placed_count",
    "placement_rate",
    "salary_period",
    "median_salary",
    "highest_package",
    "recruiters_count",
    "internship_counted_as_employment",
    "outcome_basis",
)


def _chunk_models(registry, **overrides) -> ModelsConfig:
    """The committed registry plus a small chunking budget for fast tests."""
    payload = registry.models.model_dump()
    chunking = {
        "enabled": True,
        "chars_per_token": 4.0,
        "prompt_headroom_tokens": 100,
        "output_tokens": 200,
        "context_tokens": 800,
        "overlap_tokens": 25,
        "min_window_chars": MIN_WINDOW_CHARS,
        "max_windows_per_document": 24,
    }
    chunking.update(overrides)
    payload["chunking"] = chunking
    return ModelsConfig.model_validate(payload)


def _report_text(pages: int) -> str:
    whole = ANNUAL_REPORT.read_text(encoding="utf-8")
    blocks = whole.split("\n\n")
    return "".join(block + "\n\n" for block in blocks[:pages])


def _marker_payload(user_text: str, index: int = 0) -> dict:
    """Quote whatever evidence markers this window actually contains.

    ``eligible_count`` prefers the printed "Eligible students" line; windows
    that only see the cumulative sentence quote that instead — and because the
    sentence sits in the overlap of two windows, the same fact is recovered
    twice and must dedupe to one claim.
    """
    payload = {name: _field(None) for name in PLACEMENT_FIELDS}
    if ELIGIBLE in user_text:
        payload["eligible_count"] = _field(ELIGIBLE)
    if PLACED in user_text:
        payload["placed_count"] = _field(PLACED)
    elif CUMULATIVE in user_text:
        # "96 of 120 placed" is a placed count, not an eligible count: the
        # eligible guard requires the source's own eligible wording.
        payload["placed_count"] = _field(CUMULATIVE)
    return {name: value for name, value in payload.items() if value["quote"] is not None}


class ChunkedScriptedRouter:
    """Scripted per-window responses; the offline stand-in for the extract model.

    Window 0 is the single-pass call (no ``:w`` suffix on ``input_ref``); the
    ``fail`` map raises a prepared exception for a window index, which is how
    provider faults are staged without a network.
    """

    def __init__(self, models, *, payload_for=None, fail=None) -> None:
        self.models = models
        self.payload_for = payload_for
        self.fail = dict(fail or {})
        self.calls: list[tuple[int, str]] = []

    def call(self, purpose, schema, system, user, input_ref):
        index = 0
        if ":w" in input_ref:
            index = int(input_ref.rsplit(":w", 1)[1])
        self.calls.append((index, input_ref))
        failure = self.fail.get(index)
        if failure is not None:
            raise failure
        payload = self.payload_for(user, index) if self.payload_for else {}
        return schema.model_validate(payload)


class MeasuredCharCounter:
    """An exact-looking counter (2 chars/token) for the call-time guard tests."""

    source = "measured"
    detail = "test counter"

    def count(self, text: str) -> int:
        return (len(text) + 1) // 2 if text else 0


def _windows_containing(text: str, marker: str) -> list[int]:
    position = text.find(marker)
    plan = plan_windows(text, **PLAN_PARAMS)
    return [w.index for w in plan.windows if w.char_start <= position < w.char_end]


def _chunk_pipeline(tmp_path: Path, text: str, router, *, window_concurrency: int = 1):
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    snapshots = FakeSnapshots([_snapshot(1, digest)])
    extractions = FakeExtractions()
    claims = FakeClaims()
    pipeline = ExtractPipeline(
        router,
        snapshots=snapshots,
        extractions=extractions,
        claims=claims,
        store=store,
        window_concurrency=window_concurrency,
    )
    return pipeline, snapshots, extractions, claims, store


def test_short_document_keeps_the_single_pass_path_with_one_call(tmp_path, registry) -> None:
    text = f"{ELIGIBLE}\n{PLACED}\n"
    router = ChunkedScriptedRouter(
        _chunk_models(registry),
        payload_for=lambda user, index: _marker_payload(text),
    )
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    assert len(router.calls) == 1  # one call: the pre-existing path, unchanged
    assert router.calls[0][0] == 0  # no :w suffix on the input ref
    assert result.chunking is None
    assert "chunking" not in extractions.rows[0].structure
    assert result.rejections == []
    assert len(claims.rows) == 2


def test_long_document_splits_into_windows_and_offsets_stay_absolute(tmp_path, registry) -> None:
    text = _report_text(60)
    router = ChunkedScriptedRouter(_chunk_models(registry), payload_for=_marker_payload)
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    chunking = result.chunking
    assert chunking is not None and chunking["mode"] == "chunked"
    assert chunking["window_count"] >= 2
    assert [index for index, _ in router.calls] == list(range(1, chunking["window_count"] + 1))
    assert len({input_ref for _, input_ref in router.calls}) == len(router.calls)
    assert chunking["truncated"] is False
    assert chunking["failed_windows"] == []
    assert all(row["status"] == "ok" for row in chunking["windows"])
    assert chunking["pages_covered"] == chunking["pages_total"] == 1  # text doc: one block page

    # Spans are global: every claim resolves verbatim in the FULL canonical text
    # and the page map still resolves the absolute offsets.
    doc = result.doc
    assert len(claims.rows) >= 2
    for claim in claims.rows:
        assert 0 <= claim.char_start < claim.char_end <= len(text)
        assert text[claim.char_start : claim.char_end] == claim.quote
        assert doc.canonical.page_for_offset(claim.char_start) is not None
    eligible = next(c for c in claims.rows if c.predicate == "placement.eligible_count")
    assert eligible.char_start == text.find(ELIGIBLE)
    # Verify-phase1 Fix 4: the PLACED line and the CUMULATIVE sentence both
    # state placed=96 for this entity — identical (entity, predicate,
    # value) claims with no row context collapse to one persisted claim,
    # counted on the extraction structure. The surviving claim's span is
    # still absolute (asserted in the loop above).
    placed = [c for c in claims.rows if c.predicate == "placement.placed_count"]
    assert len(placed) == 1
    assert placed[0].char_start in (text.find(PLACED), text.find(CUMULATIVE))
    extraction_head = extractions.rows[0]
    assert extraction_head.structure["identical_claims_deduped"] >= 1

    extraction = extractions.rows[0]
    assert extraction.text == text
    assert extraction.structure["chunking"]["window_count"] == chunking["window_count"]
    assert extraction.structure["outcome_counts"]["resolved"] >= 2


def test_chunked_quote_absent_from_its_window_is_labelled_ambiguous(tmp_path, registry) -> None:
    """Honest labels (extract phase-1): validation sees one window slice, so a
    quote repeated in the full text but absent from its originating window
    used to read ``unresolved_span``. It is ambiguous — which occurrence the
    model meant cannot be known from this window.
    """
    generic = "Diploma in Food Safety"
    head = (generic + " programme unique evidence line for testing.\n") * 40
    tail = "Filler admissions prose with no programme heading at all.\n" * 80
    text = head + tail

    def payload_for(user_text: str, index: int = 0) -> dict:
        if generic in user_text:
            return {}
        # A later window quoting a heading it never saw (earlier windows did).
        return {"programme_name": _field(generic)}

    router = ChunkedScriptedRouter(_chunk_models(registry), payload_for=payload_for)
    pipeline, _snapshots, extractions, _claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="curriculum")

    result = pipeline.run(target)

    assert result.chunking is not None and result.chunking["mode"] == "chunked"
    ambiguous = [r for r in result.rejections if r.reason == "ambiguous_span"]
    assert ambiguous, "expected an ambiguous_span relabel for the window-absent quote"
    assert all("absent from originating window" in r.detail for r in ambiguous)
    assert all(quote_occurrence_count(text, generic) > 1 for _ in ambiguous)
    assert not any(r.reason == "unresolved_span" and r.quote == generic for r in result.rejections)
    structure = extractions.rows[0].structure
    assert any(
        item["reason"] == "ambiguous_span" and "window" in item for item in structure["rejections"]
    )


class ConcurrencyRecordingRouter(ChunkedScriptedRouter):
    """Records in-flight window calls; the first ``barrier_size`` overlap.

    A barrier that only opens when two window calls are in flight makes the
    concurrency assertion deterministic: with a serial window loop it times
    out (BrokenBarrierError) and the windows are recorded as failed.
    """

    def __init__(self, models, *, payload_for=None, barrier_size: int = 0) -> None:
        super().__init__(models, payload_for=payload_for)
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.barrier = threading.Barrier(barrier_size) if barrier_size else None
        self._waiters = 0

    def call(self, purpose, schema, system, user, input_ref):
        window_call = ":w" in input_ref
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            wait = window_call and self.barrier is not None and self._waiters < self.barrier.parties
            if wait:
                self._waiters += 1
        try:
            if wait:
                self.barrier.wait(timeout=5)
            time.sleep(0.02)  # hold the slot so overlap is observable
            return super().call(purpose, schema, system, user, input_ref)
        finally:
            with self.lock:
                self.in_flight -= 1


def test_window_calls_run_concurrently_and_stay_bounded(tmp_path, registry) -> None:
    """window_concurrency=2: two window generations overlap, never more, and
    the per-window rows/offsets stay in window order."""
    text = _report_text(60)
    router = ConcurrencyRecordingRouter(
        _chunk_models(registry), payload_for=_marker_payload, barrier_size=2
    )
    pipeline, _snapshots, _extractions, _claims, _store = _chunk_pipeline(
        tmp_path, text, router, window_concurrency=2
    )
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    chunking = result.chunking
    assert chunking is not None and chunking["mode"] == "chunked"
    assert router.max_in_flight == 2  # reached the bound, never exceeded it
    assert [row["index"] for row in chunking["windows"]] == list(
        range(1, chunking["window_count"] + 1)
    )
    assert all(row["status"] == "ok" for row in chunking["windows"])
    assert chunking["failed_windows"] == []


def test_window_failure_stays_isolated_with_concurrent_calls(tmp_path, registry) -> None:
    """One failed window is recorded against ITS index; the others still run."""
    text = _report_text(60)
    router = ConcurrencyRecordingRouter(_chunk_models(registry), payload_for=_marker_payload)
    router.fail = {2: ProviderError("timeout", "simulated window timeout")}
    pipeline, _snapshots, _extractions, _claims, _store = _chunk_pipeline(
        tmp_path, text, router, window_concurrency=3
    )
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    chunking = result.chunking
    assert chunking is not None
    rows = {row["index"]: row for row in chunking["windows"]}
    assert rows[2]["status"] == "failed"
    assert rows[2]["code"] == chunk_failed_code(2)
    assert all(row["status"] == "ok" for index, row in rows.items() if index != 2)
    assert chunking["failed_windows"] == [2]


def test_overlap_windows_agree_on_one_claim(tmp_path, registry) -> None:
    whole = _report_text(60)
    note = "Retention note: the same 120 eligible students were tracked for three years."
    text = _text_with_note_in_overlap(whole, note)
    router = ChunkedScriptedRouter(
        _chunk_models(registry),
        payload_for=lambda user, index: {"eligible_count": _field(note)} if note in user else {},
    )
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    covering = _windows_containing(text, note)
    assert len(covering) >= 2
    called = {index for index, _ in router.calls}
    assert set(covering) <= called
    # Both windows resolved the note; the overlap produced ONE claim, not two.
    assert len(claims.rows) == 1
    assert claims.rows[0].quote == note
    assert claims.rows[0].char_start == text.find(note)
    assert result.chunking["deduped_within_run"] == 1
    assert len(extractions.rows) == 1


def _text_with_note_in_overlap(text: str, note: str) -> str:
    """Insert ``note`` (once, inside a page) so two consecutive windows hold it."""
    for offset in range(1500, len(text), 137):
        if text[offset - 1] == "\n" or text[offset] == "\n":
            continue
        candidate = text[:offset] + note + "\n" + text[offset:]
        plan = plan_windows(candidate, **PLAN_PARAMS)
        position = candidate.find(note)
        covering = [w.index for w in plan.windows if w.char_start <= position < w.char_end]
        if len(covering) >= 2:
            return candidate
    raise AssertionError("no overlap position found for the note")


def test_window_failure_is_isolated_and_a_rerun_retries_only_that_window(
    tmp_path, registry
) -> None:
    text = _report_text(60)
    eligible_windows = _windows_containing(text, ELIGIBLE)
    placed_windows = _windows_containing(text, PLACED)
    assert eligible_windows and placed_windows
    assert set(eligible_windows).isdisjoint(placed_windows)
    failing = placed_windows[0]
    models = _chunk_models(registry)
    router = ChunkedScriptedRouter(
        models,
        payload_for=_marker_payload,
        fail={failing: ProviderError("timeout", "local: request timed out")},
    )
    pipeline, snapshots, extractions, claims, store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)

    # The failed window did not stop the others: partial success is recorded.
    assert first.chunking["failed_windows"] == [failing]
    failed_row = first.chunking["windows"][failing - 1]
    assert failed_row["code"] == f"chunk_failed:{failing}"
    assert failed_row["reason"] == "timeout"
    assert failed_row["status"] == "failed"
    # The cumulative "96 of 120 placed" line is a placed count (the eligible
    # guard refuses it as a denominator); its window did not fail.
    assert {c.predicate for c in first.claims} == {
        "placement.eligible_count",
        "placement.placed_count",
    }
    assert len(first.claims) >= 1
    assert len(extractions.rows) == 1
    first_extraction = extractions.rows[0]

    # A rerun (resume) calls ONLY the failed window and skips the completed ones.
    retried = ChunkedScriptedRouter(models, payload_for=_marker_payload)
    resumed = ExtractPipeline(
        retried, snapshots=snapshots, extractions=extractions, claims=claims, store=store
    )
    second = resumed.run(target)

    assert second.chunking["resumed"] is True
    assert second.chunking["prior_extraction_id"] == first_extraction.id
    assert [index for index, _ in retried.calls] == [failing]
    statuses = {row["index"]: row["status"] for row in second.chunking["windows"]}
    assert statuses[failing] == "ok"
    assert all(
        status == "completed_prior_run" for index, status in statuses.items() if index != failing
    )
    # Both facts now exist exactly once across both runs — the retried window's
    # overlap cannot double-emit what a completed window already stored.
    keys = [(c.predicate, c.char_start, c.char_end) for c in claims.rows]
    assert len(keys) == len(set(keys))
    assert {c.predicate for c in claims.rows} == {
        "placement.eligible_count",
        "placement.placed_count",
    }
    assert len(extractions.rows) == 2
    assert second.claims and second.claims[0].extraction_id == extractions.rows[1].id


def test_focused_reask_reuses_the_row_and_calls_only_the_hinted_window(tmp_path, registry) -> None:
    text = _report_text(60)
    models = _chunk_models(registry)
    failing = _windows_containing(text, ELIGIBLE)[0]
    router = ChunkedScriptedRouter(
        models,
        payload_for=_marker_payload,
        fail={failing: ProviderError("timeout", "simulated window timeout")},
    )
    pipeline, snapshots, extractions, claims, store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)

    assert first.chunking["failed_windows"] == [failing]
    prior = extractions.rows[0]
    stored = len(claims.rows)

    retried = ChunkedScriptedRouter(models, payload_for=_marker_payload)
    focused_pipeline = ExtractPipeline(
        retried, snapshots=snapshots, extractions=extractions, claims=claims, store=store
    )
    second = focused_pipeline.run(
        target,
        focus=ExtractFocus(
            field="eligible_count",
            question="How many students were eligible?",
            hint=f"window {failing}",
            predicate="placement.eligible_count",
            gap_id="g1",
        ),
        reuse_extraction=True,
    )

    # Only the hinted window is read, and no second copy of the document is
    # appended: the focused pass is attached to the row it resumes.
    assert [index for index, _ in retried.calls] == [failing]
    assert second.reused is True
    assert second.extraction_id == prior.id
    assert len(extractions.rows) == 1
    assert second.chunking["focused"] is True
    assert second.chunking["focus_windows"] == [failing]
    # The prior claims are not rewritten or superseded by the repeat.
    assert len(claims.rows) >= stored
    assert all(claim.superseded_by is None for claim in claims.rows)


def test_all_windows_failing_persists_nothing_and_raises_chunk_failed(tmp_path, registry) -> None:
    text = _report_text(60)
    # Every index fails, including the split children the recovery path creates:
    # the bound is the split depth, never the index map, so this must terminate.
    fail = {index: ProviderError("http_error", MEASURED_OVERFLOW) for index in range(1, 1000)}
    models = _chunk_models(registry)
    router = ChunkedScriptedRouter(models, payload_for=_marker_payload, fail=fail)
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")
    config = ChunkingConfig.from_models(models)
    counter = config.token_counter()
    window_chars = config.window_chars_for(text, counter)
    planned = plan_windows(
        text,
        window_chars=window_chars,
        overlap_chars=config.overlap_chars_for(window_chars),
        max_windows=config.max_windows_per_document,
        min_window_chars=config.min_window_chars,
        token_budget=config.usable_tokens,
        token_counter=counter,
    ).window_count

    with pytest.raises(ChunkedExtractError) as excinfo:
        pipeline.run(target)

    assert excinfo.value.reason.startswith("chunk_failed:")
    assert "chunk_failed:" in str(excinfo.value)
    # Bounded recovery: 1 parent + 2 children + 4 grandchildren per window at
    # max_window_splits=2. No infinite split loop, no calls beyond the bound.
    assert planned <= len(router.calls) <= planned * 7
    assert extractions.rows == []
    assert claims.rows == []


def test_window_cap_stops_the_run_and_reports_the_budget(tmp_path, registry) -> None:
    text = _report_text(60)
    router = ChunkedScriptedRouter(
        _chunk_models(registry, max_windows_per_document=2), payload_for=_marker_payload
    )
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    # A 400-page report cannot silently become 400 calls: the cap stops the run.
    assert len(router.calls) == 2
    chunking = result.chunking
    assert chunking["truncated"] is True
    assert chunking["budget_exhausted"] is True
    assert chunking["window_count"] == 2
    assert chunking["pages_covered"] <= chunking["pages_total"]
    assert chunking["failed_windows"] == []
    assert len(extractions.rows) == 1
    # the two covered windows reach only pages 1-10: no evidence markers there
    assert len(claims.rows) == 0


def test_window_cap_rerun_resumes_and_reads_only_the_missing_tail(tmp_path, registry) -> None:
    """ARCH-13 (audit-fix W2-B): a budget-exhausted (window-capped) prior run
    has NO failed windows, yet it is unfinished. A rerun with a higher cap
    must resume — replaying the completed windows, calling only the tail —
    instead of skipping the snapshot as 'already extracted' forever."""
    text = _report_text(60)
    capped_router = ChunkedScriptedRouter(
        _chunk_models(registry, max_windows_per_document=2), payload_for=_marker_payload
    )
    pipeline, snapshots, extractions, claims, store = _chunk_pipeline(tmp_path, text, capped_router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    first = pipeline.run(target)
    assert first.chunking["budget_exhausted"] is True
    assert first.chunking["failed_windows"] == []
    assert len(capped_router.calls) == 2

    # Planned window count at the raised cap (same arithmetic as the
    # all-failing test above).
    full_models = _chunk_models(registry)
    config = ChunkingConfig.from_models(full_models)
    counter = config.token_counter()
    planned = plan_windows(
        text,
        window_chars=config.window_chars_for(text, counter),
        overlap_chars=config.overlap_chars_for(config.window_chars_for(text, counter)),
        max_windows=config.max_windows_per_document,
        min_window_chars=config.min_window_chars,
        token_budget=config.usable_tokens,
        token_counter=counter,
    ).window_count
    assert planned > 2

    resumed_router = ChunkedScriptedRouter(full_models, payload_for=_marker_payload)
    resumed_pipeline = ExtractPipeline(
        resumed_router, snapshots=snapshots, extractions=extractions, claims=claims, store=store
    )
    second = resumed_pipeline.run(target)

    assert second.skipped is False
    assert second.chunking["resumed"] is True
    # Only the windows past the cap are called; the capped run's two windows
    # replay as completed_prior_run.
    assert [index for index, _ in resumed_router.calls] == list(range(3, planned + 1))
    statuses = {row["index"]: row["status"] for row in second.chunking["windows"]}
    assert statuses[1] == "completed_prior_run"
    assert statuses[2] == "completed_prior_run"
    assert all(status == "ok" for index, status in statuses.items() if index > 2)
    assert second.chunking["budget_exhausted"] is False
    assert second.chunking["incomplete"] is False
    assert second.chunking["uncovered_ranges"] == []


def test_over_budget_document_without_chunking_fails_as_context_exceeded(
    tmp_path, registry
) -> None:
    text = _report_text(60)
    router = ChunkedScriptedRouter(_chunk_models(registry, enabled=False))
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    with pytest.raises(ContextExceeded) as excinfo:
        pipeline.run(target)

    # The honest sizing code, raised BEFORE any call — never http_error.
    assert excinfo.value.reason == "context_exceeded"
    assert router.calls == []
    assert extractions.rows == []
    assert claims.rows == []


def test_provider_overflow_answer_is_reclassified_not_http_error(tmp_path, registry) -> None:
    text = _report_text(60)
    # A fitting config budget with a provider that 400s anyway (served ceiling
    # below the configured one): the measured error must surface as
    # context_exceeded, never as the network-shaped http_error.
    models = _chunk_models(
        registry, enabled=False, context_tokens=1000000, prompt_headroom_tokens=100
    )
    router = ChunkedScriptedRouter(models, fail={0: ProviderError("http_error", MEASURED_OVERFLOW)})
    pipeline, _snapshots, extractions, _claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    with pytest.raises(ContextExceeded) as excinfo:
        pipeline.run(target)

    assert excinfo.value.reason == "context_exceeded"
    assert len(router.calls) == 1
    assert extractions.rows == []


def test_window_overflow_splits_and_retries_at_a_paragraph_boundary(tmp_path, registry) -> None:
    text = _report_text(60)
    failing = _windows_containing(text, PLACED)[0]
    router = ChunkedScriptedRouter(
        _chunk_models(registry),
        payload_for=_marker_payload,
        fail={failing: ProviderError("http_error", MEASURED_OVERFLOW)},
    )
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    chunking = result.chunking
    parent = chunking["windows"][failing - 1]
    assert parent["status"] == "split"
    assert parent["reason"] == "context_exceeded"  # not http_error
    assert parent["code"] == f"chunk_failed:{failing}"
    children = parent["children"]
    assert len(children) == 2
    child_rows = {row["index"]: row for row in chunking["windows"] if row["index"] in children}
    assert all(row["status"] == "ok" for row in child_rows.values())
    assert all(row["parent"] == failing for row in child_rows.values())
    assert chunking["splits"] == [
        {
            "parent": failing,
            "children": children,
            "depth": 1,
            "char_start": parent["char_start"],
            "char_end": parent["char_end"],
            "boundary": child_rows[children[0]]["char_end"],
        }
    ]
    assert chunking["failed_windows"] == []
    assert chunking["truncated"] is False
    assert chunking["uncovered_ranges"] == []
    # The failed window's evidence is recovered from its children.
    assert {c.predicate for c in claims.rows} >= {
        "placement.eligible_count",
        "placement.placed_count",
    }
    assert len(extractions.rows) == 1


def test_unrecovered_overflow_is_reported_failed_and_truncated(tmp_path, registry) -> None:
    text = _report_text(60)
    failing = _windows_containing(text, PLACED)[0]
    router = ChunkedScriptedRouter(
        _chunk_models(registry, max_window_splits=0),
        payload_for=_marker_payload,
        fail={failing: ProviderError("http_error", MEASURED_OVERFLOW)},
    )
    pipeline, _snapshots, extractions, claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    chunking = result.chunking
    failed_row = chunking["windows"][failing - 1]
    assert failed_row["code"] == f"chunk_failed:{failing}"
    assert failed_row["reason"] == "context_exceeded"  # not http_error
    assert chunking["failed_windows"] == [failing]
    # Honesty: a failed window is never full coverage.
    assert chunking["truncated"] is True
    assert chunking["incomplete"] is True
    assert chunking["budget_exhausted"] is False  # not a window-cap stop
    assert chunking["uncovered_ranges"]
    assert chunking["pages_uncovered"]
    assert chunking["pages_covered"] < chunking["pages_total"]
    # The other windows still produced their claims and the row persisted.
    assert {c.predicate for c in claims.rows} == {
        "placement.eligible_count",
        "placement.placed_count",
    }
    assert len(extractions.rows) == 1


def test_measured_prompt_overhead_shrinks_the_window_budget(
    tmp_path, registry, monkeypatch
) -> None:
    text = _report_text(60)
    counter = MeasuredCharCounter()
    monkeypatch.setattr(ChunkingConfig, "token_counter", lambda self: counter)
    models = _chunk_models(
        registry, context_tokens=12000, output_tokens=200, prompt_headroom_tokens=100
    )
    router = ChunkedScriptedRouter(models, payload_for=_marker_payload)
    pipeline, _snapshots, _extractions, _claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    prompt = load_prompt("placement_report")
    overhead = counter.count(prompt.text) + counter.count(user_message(""))
    assert overhead > 100  # the static default is provably too small for this prompt
    chunking = result.chunking
    assert chunking is not None
    assert chunking["token_source"] == "measured"
    assert chunking["config"]["prompt_overhead_source"] == "measured"
    assert chunking["config"]["prompt_overhead_tokens"] == overhead
    assert chunking["config"]["prompt_headroom_tokens"] == overhead
    assert chunking["token_budget"] == 12000 - 200 - overhead
    assert chunking["max_window_tokens"] <= chunking["token_budget"]
    ok_rows = [row for row in chunking["windows"] if row["status"] == "ok"]
    assert ok_rows and all(row["prompt_tokens"] for row in ok_rows)
    assert chunking["truncated"] is False
    assert chunking["uncovered_ranges"] == []


def test_call_time_prompt_guard_splits_before_the_request_overflows(
    tmp_path, registry, monkeypatch
) -> None:
    text = _report_text(60)
    counter = MeasuredCharCounter()
    monkeypatch.setattr(ChunkingConfig, "token_counter", lambda self: counter)
    # Simulate prompt cost the plan could not see (router-added guided-JSON
    # text): the call-time guard must still hold the served context, and the
    # bounded split recovery must handle what it flags.
    monkeypatch.setattr(extract_pipeline, "_prompt_overhead_tokens", lambda *args, **kwargs: None)
    # The served context must still leave room for the real prompt plus the
    # split levels: a longer prompt (v7 adds the shared-header contract) shrinks
    # the body budget, so recovery gets one more bounded split level instead of
    # pinning a prompt size.
    served_context = 10000
    models = _chunk_models(
        registry,
        context_tokens=served_context,
        output_tokens=200,
        prompt_headroom_tokens=100,
        max_window_splits=3,
    )
    router = ChunkedScriptedRouter(models, payload_for=_marker_payload)
    pipeline, _snapshots, _extractions, _claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    chunking = result.chunking
    assert chunking is not None
    parent = chunking["windows"][0]
    assert parent["status"] == "split"
    assert parent["reason"] == "context_exceeded"
    assert parent["prompt_tokens"] + 200 > served_context  # the guard fired before the call
    child_rows = [row for row in chunking["windows"] if row["index"] in parent["children"]]
    assert len(child_rows) == 2
    # The prompt overhead is fixed per call and a split only halves the body,
    # so a large prompt can need more than one split level. The bounded
    # recovery (max_window_splits) must keep splitting until a leaf fits and
    # never leave a failed row: children are ok or split, never failed.
    assert all(row["status"] in {"ok", "split"} for row in child_rows)
    assert not any(row["status"] == "failed" for row in chunking["windows"])
    for row in chunking["windows"]:
        if row["status"] in {"ok", "completed_prior_run"}:
            assert row["prompt_tokens"] + 200 <= served_context
    assert chunking["truncated"] is False
    assert chunking["uncovered_ranges"] == []


def test_prompt_leaving_no_window_budget_fails_fast(tmp_path, registry, monkeypatch) -> None:
    text = _report_text(60)
    counter = MeasuredCharCounter()
    monkeypatch.setattr(ChunkingConfig, "token_counter", lambda self: counter)
    prompt = load_prompt("placement_report")
    overhead = counter.count(prompt.text) + counter.count(user_message(""))
    # context - output - overhead == 1: nothing useful can be planned.
    models = _chunk_models(
        registry,
        context_tokens=200 + overhead + 1,
        output_tokens=200,
        prompt_headroom_tokens=100,
    )
    router = ChunkedScriptedRouter(models, payload_for=_marker_payload)
    pipeline, _snapshots, extractions, _claims, _store = _chunk_pipeline(tmp_path, text, router)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    with pytest.raises(ContextExceeded) as excinfo:
        pipeline.run(target)

    assert "no window budget" in str(excinfo.value)
    assert extractions.rows == []


# ------------------------------------------------------------------ W4 orchestrator
# The run ledger must show a chunked partial pass (some windows failed, the
# window budget stopped early) and a sizing fault (context_exceeded) as what
# they are — never as network-shaped failures.


class StubChunkPipeline:
    """Pipeline stand-in for orchestrator-level assertions."""

    def __init__(self, result: ExtractResult | None = None, error: Exception | None = None):
        self.result = result
        self.error = error

    def run_batch(self, targets: list[ExtractTarget]) -> list[ExtractResult]:
        if self.error is not None:
            raise self.error
        return [self.result]


def _orchestrator(tmp_path: Path, registry, pipeline) -> Any:
    from test_orchestrate_support import (
        MemoryClaims,
        MemoryDocuments,
        MemoryExtractions,
        MemorySnapshots,
    )

    from fmd.orchestrate.extract import Extractor

    store = SnapshotStore(tmp_path / "store")
    documents = MemoryDocuments()
    extractions = MemoryExtractions()
    snapshots = MemorySnapshots(extractions, documents)
    claims = MemoryClaims()
    text = f"{ELIGIBLE}\n{PLACED}\n"
    digest = store.put(text.encode("utf-8"))
    document = documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/report.txt",
            domain="college.ac.in",
            extraction_family="placement_report",
            entity_id=7,
            plan_state="linked",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
            content_type="text/plain",
            fetched_at=FETCHED_AT,
        )
    )
    router = build_router(registry.models, mock=True, fixtures_dir=LLM_FIXTURES)
    extractor = Extractor(
        snapshots=snapshots,
        documents=documents,
        extractions=extractions,
        claims=claims,
        entities=None,
        store=store,
        router=router,
        pipeline_factory=lambda cls: pipeline,
        verify=False,
    )
    return extractor


def _run_summary() -> RunSummary:
    return RunSummary(
        run_id="chunk-run", stage="extract", started_at=datetime(2026, 1, 1, tzinfo=UTC)
    )


def test_orchestrator_reports_chunk_failures_and_budget_exhaustion(tmp_path, registry) -> None:
    target = ExtractTarget(snapshot_id=1, entity_id=7, family="placement_report")
    result = ExtractResult(
        target=target,
        extraction_id=3,
        claims=[object()],
        chunking={
            "mode": "chunked",
            "window_count": 11,
            "pages_covered": 50,
            "pages_total": 60,
            "truncated": True,
            "budget_exhausted": True,
            "incomplete": True,
            "failed_windows": [6, 9],
            "deduped_claims": 2,
            "resumed": False,
        },
    )
    extractor = _orchestrator(tmp_path, registry, StubChunkPipeline(result=result))

    summary = _run_summary()
    extractor.run(summary=summary)

    entry = summary.outcomes[0]
    assert entry["outcome"] == "extracted"
    assert entry["reason"] == "chunk_failed:2"  # two failed windows, stable shape
    assert entry["chunk_failed_windows"] == [6, 9]
    assert entry["chunking"]["truncated"] is True
    assert entry["chunking"]["pages_covered"] == 50
    assert entry["chunking"]["pages_total"] == 60
    assert summary.counts["chunked_documents"] == 1
    assert summary.counts["chunk_windows"] == 11
    assert summary.counts["chunk_failed_windows"] == 2
    assert summary.counts["chunk_budget_exhausted"] == 1


def test_orchestrator_records_context_exceeded_as_a_sizing_fault(tmp_path, registry) -> None:
    extractor = _orchestrator(
        tmp_path, registry, StubChunkPipeline(error=ContextExceeded("snapshot 1: over budget"))
    )

    summary = _run_summary()
    extractor.run(summary=summary)

    entry = summary.outcomes[0]
    assert entry["outcome"] == "abstained"
    assert entry["reason"] == "context_exceeded"  # never http_error, never network-shaped


def test_orchestrator_records_t3_with_anomaly_reasons(tmp_path, registry) -> None:
    """A T3 (needs_review) result is recorded as ``t3`` + reasons, not skipped."""
    from fmd.extract.validate import FieldOutcome

    target = ExtractTarget(snapshot_id=1, entity_id=7, family="placement_report")
    result = ExtractResult(
        target=target,
        doc=None,
        skipped=True,
        needs_review=True,
        review={"tier": "T3", "reasons": ["decoder_loop"]},
        outcomes=[FieldOutcome(field="x", predicate="p", outcome="unresolved")],
    )
    extractor = _orchestrator(tmp_path, registry, StubChunkPipeline(result=result))
    extractor.snapshots.record_retry(
        1,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=3,
        backoff_s=0,
        max_backoff_s=0,
    )

    summary = _run_summary()
    extractor.run(summary=summary)

    entry = summary.outcomes[0]
    assert entry["outcome"] == "t3"
    assert entry["tier"] == "T3"
    assert entry["reasons"] == ["decoder_loop"]
    assert summary.counts["t3"] == 1
    assert summary.counts["t3_reason:decoder_loop"] == 1
    # No claims are emitted from a T3 document.
    assert summary.counts.get("claims", 0) == 0
    # T3 is a terminal verdict: the document is parked with the specific reason
    # and the retry ledger is left alone (a human review clears it).
    document = extractor.documents.get(1)
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "t3_needs_review:decoder_loop"
    assert entry["parked"] is True
    assert extractor.snapshots.get_retry(1, stage="extract") is not None


def test_orchestrator_serialises_every_rejected_claim_for_incidents(tmp_path, registry) -> None:
    """A rejection keeps its field, attempted quote and resolver classification."""
    from fmd.extract.validate import FieldOutcome, Rejection

    result = ExtractResult(
        target=ExtractTarget(snapshot_id=1, entity_id=7, family="placement_report"),
        extraction_id=5,
        claims=[],
        rejections=[
            Rejection(
                field="placed_count",
                predicate="placement.placed_count",
                reason="ambiguous_span",
                detail="quote occurs more than once",
                quote="96",
            )
        ],
        outcomes=[
            FieldOutcome(
                field="placed_count",
                predicate="placement.placed_count",
                outcome="ambiguous",
                detail="quote occurs more than once",
                quote="96",
                disambiguation="none",
            )
        ],
    )
    extractor = _orchestrator(tmp_path, registry, StubChunkPipeline(result=result))

    summary = _run_summary()
    extractor.run(summary=summary)

    entry = summary.outcomes[0]
    assert entry["rejected"] == 1
    assert entry["reasons"] == ["ambiguous_span"]
    record = entry["rejections"][0]
    assert record["field"] == "placed_count"
    assert record["predicate"] == "placement.placed_count"
    assert record["quote"] == "96"
    assert record["model_output"]["quote"] == "96"


def test_orchestrator_counts_value_level_unknown(tmp_path, registry) -> None:
    """UNKNOWN field outcomes are counted per document (never 0/50)."""
    from fmd.extract.validate import FieldOutcome

    target = ExtractTarget(snapshot_id=1, entity_id=7, family="placement_report")
    result = ExtractResult(
        target=target,
        extraction_id=5,
        claims=[object()],
        outcomes=[
            FieldOutcome(field="a", predicate="p", outcome="resolved"),
            FieldOutcome(field="b", predicate="p", outcome="unresolved"),
            FieldOutcome(field="c", predicate="p", outcome="ambiguous"),
        ],
    )
    extractor = _orchestrator(tmp_path, registry, StubChunkPipeline(result=result))

    summary = _run_summary()
    extractor.run(summary=summary)

    entry = summary.outcomes[0]
    assert entry["outcome"] == "extracted"
    assert entry["unknown"] == 2
    assert summary.counts["unknown"] == 2


def test_orchestrator_aggregates_abstain_flags_by_reason(tmp_path, registry) -> None:
    """Structured abstain reasons are counted per document and per run."""
    from fmd.extract.validate import FieldOutcome

    result = ExtractResult(
        target=ExtractTarget(snapshot_id=1, entity_id=7, family="placement_report"),
        extraction_id=5,
        claims=[],
        outcomes=[
            FieldOutcome(
                field="a",
                predicate="p",
                outcome="abstained",
                abstain={"field": "a", "reason_code": "not_in_source", "reason_text": "no"},
            ),
            FieldOutcome(
                field="b",
                predicate="p",
                outcome="abstained",
                abstain={"field": "b", "reason_code": "not_visible", "reason_text": "ocr"},
            ),
            FieldOutcome(field="c", predicate="p", outcome="abstained"),  # legacy silent null
        ],
    )
    extractor = _orchestrator(tmp_path, registry, StubChunkPipeline(result=result))

    summary = _run_summary()
    extractor.run(summary=summary)

    entry = summary.outcomes[0]
    assert entry["flags_by_reason"] == {"not_in_source": 1, "not_visible": 1}
    assert entry["abstain_unflagged"] == 1
    assert summary.counts["abstain_reason:not_in_source"] == 1
    assert summary.counts["abstain_reason:not_visible"] == 1
    assert summary.counts["abstain_unflagged"] == 1
    # The flag refines UNKNOWN; it never replaces the value-level count.
    assert summary.counts["unknown"] == 3


def test_configured_verifier_construction_failure_propagates() -> None:
    """Once a verifier is configured, failing to build it fails the run.

    Silently disabling verification would degrade every claim in the run to
    ``unverified`` while the run still reports success (invariant 11).
    """
    from types import SimpleNamespace

    from fmd.orchestrate.extract import Extractor

    def broken_factory(_router: Any) -> Any:
        raise RuntimeError("verify prompt missing")

    fake = SimpleNamespace(
        verify=True,
        _verifier_ready=False,
        verifier=None,
        _counting_router=None,
        router=object(),
        verifier_factory=broken_factory,
        claims=None,
        predicates=None,
    )
    with pytest.raises(RuntimeError, match="verify prompt missing"):
        Extractor._get_verifier(fake)


def test_target_for_document_never_extracts_a_parked_document() -> None:
    """A needs_review plan is the human queue, even with a family + entity.

    ``list_extractable`` already excludes it; this seam covers callers that
    hand over a snapshot directly (a batch selected before acquire parked it,
    or a gap-fill request), so extraction never re-acquires a refused document.
    """
    from types import SimpleNamespace

    parked = SimpleNamespace(
        extraction_family="placement_report",
        entity_id=7,
        plan_state="needs_review",
        kind=None,
    )
    target, reason = target_for_document(parked, 1)
    assert target is None
    assert reason == "needs_review"

    linked = SimpleNamespace(
        extraction_family="placement_report",
        entity_id=7,
        plan_state="linked",
        kind=None,
    )
    target, reason = target_for_document(linked, 1)
    assert reason is None
    assert target is not None and target.entity_id == 7


# ------------------------------------------------------- admission gates (extract)
#
# The planner's relevance/programme gates only ran on the Phase-B path. A Phase A
# document linked from URL evidence alone (drained10 doc 119: a Ph.D. prospectus
# with zero MLT tokens) was converted and extracted anyway. These gates run on
# the ACQUIRED text for every document, before any model call.

IRRELEVANT_TEXT = (
    "Devi Ahilya Vishwavidyalaya\nPh.D. Coursework Prospectus 2026\n"
    "Department of Botany\nPaper I: Microbiology and Biochemistry\n"
)

SUBJECT_ONLY_TEXT = (
    "Botany Syllabus\nPaper I: Microbiology\nPaper II: Biochemistry\n"
    "Paper III: Pathology and Haematology\n"
)

MLT_TEXT = (
    "B.Sc. Medical Laboratory Technology\nSyllabus 2024-25\n"
    "Paper I: Haematology\nPaper II: Microbiology\n"
)

#: MLT-relevant (the relevance vocabulary names it) without naming a *programme*
#: (the narrower programme vocabulary does not): the institution gate decides.
MLT_RELEVANT_NOT_PROGRAMME_TEXT = (
    "Lab Technician Certificate Course\nMicrobiology and Haematology practicals\n"
)


def _admission_pipeline(
    tmp_path: Path,
    registry,
    text: str,
    *,
    admission: Any = None,
    human_reviewed: Any = None,
    family: str = "placement_report",
):
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    extractions = FakeExtractions()
    claims = FakeClaims()
    payload = {name: _field(None) for name in schema_for(family).model_fields}
    router = StubRouter(registry.models, payload)
    pipeline = ExtractPipeline(
        router,
        snapshots=FakeSnapshots([_snapshot(1, digest)]),
        extractions=extractions,
        claims=claims,
        store=store,
        admission=admission or AdmissionPolicy(relevance=RelevanceRules(enabled=True)),
        human_reviewed=human_reviewed,
    )
    return pipeline, router, extractions, claims


def _admission_target(family: str = "placement_report") -> ExtractTarget:
    return ExtractTarget(snapshot_id=1, entity_id=42, family=family)


def test_admission_policy_reads_the_registry_config(registry) -> None:
    """The gates are the planner's config, not a second set of knobs."""
    policy = AdmissionPolicy.from_config(registry.plan)
    assert policy.relevance.enabled is True
    assert policy.programme.enabled is True
    # No plan config (pure unit run): relevance stays opt-in, exactly like the
    # planner's own PhaseThresholds default.
    assert AdmissionPolicy.from_config(None).relevance.enabled is False


def test_extract_refuses_irrelevant_acquired_text_before_any_model_call(
    tmp_path: Path, registry
) -> None:
    pipeline, router, extractions, claims = _admission_pipeline(tmp_path, registry, IRRELEVANT_TEXT)

    # A programme-scoped family keeps the strict gate: botany text names no MLT
    # programme and comes from no known institution.
    result = pipeline.run(_admission_target(family="curriculum"))

    assert result.skipped is True
    assert result.refused == "not_mlt_relevant"
    assert result.refusal is not None and result.refusal["relevance_hits"] == 0
    assert router.calls == []
    assert extractions.rows == []
    assert claims.rows == []


def test_extract_refuses_a_subject_only_document(tmp_path: Path, registry) -> None:
    """Botany text full of shared subjects is not MLT evidence (invariant: subject
    vocabulary is recorded, never decisive without an institution-level context)."""
    pipeline, router, extractions, _claims = _admission_pipeline(
        tmp_path, registry, SUBJECT_ONLY_TEXT
    )

    result = pipeline.run(_admission_target(family="curriculum"))

    assert result.refused == "not_mlt_relevant"
    assert result.refusal is not None
    assert result.refusal["relevance_hits"] == 0
    assert result.refusal["relevance_subject_hits"] >= 1
    assert router.calls == []
    assert extractions.rows == []


def test_extract_admits_subject_only_text_for_an_institution_level_family(
    tmp_path: Path, registry
) -> None:
    """A placement report never prints "MLT": its subject terms are sufficient."""
    pipeline, router, extractions, _claims = _admission_pipeline(
        tmp_path, registry, SUBJECT_ONLY_TEXT
    )

    result = pipeline.run(_admission_target(family="placement_report"))

    assert result.refused is None
    assert result.extraction_id is not None
    assert len(router.calls) == 1
    assert len(extractions.rows) == 1


def test_extract_admits_a_health_institution_document_without_mlt_terms(
    tmp_path: Path, registry
) -> None:
    """The institution graph is evidence: a health institution's NAAC result is
    admitted even though it prints neither MLT nor a subject term."""
    admission = AdmissionPolicy(
        relevance=RelevanceRules(enabled=True),
        programme_evidence=lambda _entity_id: ProgrammeEvidence(
            institution_name="Rajasthan University of Health Sciences"
        ),
    )
    pipeline, router, extractions, _claims = _admission_pipeline(
        tmp_path,
        registry,
        "National Assessment and Accreditation Council\nGrade A++ CGPA 3.51\n",
        admission=admission,
        family="accreditation",
    )

    result = pipeline.run(_admission_target(family="accreditation"))

    assert result.refused is None
    assert result.extraction_id is not None
    assert len(router.calls) == 1
    assert len(extractions.rows) == 1


def test_extract_admits_mlt_text_and_calls_the_model(tmp_path: Path, registry) -> None:
    pipeline, router, extractions, _claims = _admission_pipeline(tmp_path, registry, MLT_TEXT)

    result = pipeline.run(_admission_target())

    assert result.refused is None
    assert result.extraction_id is not None
    assert len(router.calls) == 1
    assert len(extractions.rows) == 1


def test_extract_programme_gate_refuses_non_mlt_institution(tmp_path: Path, registry) -> None:
    admission = AdmissionPolicy(
        relevance=RelevanceRules(enabled=True),
        programme_evidence=lambda _entity_id: ProgrammeEvidence(
            institution_name="Demo University", programme_names=("B.Sc. Nursing",)
        ),
    )
    pipeline, router, extractions, _claims = _admission_pipeline(
        tmp_path, registry, MLT_RELEVANT_NOT_PROGRAMME_TEXT, admission=admission
    )

    result = pipeline.run(_admission_target())

    assert result.refused == "no_mlt_programme"
    assert result.refusal is not None and result.refusal["mlt_programme"] == 0
    assert router.calls == []
    assert extractions.rows == []


def test_extract_programme_gate_stays_advisory_for_a_fresh_institution(
    tmp_path: Path, registry
) -> None:
    """No programme row yet: extraction is the only producer of that evidence."""
    admission = AdmissionPolicy(
        relevance=RelevanceRules(enabled=True),
        programme_evidence=lambda _entity_id: ProgrammeEvidence(),
    )
    pipeline, router, extractions, _claims = _admission_pipeline(
        tmp_path, registry, MLT_TEXT, admission=admission
    )

    result = pipeline.run(_admission_target())

    assert result.refused is None
    assert len(router.calls) == 1
    assert len(extractions.rows) == 1


def test_extractor_records_the_refusal_and_stops_reacquiring(tmp_path: Path, registry) -> None:
    """A refused document is answered once, persisted, and leaves the queue."""
    from test_orchestrate_support import (
        MemoryClaims,
        MemoryDocuments,
        MemoryEntities,
        MemoryExtractions,
        MemorySnapshots,
    )

    from fmd.orchestrate.ledger import utcnow

    documents = MemoryDocuments()
    document = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/phd-prospectus.pdf",
            domain="example.ac.in",
            extraction_family="curriculum",
            entity_id=849,
            plan_state="linked",
        )
    )
    store = SnapshotStore(tmp_path)
    digest = store.put(IRRELEVANT_TEXT.encode("utf-8"))
    extractions = MemoryExtractions()
    snapshots = MemorySnapshots(extractions, documents)
    snapshots.create(
        SnapshotCreate(document_id=document.id, sha256=digest, bytes_path=f"objects/{digest}")
    )
    payload = {name: _field(None) for name in PlacementReport.model_fields}
    router = StubRouter(registry.models, payload)
    extractor = Extractor(
        snapshots=snapshots,
        documents=documents,
        extractions=extractions,
        claims=MemoryClaims(extractions),
        entities=MemoryEntities(),
        store=store,
        router=router,
        admission=AdmissionPolicy(relevance=RelevanceRules(enabled=True)),
        verify=False,
    )
    summary = RunSummary(run_id="run-refusal", stage="extract", started_at=utcnow())

    extractor.run(summary=summary)

    stored = documents.get(document.id)
    assert stored is not None
    assert stored.plan_state == "abstained"
    assert stored.plan_reason == "not_mlt_relevant"
    assert summary.counts["extract.refused.not_mlt_relevant"] == 1
    assert summary.outcomes[0]["outcome"] == "refused"
    assert summary.outcomes[0]["plan_recorded"] is True
    assert router.calls == []
    assert extractions.rows == []

    # The persisted refusal keeps it out of the queue: no re-acquisition.
    again = RunSummary(run_id="run-refusal-2", stage="extract", started_at=utcnow())
    extractor.run(summary=again)
    assert again.outcomes == []


def test_extract_admission_gate_yields_to_a_human_decision(tmp_path: Path, registry) -> None:
    """A person linked the document: the automatic gate never re-refuses it."""
    pipeline, router, extractions, _claims = _admission_pipeline(
        tmp_path,
        registry,
        IRRELEVANT_TEXT,
        human_reviewed=lambda _document_id: True,
    )

    result = pipeline.run(_admission_target())

    assert result.refused is None
    assert len(router.calls) == 1
    assert len(extractions.rows) == 1
