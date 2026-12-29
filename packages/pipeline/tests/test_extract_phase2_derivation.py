"""Extract phase-2 Fix 1: derivation version in the resume key.

Measured defect: deterministic derivation fixes (whitespace rung, currency
context) changed ``validate.py`` only, so the resume key
``(tool_version, prompt_version, model)`` never moved and live documents
stayed stuck on run-#1 extractions. The key is now ``(tool_version,
prompt_version, model, schema_version, derivation_version)`` and every new
extraction is stamped. Offline fakes only.
"""

from __future__ import annotations

from pathlib import Path

from test_extract_pipeline import (
    FIXTURES,
    LLM_FIXTURES,
    ChunkedScriptedRouter,
    _accreditation_payload,
    _accreditation_pipeline,
    _chunk_models,
    _chunk_pipeline,
    _marker_payload,
    _pipeline,
    _report_text,
)

from fmd.extract.pipeline import ExtractFocus, ExtractTarget, mock_models
from fmd.extract.prompts import load_prompt
from fmd.extract.schemas import schema_for
from fmd.extract.validate import DERIVATION_VERSION
from fmd.llm import ModelRouter
from fmd.store import SnapshotStore


def _placement(tmp_path: Path, registry):
    text = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")
    store = SnapshotStore(tmp_path)
    digest = store.put(text.encode("utf-8"))
    router = ModelRouter(mock_models(registry.models, fixtures_dir=LLM_FIXTURES))
    pipeline, extractions, claims = _pipeline(tmp_path, registry, router, digest)
    return pipeline, extractions, claims


def _tamper_structure(row, **updates):
    structure = dict(row.structure or {})
    for key, value in updates.items():
        if value is None:
            structure.pop(key, None)
        else:
            structure[key] = value
    return row.model_copy(update={"structure": structure})


def test_new_extraction_is_stamped_with_derivation_version(tmp_path: Path, registry) -> None:
    pipeline, extractions, _claims = _placement(tmp_path, registry)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")

    result = pipeline.run(target)

    assert result.skipped is False
    row = extractions.rows[0]
    assert row.structure["derivation_version"] == DERIVATION_VERSION
    assert row.schema_version == schema_for("placement_report").schema_version()
    # Same full key hits: a rerun skips.
    assert pipeline.run(target).skipped is True
    assert len(extractions.rows) == 1


def test_old_derivation_version_is_stale_and_reextracts(tmp_path: Path, registry) -> None:
    pipeline, extractions, _claims = _placement(tmp_path, registry)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")
    assert pipeline.run(target).skipped is False

    extractions.rows[0] = _tamper_structure(extractions.rows[0], derivation_version="1")

    second = pipeline.run(target)
    assert second.skipped is False
    assert len(extractions.rows) == 2
    assert extractions.rows[1].structure["derivation_version"] == DERIVATION_VERSION
    # The re-extraction is at the current key: it hits on the next run.
    assert pipeline.run(target).skipped is True


def test_legacy_row_without_derivation_stamp_is_stale_exactly_once(
    tmp_path: Path, registry
) -> None:
    pipeline, extractions, _claims = _placement(tmp_path, registry)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")
    assert pipeline.run(target).skipped is False

    # Legacy shape: no derivation_version key at all.
    extractions.rows[0] = _tamper_structure(extractions.rows[0], derivation_version=None)

    assert pipeline.run(target).skipped is False
    assert len(extractions.rows) == 2
    assert pipeline.run(target).skipped is True
    assert len(extractions.rows) == 2


def test_old_schema_version_is_stale_even_at_current_derivation(tmp_path: Path, registry) -> None:
    pipeline, extractions, _claims = _placement(tmp_path, registry)
    target = ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report")
    assert pipeline.run(target).skipped is False

    stale = extractions.rows[0].model_copy(update={"schema_version": "0" * 64})
    extractions.rows[0] = _tamper_structure(stale, schema_version="0" * 64)

    assert pipeline.run(target).skipped is False
    assert len(extractions.rows) == 2
    assert extractions.rows[1].schema_version == schema_for("placement_report").schema_version()
    assert pipeline.run(target).skipped is True


def test_chunked_and_focused_new_rows_carry_the_stamp(tmp_path: Path, registry) -> None:
    # Chunked path.
    text = _report_text(60)
    router = ChunkedScriptedRouter(_chunk_models(registry), payload_for=_marker_payload)
    pipeline, _snapshots, extractions, _claims, _store = _chunk_pipeline(tmp_path, text, router)
    result = pipeline.run(ExtractTarget(snapshot_id=1, entity_id=42, family="placement_report"))
    assert result.skipped is False
    assert extractions.rows[0].structure["derivation_version"] == DERIVATION_VERSION
    assert result.chunking is not None

    # Focused path with no prior row: a new row, stamped like any other.
    focused, focused_extractions, _focused_claims = _accreditation_pipeline(
        tmp_path, registry, _accreditation_payload(None)
    )
    focused_result = focused.run(
        ExtractTarget(snapshot_id=1, entity_id=7, family="accreditation"),
        focus=ExtractFocus(
            field="naac_grade",
            question="What NAAC grade is printed?",
            predicate="accreditation.naac_grade",
            gap_id="g1",
        ),
    )
    assert focused_result.skipped is False
    assert load_prompt("accreditation").ref == focused_extractions.rows[0].prompt_version
    assert focused_extractions.rows[0].structure["derivation_version"] == DERIVATION_VERSION
