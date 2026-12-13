"""NAAC accreditation-status directory parsing and exact entity join (offline).

No network, no DB, no model: a committed CSV/XLSX/XLS fixture is parsed into
records, rendered into the canonical row text, and joined to fake entity
lookups. Every claim span is asserted to resolve inside that text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fmd.ingest.naac_directory import (
    NaacDirectoryConfig,
    NaacDirectoryError,
    NaacDirectoryFieldMap,
    NaacDirectoryRecord,
    claim_specs,
    normalise_date,
    parse_naac_directory,
    render_records,
    resolve_row_entity,
)

FIXTURES = Path(__file__).parent / "fixtures" / "ingest" / "naac_directory"


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _record(university: str, **fields: object) -> NaacDirectoryRecord:
    values: dict[str, object] = {
        "university": university,
        "sheet": "Sheet1",
        "row_number": 2,
        **fields,
    }
    return NaacDirectoryRecord(**values)  # type: ignore[arg-type]


# ------------------------------------------------------------------ parsing


def test_csv_parses_rows_with_sheet_and_row_provenance() -> None:
    parsed = parse_naac_directory(_fixture("directory.csv"))

    assert [(record.university, record.row_number) for record in parsed.records] == [
        ("Alpha Medical Sciences", 2),
        ("Beta Health University", 3),
        ("Gamma Paramedical College", 4),
        ("Delta Institute of Medical Technology", 6),
    ]
    assert all(record.sheet == "csv" for record in parsed.records)
    alpha = parsed.records[0]
    assert alpha.state == "Delhi"
    assert alpha.cgpa == "3.42"
    assert alpha.grade == "A"
    assert alpha.valid_until == "2028-01-15"
    assert alpha.aishe_code == "U-0001"
    assert alpha.status == "Accredited"
    # dd/mm/yyyy is normalised; the raw printed value is kept beside it.
    assert parsed.records[1].valid_until == "2027-06-30"
    assert parsed.records[1].valid_until_raw == "30/06/2027"


def test_xlsx_and_xls_parse_to_the_same_records_as_csv() -> None:
    csv_records = parse_naac_directory(_fixture("directory.csv")).records
    for name in ("directory.xlsx", "directory.xls"):
        parsed = parse_naac_directory(_fixture(name), filename=name)
        assert [
            (r.university, r.state, r.grade, r.valid_until, r.aishe_code, r.row_number)
            for r in parsed.records
        ] == [
            (r.university, r.state, r.grade, r.valid_until, r.aishe_code, r.row_number)
            for r in csv_records
        ], name


def test_header_is_matched_by_name_not_position() -> None:
    payload = (
        b"Remarks,Accreditation Valid Upto,AISHE Code,Grade,University Name,State\n"
        b"ok,2029-02-01,C-0100,A+,Example Institute of Technology,Kerala\n"
    )
    parsed = parse_naac_directory(payload)

    record = parsed.records[0]
    assert record.university == "Example Institute of Technology"
    assert record.grade == "A+"
    assert record.valid_until == "2029-02-01"
    assert record.aishe_code == "C-0100"
    assert record.state == "Kerala"


def test_missing_university_header_is_rejected() -> None:
    payload = b"State,Grade,Validity\nDelhi,A,2028-01-01\n"
    with pytest.raises(NaacDirectoryError, match="no header row naming a university"):
        parse_naac_directory(payload)


def test_missing_university_row_is_dropped_not_invented() -> None:
    parsed = parse_naac_directory(_fixture("directory.csv"))
    assert parsed.dropped == (
        {
            "sheet": "csv",
            "row": 5,
            "reason": "missing_university",
            "cells": ["", "Delhi", "3.00", "A", "2028-01-15", "", ""],
        },
    )
    assert all(record.university for record in parsed.records)


def test_empty_payload_is_rejected() -> None:
    with pytest.raises(NaacDirectoryError, match="is empty"):
        parse_naac_directory(b"")


def test_registry_field_aliases_override_the_defaults() -> None:
    payload = b"College Name,NAAC Grade\nExample College,A\n"
    field_map = NaacDirectoryFieldMap.from_params(
        {"fields": {"university": ["College Name"], "grade": ["NAAC Grade"]}}
    )
    record = parse_naac_directory(payload, field_map=field_map).records[0]
    assert (record.university, record.grade) == ("Example College", "A")
    with pytest.raises(NaacDirectoryError, match="not a directory column"):
        NaacDirectoryFieldMap.from_params({"fields": {"mascot": ["Lion"]}})


def test_normalise_date_never_coerces_a_non_date() -> None:
    assert normalise_date("15/01/2028") == "2028-01-15"
    assert normalise_date(46767) == "2028-01-15"  # Excel serial
    assert normalise_date("5 years") is None
    assert normalise_date("2028") is None
    assert normalise_date(None) is None


def test_parse_is_deterministic() -> None:
    first = parse_naac_directory(_fixture("directory.xlsx"))
    second = parse_naac_directory(_fixture("directory.xlsx"))
    assert first == second


# --------------------------------------------------------------- row text/span


def test_render_spans_resolve_and_each_row_keeps_its_own_span() -> None:
    records = [
        _record("Alpha Medical Sciences", grade="A", valid_until="2028-01-15"),
        # Same grade, different institution: the spans must not collide.
        _record("Beta Health University", grade="A", valid_until="2028-01-15"),
    ]
    text, rendered = render_records(records)

    assert len(rendered) == 2
    for row in rendered:
        for segment in row.segments.values():
            assert text[segment.char_start : segment.char_end] == segment.quote
        assert row.line == text[row.line_start : row.line_end]
    alpha = rendered[0].segments["grade"]
    beta = rendered[1].segments["grade"]
    assert alpha.quote == beta.quote == "Grade: A"
    assert alpha.char_start != beta.char_start


def test_claim_specs_emit_only_fields_the_row_prints() -> None:
    _, rendered = render_records(
        [
            _record("Alpha Medical Sciences", grade="A+", valid_until="2029-01-01"),
            _record("Beta Health University", status="Accredited"),
        ]
    )

    first = claim_specs(rendered[0])
    assert [(claim.field, claim.predicate, claim.value, claim.unit) for claim in first] == [
        ("grade", "accreditation.naac_grade", "A+", "grade"),
        ("valid_until", "accreditation.valid_until", "2029-01-01", "date"),
    ]
    second = claim_specs(rendered[1])
    assert [(claim.field, claim.value) for claim in second] == [("status", "Accredited")]


# ---------------------------------------------------------------------- join


def _lookups(
    *, aishe: dict[str, list[int]] | None = None, names: dict[str, list[int]] | None = None
):
    aishe, names = aishe or {}, names or {}
    return {
        "aishe_lookup": lambda code: aishe.get(code, []),
        "name_lookup": lambda name: names.get(name, []),
    }


def test_join_prefers_the_exact_aishe_code() -> None:
    row = _record("Alpha Medical Sciences", aishe_code="U-0001")
    join = resolve_row_entity(
        row,
        **_lookups(aishe={"U-0001": [7]}, names={"alpha medical sciences": [99]}),
    )
    assert (join.status, join.entity_id, join.candidates) == ("matched_aishe", 7, (7,))


def test_join_never_falls_back_to_name_when_a_code_is_printed() -> None:
    row = _record("Alpha Medical Sciences", aishe_code="U-9999")
    join = resolve_row_entity(
        row,
        **_lookups(aishe={"U-9999": []}, names={"alpha medical sciences": [7]}),
    )
    assert join.status == "unmatched_aishe"
    assert join.entity_id is None
    assert join.candidates == ()


def test_join_marks_a_shared_aishe_code_ambiguous_and_picks_nobody() -> None:
    row = _record("Alpha Medical Sciences", aishe_code="U-0001")
    join = resolve_row_entity(row, **_lookups(aishe={"U-0001": [3, 5]}))
    assert join.status == "ambiguous_aishe"
    assert join.entity_id is None
    assert join.candidates == (3, 5)


def test_join_uses_the_exact_normalised_name_when_no_code_is_printed() -> None:
    row = _record("Alpha Medical Sciences")
    join = resolve_row_entity(row, **_lookups(names={"alpha medical sciences": [7]}))
    assert (join.status, join.key, join.entity_id) == ("matched_name", "alpha medical sciences", 7)


def test_join_ambiguous_and_unmatched_names_stay_unaligned() -> None:
    row = _record("Alpha Medical Sciences")
    ambiguous = resolve_row_entity(row, **_lookups(names={"alpha medical sciences": [3, 5]}))
    assert ambiguous.status == "ambiguous_name"
    assert ambiguous.entity_id is None
    assert ambiguous.candidates == (3, 5)

    unmatched = resolve_row_entity(row, **_lookups(names={"alpha medical": [7]}))
    assert unmatched.status == "unmatched_name"
    assert unmatched.entity_id is None


def test_naac_directory_config_only_matches_declared_urls() -> None:
    config = NaacDirectoryConfig.from_params(
        {
            "naac_directory": {
                "url_patterns": [r"(?i)\.xlsx?(?:[?#]|$)"],
                "predicates": {"grade": "accreditation.naac_grade"},
            }
        }
    )
    assert config is not None
    assert config.matches("https://naac.gov.in/images/docs/AccreditationStatus.xls")
    assert not config.matches("https://naac.gov.in/images/docs/AccreditationResults/258SC.pdf")
    assert config.family == "accreditation"
    assert config.document_kind == "naac_directory"
    assert NaacDirectoryConfig.from_params({}) is None
