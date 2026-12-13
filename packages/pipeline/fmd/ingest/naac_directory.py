"""NAAC accreditation-status directory: spreadsheet rows -> sourced records.

The NAAC publishes one accreditation-status directory (XLS/XLSX/CSV) listing
every accredited institution with its state, CGPA, grade and validity date.
It is a *structured inventory*, not prose: parsing it with a model would be
wasteful and would let a row's grade drift to a neighbouring institution. This
module parses it deterministically instead:

* columns are found by **header name**, never by position. A sheet whose header
  does not name a university column is rejected loudly (the parser never
  guesses which column is the institution);
* one :class:`NaacDirectoryRecord` per data row keeps the sheet and row number
  as provenance, and a row without a university name is dropped with a reason,
  never invented;
* :func:`render_records` builds the canonical text representation of the rows.
  Every claim span points into *that* text (invariant 3), so a claim's quote is
  the exact ``Label: value`` segment of its own row;
* :func:`resolve_row_entity` joins a row to an entity by the exact AISHE code
  when the row prints one, else by the exact ER-normalised university name
  (invariant 12: no fuzzy name guesses). An unmatched or ambiguous row is
  recorded as unaligned and produces no claim at all.

The parser is deliberately format-tolerant but header-strict: CSV/TSV text,
XLSX workbooks (stdlib ``zipfile`` + XML) and legacy BIFF8 ``.xls`` workbooks
(``OLE2`` container, see :func:`_parse_xls`) all yield the same records.
"""

from __future__ import annotations

import csv
import io
import posixpath
import re
import struct
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

from fmd.er.normalise import normalise_name
from fmd.identifiers import normalise_aishe_code


class NaacDirectoryError(ValueError):
    """The payload is not a NAAC directory (unknown format, no header, ...)."""


#: Header aliases per logical column. Matching is on the normalised header
#: (case/punctuation collapsed), so "Accreditation Valid Up To" and
#: "accreditation valid upto" are the same key. Registry params override these.
DEFAULT_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "university": (
        "university",
        "university name",
        "name of the university",
        "institution",
        "institution name",
        "name of institution",
        "name of the institution",
        "college",
        "college name",
    ),
    "state": ("state", "state ut", "state name", "state ut name"),
    "cgpa": ("cgpa", "naac cgpa", "grade point average", "grade point"),
    "grade": ("grade", "naac grade", "grade awarded", "accreditation grade"),
    "valid_until": (
        "accreditation valid up to",
        "accreditation valid upto",
        "valid up to",
        "valid upto",
        "valid till",
        "validity",
        "validity date",
        "validity upto",
        "validity up to",
        "date of validity",
        "accreditation validity",
    ),
    "status": ("status", "accreditation status", "result", "naac status"),
    "aishe_code": ("aishe code", "aishe id", "aishe", "aishe code no"),
}

#: Labels printed in the canonical row text. They are the claim quotes' prefix
#: and deliberately match the directory's own wording.
FIELD_LABELS: dict[str, str] = {
    "university": "University",
    "state": "State",
    "cgpa": "CGPA",
    "grade": "Grade",
    "valid_until": "Accreditation valid up to",
    "status": "Status",
    "aishe_code": "AISHE Code",
}

#: A row may repeat the header (merged cells, page breaks): never treat it as data.
_MAX_HEADER_SCAN = 25

JoinStatus = Literal[
    "matched_aishe",
    "matched_name",
    "unmatched_aishe",
    "unmatched_name",
    "ambiguous_aishe",
    "ambiguous_name",
    "missing_university",
]

EntityLookup = Callable[[str], Sequence[int]]


@dataclass(frozen=True)
class NaacDirectoryFieldMap:
    """Header aliases for one directory. Missing columns stay unmapped."""

    aliases: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_FIELD_ALIASES)
    )

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> NaacDirectoryFieldMap:
        aliases = {key: tuple(value) for key, value in DEFAULT_FIELD_ALIASES.items()}
        raw = (params or {}).get("fields") or {}
        if isinstance(raw, Mapping):
            for key, values in raw.items():
                if key not in aliases:
                    raise NaacDirectoryError(
                        f"params.naac_directory.fields.{key} is not a directory column; "
                        f"known columns: {', '.join(sorted(aliases))}"
                    )
                aliases[str(key)] = tuple(str(value) for value in values or ())
        if not aliases["university"]:
            raise NaacDirectoryError(
                "params.naac_directory.fields.university must name at least one header: "
                "the parser never guesses which column holds the institution"
            )
        return cls(aliases=aliases)


@dataclass(frozen=True)
class NaacDirectoryRecord:
    """One institution row of the directory, with its sheet/row provenance."""

    university: str
    sheet: str
    row_number: int
    state: str | None = None
    cgpa: str | None = None
    grade: str | None = None
    #: ISO date when the printed value parses; ``valid_until_raw`` keeps what
    #: the directory actually printed (a value we cannot parse is never a date).
    valid_until: str | None = None
    valid_until_raw: str | None = None
    status: str | None = None
    #: Canonical ``<letter>-<digits>`` code, or ``None`` when the cell holds no
    #: single code. ``aishe_raw`` keeps the printed cell.
    aishe_code: str | None = None
    aishe_raw: str | None = None


@dataclass(frozen=True)
class NaacDirectoryParse:
    """Parsed directory: kept records plus every dropped row with its reason."""

    records: tuple[NaacDirectoryRecord, ...]
    dropped: tuple[dict[str, Any], ...]

    def __len__(self) -> int:
        return len(self.records)


#: The claim each printed field produces. CGPA and the university name have no
#: predicate: the name is the join key, and CGPA is not a published fact.
DEFAULT_PREDICATES: dict[str, str] = {
    "grade": "accreditation.naac_grade",
    "valid_until": "accreditation.valid_until",
    "status": "accreditation.institution_recognition_status",
}

#: Unit of each predicate's value, checked by the claim layer downstream.
FIELD_UNITS: dict[str, str] = {"grade": "grade", "valid_until": "date", "status": "text"}


@dataclass(frozen=True)
class NaacDirectoryConfig:
    """Registry block ``params.naac_directory`` on the owning source."""

    field_map: NaacDirectoryFieldMap = field(default_factory=NaacDirectoryFieldMap)
    url_patterns: tuple[str, ...] = ()
    predicates: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_PREDICATES))
    family: str = "accreditation"
    document_kind: str = "naac_directory"

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> NaacDirectoryConfig | None:
        block = (params or {}).get("naac_directory")
        if not isinstance(block, Mapping):
            return None
        predicates = dict(DEFAULT_PREDICATES)
        raw_predicates = block.get("predicates") or {}
        if isinstance(raw_predicates, Mapping):
            for key, value in raw_predicates.items():
                if key not in predicates:
                    raise NaacDirectoryError(
                        f"params.naac_directory.predicates.{key} is not a directory field; "
                        f"known fields: {', '.join(sorted(predicates))}"
                    )
                predicates[str(key)] = str(value)
        return cls(
            field_map=NaacDirectoryFieldMap.from_params(block),
            url_patterns=tuple(str(value) for value in block.get("url_patterns") or ()),
            predicates=predicates,
            family=str(block.get("family") or "accreditation"),
            document_kind=str(block.get("document_kind") or "naac_directory"),
        )

    @classmethod
    def from_source(cls, source: object | None) -> NaacDirectoryConfig | None:
        if source is None:
            return None
        from fmd.discover.base import params_from_source

        return cls.from_params(params_from_source(source))

    def matches(self, url: str) -> bool:
        """Does this URL belong to the directory? No pattern means any payload."""
        if not self.url_patterns:
            return True
        return any(re.search(pattern, url or "", re.IGNORECASE) for pattern in self.url_patterns)


@dataclass(frozen=True)
class RowSegment:
    """One ``Label: value`` fragment of a rendered row and its span."""

    field: str
    quote: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class RenderedRow:
    """A record's canonical text line and the span of every printed field."""

    record: NaacDirectoryRecord
    line: str
    line_start: int
    line_end: int
    segments: Mapping[str, RowSegment]


@dataclass(frozen=True)
class RowJoin:
    """The exact join decision for one row (never a fuzzy match)."""

    status: JoinStatus
    key: str | None = None
    entity_id: int | None = None
    candidates: tuple[int, ...] = ()

    @property
    def aligned(self) -> bool:
        return self.entity_id is not None

    def as_structure(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "key": self.key,
            "entity_id": self.entity_id,
            "candidates": list(self.candidates),
        }


# ----------------------------------------------------------------------- parsing


def _text(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


def _header_key(value: Any) -> str:
    folded = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"[^a-z0-9]+", " ", folded).strip()


def _decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise NaacDirectoryError("directory payload is neither UTF-8 nor cp1252 text")


def _excel_date(value: float) -> date | None:
    """Excel's 1900 date system -> calendar date (epoch 1899-12-30)."""
    if value <= 0:
        return None
    return date(1899, 12, 30) + timedelta(days=int(value))


_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
)


def normalise_date(value: Any) -> str | None:
    """ISO date for a printed validity value, or ``None`` when it is not a date.

    A spreadsheet often stores the validity as an Excel serial number; a string
    may be ISO, ``dd/mm/yyyy`` or ``15 Jan 2028``. Anything else (``"5 years"``,
    a bare year) is not a date and is never coerced into one.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (int, float)):
        parsed = _excel_date(float(value)) if float(value) > 20000 else None
        return parsed.isoformat() if parsed else None
    text = _text(value)
    if not text:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _row_cells(row: Sequence[Any], width: int) -> list[Any]:
    cells = list(row[:width])
    return cells + [None] * (width - len(cells))


def _header_columns(
    rows: Sequence[tuple[int, Sequence[Any]]], field_map: NaacDirectoryFieldMap
) -> tuple[int, dict[int, str]] | None:
    """Find the header row and map column index -> logical field.

    Exact alias matches win across the whole row first, then the longest alias
    that is a prefix/containment match. A column maps at most one field, and a
    field maps at most one column (first wins), so ``Grade`` can never also be
    read as ``CGPA``.
    """
    aliases = {
        field: tuple(_header_key(alias) for alias in values if _header_key(alias))
        for field, values in field_map.aliases.items()
    }
    for index, (_, row) in enumerate(rows[:_MAX_HEADER_SCAN]):
        headers = [_header_key(cell) for cell in row]
        mapped: dict[int, str] = {}
        used: set[str] = set()
        # Pass 1: exact header names.
        for column, header in enumerate(headers):
            if not header:
                continue
            for candidate, values in aliases.items():
                if candidate not in used and header in values:
                    mapped[column] = candidate
                    used.add(candidate)
                    break
        # Pass 2: the longest alias contained in the header ("Accreditation
        # valid up to (date)" still maps). Never steal a field already mapped.
        candidates = [
            (len(alias), field, alias)
            for field, values in aliases.items()
            if field not in used
            for alias in values
        ]
        candidates.sort(reverse=True)
        for column, header in enumerate(headers):
            if not header or column in mapped:
                continue
            for _, name, alias in candidates:
                if name in used:
                    continue
                if alias and alias in header:
                    mapped[column] = name
                    used.add(name)
                    break
        if "university" in used and len(used) >= 2:
            return index, mapped
    return None


def _records_from_rows(
    rows: Sequence[tuple[int, Sequence[Any]]],
    *,
    sheet: str,
    field_map: NaacDirectoryFieldMap,
    drop: list[dict[str, Any]],
) -> list[NaacDirectoryRecord]:
    """Turn one sheet's ``(row_number, cells)`` rows into directory records."""
    header = _header_columns(rows, field_map)
    if header is None:
        raise NaacDirectoryError(
            f"sheet {sheet!r}: no header row naming a university column and at least "
            "one other directory column; refusing to guess column positions"
        )
    header_index, columns = header
    body = rows[header_index + 1 :]
    width = max((len(row) for _, row in body), default=0)
    records: list[NaacDirectoryRecord] = []
    for row_number, row in body:
        cells = _row_cells(row, width)
        value = {
            field: cells[column] if column < len(cells) else None
            for column, field in columns.items()
        }
        if not any(_text(cell) for cell in cells):
            continue
        university = _text(value.get("university"))
        if not university:
            drop.append(
                {
                    "sheet": sheet,
                    "row": row_number,
                    "reason": "missing_university",
                    "cells": [_text(cell) for cell in cells],
                }
            )
            continue
        # A repeated header mid-sheet is a page artefact, not an institution.
        if _header_key(university) in {
            _header_key(alias) for alias in field_map.aliases["university"]
        }:
            continue
        raw_valid = value.get("valid_until")
        raw_aishe = _text(value.get("aishe_code")) or None
        records.append(
            NaacDirectoryRecord(
                university=university,
                sheet=sheet,
                row_number=row_number,
                state=_text(value.get("state")) or None,
                cgpa=_text(value.get("cgpa")) or None,
                grade=_text(value.get("grade")) or None,
                valid_until=normalise_date(raw_valid),
                valid_until_raw=_text(raw_valid) or None,
                status=_text(value.get("status")) or None,
                aishe_code=normalise_aishe_code(raw_aishe),
                aishe_raw=raw_aishe,
            )
        )
    return records


def _csv_rows(text: str) -> list[list[str]]:
    sample = "\n".join(text.splitlines()[:5])
    delimiter = ","
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        # One-column or irregular text: comma is the only defensible default,
        # and the header check still refuses it when no university column exists.
        delimiter = ","
    return [list(row) for row in csv.reader(io.StringIO(text), delimiter=delimiter)]


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        payload = archive.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    root = ET.fromstring(payload)
    values: list[str] = []
    for item in root:
        values.append("".join(node.text or "" for node in item.iter() if node.tag.endswith("}t")))
    return values


def _xlsx_sheet_rows(
    archive: zipfile.ZipFile, path: str, shared: Sequence[str]
) -> list[tuple[int, list[Any]]]:
    root = ET.fromstring(archive.read(path))
    rows: list[tuple[int, list[Any]]] = []
    next_row = 1
    for row in root.iter():
        if not row.tag.endswith("}row"):
            continue
        try:
            row_number = int(row.attrib.get("r") or next_row)
        except ValueError:
            row_number = next_row
        next_row = row_number + 1
        cells: dict[int, Any] = {}
        for cell in row:
            if not cell.tag.endswith("}c"):
                continue
            reference = str(cell.attrib.get("r") or "")
            match = re.match(r"([A-Z]+)", reference)
            if match is None:
                continue
            column = 0
            for char in match.group(1):
                column = column * 26 + (ord(char) - 64)
            column -= 1
            kind = cell.attrib.get("t")
            value: Any = None
            if kind == "inlineStr":
                value = "".join(node.text or "" for node in cell.iter() if node.tag.endswith("}t"))
            else:
                raw = next(
                    (node.text for node in cell if node.tag.endswith("}v")),
                    None,
                )
                if raw is None:
                    continue
                if kind == "s":
                    index = int(raw)
                    value = shared[index] if 0 <= index < len(shared) else None
                elif kind in ("str", "b", "e"):
                    value = raw
                else:
                    try:
                        number = float(raw)
                    except ValueError:
                        value = raw
                    else:
                        value = int(number) if number.is_integer() else number
            if value is not None:
                cells[column] = value
        if cells:
            rows.append((row_number, [cells.get(index) for index in range(max(cells) + 1)]))
    return rows


def _parse_xlsx(data: bytes, field_map: NaacDirectoryFieldMap) -> NaacDirectoryParse:
    records: list[NaacDirectoryRecord] = []
    dropped: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        shared = _shared_strings(archive)
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships: dict[str, str] = {}
        try:
            rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        except KeyError:
            rels = None
        if rels is not None:
            for relation in rels:
                relationships[str(relation.attrib.get("Id"))] = str(
                    relation.attrib.get("Target") or ""
                )
        sheets = [node for node in workbook.iter() if node.tag.endswith("}sheet")]
        if not sheets:
            raise NaacDirectoryError("xlsx workbook has no sheets")
        for sheet in sheets:
            name = str(sheet.attrib.get("name") or "sheet")
            relation_id = next(
                (value for key, value in sheet.attrib.items() if key.endswith("}id")),
                None,
            )
            target = relationships.get(str(relation_id), "")
            if not target:
                continue
            # Relationships are relative to xl/ ("worksheets/sheet1.xml",
            # "../worksheets/..." or an absolute "/xl/..."): normalise, never
            # concatenate blindly.
            path = (
                target.lstrip("/")
                if target.startswith("/")
                else posixpath.normpath(posixpath.join("xl", target))
            )
            rows = _xlsx_sheet_rows(archive, path, shared)
            if not rows:
                continue
            records.extend(_records_from_rows(rows, sheet=name, field_map=field_map, drop=dropped))
    return NaacDirectoryParse(records=tuple(records), dropped=tuple(dropped))


def parse_naac_directory(
    data: bytes,
    *,
    field_map: NaacDirectoryFieldMap | None = None,
    filename: str = "",
) -> NaacDirectoryParse:
    """Parse an XLS/XLSX/CSV directory payload into records + dropped rows.

    The format is read from the bytes, not the file name: an OLE2 container is
    a legacy ``.xls``, a ZIP is an ``.xlsx``, anything else is CSV/TSV text.
    ``filename`` is diagnostic only (it appears in error messages).
    """
    field_map = field_map or NaacDirectoryFieldMap()
    if not data:
        raise NaacDirectoryError(f"directory payload {filename!r} is empty")
    if data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return _parse_xls(data, field_map=field_map)
    if data.startswith(b"PK"):
        return _parse_xlsx(data, field_map=field_map)
    text = _decode_text(data)
    rows = [(number, row) for number, row in enumerate(_csv_rows(text), start=1)]
    records: list[NaacDirectoryRecord] = []
    dropped: list[dict[str, Any]] = []
    if rows:
        records = _records_from_rows(rows, sheet="csv", field_map=field_map, drop=dropped)
    return NaacDirectoryParse(records=tuple(records), dropped=tuple(dropped))


# ------------------------------------------------------------------- rendering


def render_records(records: Iterable[NaacDirectoryRecord]) -> tuple[str, list[RenderedRow]]:
    """Canonical text of the directory: one ``Label: value`` line per record.

    Returns the whole text and each row's line span plus the exact span of every
    printed field inside it. Claims quote a segment of their own row, so a span
    always resolves to the row that printed it -- never to another institution's
    identical grade.
    """
    lines: list[str] = []
    rendered: list[RenderedRow] = []
    offset = 0
    for record in records:
        parts: list[tuple[str, str]] = [("university", record.university)]
        for name in ("state", "cgpa", "grade"):
            value = getattr(record, name)
            if value:
                parts.append((name, value))
        if record.valid_until:
            parts.append(("valid_until", record.valid_until))
        if record.aishe_code:
            parts.append(("aishe_code", record.aishe_code))
        if record.status:
            parts.append(("status", record.status))
        pieces: list[str] = []
        segments: dict[str, RowSegment] = {}
        cursor = offset
        for index, (name, value) in enumerate(parts):
            quote = f"{FIELD_LABELS[name]}: {value}"
            if index:
                pieces.append(" | ")
                cursor += 3
            start = cursor
            pieces.append(quote)
            cursor += len(quote)
            segments[name] = RowSegment(field=name, quote=quote, char_start=start, char_end=cursor)
        line = "".join(pieces)
        lines.append(line)
        rendered.append(
            RenderedRow(
                record=record,
                line=line,
                line_start=offset,
                line_end=offset + len(line),
                segments=segments,
            )
        )
        offset += len(line) + 1  # the newline between rows
    return "\n".join(lines), rendered


@dataclass(frozen=True)
class DirectoryClaim:
    """One sourced fact a rendered row proves, before it gets an entity."""

    field: str
    predicate: str
    value: Any
    unit: str | None
    quote: str
    char_start: int
    char_end: int


def claim_specs(
    row: RenderedRow, *, predicates: Mapping[str, str] | None = None
) -> list[DirectoryClaim]:
    """The claims one row proves: grade, validity and an explicit status.

    A field the row does not print produces no claim (``UNKNOWN`` is the
    absence of a claim, never a 0/50 placeholder). The status claim is emitted
    only when the directory printed a status column; otherwise the NAAC issuer
    is recorded as the claim's ``body`` qualifier by the ingest layer.
    """
    mapping = predicates or DEFAULT_PREDICATES
    specs: list[DirectoryClaim] = []
    for name in ("grade", "valid_until", "status"):
        segment = row.segments.get(name)
        if segment is None:
            continue
        value = getattr(row.record, name)
        if value in (None, ""):
            continue
        specs.append(
            DirectoryClaim(
                field=name,
                predicate=mapping[name],
                value=value,
                unit=FIELD_UNITS.get(name),
                quote=segment.quote,
                char_start=segment.char_start,
                char_end=segment.char_end,
            )
        )
    return specs


# ------------------------------------------------------------------------ join


def resolve_row_entity(
    record: NaacDirectoryRecord,
    *,
    aishe_lookup: EntityLookup,
    name_lookup: EntityLookup,
) -> RowJoin:
    """Join one row to exactly one entity: AISHE code first, then exact name.

    ``aishe_lookup`` receives the canonical code and ``name_lookup`` the
    ER-normalised university name; both return candidate entity ids. One
    candidate matches, zero is ``unmatched`` (UNKNOWN), several are
    ``ambiguous`` -- and neither ever picks a winner. No name similarity, no
    near code.
    """
    university = _text(record.university)
    if not university:
        return RowJoin(status="missing_university")
    if record.aishe_code:
        candidates = tuple(sorted({int(value) for value in aishe_lookup(record.aishe_code)}))
        if len(candidates) == 1:
            return RowJoin(
                status="matched_aishe",
                key=record.aishe_code,
                entity_id=candidates[0],
                candidates=candidates,
            )
        return RowJoin(
            status="ambiguous_aishe" if candidates else "unmatched_aishe",
            key=record.aishe_code,
            candidates=candidates,
        )
    normalised = normalise_name(university).text
    if not normalised:
        return RowJoin(status="unmatched_name", key=university)
    candidates = tuple(sorted({int(value) for value in name_lookup(normalised)}))
    if len(candidates) == 1:
        return RowJoin(
            status="matched_name",
            key=normalised,
            entity_id=candidates[0],
            candidates=candidates,
        )
    return RowJoin(
        status="ambiguous_name" if candidates else "unmatched_name",
        key=normalised,
        candidates=candidates,
    )


# --------------------------------------------------------------- legacy binary
# The legacy .xls format is an OLE2 compound document whose "Workbook" stream
# holds BIFF8 records. Only the records a directory sheet uses are read:
# BOUNDSHEET, SST, LABELSST, LABEL, NUMBER, RK, MULRK and FORMULA/STRING.

_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_BIFF_EOF = 0x000A
_BIFF_BOUNDSHEET = 0x0085
_BIFF_SST = 0x00FC
_BIFF_CONTINUE = 0x003C
_BIFF_LABELSST = 0x00FD
_BIFF_LABEL = 0x0204
_BIFF_NUMBER = 0x0203
_BIFF_RK = 0x027E
_BIFF_MULRK = 0x00BD
_BIFF_FORMULA = 0x0006
_BIFF_BOOLERR = 0x0205


def _ole_stream(data: bytes, name: str) -> bytes | None:
    """Extract one stream from an OLE2 compound document (stdlib only)."""
    if len(data) < 512 or not data.startswith(_OLE_MAGIC):
        return None
    sector_shift = struct.unpack_from("<H", data, 30)[0]
    sector_size = 1 << sector_shift
    mini_shift = struct.unpack_from("<H", data, 32)[0]
    mini_size = 1 << mini_shift
    fat_count = struct.unpack_from("<I", data, 44)[0]
    dir_start = struct.unpack_from("<I", data, 48)[0]
    mini_cutoff = struct.unpack_from("<I", data, 56)[0]
    mini_fat_start = struct.unpack_from("<I", data, 60)[0]
    difat_start = struct.unpack_from("<I", data, 68)[0]

    def sector(number: int) -> bytes:
        start = (number + 1) * sector_size
        return data[start : start + sector_size]

    # Build the FAT: the header's DIFAT array plus the DIFAT sector chain.
    fat_sectors = list(struct.unpack_from("<109I", data, 76))[:fat_count]
    current = difat_start
    seen: set[int] = set()
    while current not in (0xFFFFFFFE, 0xFFFFFFFF) and current not in seen:
        seen.add(current)
        values = struct.unpack(f"<{sector_size // 4}I", sector(current))
        fat_sectors.extend(values[:-1])
        current = values[-1]
    fat: list[int] = []
    for number in fat_sectors[:fat_count]:
        fat.extend(struct.unpack(f"<{sector_size // 4}I", sector(number)))

    def chain(start: int) -> list[int]:
        result: list[int] = []
        current = start
        while current not in (0xFFFFFFFE, 0xFFFFFFFF) and current not in result:
            result.append(current)
            if current >= len(fat):
                break
            current = fat[current]
        return result

    def stream_bytes(start: int, size: int) -> bytes:
        return b"".join(sector(number) for number in chain(start))[:size]

    directory = b"".join(sector(number) for number in chain(dir_start))
    entries: list[tuple[str, int, int, int]] = []
    for offset in range(0, len(directory) - 127, 128):
        entry = directory[offset : offset + 128]
        name_length = struct.unpack_from("<H", entry, 64)[0]
        if not 2 <= name_length <= 64:
            continue
        entry_name = entry[: name_length - 2].decode("utf-16-le", "replace")
        entries.append(
            (
                entry_name,
                entry[66],
                struct.unpack_from("<I", entry, 116)[0],
                struct.unpack_from("<I", entry, 120)[0],
            )
        )
    root = next((item for item in entries if item[1] == 5), None)
    target = next((item for item in entries if item[0] == name and item[1] == 2), None)
    if target is None:
        return None
    _, _, start, size = target
    if size >= mini_cutoff or root is None:
        return stream_bytes(start, size)
    # Small streams live in the root entry's mini stream, chained by the mini FAT.
    mini_fat: list[int] = []
    for number in chain(mini_fat_start):
        mini_fat.extend(struct.unpack(f"<{sector_size // 4}I", sector(number)))
    mini_stream = stream_bytes(root[2], root[3])
    chunks: list[bytes] = []
    seen_mini: set[int] = set()
    current = start
    while current not in (0xFFFFFFFE, 0xFFFFFFFF) and current not in seen_mini:
        seen_mini.add(current)
        begin = current * mini_size
        chunks.append(mini_stream[begin : begin + mini_size])
        if current >= len(mini_fat):
            break
        current = mini_fat[current]
    return b"".join(chunks)[:size]


def _unicode_string(data: bytes, offset: int, *, length_bytes: int) -> tuple[str, int]:
    """Read a BIFF8 unicode string (optionally high-byte, rich/ext runs)."""
    if length_bytes == 2:
        count = struct.unpack_from("<H", data, offset)[0]
        offset += 2
    else:
        count = data[offset]
        offset += 1
    flags = data[offset]
    offset += 1
    high_byte = bool(flags & 0x01)
    rich = bool(flags & 0x08)
    extended = bool(flags & 0x04)
    runs = struct.unpack_from("<H", data, offset)[0] if rich else 0
    if rich:
        offset += 2
    ext_size = struct.unpack_from("<I", data, offset)[0] if extended else 0
    if extended:
        offset += 4
    byte_length = count * 2 if high_byte else count
    raw = data[offset : offset + byte_length]
    text = raw.decode("utf-16-le" if high_byte else "latin-1", "replace")
    offset += byte_length
    offset += runs * 4 + ext_size
    return text, offset


def _sst_buffers(records: Sequence[tuple[int, bytes]]) -> list[bytes]:
    """The SST record payload plus the CONTINUE payloads that extend it."""
    buffers: list[bytes] = []
    for record, payload in records:
        if record == _BIFF_SST:
            buffers = [payload]
        elif record == _BIFF_CONTINUE and buffers:
            buffers.append(payload)
        elif buffers:
            break
    return buffers


class _SstCursor:
    """Sequential reader over the SST record and its CONTINUE records.

    Plain fields (counts, rich runs, extended data) continue raw across a record
    boundary; character data of a split string is the one thing that restarts
    with an option byte, because its high-byte flag may change mid-string.
    """

    def __init__(self, buffers: Sequence[bytes]) -> None:
        self.buffers = buffers
        self.index = 0
        self.offset = 8  # total + unique counts

    def _skip_empty(self) -> None:
        while self.index < len(self.buffers) and self.offset >= len(self.buffers[self.index]):
            self.index += 1
            self.offset = 0

    def read(self, size: int) -> bytes:
        out = bytearray()
        while size:
            self._skip_empty()
            if self.index >= len(self.buffers):
                break
            data = self.buffers[self.index]
            take = min(size, len(data) - self.offset)
            out += data[self.offset : self.offset + take]
            self.offset += take
            size -= take
        return bytes(out)

    def read_u16(self) -> int:
        raw = self.read(2)
        return struct.unpack("<H", raw)[0] if len(raw) == 2 else 0

    def read_u32(self) -> int:
        raw = self.read(4)
        return struct.unpack("<I", raw)[0] if len(raw) == 4 else 0

    def read_chars(self, count: int, high_byte: bool) -> str:
        pieces: list[str] = []
        remaining = count
        while remaining:
            if self.index >= len(self.buffers):
                break
            if self.offset >= len(self.buffers[self.index]):
                self.index += 1
                if self.index >= len(self.buffers):
                    break
                self.offset = 0
                high_byte = bool(self.buffers[self.index][0] & 0x01)
                self.offset = 1
            data = self.buffers[self.index]
            width = 2 if high_byte else 1
            take = min(remaining, (len(data) - self.offset) // width)
            if take <= 0:
                self.index += 1
                if self.index >= len(self.buffers):
                    break
                self.offset = 0
                high_byte = bool(self.buffers[self.index][0] & 0x01)
                self.offset = 1
                continue
            raw = data[self.offset : self.offset + take * width]
            pieces.append(raw.decode("utf-16-le" if high_byte else "latin-1", "replace"))
            self.offset += take * width
            remaining -= take
        return "".join(pieces)


def _sst_strings(records: Sequence[tuple[int, bytes]]) -> list[str]:
    """Decode the shared string table across CONTINUE record boundaries."""
    buffers = _sst_buffers(records)
    if not buffers:
        return []
    unique = struct.unpack_from("<I", buffers[0], 4)[0]
    cursor = _SstCursor(buffers)
    strings: list[str] = []
    for _ in range(unique):
        count = cursor.read_u16()
        flags = cursor.read(1)
        if not flags:
            break
        high_byte = bool(flags[0] & 0x01)
        runs = cursor.read_u16() if flags[0] & 0x08 else 0
        ext_size = cursor.read_u32() if flags[0] & 0x04 else 0
        strings.append(cursor.read_chars(count, high_byte))
        cursor.read(runs * 4 + ext_size)
    return strings


def _rk_value(raw: int) -> float:
    """Decode a BIFF RK number (30-bit int or truncated double, /100 flag)."""
    if raw & 0x02:
        value = float((raw >> 2) - 0x40000000 if raw & 0x80000000 else raw >> 2)
    else:
        value = struct.unpack("<d", struct.pack("<Q", (raw & 0xFFFFFFFC) << 32))[0]
    return value / 100 if raw & 0x01 else value


def _parse_xls(data: bytes, *, field_map: NaacDirectoryFieldMap) -> NaacDirectoryParse:
    workbook = _ole_stream(data, "Workbook") or _ole_stream(data, "Book")
    if workbook is None:
        raise NaacDirectoryError("xls payload has no Workbook stream")
    records: list[tuple[int, bytes]] = []
    offset = 0
    while offset + 4 <= len(workbook):
        record_id, length = struct.unpack_from("<HH", workbook, offset)
        payload = workbook[offset + 4 : offset + 4 + length]
        records.append((record_id, payload))
        offset += 4 + length
    shared = _sst_strings(records)
    sheets: list[tuple[str, int]] = []
    for record, payload in records:
        if record == _BIFF_BOUNDSHEET and len(payload) >= 8:
            position = struct.unpack_from("<I", payload, 0)[0]
            name, _ = _unicode_string(payload, 6, length_bytes=1)
            sheets.append((name, position))
    if not sheets:
        raise NaacDirectoryError("xls workbook has no boundsheets")
    parsed: list[NaacDirectoryRecord] = []
    dropped: list[dict[str, Any]] = []
    for sheet_name, position in sheets:
        rows: dict[int, dict[int, Any]] = {}
        offset = position
        while offset + 4 <= len(workbook):
            record_id, length = struct.unpack_from("<HH", workbook, offset)
            payload = workbook[offset + 4 : offset + 4 + length]
            offset += 4 + length
            if record_id == _BIFF_EOF:
                break
            if record_id == _BIFF_LABELSST and len(payload) >= 10:
                row, column = struct.unpack_from("<HH", payload, 0)
                index = struct.unpack_from("<I", payload, 6)[0]
                if 0 <= index < len(shared):
                    rows.setdefault(row, {})[column] = shared[index]
            elif record_id == _BIFF_LABEL and len(payload) >= 8:
                row, column = struct.unpack_from("<HH", payload, 0)
                text, _ = _unicode_string(payload, 6, length_bytes=2)
                rows.setdefault(row, {})[column] = text
            elif record_id == _BIFF_NUMBER and len(payload) >= 14:
                row, column = struct.unpack_from("<HH", payload, 0)
                value = struct.unpack_from("<d", payload, 6)[0]
                rows.setdefault(row, {})[column] = value
            elif record_id == _BIFF_RK and len(payload) >= 10:
                row, column = struct.unpack_from("<HH", payload, 0)
                raw = struct.unpack_from("<I", payload, 6)[0]
                rows.setdefault(row, {})[column] = _rk_value(raw)
            elif record_id == _BIFF_MULRK and len(payload) >= 6:
                row = struct.unpack_from("<H", payload, 0)[0]
                first = struct.unpack_from("<H", payload, 2)[0]
                count = (len(payload) - 6) // 6
                for index in range(count):
                    raw = struct.unpack_from("<I", payload, 4 + index * 6 + 2)[0]
                    rows.setdefault(row, {})[first + index] = _rk_value(raw)
            elif record_id == _BIFF_FORMULA and len(payload) >= 14:
                row, column = struct.unpack_from("<HH", payload, 0)
                # A cached numeric result; a string/bool/error result starts
                # with the 0xFFFF marker and is left to the STRING record we do
                # not read (documented residual, never silently misread).
                if payload[6:8] != b"\xff\xff":
                    rows.setdefault(row, {})[column] = struct.unpack_from("<d", payload, 6)[0]
            elif record_id == _BIFF_BOOLERR and len(payload) >= 8:
                row, column = struct.unpack_from("<HH", payload, 0)
                rows.setdefault(row, {})[column] = bool(payload[6])
        table = [
            (index + 1, [cells.get(column) for column in range(max(cells) + 1)])
            for index, cells in sorted(rows.items())
            if cells
        ]
        if not table:
            continue
        parsed.extend(
            _records_from_rows(table, sheet=sheet_name, field_map=field_map, drop=dropped)
        )
    return NaacDirectoryParse(records=tuple(parsed), dropped=tuple(dropped))


__all__ = [
    "DEFAULT_FIELD_ALIASES",
    "DEFAULT_PREDICATES",
    "FIELD_LABELS",
    "FIELD_UNITS",
    "DirectoryClaim",
    "EntityLookup",
    "JoinStatus",
    "NaacDirectoryConfig",
    "NaacDirectoryError",
    "NaacDirectoryFieldMap",
    "NaacDirectoryParse",
    "NaacDirectoryRecord",
    "RenderedRow",
    "RowJoin",
    "RowSegment",
    "claim_specs",
    "normalise_date",
    "parse_naac_directory",
    "render_records",
    "resolve_row_entity",
]
