"""Parse an inventory payload into institution records (pure, offline).

The UGC ``Getuniversity_details`` XHR is a JSON object with a ``List`` member
(one object per university). AISHE/other inventories publish workbooks or JSON
with different keys. The shape is not hardcoded: each registry source declares
its field map under ``params.inventory``::

    params:
      inventory:
        country: IN
        fields:
          name: uni_name
          state: state
        # optional
          type: uni_type
          website: url
          status: status
        keep_statuses: ["2(f) & 12B"]

Parsing is defensive: a row without a name is dropped (never invented), values
are whitespace-collapsed, and the payload's own error shell is rejected loudly.
No PII is read: the field map can only name whitelisted columns.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from fmd.discover.base import DocumentRef, params_from_source
from fmd.er.normalise import normalise_name


class InventoryPayloadError(ValueError):
    """The payload is not an inventory document (HTML shell, bad JSON, no rows)."""


@dataclass(frozen=True)
class InventoryFieldMap:
    """Registry-declared mapping from a payload row to an inventory record."""

    name: str
    state: str | None = None
    institution_type: str | None = None
    website: str | None = None
    status: str | None = None
    aishe_code: str | None = None
    list_key: str | None = None
    country: str | None = None
    keep_statuses: tuple[str, ...] = ()

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> InventoryFieldMap:
        fields = params.get("fields") or {}
        if not isinstance(fields, Mapping) or not fields.get("name"):
            raise InventoryPayloadError(
                "params.inventory.fields.name is required; the ingester never guesses "
                "which column holds the institution name"
            )
        return cls(
            name=str(fields["name"]),
            state=_opt(fields.get("state")),
            institution_type=_opt(fields.get("type")),
            website=_opt(fields.get("website")),
            status=_opt(fields.get("status")),
            aishe_code=_opt(fields.get("aishe_code")),
            list_key=_opt(params.get("list_key")),
            country=_opt(params.get("country")),
            keep_statuses=tuple(str(value) for value in (params.get("keep_statuses") or ())),
        )

    @classmethod
    def from_source(cls, source: object) -> InventoryFieldMap:
        params = params_from_source(source)
        block = params.get("inventory")
        if not isinstance(block, Mapping):
            raise InventoryPayloadError(
                f"{getattr(source, 'id', 'source')} declares no params.inventory field map"
            )
        return cls.from_params(block)


@dataclass(frozen=True)
class JsonMember:
    """One ``"field": value`` member located in a payload, with its owner row."""

    key_start: int
    value_end: int
    value: Any
    row: Mapping[str, Any] | None


@dataclass(frozen=True)
class JsonRowIndex:
    """Position-aware view of a JSON payload: exact member spans inside a row.

    ``json.loads`` returns values, not offsets, and the raw text is not the
    decoded value: a payload may escape characters (``\\u0026`` for ``&``) or
    carry whitespace the ingester collapses (``"A.K.S. University "`` becomes
    ``A.K.S. University``). A claim must quote the exact fragment it came from
    (invariant 3), so this index keeps the object spans and finds the member
    inside the object that owns the row, never the first look-alike elsewhere.
    """

    text: str
    objects: tuple[tuple[int, int], ...]
    #: Per field-name scan cache: the text is scanned once per field, not once
    #: per record (a 1,304-row UGC payload is otherwise scanned 1,304 times).
    _members: dict[str, tuple[JsonMember, ...]] = field(
        default_factory=dict, compare=False, repr=False
    )

    @classmethod
    def build(cls, text: str) -> JsonRowIndex:
        """One string-aware pass over the text records every object span."""
        spans: list[tuple[int, int]] = []
        stack: list[int] = []
        in_string = False
        escaped = False
        for position, char in enumerate(text):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                stack.append(position)
            elif char == "}" and stack:
                spans.append((stack.pop(), position + 1))
        spans.sort()
        return cls(text=text, objects=tuple(spans))

    def enclosing_object(self, position: int) -> tuple[int, int] | None:
        """The innermost object span containing ``position``, or ``None``."""
        low, high = 0, len(self.objects)
        while low < high:
            middle = (low + high) // 2
            if self.objects[middle][0] < position:
                low = middle + 1
            else:
                high = middle
        candidate = low - 1
        while candidate >= 0:
            start, end = self.objects[candidate]
            if start < position < end:
                return start, end
            candidate -= 1
        return None

    def members(self, value_field: str) -> tuple[JsonMember, ...]:
        """Every member named ``value_field``, decoded, with its owning row."""
        cached = self._members.get(value_field)
        if cached is not None:
            return cached
        pattern = re.compile(r'"' + re.escape(value_field) + r'"\s*:\s*')
        decoder = json.JSONDecoder()
        found: list[JsonMember] = []
        for match in pattern.finditer(self.text):
            try:
                decoded, end = decoder.raw_decode(self.text, match.end())
            except json.JSONDecodeError:
                continue
            row: Mapping[str, Any] | None = None
            bounds = self.enclosing_object(match.start())
            if bounds is not None:
                try:
                    parsed = json.loads(self.text[bounds[0] : bounds[1]])
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, Mapping):
                    row = parsed
            found.append(JsonMember(key_start=match.start(), value_end=end, value=decoded, row=row))
        cached = tuple(found)
        self._members[value_field] = cached
        return cached

    def row_member_span(
        self,
        *,
        name_field: str,
        name: str,
        value_field: str,
        value: str,
    ) -> tuple[str, int, int] | None:
        """The exact ``value_field: value`` fragment of the row named ``name``.

        The row is identified by decoding the enclosing object, so the anchor
        survives escapes and collapsed whitespace. A value that occurs once in
        the whole payload is still returned when no row can be located; a value
        that occurs several times without a matching row is refused rather than
        attributed to the first occurrence.
        """
        wanted_name = _collapse(name)
        wanted_value = _collapse(value)
        matching = [
            member
            for member in self.members(value_field)
            if _collapse(member.value) == wanted_value
        ]
        for member in matching:
            if member.row is None:
                continue
            if _collapse(member.row.get(name_field)) == wanted_name:
                return (
                    self.text[member.key_start : member.value_end],
                    member.key_start,
                    member.value_end,
                )
        if len(matching) == 1:
            member = matching[0]
            return (
                self.text[member.key_start : member.value_end],
                member.key_start,
                member.value_end,
            )
        return None


def _collapse(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


#: Entity kind a source's rows denote, keyed by the registry source ``kind``.
#: A clinical directory (NABH) lists hospitals and clinics, not degree-granting
#: institutions: ``hospital`` keeps them out of institution alias/ER resolution
#: while the clinical evidence stays usable. Every other inventory source (UGC,
#: AISHE, NAAC, affiliated-college lists) names institutions.
ENTITY_KIND_BY_SOURCE_KIND = {"clinical": "hospital"}

#: Kind used when the source declares nothing more specific.
DEFAULT_ENTITY_KIND = "institution"


def entity_kind_for_source(source: object | None) -> str:
    """The ``entities.kind`` an inventory source's rows create.

    The registry declaration is the only input: a source's ``kind`` says what
    it inventories (``clinical`` -> hospital), never the row's name. A hospital
    therefore cannot be promoted into an institution by looking like one, and
    an institution source keeps creating institutions.
    """
    source_kind = str(getattr(source, "kind", "") or "")
    return ENTITY_KIND_BY_SOURCE_KIND.get(source_kind, DEFAULT_ENTITY_KIND)


def inventory_not_applicable(source: object) -> str | None:
    """The declared reason this source's inventory documents carry no rows.

    Some sources park non-institution documents in the inventory role on
    purpose (regulator notices, curricula): the planner then marks them
    ``not_applicable`` instead of abstaining on a family they can never
    satisfy. Such a source declares ``params.inventory.not_applicable`` with
    the reason; the ingest stage records it instead of pretending a field map
    exists. A source that later publishes a real inventory removes the
    declaration and adds a field map.
    """
    params = params_from_source(source)
    block = params.get("inventory")
    if isinstance(block, Mapping):
        reason = block.get("not_applicable")
        if reason:
            return str(reason)
    return None


@dataclass(frozen=True)
class InventoryRecord:
    """One institution named by an inventory payload."""

    name: str
    state: str | None = None
    institution_type: str | None = None
    website: str | None = None
    status: str | None = None
    country: str | None = None
    #: AISHE code (migration 0016): the join key shared with AISHE reports and
    #: NAAC results PDFs. Absent means unknown, never guessed.
    aishe_code: str | None = None

    @property
    def normalised_name(self) -> str:
        return normalise_name(self.name).text

    @property
    def acronyms(self) -> tuple[str, ...]:
        """Aliases the name itself derives (``King George's Medical University`` → ``kgmu``)."""
        canonical = normalise_name(self.name)
        return tuple(
            acronym
            for acronym in canonical.acronyms
            if acronym and acronym.casefold() != canonical.text.replace(" ", "")
        )

    @property
    def domain(self) -> str | None:
        return domain_from_website(self.website)


def _opt(value: Any) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def _string(value: Any) -> str:
    return " ".join(str(value or "").split())


def parse_inventory(text: str, *, field_map: InventoryFieldMap) -> list[dict[str, Any]]:
    """Return the raw row dicts from a JSON inventory payload.

    Rejects the UGC-style 200 HTML error shell: a shell is not an empty
    inventory, and treating it as one is how a run reports success while
    learning nothing.
    """
    stripped = text.lstrip()
    if stripped.startswith("<"):
        raise InventoryPayloadError("payload is HTML, not an inventory document")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        if "<html" in text.lower() or "<!doctype" in text.lower():
            raise InventoryPayloadError("payload is an HTML error shell") from exc
        raise InventoryPayloadError(f"payload is not valid JSON: {exc}") from exc

    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, Mapping):
        key = field_map.list_key
        if key is None:
            # No guessed row list (CR-52): an undeclared list_key in a mapping
            # payload is reported loudly instead of silently taking the first
            # list-valued key, which may be metadata rather than the rows.
            raise InventoryPayloadError(
                "payload is a mapping with no declared list_key; declare params.inventory.list_key"
            )
        rows = payload.get(key) if key else None
        if rows is None:
            raise InventoryPayloadError(
                "payload has no row list; declare params.inventory.list_key"
            )
    else:
        raise InventoryPayloadError("payload is not a JSON object or list")
    return [row for row in rows if isinstance(row, Mapping)]


def records_from_payload(
    text: str, *, field_map: InventoryFieldMap
) -> tuple[list[InventoryRecord], list[dict[str, Any]]]:
    """Parse rows into records, returning ``(kept, dropped)`` with a reason each."""
    kept: list[InventoryRecord] = []
    dropped: list[dict[str, Any]] = []
    for raw in parse_inventory(text, field_map=field_map):
        name = _string(raw.get(field_map.name))
        if not name:
            dropped.append({"reason": "missing_name", "row": dict(raw)})
            continue
        status = _string(raw.get(field_map.status)) if field_map.status else None
        if field_map.keep_statuses and (status or "") not in field_map.keep_statuses:
            dropped.append({"reason": "status_filtered", "name": name, "status": status})
            continue
        kept.append(
            InventoryRecord(
                name=name,
                state=_opt(raw.get(field_map.state)) if field_map.state else None,
                institution_type=(
                    _opt(raw.get(field_map.institution_type))
                    if field_map.institution_type
                    else None
                ),
                website=_opt(raw.get(field_map.website)) if field_map.website else None,
                status=status,
                country=field_map.country,
                aishe_code=(_opt(raw.get(field_map.aishe_code)) if field_map.aishe_code else None),
            )
        )
    return kept, dropped


_EXPLICIT_SCHEME = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):")


def _http_value(value: str) -> str | None:
    """Return an http(s) URL string, or ``None`` for mailto/tel/javascript/..."""
    candidate = str(value).strip()
    if not candidate:
        return None
    match = _EXPLICIT_SCHEME.match(candidate)
    if match:
        if match.group(1).lower() not in {"http", "https"}:
            return None
        return candidate
    return f"https://{candidate.lstrip('/')}"


def domain_from_website(value: str | None) -> str | None:
    """Registrable host from an inventory website field, or ``None``.

    The UGC payload mixes bare hosts (``www.example.ac.in``), schemes and
    trailing paths. We keep only an http(s) host; a mailto or javascript value is
    not a website and must not become a crawl seed.
    """
    if not value:
        return None
    candidate = _http_value(str(value))
    if candidate is None:
        return None
    host = (urlsplit(candidate).hostname or "").lower().strip(".")
    if not host or "." not in host:
        return None
    return host


def seed_url(value: str | None) -> str | None:
    if not value:
        return None
    candidate = _http_value(str(value))
    if candidate is None:
        return None
    parts = urlsplit(candidate)
    if not parts.hostname:
        return None
    return f"{parts.scheme}://{parts.netloc}/"


def document_refs(records: Iterable[InventoryRecord], *, source_id: str) -> list[DocumentRef]:
    """Website roots as crawl leads (never evidence; ``is_lead`` stays True)."""
    refs: list[DocumentRef] = []
    for record in records:
        url = seed_url(record.website)
        if url is None:
            continue
        refs.append(DocumentRef(url=url, source_id=source_id, metadata={"inventory": record.name}))
    return refs


__all__ = [
    "DEFAULT_ENTITY_KIND",
    "ENTITY_KIND_BY_SOURCE_KIND",
    "InventoryFieldMap",
    "InventoryPayloadError",
    "InventoryRecord",
    "JsonMember",
    "JsonRowIndex",
    "document_refs",
    "domain_from_website",
    "entity_kind_for_source",
    "inventory_not_applicable",
    "parse_inventory",
    "records_from_payload",
    "seed_url",
]
