"""Inventory parsing, targeting and idempotent ingest (offline, no DB, no network)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_orchestrate_support import MemoryDocuments, MemoryEntities, MemorySnapshots

from fmd.db.repositories import (
    AliasCreate,
    DocumentUpsert,
    EntityCreate,
    EntityRecord,
    SnapshotCreate,
)
from fmd.ingest import (
    InventoryFieldMap,
    TargetWeights,
    domain_from_website,
    priority_for,
    records_from_payload,
    select_targets,
)
from fmd.ingest.colleges import college_records_from_html, per_domain_state
from fmd.ingest.inventory import InventoryPayloadError, JsonRowIndex, entity_kind_for_source
from fmd.orchestrate.ingest import DEDUPE_ALIAS_EXTRACTOR, InventoryStage
from fmd.orchestrate.ledger import RunSummary, utcnow

FIXTURES = Path(__file__).parent / "fixtures" / "ingest"
UGC_PAYLOAD = (FIXTURES / "ugc_university_details.json").read_text(encoding="utf-8")
ESCAPED_UGC_PAYLOAD = (FIXTURES / "ugc_university_details_escaped.json").read_text(encoding="utf-8")
NABH_PAYLOAD = (FIXTURES / "nabh_hospitals.json").read_text(encoding="utf-8")
TNMGRMU_NAV = (FIXTURES / "tnmgrmu_academics_nav.html").read_text(encoding="utf-8")

FIELD_MAP = InventoryFieldMap.from_params(
    {
        "list_key": "List",
        "country": "IN",
        "fields": {
            "name": "uni_name",
            "state": "state",
            "type": "uni_type",
            "website": "url",
            "status": "status",
        },
    }
)


class FakeSource:
    def __init__(self, source_id: str = "fixture_inventory", adapter: str = "ugc") -> None:
        self.id = source_id
        self.adapter = adapter
        self.enabled = True
        self.params: dict[str, Any] = (
            {
                "inventory": {
                    "list_key": "List",
                    "country": "IN",
                    "fields": {
                        "name": "uni_name",
                        "state": "state",
                        "type": "uni_type",
                        "website": "url",
                        "status": "status",
                    },
                }
            }
            if adapter == "ugc"
            else {}
        )


class TargetSource(FakeSource):
    def __init__(self) -> None:
        super().__init__(source_id="fixture_institution_sites", adapter="institution_site")
        self.params = {
            "targeting": {
                "max_domains_per_run": 2,
                "known_website_bonus": 15,
                "programme_bonus": 40,
                "programme_predicates": ["seats.intake"],
                "type_weights": {"central": 40, "state": 20, "deemed": 30},
            }
        }


class FakeDomain:
    def __init__(self, **fields: Any) -> None:
        self.domain = fields["domain"]
        self.seed_url = fields["seed_url"]
        self.entity_id = fields.get("entity_id")
        self.priority = fields.get("priority", 0)
        self.state = fields.get("state", "pending")
        self.last_crawled_at = fields.get("last_crawled_at")
        self.caps_version = fields.get("caps_version")
        self.institution_type = None


class MemoryDomains:
    def __init__(self) -> None:
        self.rows: dict[str, FakeDomain] = {}
        #: (domain, priority, reason) for every persisted targeting score.
        self.priorities: list[tuple[str, int, str | None]] = []

    def upsert(self, seed) -> FakeDomain:
        existing = self.rows.get(seed.domain)
        if existing is None:
            existing = FakeDomain(
                domain=seed.domain,
                seed_url=seed.seed_url,
                entity_id=seed.entity_id,
                priority=seed.priority,
            )
            self.rows[seed.domain] = existing
        return existing

    def set_priority(self, domain: str, priority: int, *, reason: str | None = None) -> None:
        row = self.rows.get(domain)
        if row is not None:
            row.priority = max(row.priority, priority)
        self.priorities.append((domain, priority, reason))

    def list_candidates(
        self,
        limit: int = 500,
        *,
        recrawl_after_days: float | None = None,
        caps_version: str | None = None,
    ) -> list[FakeDomain]:
        rows = [
            row
            for row in self.rows.values()
            if row.state in {"pending", "queued"}
            or (
                recrawl_after_days is not None
                and row.state == "planned"
                and (row.last_crawled_at is None or row.caps_version != caps_version)
            )
        ]
        return sorted(rows, key=lambda row: (-row.priority, row.domain))[:limit]

    def list_by_state(self, state: str, limit: int = 500) -> list[FakeDomain]:
        return [row for row in self.rows.values() if row.state == state][:limit]

    def mark(
        self,
        domains,
        state: str,
        *,
        reason: str | None = None,
        caps_version: str | None = None,
        admitted: bool = False,
    ) -> int:
        marked = 0
        for domain in domains:
            row = self.rows.get(domain)
            if row is None:
                continue
            row.state = state
            if state == "planned":
                row.caps_version = caps_version
            marked += 1
        return marked

    def mark_seed_urls(self, urls, state: str) -> int:
        wanted = set(urls)
        marked = 0
        for row in self.rows.values():
            if row.seed_url in wanted:
                row.state = state
                marked += 1
        return marked

    def counts_by_state(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.rows.values():
            counts[row.state] = counts.get(row.state, 0) + 1
        return counts


class MemoryAliases:
    def __init__(self) -> None:
        self.rows: list[Any] = []

    def create_if_missing(self, create):
        key = (create.entity_id, create.alias, create.alias_type)
        if any((row.entity_id, row.alias, row.alias_type) == key for row in self.rows):
            return None
        self.rows.append(create)
        return create


class FakeStore:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def get(self, sha256: str) -> bytes:
        return self.objects[sha256]


class FakeRegistry:
    def __init__(self, sources: list[Any]) -> None:
        self.sources = type("Sources", (), {"sources": sources})()

    def by_id(self, source_id: str):
        return next((s for s in self.sources.sources if s.id == source_id), None)


def _seed_document(documents, snapshots, store_objects, *, url: str, source_id: str):
    document = documents.upsert(
        DocumentUpsert(url=url, domain="ugc.example.gov.in", source_id=source_id, role="inventory")
    )
    payload = UGC_PAYLOAD.encode("utf-8")
    digest = __import__("hashlib").sha256(payload).hexdigest()
    store_objects[digest] = payload
    snapshots.create(SnapshotCreate(document_id=document.id, sha256=digest, bytes_path="objects/x"))
    return document


def _stage(objects, documents, snapshots, entities, aliases, domains, source) -> InventoryStage:
    return InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=FakeStore(objects),
        entities=entities,
        aliases=aliases,
        domains=domains,
        sources=[source],
        registry=FakeRegistry([source, TargetSource()]),
    )


# ------------------------------------------------------------------- parsing


def test_payload_yields_records_and_domains() -> None:
    records, dropped = records_from_payload(UGC_PAYLOAD, field_map=FIELD_MAP)

    assert [record.name for record in records] == [
        "Alpha Institute of Medical Sciences",
        "Beta Health University",
        "Gamma Paramedical University",
    ]
    # The nameless row is dropped with a reason, never invented.
    assert [entry["reason"] for entry in dropped] == ["missing_name"]
    assert records[0].state == "Delhi"  # whitespace collapsed
    assert records[0].institution_type == "Central"
    assert records[0].country == "IN"
    assert records[0].domain == "www.alpha-med.example.ac.in"
    assert records[1].domain == "beta-health.example.ac.in"  # bare host + path
    assert records[2].domain is None  # mailto is not a website
    assert records[1].acronyms  # derived acronym aliases exist


def test_nabh_directory_maps_only_the_fields_it_publishes() -> None:
    """The hospital directory has a name; website/state/type are UNKNOWN."""
    field_map = InventoryFieldMap.from_params(
        {"list_key": "mapData", "country": "IN", "fields": {"name": "name"}}
    )
    records, dropped = records_from_payload(NABH_PAYLOAD, field_map=field_map)

    assert dropped == []
    assert [record.name for record in records] == [
        "SGK Hospital & Research Centre",
        "Virat Hospitals",
        "Kare Partners Heart Center",
    ]
    # No column exists for these: they must never be guessed from the address.
    assert all(record.website is None for record in records)
    assert all(record.state is None for record in records)
    assert all(record.institution_type is None for record in records)


def test_entity_kind_comes_from_the_source_declaration(registry) -> None:
    """A clinical directory names hospitals; institution inventories stay institutions."""
    assert entity_kind_for_source(registry.sources.by_id("nabh_hospitals")) == "hospital"
    assert entity_kind_for_source(registry.sources.by_id("ugc_university_list")) == "institution"
    assert entity_kind_for_source(registry.sources.by_id("institution_sites")) == "institution"
    # No source (a bare parsing test) is the institution default, never a guess.
    assert entity_kind_for_source(None) == "institution"


class _KindSource:
    """Registry-shaped source stub carrying the declared ``kind``."""

    def __init__(self, source_id: str, kind: str) -> None:
        self.id = source_id
        self.kind = kind
        self.adapter = "fixture"
        self.enabled = True
        self.params: dict[str, Any] = {}


def test_kind_backfill_reclassifies_only_provenance_bound_entities() -> None:
    """Pre-fix clinical rows become hospitals; name look-alikes stay untouched.

    Provenance is the recorded source binding (here the alias rows' source_id),
    never the name: a hospital-sounding institution with no clinical binding
    and an entity bound to both a clinical and an institution inventory both
    stay ``institution``.
    """
    hospital = EntityRecord(
        id=1,
        kind="institution",
        canonical_name="SGK Hospital & Research Centre",
        normalised_name="sgk hospital research centre",
    )
    lookalike = EntityRecord(
        id=2,
        kind="institution",
        canonical_name="Virat Hospitals",
        normalised_name="virat hospitals",
    )
    both_bound = EntityRecord(
        id=3,
        kind="institution",
        canonical_name="Kare Partners Heart Center",
        normalised_name="kare partners heart center",
    )
    institution_only = EntityRecord(
        id=4,
        kind="institution",
        canonical_name="Alpha Institute of Medical Sciences",
        normalised_name="alpha institute of medical sciences",
    )
    entities = MemoryEntities(rows=[hospital, lookalike, both_bound, institution_only])
    entities.provenance = {
        hospital.id: {"nabh_hospitals"},
        both_bound.id: {"nabh_hospitals", "ugc_university_list"},
        institution_only.id: {"ugc_university_list"},
    }
    aliases = MemoryAliases()
    aliases.create_if_missing(
        AliasCreate(
            entity_id=hospital.id,
            alias="shrc",
            alias_type="acronym",
            source_id="nabh_hospitals",
            confidence=0.8,
        )
    )
    sources = [
        _KindSource("nabh_hospitals", "clinical"),
        _KindSource("ugc_university_list", "inventory"),
    ]
    stage = InventoryStage(
        documents=MemoryDocuments(),
        snapshots=MemorySnapshots(),
        store=FakeStore({}),
        entities=entities,
        aliases=aliases,
        domains=MemoryDomains(),
        sources=sources,
        registry=FakeRegistry(sources),
    )

    first = RunSummary(run_id="kind-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first)

    assert first.counts["entities_reclassified_hospital"] == 1
    assert first.counts["entities_kind_skipped_conflicted"] == 1
    assert first.counts["entities_kind_skipped_duplicate"] == 0
    # The provenance-bound row leaves the institution namespace entirely: the
    # kind-scoped finders (and with them alias/ER resolution) no longer see it
    # as an institution, and its alias row is left in place, not deleted.
    assert entities.find_normalised("institution", "sgk hospital research centre") is None
    reclassified = entities.find_normalised("hospital", "sgk hospital research centre")
    assert reclassified is not None and reclassified.id == hospital.id
    assert [row.alias for row in aliases.rows] == ["shrc"]
    # No clinical provenance (look-alike) and institution-only provenance: untouched.
    assert entities.get(lookalike.id).kind == "institution"
    assert entities.get(both_bound.id).kind == "institution"
    assert entities.get(institution_only.id).kind == "institution"

    second = RunSummary(run_id="kind-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)
    assert second.counts["entities_reclassified_hospital"] == 0
    assert entities.find_normalised("hospital", "sgk hospital research centre") is not None


def test_status_span_survives_escapes_and_collapsed_names() -> None:
    """The raw payload escapes `&` and pads names: the span still resolves."""
    records, _ = records_from_payload(ESCAPED_UGC_PAYLOAD, field_map=FIELD_MAP)
    index = JsonRowIndex.build(ESCAPED_UGC_PAYLOAD)

    starts: list[int] = []
    for record in records:
        span = index.row_member_span(
            name_field="uni_name",
            name=record.name,
            value_field="status",
            value=record.status,
        )
        assert span is not None, record.name
        quote, start, end = span
        assert ESCAPED_UGC_PAYLOAD[start:end] == quote
        bounds = index.enclosing_object(start)
        assert bounds is not None
        row = json.loads(ESCAPED_UGC_PAYLOAD[bounds[0] : bounds[1]])
        assert " ".join(str(row["uni_name"]).split()) == record.name
        starts.append(start)
    # Each row owns its own span; no two claims point at the same fragment.
    assert len(set(starts)) == len(starts)
    first = index.row_member_span(
        name_field="uni_name",
        name="Delta Institute of Allied Health Sciences",
        value_field="status",
        value="2(f) & 12B",
    )
    assert first is not None and "\\u0026" in first[0]  # verbatim raw fragment


def test_status_span_refuses_an_ambiguous_value_without_its_row() -> None:
    index = JsonRowIndex.build(ESCAPED_UGC_PAYLOAD)
    # Two rows print this status: without a matching row name it is refused,
    # never attributed to the first occurrence.
    assert (
        index.row_member_span(
            name_field="uni_name",
            name="No Such College",
            value_field="status",
            value="2(f) & 12B",
        )
        is None
    )


def test_html_error_shell_is_not_an_empty_inventory() -> None:
    with pytest.raises(InventoryPayloadError):
        records_from_payload("<html><body>Not found</body></html>", field_map=FIELD_MAP)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("http://www.example.ac.in", "www.example.ac.in"),
        ("example.ac.in/some/page", "example.ac.in"),
        ("mailto:registrar@example.ac.in", None),
        ("javascript:void(0)", None),
        ("not-a-host", None),
    ],
)
def test_domain_from_website(value, expected) -> None:
    assert domain_from_website(value) == expected


# ----------------------------------------------------------------- targeting


class _Target:
    def __init__(
        self,
        domain,
        priority=0,
        institution_type=None,
        seed_url=None,
        has_programme=False,
        names=(),
    ):
        self.domain = domain
        self.seed_url = seed_url or f"https://{domain}/"
        self.priority = priority
        self.institution_type = institution_type
        self.has_programme = has_programme
        self.names = tuple(names)


def test_targeting_prefers_type_and_known_website_then_caps() -> None:
    weights = TargetWeights.from_params(
        {
            "targeting": {
                "max_domains_per_run": 2,
                "known_website_bonus": 15,
                "type_weights": {"central": 40, "state": 20},
            }
        }
    )
    rows = [
        _Target("state.example.ac.in", institution_type="State"),
        _Target("central.example.ac.in", institution_type="Central"),
        _Target("private.example.ac.in", institution_type="Private"),
    ]

    chosen = select_targets(rows, weights=weights)

    assert [row.domain for row in chosen] == ["central.example.ac.in", "state.example.ac.in"]
    central = priority_for(institution_type="Central", has_website=True, weights=weights)
    assert central.priority == 55


# ------------------------------------------------------------ idempotent ingest


def test_ingest_is_idempotent_and_emits_bounded_domains() -> None:
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    aliases = MemoryAliases()
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = FakeSource()
    _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1",
        source_id=source.id,
    )
    stage = _stage(objects, documents, snapshots, entities, aliases, domains, source)

    first = RunSummary(run_id="run-1", stage="ingest", started_at=utcnow())
    selected = stage.run(summary=first)

    assert first.counts["inventory_documents"] == 1
    assert first.counts["records"] == 3
    assert first.counts["entities_created"] == 3
    assert first.counts["domains_discovered"] == 2  # mailto row yields no domain
    assert len(entities.rows) == 3
    assert len(aliases.rows) >= 1
    # max_domains_per_run=2 from the institution_sites targeting block.
    assert len(selected) == 2
    assert all(row.state == "queued" for row in domains.rows.values())
    assert first.counts["domains_queued"] == 2

    alias_count = len(aliases.rows)
    second = RunSummary(run_id="run-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)

    # The marker proves this exact snapshot was fully ingested: the second run
    # reads nothing, matches nothing and writes nothing.
    assert second.counts["skipped_already_ingested"] == 1
    # The run visited the document (offered work) and settled it with a
    # recorded outcome: the real-work gate reads this as a drained inventory.
    assert second.counts["inventory_considered"] == 1
    assert second.counts["inventory_documents"] == 0
    assert second.counts.get("records", 0) == 0
    assert second.counts.get("entities_matched", 0) == 0
    assert len(entities.rows) == 3
    assert len(aliases.rows) == alias_count  # no duplicate aliases written
    assert len(domains.rows) == 2


def test_ingest_reingests_when_the_snapshot_changes() -> None:
    """A new snapshot sha invalidates the marker: changed bytes are read again."""
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    aliases = MemoryAliases()
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = FakeSource()
    document = _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1",
        source_id=source.id,
    )
    stage = _stage(objects, documents, snapshots, entities, aliases, domains, source)
    stage.run(summary=RunSummary(run_id="run-1", stage="ingest", started_at=utcnow()))

    # Same records, different bytes: whitespace is enough to change the sha.
    changed = (UGC_PAYLOAD + "\n").encode("utf-8")
    digest = hashlib.sha256(changed).hexdigest()
    objects[digest] = changed
    snapshots.create(SnapshotCreate(document_id=document.id, sha256=digest, bytes_path="objects/y"))

    second = RunSummary(run_id="run-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)

    assert second.counts.get("skipped_already_ingested", 0) == 0
    assert second.counts["inventory_documents"] == 1
    assert second.counts["entities_matched"] == 3
    mark = documents.get_ingest_mark(document.id, extractor="fmd.ingest.inventory")
    assert mark is not None and mark.snapshot_sha256 == digest


def test_ingest_reingests_when_the_extractor_version_changes(monkeypatch) -> None:
    """A new parser version invalidates the marker even for the same bytes."""
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    aliases = MemoryAliases()
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = FakeSource()
    _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1",
        source_id=source.id,
    )
    stage = _stage(objects, documents, snapshots, entities, aliases, domains, source)
    stage.run(summary=RunSummary(run_id="run-1", stage="ingest", started_at=utcnow()))

    monkeypatch.setattr("fmd.orchestrate.ingest.INVENTORY_EXTRACTOR_VERSION", "2.0.0")
    second = RunSummary(run_id="run-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)

    assert second.counts.get("skipped_already_ingested", 0) == 0
    assert second.counts["inventory_documents"] == 1
    assert second.counts["entities_matched"] == 3


# --------------------------------------------------- dedupe aliases and budget


def _seed_alias(documents, canonical_id: int, *, source_id: str, suffix: str = "mirror"):
    return documents.upsert(
        DocumentUpsert(
            url=f"https://www.ugc.gov.in/universitydetails/{suffix}",
            domain="ugc.example.gov.in",
            source_id=source_id,
            role="inventory",
            dedupe_mode="simhash",
            dedupe_basis="extracted_text",
            dedupe_compared_document_id=canonical_id,
        )
    )


def test_dedupe_alias_without_a_snapshot_does_not_starve_the_next_document() -> None:
    """A dropped duplicate owns no bytes: it must never refill the work budget."""
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    aliases = MemoryAliases()
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = FakeSource()
    canonical = _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1",
        source_id=source.id,
    )
    alias = _seed_alias(documents, canonical.id, source_id=source.id)
    later = _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=2",
        source_id=source.id,
    )
    stage = _stage(objects, documents, snapshots, entities, aliases, domains, source)

    first = RunSummary(run_id="run-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first, limit=1)
    assert first.counts["inventory_documents"] == 1  # the canonical

    second = RunSummary(run_id="run-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second, limit=1)

    # The alias is settled without work, so the one budget slot goes to `later`.
    assert second.counts["skipped_dedupe_alias"] == 1
    assert second.counts["inventory_documents"] == 1
    assert second.counts["inventory_documents_scanned"] == 3
    assert second.counts["records"] == 3
    assert documents.get_ingest_mark(later.id, extractor="fmd.ingest.inventory") is not None
    assert documents.get_ingest_mark(alias.id, extractor="fmd.ingest.inventory") is None


def test_dedupe_alias_marker_is_terminal_and_idempotent() -> None:
    """The alias is marked once against the canonical snapshot, then reused."""
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    aliases = MemoryAliases()
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = FakeSource()
    canonical = _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1",
        source_id=source.id,
    )
    alias = _seed_alias(documents, canonical.id, source_id=source.id)
    stage = _stage(objects, documents, snapshots, entities, aliases, domains, source)
    canonical_snapshot = snapshots.latest_for_document(canonical.id)

    first = RunSummary(run_id="run-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first)

    mark = documents.get_ingest_mark(alias.id, extractor=DEDUPE_ALIAS_EXTRACTOR)
    assert mark is not None
    assert mark.snapshot_sha256 == canonical_snapshot.sha256
    assert first.counts["skipped_dedupe_alias"] == 1
    outcome = next(
        row
        for row in first.outcomes
        if row.get("document_id") == alias.id and row.get("outcome") == "not_applicable"
    )
    assert outcome["reason"] == "dedupe_alias"
    assert outcome["canonical_document_id"] == canonical.id

    second = RunSummary(run_id="run-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)

    # Same marker object: the terminal row is read, not rewritten.
    assert documents.get_ingest_mark(alias.id, extractor=DEDUPE_ALIAS_EXTRACTOR) is mark
    assert second.counts["skipped_dedupe_alias"] == 1
    assert second.counts["inventory_documents"] == 0


def test_missing_snapshot_documents_do_not_starve_the_queue() -> None:
    """Retryable skips (no bytes yet) spend no budget; nothing is marked done."""
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    aliases = MemoryAliases()
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = FakeSource()
    missing = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/missing",
            domain="ugc.example.gov.in",
            source_id=source.id,
            role="inventory",
        )
    )
    canonical = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/canonical-missing",
            domain="ugc.example.gov.in",
            source_id=source.id,
            role="inventory",
        )
    )
    alias = _seed_alias(documents, canonical.id, source_id=source.id)
    later = _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=2",
        source_id=source.id,
    )
    stage = _stage(objects, documents, snapshots, entities, aliases, domains, source)

    summary = RunSummary(run_id="run-missing", stage="ingest", started_at=utcnow())
    stage.run(summary=summary, limit=1)

    assert summary.counts["skipped_no_snapshot"] == 3  # missing, canonical, alias
    assert summary.counts["inventory_documents"] == 1  # `later` still gets its turn
    assert documents.get_ingest_mark(later.id, extractor="fmd.ingest.inventory") is not None
    assert documents.get_ingest_mark(alias.id, extractor=DEDUPE_ALIAS_EXTRACTOR) is None
    assert documents.get_ingest_mark(missing.id, extractor="fmd.ingest.inventory") is None


def test_ingest_skips_a_source_without_a_field_map() -> None:
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = type("NoMap", (), {"id": "no_map", "adapter": "ugc", "params": {}})()
    _seed_document(
        documents, snapshots, objects, url="https://x.gov.in/list.json", source_id="no_map"
    )
    stage = _stage(objects, documents, snapshots, entities, MemoryAliases(), domains, source)

    summary = RunSummary(run_id="run-3", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    assert summary.counts["skipped"] == 1
    assert entities.rows == []
    assert domains.rows == {}


def test_ingest_records_a_declared_non_inventory_source() -> None:
    """A source that parks notices as inventory says so; the skip is counted."""
    reason = "regulator PDFs carry no institution rows"
    source = type(
        "NotApplicable",
        (),
        {
            "id": "regulator_notices",
            "adapter": "ncahp",
            "params": {"inventory": {"not_applicable": reason}},
        },
    )()
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    objects: dict[str, bytes] = {}
    _seed_bytes(
        documents,
        snapshots,
        objects,
        url="https://regulator.example.gov.in/notice.pdf",
        source_id=source.id,
        payload=b"%PDF-1.7 notice",
    )
    stage = _stage(
        objects, documents, snapshots, entities, MemoryAliases(), MemoryDomains(), source
    )

    summary = RunSummary(run_id="run-na", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    assert summary.counts["inventory_not_applicable"] == 1
    assert summary.counts.get("skipped", 0) == 0
    outcome = next(row for row in summary.outcomes if row.get("outcome") == "not_applicable")
    assert outcome["reason"] == reason
    metrics = summary.metadata["ingest"]["sources"][source.id]
    assert metrics["skipped"] == 1
    assert metrics["skip_reasons"] == {reason: 1}


def test_pii_columns_never_enter_an_inventory_record() -> None:
    # PII columns exist in the payload but ingest reads only mapped fields.
    raw = json.loads(UGC_PAYLOAD)["List"][0]
    records, _ = records_from_payload(UGC_PAYLOAD, field_map=FIELD_MAP)
    serialised = json.dumps(records[0].__dict__, default=str)
    assert "must-never-enter-ingest" not in serialised
    assert raw["user_password"] == "must-never-enter-ingest"


# --------------------------------------------------- health college lists

COLLEGE_HTML = """
<html><body>
  <select id="college">
    <option value="">Select College</option>
    <option value="1">Stanley Medical College</option>
    <option value="2">Stanley Dental College</option>
    <option value="3">Government Medical College, Pali</option>
  </select>
  <a href="https://stanley.example.ac.in/">Stanley Medical College</a>
  <a href="https://stanley.example.ac.in/dental">Stanley Dental College</a>
  <a href="https://tnmgrmu.ac.in/affiliated-colleges/">Affiliated Colleges</a>
</body></html>
"""


def _seed_bytes(
    documents,
    snapshots,
    objects,
    *,
    url: str,
    source_id: str,
    payload: bytes,
    domain: str = "tnmgrmu.ac.in",
    role: str = "inventory",
) -> None:
    document = documents.upsert(
        DocumentUpsert(url=url, domain=domain, source_id=source_id, role=role)
    )
    digest = hashlib.sha256(payload).hexdigest()
    objects[digest] = payload
    snapshots.create(SnapshotCreate(document_id=document.id, sha256=digest, bytes_path="objects/x"))


def _health_source() -> FakeSource:
    source = FakeSource(source_id="state_health_universities", adapter="health_university")
    source.params = {
        "college_pattern": r"(?i)college",
        "college_list": {
            "country": "IN",
            "type_patterns": {
                "dental": r"(?i)\bdental\b",
                "nursing": r"(?i)\bnursing\b",
                "medical": r"(?i)\bmedical\b",
            },
        },
        # The university's own state: stamped onto its college list, never
        # parsed out of a college name.
        "per_domain": {
            "tnmgrmu.ac.in": {"state": "Tamil Nadu"},
            "ruhsraj.org": {"state": "Rajasthan"},
        },
    }
    return source


def test_college_list_reads_options_and_only_off_host_links() -> None:
    records, dropped = college_records_from_html(
        COLLEGE_HTML,
        college_pattern=r"(?i)college",
        base_url="https://tnmgrmu.ac.in/affiliated-colleges/",
    )

    assert [record.name for record in records] == [
        "Stanley Medical College",
        "Stanley Dental College",
        "Government Medical College, Pali",
    ]
    assert [record.website for record in records] == [
        "https://stanley.example.ac.in/",
        "https://stanley.example.ac.in/dental",
        None,
    ]
    # A placeholder and the two option/anchor repeats are dropped with a reason,
    # and the in-site "Affiliated Colleges" nav link is recorded as in_site --
    # it is never a college record, but the refusal is not silent.
    assert [entry["reason"] for entry in dropped] == [
        "in_site",
        "placeholder",
        "duplicate",
        "duplicate",
    ]


TYPE_PATTERNS = {
    "dental": r"(?i)\bdental\b",
    "nursing": r"(?i)\bnursing\b|\bnuring\b",
    "pharmacy": r"(?i)\bpharm\w*|\bphram\w*|\bphrm\w*",
    "medical": r"(?i)\bmedical\b",
}

TYPED_COLLEGE_HTML = """
<html><body>
  <select>
    <option>GOVT DENTAL COLLEGE, JAIPUR</option>
    <option>COLLEGE OF NURSING, AJMER</option>
    <option>R. R. COLLEGE OF NURING, AJMER</option>
    <option>SMS MEDICAL COLLEGE, JAIPUR</option>
    <option>SHRI PHARMCY COLLEGE, BIKANER</option>
    <option>GENERAL COLLEGE, KOTA</option>
  </select>
</body></html>
"""


def test_college_list_maps_only_explicit_type_and_source_state() -> None:
    records, _ = college_records_from_html(
        TYPED_COLLEGE_HTML,
        college_pattern=r"(?i)college",
        base_url="https://ruhsraj.org/affiliated-colleges/",
        type_patterns=TYPE_PATTERNS,
        state="Rajasthan",
    )

    assert [record.institution_type for record in records] == [
        "dental",
        "nursing",
        "nursing",  # the source's printed spelling of the same explicit word
        "medical",
        "pharmacy",
        None,  # no type word printed: UNKNOWN, never a default
    ]
    assert {record.state for record in records} == {"Rajasthan"}
    # An option carries no href: no website, and therefore no crawl seed.
    assert {record.website for record in records} == {None}
    assert {record.domain for record in records} == {None}


def test_college_list_without_type_patterns_or_state_keeps_unknown() -> None:
    records, _ = college_records_from_html(
        TYPED_COLLEGE_HTML,
        college_pattern=r"(?i)college",
        base_url="https://ruhsraj.org/affiliated-colleges/",
    )

    assert all(record.institution_type is None for record in records)
    assert all(record.state is None for record in records)
    assert all(record.website is None for record in records)


def test_per_domain_state_is_source_metadata_not_a_name_guess() -> None:
    params = {
        "per_domain": {
            "ruhsraj.org": {"state": "Rajasthan"},
            "tnmgrmu.ac.in": {"state": "Tamil Nadu"},
            "wbuhs.ac.in": {},
        }
    }

    assert per_domain_state(params, "https://ruhsraj.org/affiliated-colleges/") == "Rajasthan"
    # A subdomain belongs to the same university site.
    assert per_domain_state(params, "https://old.ruhsraj.org/notice.pdf") == "Rajasthan"
    assert per_domain_state(params, "https://www.tnmgrmu.ac.in/affiliation/") == "Tamil Nadu"
    # No declared state: UNKNOWN, not a neighbouring entry's state.
    assert per_domain_state(params, "https://wbuhs.ac.in/colleges") is None
    assert per_domain_state(params, "https://example.org/list") is None


def test_ingest_college_list_creates_entities_and_dedupes_domains() -> None:
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    aliases = MemoryAliases()
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = _health_source()
    _seed_bytes(
        documents,
        snapshots,
        objects,
        url="https://tnmgrmu.ac.in/affiliated-colleges/",
        source_id=source.id,
        payload=COLLEGE_HTML.encode("utf-8"),
    )
    stage = _stage(objects, documents, snapshots, entities, aliases, domains, source)

    first = RunSummary(run_id="run-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first)

    assert first.counts["records"] == 3
    assert first.counts["entities_created"] == 3
    # Two colleges publish the same host: one queue row, not two.
    assert first.counts["domains_discovered"] == 1
    assert {row.domain for row in domains.rows.values()} == {"stanley.example.ac.in"}
    outcome = next(row for row in first.outcomes if row.get("outcome") == "college_list")
    assert outcome["domains"] == 1
    # Explicit name tokens and the source's own state are recorded; the option
    # with no printed link keeps website UNKNOWN.
    assert {row.institution_type for row in entities.rows} == {"medical", "dental"}
    assert {row.state for row in entities.rows} == {"Tamil Nadu"}
    assert outcome["fields"] == {"institution_type": 3, "state": 3, "website": 2}
    assert first.metadata["ingest"]["sources"][source.id]["fields"] == {
        "institution_type": 3,
        "state": 3,
        "website": 2,
    }

    alias_count = len(aliases.rows)
    second = RunSummary(run_id="run-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)

    assert second.counts["skipped_already_ingested"] == 1
    assert second.counts.get("entities_created", 0) == 0
    assert second.counts.get("entities_matched", 0) == 0
    assert len(entities.rows) == 3
    assert len(aliases.rows) == alias_count
    assert len(domains.rows) == 1


def test_ingest_records_why_a_college_page_named_nothing() -> None:
    """A page with only in-site navigation is a finding, not a silent zero."""
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = _health_source()
    source.params = {**source.params, "college_pattern": r"(?i)college|institut"}
    _seed_bytes(
        documents,
        snapshots,
        objects,
        url="https://www.tnmgrmu.ac.in/academics/",
        source_id=source.id,
        payload=TNMGRMU_NAV.encode("utf-8"),
    )
    stage = _stage(objects, documents, snapshots, entities, MemoryAliases(), domains, source)

    summary = RunSummary(run_id="run-nav", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    outcome = next(row for row in summary.outcomes if row.get("outcome") == "college_list")
    assert outcome["parsed"] == 0
    assert outcome["reason"] == "no_college_rows"
    assert outcome["dropped_reasons"] == {"in_site": 3}
    metrics = summary.metadata["ingest"]["sources"][source.id]
    assert metrics["parsed"] == 0
    assert metrics["unaligned"] == 3
    assert metrics["skipped"] == 0
    assert entities.rows == []
    assert domains.rows == {}


def test_ingest_metadata_reports_per_source_metrics() -> None:
    documents = MemoryDocuments()
    entities = MemoryEntities()
    snapshots = MemorySnapshots(documents=documents)
    domains = MemoryDomains()
    objects: dict[str, bytes] = {}
    source = FakeSource()
    _seed_document(
        documents,
        snapshots,
        objects,
        url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1",
        source_id=source.id,
    )
    stage = _stage(objects, documents, snapshots, entities, MemoryAliases(), domains, source)

    summary = RunSummary(run_id="run-metrics", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    metrics = summary.metadata["ingest"]["sources"][source.id]
    assert metrics["documents"] == 1
    assert metrics["parsed"] == 3
    # The nameless row is unaligned, not silently ignored.
    assert metrics["unaligned"] == 1
    assert metrics["skipped"] == 0
    assert metrics["entities_created"] == 3
    assert metrics["domains"] == 2


class FakeProgrammes:
    def __init__(self, institution_ids: list[int]) -> None:
        self.institution_ids = institution_ids

    def in_scope_institution_ids(self) -> list[int]:
        return list(self.institution_ids)


class FakeClaims:
    def __init__(self, entity_ids: list[int]) -> None:
        self.entity_ids = entity_ids

    def entity_ids_for_predicates(self, predicates) -> list[int]:
        assert tuple(predicates) == ("seats.intake",)
        return list(self.entity_ids)


def test_targeting_weights_health_institution_names() -> None:
    """Registry-declared name weights put health institutions first."""
    weights = TargetWeights.from_params(
        {
            "targeting": {
                "max_domains_per_run": 2,
                "name_weights": {r"(?i)\b(medical|health)\b": 30},
            }
        }
    )
    rows = [
        _Target("generic.example.ac.in", names=("Alpha University",)),
        _Target("medical.example.ac.in", names=("Alpha Medical College",)),
    ]

    chosen = select_targets(rows, weights=weights)

    assert [row.domain for row in chosen] == [
        "medical.example.ac.in",
        "generic.example.ac.in",
    ]
    score = priority_for(names=["Alpha Health Sciences University"], weights=weights)
    assert score.priority == 30
    assert score.reasons == (r"name:(?i)\b(medical|health)\b+30",)
    # A name that does not match earns nothing.
    assert priority_for(names=["Alpha University"], weights=weights).priority == 0


def test_targeting_reads_health_vocabulary_from_the_domain_label() -> None:
    """The domain itself is name evidence: no host is hardcoded anywhere."""
    weights = TargetWeights.from_params(
        {
            "targeting": {
                "max_domains_per_run": 2,
                "name_weights": {r"(?i)\b(medical|health)\b": 30},
            }
        }
    )
    rows = [
        _Target("alpha.ac.in", names=("Alpha University",)),
        _Target("medical.example.ac.in", names=("Example University",)),
    ]

    chosen = select_targets(rows, weights=weights)

    assert [row.domain for row in chosen] == [
        "medical.example.ac.in",
        "alpha.ac.in",
    ]


def test_targeting_order_is_deterministic_on_equal_priority() -> None:
    weights = TargetWeights.from_params({"targeting": {"max_domains_per_run": 3}})
    rows = [
        _Target("zeta.ac.in"),
        _Target("alpha.ac.in"),
        _Target("beta.ac.in"),
    ]

    first = select_targets(rows, weights=weights)
    second = select_targets(list(reversed(rows)), weights=weights)

    assert [row.domain for row in first] == ["alpha.ac.in", "beta.ac.in", "zeta.ac.in"]
    assert [row.domain for row in first] == [row.domain for row in second]


def test_targeting_persists_the_ranked_priority_the_queue_orders_on() -> None:
    """Admission orders on the stored column, so the ranked score is persisted."""
    entities = MemoryEntities()
    generic = entities.create(EntityCreate(kind="institution", canonical_name="Alpha University"))
    health = entities.create(
        EntityCreate(kind="institution", canonical_name="Beta Medical College")
    )
    documents = MemoryDocuments()
    snapshots = MemorySnapshots(documents=documents)
    domains = MemoryDomains()
    for entity, domain in ((generic, "alpha.ac.in"), (health, "beta.ac.in")):
        domains.upsert(
            type(
                "Seed",
                (),
                {
                    "domain": domain,
                    "seed_url": f"https://{domain}/",
                    "entity_id": entity.id,
                    "priority": 0,
                },
            )()
        )
    source = TargetSource()
    source.params = {
        **source.params,
        "targeting": {
            **source.params["targeting"],
            "max_domains_per_run": 2,
            "name_weights": {r"(?i)\b(medical|health)\b": 30},
        },
    }
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=FakeStore({}),
        entities=entities,
        aliases=MemoryAliases(),
        domains=domains,
        sources=[source],
        registry=FakeRegistry([source]),
    )
    summary = RunSummary(run_id="run-rank", stage="ingest", started_at=utcnow())

    targets = stage._select_targets(summary=summary)

    assert [target.domain for target in targets] == ["beta.ac.in", "alpha.ac.in"]
    assert domains.rows["beta.ac.in"].priority == 45  # known website 15 + name 30
    assert domains.rows["alpha.ac.in"].priority == 15
    assert [domain for domain, _priority, _reason in domains.priorities] == [
        "beta.ac.in",
        "alpha.ac.in",
    ]
    assert summary.counts["domains_queued.band.name"] == 1
    assert summary.counts["domains_queued.band.generic"] == 1


def test_targeting_prefers_institutions_that_run_a_programme() -> None:
    weights = TargetWeights.from_params(
        {
            "targeting": {
                "max_domains_per_run": 3,
                "programme_bonus": 40,
                "type_weights": {"central": 10},
            }
        }
    )
    rows = [
        _Target("central.example.ac.in", institution_type="Central"),
        _Target("college.example.ac.in", has_programme=True),
    ]

    chosen = select_targets(rows, weights=weights)

    assert [row.domain for row in chosen] == [
        "college.example.ac.in",
        "central.example.ac.in",
    ]
    score = priority_for(has_programme=True, weights=weights)
    assert score.priority == 40
    assert score.reasons == ("programme+40",)


def test_targeting_reads_programmes_and_seat_claims_from_repositories() -> None:
    entities = MemoryEntities()
    alpha = entities.create(EntityCreate(kind="institution", canonical_name="Alpha College"))
    beta = entities.create(EntityCreate(kind="institution", canonical_name="Beta College"))
    gamma = entities.create(EntityCreate(kind="institution", canonical_name="Gamma College"))
    documents = MemoryDocuments()
    snapshots = MemorySnapshots(documents=documents)
    domains = MemoryDomains()
    for entity, domain in ((alpha, "alpha.ac.in"), (beta, "beta.ac.in"), (gamma, "gamma.ac.in")):
        domains.upsert(
            type(
                "Seed",
                (),
                {
                    "domain": domain,
                    "seed_url": f"https://{domain}/",
                    "entity_id": entity.id,
                    "priority": 0,
                },
            )()
        )
    source = TargetSource()
    source.params = {
        **source.params,
        "targeting": {**source.params["targeting"], "max_domains_per_run": 3},
    }
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=FakeStore({}),
        entities=entities,
        aliases=MemoryAliases(),
        domains=domains,
        sources=[source],
        registry=FakeRegistry([source]),
        programmes=FakeProgrammes([alpha.id]),
        claims=FakeClaims([beta.id]),
    )

    targets = stage._select_targets(
        summary=RunSummary(run_id="run-t", stage="ingest", started_at=utcnow())
    )

    by_domain = {target.domain: target for target in targets}
    assert by_domain["alpha.ac.in"].has_programme is True  # materialised programme
    assert by_domain["beta.ac.in"].has_programme is True  # live seat-matrix claim
    assert by_domain["gamma.ac.in"].has_programme is False
    assert [target.domain for target in targets][:2] == ["alpha.ac.in", "beta.ac.in"]


def test_college_list_reads_unclosed_option_tags() -> None:
    """Browsers close <option> implicitly; a tag-perfect parser would lose names."""
    html = '<select><option value="1">Alpha College<option value="2">Beta College</select>'
    records, _ = college_records_from_html(
        html, college_pattern=r"(?i)college", base_url="https://x.ac.in/"
    )
    assert [record.name for record in records] == ["Alpha College", "Beta College"]


def test_mapping_payload_without_declared_list_key_is_reported_not_guessed() -> None:
    # CR-52: an undeclared list_key must fail loudly — taking the first
    # list-valued key could silently ingest a metadata list as rows.
    import json

    import pytest

    from fmd.ingest.inventory import InventoryPayloadError, parse_inventory

    undeclared = InventoryFieldMap.from_params({"country": "IN", "fields": {"name": "uni_name"}})
    payload = json.dumps({"List": [{"uni_name": "Example University"}], "total": 1})
    with pytest.raises(InventoryPayloadError, match="list_key"):
        parse_inventory(payload, field_map=undeclared)


def test_inventory_documents_explicit_limit_over_scan_page_drains_exactly() -> None:
    # W2-C fixback: with an explicit limit above the 500-row scan page the
    # drain used to refetch the head with want = limit - len(rows), adding
    # nothing and looping forever. A 600 limit over 600 rows drains exactly.
    from types import SimpleNamespace

    rows = [SimpleNamespace(id=index) for index in range(1, 601)]

    class HeadDocuments:
        def list_by_role(self, role: str, *, limit: int = 100) -> list[Any]:
            assert role == "inventory"
            return rows[:limit]

    stage = InventoryStage(
        documents=HeadDocuments(),
        snapshots=object(),
        store=object(),
        entities=object(),
        aliases=object(),
        domains=object(),
        sources=[],
    )
    selected = stage._inventory_documents(600)
    assert [document.id for document in selected] == [row.id for row in rows]
