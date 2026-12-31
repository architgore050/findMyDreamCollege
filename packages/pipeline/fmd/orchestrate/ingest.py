"""Ingest stage: inventory documents -> entities -> institution-site crawl seeds.

This is the link the first live crawl was missing. Inventory payloads (UGC JSON)
used to be stored, sent to the planner, and abstained on as ``family_undetected``
forever. Here they are read once, turned into ``entities`` (institution, state,
type, website) and a bounded, prioritised ``institution_domains`` work queue.

The stage is idempotent: entities match on the ER-normalised name, aliases are
inserted only when absent, a domain that is already queued or planned is not
reset by a re-ingest, and a document whose latest snapshot was already ingested
by the current extractor version is skipped entirely (``document_ingests``,
``skipped_already_ingested``) instead of being re-parsed. Nothing here fetches:
the payload bytes come from the snapshot store, so a re-run over the same
evidence produces the same rows.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from fmd.db.repositories import (
    AliasCreate,
    ClaimCreate,
    ClaimVerification,
    EntityCreate,
    ExtractionCreate,
    IngestMarkCreate,
    InstitutionDomainSeed,
)
from fmd.discover.base import params_from_source
from fmd.domains import normalise_host
from fmd.er.normalise import blocking_key
from fmd.ingest.colleges import (
    DEFAULT_PLACEHOLDER_PATTERN,
    college_list_config,
    college_records_from_html,
    per_domain_state,
)
from fmd.ingest.inventory import (
    DEFAULT_ENTITY_KIND,
    ENTITY_KIND_BY_SOURCE_KIND,
    InventoryFieldMap,
    InventoryPayloadError,
    JsonRowIndex,
    domain_from_website,
    entity_kind_for_source,
    inventory_not_applicable,
    records_from_payload,
    seed_url,
)
from fmd.ingest.naac_directory import (
    NaacDirectoryConfig,
    NaacDirectoryError,
    claim_specs,
    parse_naac_directory,
    render_records,
    resolve_row_entity,
)
from fmd.ingest.programmes import ProgrammeMapping
from fmd.ingest.recognition import (
    RecognitionRow,
    decide_recognition,
)
from fmd.ingest.targeting import (
    TargetWeights,
    priority_band,
    priority_for,
    rank_targets,
)
from fmd.orchestrate.ledger import RunSummary
from fmd.recognition import (
    parse_recognition_value,
    raw_recognition_value,
)

logger = logging.getLogger(__name__)

#: Registry source whose adapter consumes the discovered domains.
INSTITUTION_ADAPTER = "institution_site"
#: The institution-level recognition predicate this stage writes and reconciles.
RECOGNITION_PREDICATE = "accreditation.institution_recognition_status"
#: Qualifier value that marks a claim written from a structured inventory row.
INVENTORY_STATUS_FIELD = "status"
#: ``structured_version`` stamped into the verification notes of NEW UGC
#: inventory claims (verify-phase1 Fix 4): the structured-ingest verifier
#: version, so unstamped legacy rows stay distinguishable from rows this
#: version wrote. Append-only: legacy notes are never rewritten.
STRUCTURED_INVENTORY_VERSION = "ugc_inventory_v1"
#: ``verified_by`` of a reconciliation decision (machine, never a human).
RECONCILER = "recognition_reconcile"
#: ``verified_by`` of the human review console (``fmd.api.REVIEW_DECIDER``).
#: A human verdict is the authority: reconciliation never retires or relabels it.
HUMAN_DECIDER = "human"
#: Extractor identity of the deterministic inventory ingest (marker key).
INVENTORY_EXTRACTOR = "fmd.ingest.inventory"
#: Parser version of that ingest. Bump it when payload reading changes: every
#: document is then ingested again (the marker stores the version).
#: 1.1.0: row spans resolve escaped/collapsed JSON; college lists record why a
#: page named no college; per-source parsed/unaligned/skipped metrics.
#: 1.2.0: college lists derive the college type from an explicit name token and
#: the state from the source's per-domain metadata; field metrics per source.
INVENTORY_EXTRACTOR_VERSION = "1.2.0"
#: Page size for inventory scans (not a cap, ARCH-21): a run scans the whole
#: inventory queue in doubling pages so already-ingested rows cannot starve
#: the rest behind a silent scan bound. An explicit ``--limit`` bounds how
#: many documents are *ingested*, never how far the scan may need to look.
INVENTORY_SCAN_PAGE = 500
#: Extractor identity of the terminal dedupe-alias marker. The crawler dropped
#: an alias as a duplicate, so it owns no snapshot: its bytes are the canonical
#: document's and are ingested there. The marker records that the alias is
#: settled, so it is never re-read and never consumes the ingest budget.
DEDUPE_ALIAS_EXTRACTOR = "fmd.ingest.dedupe_alias"
#: Version of that marker. Bump it when alias settlement changes.
DEDUPE_ALIAS_VERSION = "1.0.0"
#: Extraction tool/version for the deterministic NAAC-directory parse. It is
#: the resume key: a re-ingest at the same version reuses the parse record.
NAAC_DIRECTORY_TOOL = "fmd.ingest.naac_directory"
NAAC_DIRECTORY_TOOL_VERSION = "1.0.0"


@dataclass(frozen=True)
class _Target:
    """One domain plus the inventory facts targeting is allowed to see."""

    domain: str
    seed_url: str
    entity_id: int | None
    institution_type: str | None
    priority: int
    has_programme: bool = False
    #: Institution name + aliases, for registry-declared name weights.
    names: tuple[str, ...] = ()


class InventoryStage:
    def __init__(
        self,
        *,
        documents: Any,
        snapshots: Any,
        store: Any,
        entities: Any,
        aliases: Any,
        domains: Any,
        sources: Any | None = None,
        registry: Any | None = None,
        naac_domains: Any | None = None,
        extractions: Any | None = None,
        claims: Any | None = None,
        programmes: Any | None = None,
    ) -> None:
        self.documents = documents
        self.snapshots = snapshots
        self.store = store
        self.entities = entities
        self.aliases = aliases
        self.domains = domains
        self.sources = {str(getattr(source, "id", "")): source for source in (sources or ())}
        self.registry = registry
        self.naac_domains = naac_domains
        #: Optional evidence write path: the UGC inventory's 2(f)/12(B) status
        #: used to be parsed and dropped. With these repos it becomes a sourced
        #: claim (span -> extraction -> snapshot), never an unscoped column.
        self.extractions = extractions
        self.claims = claims
        #: Materialised programmes: a domain whose institution already runs an
        #: in-scope programme is crawled first (params.targeting.programme_bonus).
        self.programmes = programmes

    # ------------------------------------------------------------------ helpers
    def _source(self, source_id: str | None) -> Any | None:
        if not source_id:
            return None
        if source_id in self.sources:
            return self.sources[source_id]
        if self.registry is not None:
            try:
                return self.registry.sources.by_id(source_id)
            except Exception:  # pragma: no cover - registry shape is stable
                return None
        return None

    def _institution_source(self) -> Any | None:
        injected = next(
            (
                source
                for source in self.sources.values()
                if getattr(source, "adapter", None) == INSTITUTION_ADAPTER
            ),
            None,
        )
        if injected is not None:
            return injected
        if self.registry is None:
            return None
        return next(
            (
                source
                for source in self.registry.sources.sources
                if getattr(source, "adapter", None) == INSTITUTION_ADAPTER
            ),
            None,
        )

    def _payload(self, document: Any, snapshot: Any | None = None) -> bytes | None:
        """The latest snapshot's raw bytes (XLS/XLSX payloads are not UTF-8)."""
        if snapshot is None:
            snapshot = self.snapshots.latest_for_document(document.id)
        if snapshot is None:
            return None
        try:
            payload = self.store.get(snapshot.sha256)
        except Exception as exc:  # missing/corrupt object: surface, never guess
            logger.warning("inventory snapshot %s unreadable: %s", snapshot.id, exc)
            return None
        if isinstance(payload, bytes):
            return payload
        return str(payload).encode("utf-8")

    def _text(self, document: Any, snapshot: Any | None = None) -> str | None:
        payload = self._payload(document, snapshot)
        return None if payload is None else payload.decode("utf-8", "replace")

    # --------------------------------------------------------------------- run
    def _structured_source(self, source_id: str | None) -> Any | None:
        """The registry source that owns a structured inventory payload, if any."""
        source = self._source(source_id)
        if source is None or getattr(source, "kind", None) != "inventory":
            return None
        try:
            InventoryFieldMap.from_source(source)
        except InventoryPayloadError:
            return None
        return source

    def _inventory_documents(self, limit: int | None) -> list[Any]:
        """Role=inventory documents, plus stale-roled structured payloads.

        Migrations 0003/0004 introduced ``documents.role`` after the first UGC
        payload was fetched, so an old row can still be marked ``evidence``.
        Re-planning it is out of this stage's control (the crawler skips URLs
        already in the frontier), but the bytes are authoritative: a source that
        declares ``params.inventory`` is an inventory payload whatever the row
        says. The union stays deterministic (oldest first). ``limit=None``
        drains the whole queue in doubling pages (ARCH-21); an explicit
        limit caps the union size.
        """

        def _drain(fetch: Any) -> list[Any]:
            """All rows a ``fetch(limit)`` callable returns, paged by doubling.

            ``fetch(want)`` returns the head ``want`` rows, so ``want`` must
            grow monotonically (500, 1000, ... capped at an explicit limit):
            shrinking it to ``limit - len(rows)`` refetches an already-seen
            head, makes no progress and loops forever for limit > page.
            """
            rows: list[Any] = []
            local_seen: set[Any] = set()
            page = INVENTORY_SCAN_PAGE
            while True:
                if limit is not None and len(rows) >= limit:
                    break
                want = page if limit is None else min(page, limit)
                if want <= 0:
                    break
                before = len(rows)
                fetched = list(fetch(want))
                for row in fetched:
                    key = getattr(row, "id", None)
                    if key is None or key not in local_seen:
                        local_seen.add(key)
                        rows.append(row)
                if len(fetched) < want or len(rows) == before:
                    break
                page *= 2
            return rows

        selected = _drain(lambda want: self.documents.list_by_role("inventory", limit=want))
        seen = {getattr(document, "id", None) for document in selected}
        lister = getattr(self.documents, "list_by_domain", None)
        if lister is None:
            return selected if limit is None else selected[:limit]
        for source in self._all_sources():
            inventory = getattr(source, "kind", None) == "inventory"
            naac_directory = NaacDirectoryConfig.from_source(source)
            if not inventory and naac_directory is None:
                continue
            if inventory:
                try:
                    InventoryFieldMap.from_source(source)
                except InventoryPayloadError:
                    inventory = False
            if not inventory and naac_directory is None:
                continue
            base_url = getattr(source, "base_url", None)
            if not base_url:
                continue
            from urllib.parse import urlsplit

            # documents.domain is the registrable domain, so the ``www.`` host of
            # a registry base_url would select nothing.
            domain = normalise_host(urlsplit(str(base_url)).hostname)
            if not domain:
                continue
            source_id = str(getattr(source, "id", ""))
            domain_rows = _drain(lambda want, d=domain: lister(d, want))
            for document in domain_rows:
                if getattr(document, "source_id", None) != source_id:
                    continue
                if getattr(document, "id", None) in seen:
                    continue
                if getattr(document, "role", None) == "inventory" and naac_directory is None:
                    continue
                if naac_directory is not None and not naac_directory.matches(
                    getattr(document, "url", "") or ""
                ):
                    continue
                seen.add(getattr(document, "id", None))
                selected.append(document)
        selected.sort(key=lambda document: getattr(document, "id", 0) or 0)
        return selected if limit is None else selected[:limit]

    def _all_sources(self) -> list[Any]:
        if self.sources:
            return list(self.sources.values())
        if self.registry is None:
            return []
        return list(self.registry.sources.sources)

    def run(self, *, summary: RunSummary, limit: int | None = None) -> list[str]:
        """Ingest inventory documents; return the seed URLs selected to crawl.

        Already-ingested documents are skipped before any payload read: the
        ``document_ingests`` marker proves the same snapshot bytes were fully
        processed by the same extractor version. The ``limit`` budget is spent
        only on documents that actually did work (``ingested``): a document
        skipped as an already-ingested row, a dedupe alias with no bytes of its
        own or a missing snapshot must not refill the budget and starve the rest
        of the queue. ``inventory_considered`` counts what the run visited (the
        real-work gate's offered count), ``inventory_documents`` what it
        ingested. The scan drains the queue in doubling pages; ``limit``
        bounds ingested documents only (ARCH-21).
        """
        if self.domains is None or self.entities is None:
            summary.bump("skipped")
            summary.metadata["ingest"] = {"reason": "no_inventory_repository"}
            return []

        self._backfill_entity_kinds(summary=summary)

        # No silent default budget (ARCH-21): limit=None ingests the whole
        # queue; an explicit --limit bounds ingested documents only.
        budget = None if limit is None else int(limit)
        documents = self._inventory_documents(None)
        summary.bump("inventory_documents_scanned", len(documents))
        processed = 0
        considered = 0
        for document in documents:
            if budget is not None and processed >= budget:
                break
            considered += 1
            if self._ingest_document(document, summary=summary) == "ingested":
                processed += 1
        # Offered work is what the run actually visited: the budget stops the
        # loop, so a capped run never reports unvisited documents as offered.
        # Recorded even at 0 so the real-work gate reads a measured zero, not
        # UNKNOWN.
        summary.bump("inventory_considered", considered)
        summary.bump("inventory_documents", processed)

        self._reconcile_recognition_claims(summary=summary)

        selected = self._select_targets(summary=summary)
        self.domains.mark(
            [target.domain for target in selected], "queued", reason="selected_for_crawl"
        )
        summary.bump("domains_queued", len(selected))
        summary.metadata["domains"] = [target.seed_url for target in selected]
        summary.metadata["institution_domains"] = _safe_counts(self.domains)
        summary.metadata["ingest"] = {"sources": _source_metrics(summary.outcomes)}
        return [target.seed_url for target in selected]

    def _backfill_entity_kinds(self, *, summary: RunSummary) -> None:
        """Repair the kind of pre-fix clinical entities from recorded provenance.

        New ingests have been kind-scoped since the source-kind mapping landed
        (``entity_kind_for_source``), but rows created before it -- thousands of
        hospitals persisted as ``kind='institution'`` -- stayed in the
        institution namespace, polluting alias/ER resolution. Their kind is
        re-derived here, at the top of every normal ingest pass and before any
        document is read, from the provenance rows ingest recorded when each
        entity was created (alias/domain/claim source bindings; see
        ``EntitiesRepo.reclassify_kind_from_provenance``). A row bound only to a
        clinical source becomes ``hospital``; a row also bound to an
        institution-inventory source, or to no source at all, is left untouched
        and counted -- never guessed from its name. Reclassified rows are
        ``hospital`` kind, so the kind-scoped planner/ER universes exclude them
        and their aliases from institution resolution with no alias row deleted
        or relabelled. Idempotent: a second pass finds no candidates and records
        a measured zero. The payloads are deliberately not re-read for this, so
        no extractor-version bump is involved.
        """
        method = getattr(self.entities, "reclassify_kind_from_provenance", None)
        if method is None:
            return
        sources = self._all_sources()
        institution_ids = [
            str(getattr(source, "id", ""))
            for source in sources
            if getattr(source, "kind", None) == "inventory" and getattr(source, "id", None)
        ]
        for source_kind, to_kind in ENTITY_KIND_BY_SOURCE_KIND.items():
            clinical_ids = [
                str(getattr(source, "id", ""))
                for source in sources
                if getattr(source, "kind", None) == source_kind and getattr(source, "id", None)
            ]
            if not clinical_ids:
                continue
            result = method(
                clinical_source_ids=clinical_ids,
                institution_source_ids=institution_ids,
                from_kind=DEFAULT_ENTITY_KIND,
                to_kind=to_kind,
            )
            summary.bump(f"entities_reclassified_{to_kind}", int(result.get("reclassified", 0)))
            summary.bump(
                "entities_kind_skipped_conflicted", int(result.get("skipped_conflicted", 0))
            )
            summary.bump("entities_kind_skipped_duplicate", int(result.get("skipped_duplicate", 0)))

    def _ingest_document(self, document: Any, *, summary: RunSummary) -> str:
        """Ingest one inventory document; return ``ingested``/``already_ingested``/``skipped``.

        ``already_ingested`` means the marker row holds this document's latest
        snapshot sha and the current extractor version: the payload is not read
        again. A new snapshot or a new extractor version re-ingests.
        ``dedupe_alias`` means the crawler dropped this document as a duplicate:
        it owns no snapshot, its content is the canonical document's, and a
        terminal marker settles it without spending the work budget. ``skipped``
        (no snapshot, unreadable bytes, rejected payload) writes no marker, so a
        later run retries instead of remembering a failure as done.
        """
        source = self._source(getattr(document, "source_id", None))
        source_id = getattr(document, "source_id", None)
        naac_config = NaacDirectoryConfig.from_source(source)
        if naac_config is not None and naac_config.matches(getattr(document, "url", "") or ""):
            extractor = NAAC_DIRECTORY_TOOL
            version = NAAC_DIRECTORY_TOOL_VERSION
            snapshot = self.snapshots.latest_for_document(document.id)
            if snapshot is None:
                return self._settle_without_snapshot(document, summary=summary)
            if self._already_ingested(
                document, extractor=extractor, version=version, snapshot=snapshot
            ):
                self._note_already_ingested(
                    document, summary=summary, extractor=extractor, snapshot=snapshot
                )
                return "already_ingested"
            payload = self._payload(document, snapshot)
            if payload is None:
                self._skip_document(document, summary=summary, reason="no_snapshot")
                return "skipped"
            done = self._ingest_naac_directory(
                document,
                snapshot,
                payload,
                config=naac_config,
                source_id=source_id,
                summary=summary,
            )
            return self._settle_document(
                document,
                snapshot,
                extractor=extractor,
                version=version,
                done=done,
            )
        college_config = college_list_config(
            params_from_source(source) if source is not None else {}
        )
        try:
            field_map: InventoryFieldMap | None = InventoryFieldMap.from_source(source)
        except InventoryPayloadError as exc:
            if college_config is not None:
                # Not a structured inventory: this source declares an HTML
                # affiliated-college list instead (health universities).
                field_map = None
            else:
                not_applicable = inventory_not_applicable(source) if source is not None else None
                if not_applicable is not None:
                    self._not_ingestible(document, summary=summary, reason=not_applicable)
                    return "skipped"
                self._skip_document(document, summary=summary, reason=str(exc))
                return "skipped"

        extractor = INVENTORY_EXTRACTOR
        version = INVENTORY_EXTRACTOR_VERSION
        snapshot = self.snapshots.latest_for_document(document.id)
        if snapshot is None:
            return self._settle_without_snapshot(document, summary=summary)
        if self._already_ingested(
            document, extractor=extractor, version=version, snapshot=snapshot
        ):
            self._note_already_ingested(
                document, summary=summary, extractor=extractor, snapshot=snapshot
            )
            return "already_ingested"
        text = self._text(document, snapshot)
        if text is None:
            self._skip_document(document, summary=summary, reason="no_snapshot")
            return "skipped"

        if field_map is None:
            self._ingest_college_list(
                document,
                text,
                source=source,
                config=college_config or {},
                summary=summary,
            )
            return self._settle_document(
                document, snapshot, extractor=extractor, version=version, done=True
            )

        try:
            records, dropped = records_from_payload(text, field_map=field_map)
        except InventoryPayloadError as exc:
            summary.bump("rejected")
            summary.outcomes.append(
                {
                    "document_id": getattr(document, "id", None),
                    "source_id": source_id,
                    "url": getattr(document, "url", None),
                    "outcome": "rejected",
                    "reason": str(exc),
                }
            )
            return "skipped"

        summary.bump("records", len(records))
        summary.bump("records_dropped", len(dropped))
        # One extraction row per inventory document, shared by its recognition
        # claims: the text is the same payload and duplicating it per row would
        # multiply a megabyte of JSON by the institution count.
        recognition_extraction: dict[str, int | None] = {"id": None}
        row_index = JsonRowIndex.build(text)
        before = dict(summary.counts)
        for record in records:
            entity, created = self._upsert_entity(record, source_id=source_id)
            if entity is None:
                summary.bump("records_dropped")
                continue
            summary.bump("entities_created" if created else "entities_matched")
            summary.bump("aliases", self._put_aliases(entity.id, record, source_id=source_id))
            if self._put_domain(entity, record, source_id=source_id):
                summary.bump("domains_discovered")
            if self._put_recognition_claim(
                document,
                record,
                entity,
                source_id=source_id,
                summary=summary,
                extraction=recognition_extraction,
                row_index=row_index,
                field_map=field_map,
            ):
                summary.bump("recognition_claims")
        delta = {key: summary.counts.get(key, 0) - before.get(key, 0) for key in summary.counts}
        summary.outcomes.append(
            {
                "document_id": getattr(document, "id", None),
                "source_id": source_id,
                "url": getattr(document, "url", None),
                "outcome": "inventory",
                "parsed": len(records),
                "unaligned": len(dropped)
                + delta.get("records_dropped", 0)
                + delta.get("recognition_unaligned", 0),
                "entities_created": delta.get("entities_created", 0),
                "entities_matched": delta.get("entities_matched", 0),
                "aliases": delta.get("aliases", 0),
                "domains": delta.get("domains_discovered", 0),
                "claims": delta.get("recognition_claims", 0),
                "claims_existing": delta.get("recognition_claims_existing", 0),
                "claims_unaligned": delta.get("recognition_unaligned", 0),
            }
        )
        return self._settle_document(
            document, snapshot, extractor=extractor, version=version, done=True
        )

    def _skip_document(self, document: Any, *, summary: RunSummary, reason: str) -> None:
        summary.bump("skipped")
        if reason == "no_snapshot":
            summary.bump("skipped_no_snapshot")
        summary.outcomes.append(
            {
                "document_id": getattr(document, "id", None),
                "source_id": getattr(document, "source_id", None),
                "url": getattr(document, "url", None),
                "outcome": "skipped",
                "reason": reason,
            }
        )

    def _canonical_document(self, document: Any) -> Any | None:
        """The document this one duplicates, when the crawler recorded an alias.

        ``dedupe_compared_document_id`` is written by the crawl dedupe decision
        on the dropped document. A self-reference (``unchanged_content``) is not
        an alias: it means the document's own bytes were seen again.
        """
        canonical_id = getattr(document, "dedupe_compared_document_id", None)
        document_id = getattr(document, "id", None)
        if canonical_id is None or document_id is None:
            return None
        if int(canonical_id) == int(document_id):
            return None
        getter = getattr(self.documents, "get", None)
        if getter is None:
            return None
        return getter(int(canonical_id))

    def _settle_without_snapshot(self, document: Any, *, summary: RunSummary) -> str:
        """Settle a document that owns no snapshot; never spend budget on it.

        A dedupe alias was dropped by the crawler as a duplicate, so its bytes
        belong to the canonical document and are ingested there. It gets a
        terminal marker pointing at the canonical snapshot (idempotent on
        document+extractor) and is counted ``skipped_dedupe_alias``. Anything
        else stays retryable: ``skipped_no_snapshot`` writes no marker, so a
        later fetch is ingested instead of a failure being remembered as done.
        """
        canonical = self._canonical_document(document)
        snapshot = (
            self.snapshots.latest_for_document(int(canonical.id)) if canonical is not None else None
        )
        if canonical is None or snapshot is None:
            self._skip_document(document, summary=summary, reason="no_snapshot")
            return "skipped"
        mark = self.documents.get_ingest_mark(int(document.id), extractor=DEDUPE_ALIAS_EXTRACTOR)
        sha = str(getattr(snapshot, "sha256", ""))
        if (
            mark is None
            or str(getattr(mark, "extractor_version", "")) != DEDUPE_ALIAS_VERSION
            or str(getattr(mark, "snapshot_sha256", "")) != sha
        ):
            self.documents.record_ingest_mark(
                IngestMarkCreate(
                    document_id=int(document.id),
                    extractor=DEDUPE_ALIAS_EXTRACTOR,
                    extractor_version=DEDUPE_ALIAS_VERSION,
                    snapshot_sha256=sha,
                )
            )
        summary.bump("skipped_dedupe_alias")
        summary.outcomes.append(
            {
                "document_id": getattr(document, "id", None),
                "source_id": getattr(document, "source_id", None),
                "url": getattr(document, "url", None),
                "outcome": "not_applicable",
                "reason": "dedupe_alias",
                "canonical_document_id": int(canonical.id),
            }
        )
        return "dedupe_alias"

    def _not_ingestible(self, document: Any, *, summary: RunSummary, reason: str) -> None:
        """Record a declared non-inventory document; never a silent skip."""
        summary.bump("inventory_not_applicable")
        summary.outcomes.append(
            {
                "document_id": getattr(document, "id", None),
                "source_id": getattr(document, "source_id", None),
                "url": getattr(document, "url", None),
                "outcome": "not_applicable",
                "reason": reason,
            }
        )

    def _already_ingested(
        self,
        document: Any,
        *,
        extractor: str,
        version: str,
        snapshot: Any,
    ) -> bool:
        """Does the marker prove these exact bytes were ingested by this parser?"""
        mark = self.documents.get_ingest_mark(int(document.id), extractor=extractor)
        if mark is None:
            return False
        return str(getattr(mark, "extractor_version", "")) == version and str(
            getattr(mark, "snapshot_sha256", "")
        ) == str(getattr(snapshot, "sha256", ""))

    def _note_already_ingested(
        self, document: Any, *, summary: RunSummary, extractor: str, snapshot: Any
    ) -> None:
        summary.bump("skipped_already_ingested")
        summary.outcomes.append(
            {
                "document_id": getattr(document, "id", None),
                "source_id": getattr(document, "source_id", None),
                "url": getattr(document, "url", None),
                "outcome": "already_ingested",
                "extractor": extractor,
                "snapshot_sha256": getattr(snapshot, "sha256", None),
            }
        )

    def _settle_document(
        self,
        document: Any,
        snapshot: Any,
        *,
        extractor: str,
        version: str,
        done: bool,
    ) -> str:
        """Write the marker after a complete ingest; never after a failure."""
        if not done:
            return "skipped"
        self.documents.record_ingest_mark(
            IngestMarkCreate(
                document_id=int(document.id),
                extractor=extractor,
                extractor_version=version,
                snapshot_sha256=str(getattr(snapshot, "sha256", "")),
            )
        )
        return "ingested"

    # --------------------------------------------------------- college lists
    def _ingest_college_list(
        self,
        document: Any,
        text: str,
        *,
        source: Any | None,
        config: Any,
        summary: RunSummary,
    ) -> None:
        """A health university's affiliated-college page -> entities + domains.

        The page is inventory (it names institutions), so it is ingested, never
        extracted. A college website is only taken from a link that leaves the
        university's host; a name with no published link becomes an entity with
        no crawl seed instead of a guessed domain.
        """
        params = params_from_source(source) if source is not None else {}
        pattern = str(
            config.get("college_pattern")
            or params.get("college_pattern")
            or r"(?i)college|institut"
        )
        placeholder = str(config.get("placeholder_pattern") or DEFAULT_PLACEHOLDER_PATTERN)
        base_url = str(getattr(document, "url", "") or "")
        type_patterns = config.get("type_patterns") or {}
        if not isinstance(type_patterns, Mapping):
            raise InventoryPayloadError(
                "college_list.type_patterns must be a mapping of type -> regex"
            )
        records, dropped = college_records_from_html(
            text,
            college_pattern=pattern,
            base_url=base_url,
            placeholder_pattern=placeholder,
            type_patterns={str(key): str(value) for key, value in type_patterns.items()},
            state=per_domain_state(params, base_url),
        )
        summary.bump("records", len(records))
        summary.bump("records_dropped", len(dropped))
        source_id = getattr(document, "source_id", None)
        country = config.get("country")
        institution_type = config.get("institution_type")
        domain_count = 0
        seen_domains: set[str] = set()
        fields: dict[str, int] = {"institution_type": 0, "state": 0, "website": 0}
        for record in records:
            record = replace(
                record,
                country=str(country) if country else None,
                # A name-derived type is explicit evidence; the registry's
                # blanket type is only a fallback for pages that print none.
                institution_type=(
                    record.institution_type or (str(institution_type) if institution_type else None)
                ),
            )
            entity, created = self._upsert_entity(record, source_id=source_id)
            if entity is None:
                summary.bump("records_dropped")
                continue
            for name in fields:
                if getattr(record, name, None):
                    fields[name] += 1
            summary.bump("entities_created" if created else "entities_matched")
            summary.bump("aliases", self._put_aliases(entity.id, record, source_id=source_id))
            domain = domain_from_website(record.website)
            if domain is not None and domain in seen_domains:
                # One queue row per domain: two colleges on one host are still
                # two entities, but they must not enqueue the host twice.
                summary.bump("domains_deduped")
                continue
            if domain is not None:
                seen_domains.add(domain)
            if self._put_domain(
                entity,
                record,
                source_id=source_id,
                reason_prefix=f"college_list:{base_url}",
            ):
                summary.bump("domains_discovered")
                domain_count += 1
        reasons: dict[str, int] = {}
        for entry in dropped:
            reason = str(entry.get("reason") or "unknown")
            reasons[reason] = reasons.get(reason, 0) + 1
        outcome: dict[str, Any] = {
            "document_id": getattr(document, "id", None),
            "source_id": getattr(document, "source_id", None),
            "url": base_url,
            "outcome": "college_list",
            "parsed": len(records),
            "colleges": len(records),
            "domains": domain_count,
            "unaligned": len(dropped),
            "dropped": len(dropped),
            "dropped_reasons": reasons,
            # What the source actually supplied, field by field: a run can say
            # "573 colleges, 540 typed, 573 stated, 0 with a website" instead of
            # only a total. UNKNOWN fields are absent here, not counted as 0.
            "fields": fields,
        }
        if not records:
            # An empty parse is a finding, not a success: say so, with the
            # reasons the page offered nothing (usually in-site navigation).
            outcome["reason"] = "no_college_rows"
        summary.outcomes.append(outcome)

    # ---------------------------------------------------- NAAC directory rows
    def _entity_ids_by_name(self, normalised_name: str) -> list[int]:
        """Exact ER-normalised name lookup: zero or one entity, never a guess."""
        found = self.entities.find_normalised("institution", normalised_name)
        return [] if found is None else [int(found.id)]

    def _naac_extraction(self, document_id: int) -> Any | None:
        """The newest directory extraction of this document, any snapshot."""
        for snapshot in reversed(self.snapshots.list_for_document(document_id)):
            for record in reversed(self.extractions.list_for_snapshot(snapshot.id)):
                if (
                    getattr(record, "tool", None) == NAAC_DIRECTORY_TOOL
                    and getattr(record, "tool_version", None) == NAAC_DIRECTORY_TOOL_VERSION
                ):
                    return record
        return None

    @staticmethod
    def _claim_value_key(value: Any) -> str:
        return json.dumps(value, sort_keys=True, default=str)

    def _active_naac_claims(
        self,
        cache: dict[tuple[int, str], list[Any]],
        entity_id: int,
        predicate: str,
    ) -> list[Any]:
        key = (entity_id, predicate)
        if key not in cache:
            cache[key] = list(self.claims.list_for_entity(entity_id, predicate=predicate))
        return cache[key]

    def _existing_naac_claim(
        self,
        cache: dict[tuple[int, str], list[Any]],
        entity_id: int,
        predicate: str,
        value: Any,
    ) -> bool:
        wanted = self._claim_value_key(value)
        return any(
            self._claim_value_key(getattr(claim, "value", None)) == wanted
            for claim in self._active_naac_claims(cache, entity_id, predicate)
        )

    def _ingest_naac_directory(
        self,
        document: Any,
        snapshot: Any,
        payload: bytes,
        *,
        config: NaacDirectoryConfig,
        source_id: str | None,
        summary: RunSummary,
    ) -> bool:
        """Turn directory rows into sourced claims, joined to exact entities.

        One extraction per parse records the whole sheet text and every
        unaligned row (UNKNOWN is a value). A row with no exact entity gets no
        claim at all: misattributing a grade to a similarly named institution is
        worse than leaving it unknown. Re-ingest is idempotent (same
        entity/predicate/value is kept) and a changed value appends a new claim
        that supersedes the old one. Returns whether the document is fully
        ingested (a rejected payload or a missing claim repository is not).
        """
        url = getattr(document, "url", None)
        try:
            parsed = parse_naac_directory(
                payload, field_map=config.field_map, filename=str(url or "")
            )
        except NaacDirectoryError as exc:
            summary.bump("rejected")
            summary.outcomes.append(
                {
                    "document_id": getattr(document, "id", None),
                    "url": url,
                    "outcome": "rejected",
                    "reason": str(exc),
                }
            )
            return False

        text, rendered = render_records(parsed.records)
        summary.bump("naac_rows", len(rendered))
        summary.bump("naac_rows_dropped", len(parsed.dropped))
        if self.claims is None or self.extractions is None:
            summary.bump("naac_claims_skipped")
            return False

        unaligned: list[dict[str, Any]] = []
        pending: list[tuple[Any, Any, Any]] = []  # (ClaimCreate, join, spec)
        seen: set[tuple[int, str, str]] = set()
        existing: dict[tuple[int, str], list[Any]] = {}
        aligned = 0
        for row in rendered:
            join = resolve_row_entity(
                row.record,
                aishe_lookup=self.entities.find_by_aishe_code,
                name_lookup=self._entity_ids_by_name,
            )
            if join.entity_id is None:
                summary.bump("naac_rows_unaligned")
                unaligned.append(
                    {
                        "university": row.record.university,
                        "state": row.record.state,
                        "sheet": row.record.sheet,
                        "row": row.record.row_number,
                        "aishe_code": row.record.aishe_code,
                        **join.as_structure(),
                    }
                )
                continue
            aligned += 1
            summary.bump("naac_rows_aligned")
            for spec in claim_specs(row, predicates=config.predicates):
                key = (join.entity_id, spec.predicate, self._claim_value_key(spec.value))
                if key in seen:
                    summary.bump("naac_claims_duplicate")
                    continue
                seen.add(key)
                if self._existing_naac_claim(existing, join.entity_id, spec.predicate, spec.value):
                    summary.bump("naac_claims_existing")
                    continue
                qualifier = {
                    "source_id": source_id,
                    "source_url": url,
                    "family": config.family,
                    "document_kind": config.document_kind,
                    "body": "NAAC",
                    "sheet": row.record.sheet,
                    "row": row.record.row_number,
                    "university": row.record.university,
                    "state": row.record.state,
                    "cgpa": row.record.cgpa,
                    "valid_until_raw": row.record.valid_until_raw,
                    "aishe_code": row.record.aishe_code,
                    "join": join.as_structure(),
                }
                claim = ClaimCreate(
                    extraction_id=0,
                    entity_id=join.entity_id,
                    predicate=spec.predicate,
                    value=spec.value,
                    unit=spec.unit,
                    qualifier=qualifier,
                    quote=spec.quote,
                    char_start=spec.char_start,
                    char_end=spec.char_end,
                    confidence=1.0,
                    observed_at=getattr(snapshot, "fetched_at", None),
                    method="extracted",
                )
                pending.append((claim, join, spec))

        previous = self._naac_extraction(document.id)
        if not pending and previous is not None:
            summary.bump("naac_extraction_existing")
            return True
        structure = {
            "source_id": source_id,
            "source_url": url,
            "family": config.family,
            "document_kind": config.document_kind,
            "join_key": "aishe_code_then_exact_normalised_name",
            "rows": len(rendered),
            "rows_aligned": aligned,
            "rows_unaligned": len(unaligned),
            "dropped": list(parsed.dropped),
            "unaligned": unaligned,
            "claims": len(pending),
        }
        if previous is not None:
            structure["supersedes_extraction_id"] = previous.id
        extraction = self.extractions.create(
            ExtractionCreate(
                snapshot_id=snapshot.id,
                tool=NAAC_DIRECTORY_TOOL,
                tool_version=NAAC_DIRECTORY_TOOL_VERSION,
                text=text,
                structure=structure,
            )
        )
        superseded = 0
        for claim, _join, spec in pending:
            stored = self.claims.create(claim.model_copy(update={"extraction_id": extraction.id}))
            # A newer directory release replaces the old value: append the new
            # claim, then point every active claim of this same directory
            # document for that (entity, predicate) at it (invariant 8). Claims
            # from other sources (a NAAC certificate, a UGC letter) are never
            # superseded by a spreadsheet row.
            for old in self._active_naac_claims(existing, stored.entity_id, spec.predicate):
                qualifier = getattr(old, "qualifier", None) or {}
                if qualifier.get("document_kind") != config.document_kind:
                    continue
                if qualifier.get("source_url") != url:
                    continue
                if self._claim_value_key(getattr(old, "value", None)) == self._claim_value_key(
                    stored.value
                ):
                    continue
                self.claims.supersede(old.id, stored.id)
                superseded += 1
            existing.setdefault((stored.entity_id, spec.predicate), []).append(stored)
            verifier = getattr(self.claims, "record_verification", None)
            if verifier is not None:
                verifier(
                    stored.id,
                    ClaimVerification(
                        status="supported",
                        verified_by="naac_directory_row",
                        notes={
                            "verifier": "structured_inventory",
                            "field": spec.field,
                            "sheet": claim.qualifier["sheet"],
                            "row": claim.qualifier["row"],
                        },
                    ),
                )
        summary.bump("naac_claims", len(pending))
        if superseded:
            summary.bump("naac_claims_superseded", superseded)
        return True

    def _upsert_entity(self, record: Any, *, source_id: str | None) -> tuple[Any | None, bool]:
        normalised = record.normalised_name
        if not normalised:
            return None, False
        # The source declaration decides what a row is: a clinical directory
        # creates hospitals, an institution inventory creates institutions.
        # Matching is scoped to that kind, so a hospital name can never update
        # (or merge into) an institution row, and vice versa.
        kind = entity_kind_for_source(self._source(source_id))
        existing = None
        finder = getattr(self.entities, "find_normalised", None)
        if finder is not None:
            existing = finder(kind, normalised)
        if existing is None:
            existing = self.entities.find(kind, record.name)
        if existing is not None:
            update = getattr(self.entities, "update_details", None)
            if update is not None:
                existing = (
                    update(
                        existing.id,
                        state=record.state,
                        institution_type=record.institution_type,
                        website_url=record.website,
                        aishe_code=getattr(record, "aishe_code", None),
                    )
                    or existing
                )
            return existing, False

        keys = blocking_key(record.name, record.state)
        created = self.entities.create(
            EntityCreate(
                kind=kind,
                canonical_name=record.name,
                country=record.country,
                state=record.state,
                status="active",
                normalised_name=normalised,
                blocking_key=keys[0] if keys else None,
                website_url=record.website,
                institution_type=record.institution_type,
                aishe_code=getattr(record, "aishe_code", None),
            )
        )
        return created, True

    # ------------------------------------------------- recognition claims
    def _existing_recognition_claim(self, entity_id: int, status: str) -> Any | None:
        finder = getattr(self.claims, "list_for_entity", None)
        if finder is None:
            return None
        # Superseded rows count as existing: the evidence was already recorded
        # and reconciled away, so re-ingesting the same payload must not
        # re-create it (that would supersede a fresh duplicate on every run).
        # The comparison is on the PRINTED status (qualifier raw_value): the
        # claim value is normalised, but 2(f) and 12B are different evidence
        # even though both read as recognised -- the reconciler ranks them.
        for claim in finder(
            entity_id,
            predicate=RECOGNITION_PREDICATE,
            include_superseded=True,
            limit=200,
        ):
            if raw_recognition_value(claim) == status:
                return claim
        return None

    def _put_recognition_claim(
        self,
        document: Any,
        record: Any,
        entity: Any,
        *,
        source_id: str | None,
        summary: RunSummary,
        extraction: dict[str, int | None],
        row_index: JsonRowIndex,
        field_map: InventoryFieldMap,
    ) -> bool:
        """Persist UGC 2(f)/12(B) status as a sourced claim, not a dropped field.

        The value already lives in the inventory JSON; the claim points into
        that exact JSON text (invariant 3) and is verified deterministically
        because the field is structured, not model-read. A re-ingest is
        idempotent: an existing claim with the same value is kept, superseded
        or not. Duplicate rows for one institution are reconciled after the
        document loop (:meth:`_reconcile_recognition_claims`): the strongest
        status stays current, the rest are superseded, never deleted.
        A row whose span cannot be located is recorded as unaligned, never
        attributed to the first look-alike.
        """
        status = (getattr(record, "status", None) or "").strip()
        if not status or entity is None:
            return False
        if self.claims is None or self.extractions is None:
            summary.bump("recognition_claims_skipped")
            return False
        if self._existing_recognition_claim(entity.id, status) is not None:
            summary.bump("recognition_claims_existing")
            return False
        span = row_index.row_member_span(
            name_field=field_map.name,
            name=record.name,
            value_field=field_map.status or "status",
            value=status,
        )
        if span is None:
            summary.bump("recognition_unaligned")
            summary.outcomes.append(
                {
                    "document_id": getattr(document, "id", None),
                    "source_id": source_id,
                    "url": getattr(document, "url", None),
                    "outcome": "recognition_unaligned",
                    "reason": "status_span_not_found",
                    "name": record.name,
                    "status": status,
                }
            )
            return False
        quote, char_start, char_end = span
        snapshot = self.snapshots.latest_for_document(document.id)
        if snapshot is None:
            return False
        if extraction.get("id") is None:
            created = self.extractions.create(
                ExtractionCreate(
                    snapshot_id=snapshot.id,
                    tool="fmd.ingest.inventory",
                    tool_version=INVENTORY_EXTRACTOR_VERSION,
                    text=row_index.text,
                    structure={"source_id": source_id, "inventory_field": "status"},
                )
            )
            extraction["id"] = created.id
        # The printed status is the evidence; the value is normalised into the
        # scoring vocabulary (fmd.recognition) and the raw string stays in the
        # qualifier so ranking, re-ingest idempotency and provenance all read
        # the original wording.
        parsed = parse_recognition_value(status)
        claim = self.claims.create(
            ClaimCreate(
                extraction_id=int(extraction["id"]),
                entity_id=entity.id,
                predicate=RECOGNITION_PREDICATE,
                value=parsed.value if parsed.kind != "unknown" else status,
                unit="text",
                qualifier={
                    "source_id": source_id,
                    "inventory_field": INVENTORY_STATUS_FIELD,
                    "source_url": getattr(document, "url", None),
                    # The row identity that this claim came from: reconciliation
                    # needs it to tell a duplicate row from an ER merge of two
                    # same-named institutions (the entity's own state is the
                    # last write, not each row's).
                    "institution_name": record.name,
                    "state": record.state,
                    **parsed.as_qualifier(),
                },
                quote=quote,
                char_start=char_start,
                char_end=char_end,
                confidence=1.0,
                observed_at=getattr(snapshot, "fetched_at", None),
                method="extracted",
            )
        )
        verifier = getattr(self.claims, "record_verification", None)
        if verifier is not None:
            verifier(
                claim.id,
                ClaimVerification(
                    status="supported",
                    verified_by="ugc_inventory_json",
                    notes={
                        "verifier": "structured_inventory",
                        "structured_version": STRUCTURED_INVENTORY_VERSION,
                        "field": "status",
                    },
                ),
            )
        return True

    # ------------------------------------------------- recognition reconcile
    def _reconcile_recognition_claims(self, *, summary: RunSummary) -> None:
        """Collapse an entity's duplicate inventory recognition rows to one.

        The UGC payload repeats an institution with different statuses; ingest
        is append-only, so all of them stayed current. The strongest status
        wins (:mod:`fmd.ingest.recognition` documents the UGC-derived order),
        the rest are retired with ``superseded_by`` and keep their spans. An
        entity whose rows disagree on institution name or state is flagged for
        human review instead of guessing: that shape is an ER merge, not a
        duplicate row. Idempotent: a reconciled entity has one current row and
        a flagged one keeps its marker, so a re-run changes nothing.
        """
        if self.claims is None:
            return
        groups = getattr(self.claims, "duplicate_entity_ids", None)
        supersede = getattr(self.claims, "supersede", None)
        if groups is None or supersede is None:
            return
        indexes: dict[int, JsonRowIndex] = {}
        for entity_id in groups(RECOGNITION_PREDICATE):
            current = [
                claim
                for claim in self.claims.list_for_entity(
                    entity_id, predicate=RECOGNITION_PREDICATE, limit=200
                )
                if getattr(claim, "verified_by", None) != HUMAN_DECIDER
            ]
            # Free-text recognition claims (NAAC grade sentences, the same
            # status quoted from two documents) never reach the UGC ranker:
            # identical normalised values are one fact, so the strongest copy
            # stays current and the rest are superseded (invariant 8: never
            # deleted, their spans keep resolving).
            retired = self._dedupe_recognition_values(current, supersede, summary)
            rows = [
                claim
                for claim in current
                if claim.id not in retired and _is_inventory_status_claim(claim)
            ]
            if len(rows) < 2:
                continue
            decision = decide_recognition(
                [self._recognition_row(claim, indexes=indexes) for claim in rows]
            )
            if decision.action == "supersede" and decision.winner_id is not None:
                for old_id in decision.superseded_ids:
                    supersede(old_id, decision.winner_id)
                summary.bump("recognition_claims_reconciled")
                summary.bump("recognition_claims_superseded", len(decision.superseded_ids))
            elif decision.action == "needs_review":
                summary.bump(
                    "recognition_claims_needs_review",
                    self._flag_recognition_review(rows, reason=decision.reason),
                )

    def _dedupe_recognition_values(
        self, claims: list[Any], supersede: Any, summary: RunSummary
    ) -> set[int]:
        """Supersede claims that restate the same recognition fact; return ids.

        Identity is :meth:`ParsedRecognition.identity`: the same UGC component
        set (12B == 2(f) & 12B) or the same NAAC grade. Different values are
        left alone -- they are a contradiction for a human, not a duplicate.
        Inventory rows are skipped: the UGC ranker picks their winner with the
        documented strength order. The strongest copy (confidence, then the
        earliest claim) stays current.
        """
        groups: dict[tuple[str, tuple[str, str]], list[Any]] = {}
        for claim in claims:
            if _is_inventory_status_claim(claim) or _review_requested(claim):
                continue
            parsed = parse_recognition_value(raw_recognition_value(claim))
            groups.setdefault((str(claim.predicate), parsed.identity()), []).append(claim)
        retired: set[int] = set()
        for rows in groups.values():
            if len(rows) < 2:
                continue
            keeper = max(
                rows,
                key=lambda claim: (
                    float(getattr(claim, "confidence", 0.0) or 0.0),
                    -int(claim.id),
                ),
            )
            for old in rows:
                if old.id == keeper.id:
                    continue
                supersede(int(old.id), int(keeper.id))
                retired.add(int(old.id))
            summary.bump("recognition_claims_deduped", len(rows) - 1)
        return retired

    def _recognition_row(self, claim: Any, *, indexes: dict[int, JsonRowIndex]) -> RecognitionRow:
        """The claim plus the inventory row identity it came from.

        New claims carry the identity in their qualifier. Older rows do not, so
        it is recovered from the extraction text: the claim span is the exact
        status fragment and ``JsonRowIndex`` finds the object that owns it.
        """
        qualifier = getattr(claim, "qualifier", None) or {}
        name = qualifier.get("institution_name")
        state = qualifier.get("state")
        if name is None and state is None:
            name, state = self._identity_from_span(claim, indexes=indexes)
        return RecognitionRow(
            claim_id=int(claim.id),
            # Rank the PRINTED status: the claim value is normalised, and
            # "recognised" carries no 12(B)/Section-III component to rank.
            status=raw_recognition_value(claim),
            institution_name=name,
            state=state,
        )

    def _identity_from_span(
        self, claim: Any, *, indexes: dict[int, JsonRowIndex]
    ) -> tuple[str | None, str | None]:
        """``(name, state)`` of the inventory row around a legacy claim span."""
        getter = getattr(self.extractions, "get", None)
        if getter is None:
            return None, None
        extraction = getter(getattr(claim, "extraction_id", None))
        if extraction is None:
            return None, None
        qualifier = getattr(claim, "qualifier", None) or {}
        field_map = self._inventory_field_map(qualifier.get("source_id"))
        if field_map is None:
            return None, None
        key = int(extraction.id)
        index = indexes.get(key)
        if index is None:
            index = JsonRowIndex.build(str(extraction.text or ""))
            indexes[key] = index
        bounds = index.enclosing_object(int(claim.char_start))
        if bounds is None:
            return None, None
        try:
            row = json.loads(index.text[bounds[0] : bounds[1]])
        except json.JSONDecodeError:
            return None, None
        if not isinstance(row, dict):
            return None, None
        state = _text(row.get(field_map.state)) if field_map.state else None
        return _text(row.get(field_map.name)), state

    def _inventory_field_map(self, source_id: str | None) -> InventoryFieldMap | None:
        source = self._source(source_id)
        if source is None:
            return None
        try:
            return InventoryFieldMap.from_source(source)
        except InventoryPayloadError:
            return None

    def _flag_recognition_review(self, rows: list[Any], *, reason: str | None) -> int:
        """Route an ambiguous entity's rows to the human queue; return count.

        The claim content and its verdict are untouched: the ambiguity is
        *between* claims, not about one quote, so a supported claim stays
        supported (and keeps its verifier). The request is recorded in
        ``verification_notes[RECONCILER]``; the claim review queue surfaces it
        and the verifier skips it (``ClaimsRepo.list_unverified``), so the same
        rows are not re-verified every cycle. Rows already marked for this
        exact candidate set are left alone, so a re-run is a no-op.
        """
        recorder = getattr(self.claims, "record_verification", None)
        if recorder is None:
            return 0
        candidates = sorted(int(row.id) for row in rows)
        flagged = 0
        for claim in rows:
            notes = dict(getattr(claim, "verification_notes", None) or {})
            marker = notes.get(RECONCILER)
            if (
                isinstance(marker, dict)
                and marker.get("decision") == "needs_review"
                and marker.get("candidates") == candidates
            ):
                continue
            previous = marker.get("previous") if isinstance(marker, dict) else None
            if previous is None:
                verified_at = getattr(claim, "verified_at", None)
                previous = {
                    "verification_status": getattr(claim, "verification_status", None),
                    "verified_by": getattr(claim, "verified_by", None),
                    "verified_at": verified_at.isoformat() if verified_at else None,
                }
            notes[RECONCILER] = {
                "decision": "needs_review",
                "reason": reason,
                "candidates": candidates,
                "requested_at": datetime.now(UTC).isoformat(),
                "previous": previous,
            }
            recorder(
                claim.id,
                ClaimVerification(
                    status=getattr(claim, "verification_status", None) or "unverified",
                    verified_by=getattr(claim, "verified_by", None),
                    # Keep the content-verification timestamp; the marker's
                    # requested_at records when review was asked for.
                    verified_at=getattr(claim, "verified_at", None),
                    notes=notes,
                ),
            )
            flagged += 1
        return flagged

    def _put_aliases(self, entity_id: int, record: Any, *, source_id: str | None) -> int:
        writer = getattr(self.aliases, "create_if_missing", None)
        if writer is None:
            return 0
        written = 0
        for acronym in record.acronyms:
            row = writer(
                AliasCreate(
                    entity_id=entity_id,
                    alias=acronym,
                    alias_type="acronym",
                    source_id=source_id,
                    confidence=0.8,
                )
            )
            if row is not None:
                written += 1
        return written

    def _put_domain(
        self,
        entity: Any,
        record: Any,
        *,
        source_id: str | None,
        reason_prefix: str | None = None,
    ) -> bool:
        domain = domain_from_website(record.website)
        url = seed_url(record.website)
        if domain is None or url is None:
            return False
        score = priority_for(
            institution_type=record.institution_type,
            has_website=True,
            weights=self._weights(),
        )
        reason = ";".join(part for part in (reason_prefix, ",".join(score.reasons) or None) if part)
        self.domains.upsert(
            InstitutionDomainSeed(
                domain=domain,
                seed_url=url,
                entity_id=getattr(entity, "id", None),
                discovered_by=source_id,
                priority=score.priority,
                reason=reason or None,
            )
        )
        return True

    def _weights(self) -> TargetWeights:
        source = self._institution_source()
        if source is None:
            return TargetWeights()
        try:
            return TargetWeights.from_source(source)
        except Exception:  # pragma: no cover - defensive registry read
            return TargetWeights()

    def _recrawl_policy(self) -> tuple[float | None, str | None]:
        """Recrawl cadence and cap fingerprint from the institution source.

        ``recrawl_after_days`` defaults to the source's own ``cadence_days``
        (90 for institution sites) so the registry stays the single authority.
        ``caps_version`` is an opaque string the source declares; a change means
        the per-domain page/document caps moved and a planned domain is due
        again immediately.
        """
        source = self._institution_source()
        if source is None:
            return None, None
        params = params_from_source(source)
        raw = params.get("recrawl_after_days", getattr(source, "cadence_days", None))
        try:
            days = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            days = None
        caps = params.get("caps_version")
        return days, (str(caps) if caps else None)

    def _select_targets(self, *, summary: RunSummary) -> list[_Target]:
        weights = self._weights()
        recrawl_after_days, caps_version = self._recrawl_policy()
        # No limit: the whole backlog is ranked. A fixed window ordered by the
        # *stored* priority would cut off exactly the health-sciences domains
        # this ranking exists to lift (they sit low in the old type-only order),
        # so they must be in the scored set before the cap is applied.
        if recrawl_after_days is None:
            candidates = self.domains.list_candidates(limit=None)
        else:
            candidates = self.domains.list_candidates(
                limit=None,
                recrawl_after_days=recrawl_after_days,
                caps_version=caps_version,
            )
        naac = list(self.naac_domains() if callable(self.naac_domains) else ())
        # Institutions that demonstrably run a programme in our scope are the
        # whole point of discovery: crawl them before the rest of the universe.
        programme_entities = self._programme_entity_ids()
        seat_matrix_entities = self._seat_matrix_entity_ids(weights)
        alias_names = self._alias_names_by_entity()
        targets: list[_Target] = []
        for row in candidates:
            entity = None
            if getattr(row, "entity_id", None) is not None:
                getter = getattr(self.entities, "get", None)
                entity = getter(row.entity_id) if getter is not None else None
            entity_id = getattr(row, "entity_id", None)
            names: list[str] = []
            canonical = getattr(entity, "canonical_name", None)
            if canonical:
                names.append(str(canonical))
            if entity_id is not None:
                names.extend(alias_names.get(int(entity_id), ()))
            targets.append(
                _Target(
                    domain=row.domain,
                    seed_url=row.seed_url,
                    entity_id=entity_id,
                    institution_type=getattr(entity, "institution_type", None),
                    priority=int(getattr(row, "priority", 0) or 0),
                    has_programme=(
                        entity_id is not None
                        and (
                            int(entity_id) in programme_entities
                            or int(entity_id) in seat_matrix_entities
                        )
                    ),
                    names=tuple(names),
                )
            )
        ranked = rank_targets(targets, weights=weights, naac_domains=naac)
        selected = ranked[: weights.max_domains_per_run]
        # Persist the effective priority: admission (promote/list_for_cycle)
        # orders on the stored column, so a score computed only in memory would
        # be discarded the moment the batch is marked queued and the queue would
        # fall back to the old type-only (effectively alphabetical) order.
        for entry in selected:
            stored = int(getattr(entry.candidate, "priority", 0) or 0)
            if entry.priority > stored:
                self.domains.set_priority(
                    entry.domain,
                    entry.priority,
                    reason=";".join(entry.reasons) or None,
                )
            summary.bump(f"domains_queued.band.{priority_band(entry.reasons)}")
        return [entry.candidate for entry in selected]

    def _alias_names_by_entity(self) -> dict[int, list[str]]:
        """Alias text grouped by entity, for registry-declared name weights."""
        lister = getattr(self.aliases, "list_all", None)
        if lister is None:
            return {}
        grouped: dict[int, list[str]] = {}
        for alias in lister():
            entity_id = getattr(alias, "entity_id", None)
            name = getattr(alias, "alias", None)
            if entity_id is not None and name:
                grouped.setdefault(int(entity_id), []).append(str(name))
        return grouped

    def _programme_entity_ids(self) -> set[int]:
        """Institution ids with a materialised in-scope programme."""
        if self.programmes is None:
            return set()
        finder = getattr(self.programmes, "in_scope_institution_ids", None)
        if finder is None:
            return set()
        return {int(value) for value in finder() if value is not None}

    def _seat_matrix_entity_ids(self, weights: TargetWeights) -> set[int]:
        """Institution ids with a live, supported seat-matrix claim.

        A programme row is the materialised form, but a seat matrix can be
        verified before scoping runs; both are "this institution runs a
        programme". Predicates are registry data on the institution source.
        """
        predicates = tuple(getattr(weights, "programme_predicates", ()) or ())
        if self.claims is None or not predicates:
            return set()
        finder = getattr(self.claims, "entity_ids_for_predicates", None)
        if finder is None:
            return set()
        return {int(value) for value in finder(predicates) if value is not None}


class ProgrammeStage:
    """Verified claims -> ``programmes`` rows (idempotent, sourced).

    Scoring selects from ``programmes``, so an un-materialised evidence table
    produces an empty shortlist by construction. This stage is the missing
    link. It refuses:

    * unverified/rejected/superseded claims (``materialisation_claims`` filters
      them in SQL, the pure mapper re-checks);
    * claims from navigation documents, and from inventory documents unless
      they are institution-scoped recognition (same SQL filter: a regulator
      directory is the authoritative source for an institution's recognition);
    * claims whose entity is not a resolvable institution;
    * any attribute without a claim (the column stays NULL).

    The registry block is ``params.programme_mapping`` on the institution-site
    source; predicate names, credential rules, recognition values and the
    name-alias table are all data.
    """

    def __init__(
        self,
        *,
        programmes: Any,
        entities: Any,
        registry: Any | None = None,
        sources: Any | None = None,
        mapping: ProgrammeMapping | None = None,
        database: Any | None = None,
    ) -> None:
        self.programmes = programmes
        self.entities = entities
        self.registry = registry
        self.sources = {str(getattr(source, "id", "")): source for source in (sources or ())}
        self._mapping = mapping
        #: Real DB handle when built ``from_database`` (the seats-gapfill sink
        #: is wired from it); ``None`` for fakes/offline stages, which stay inert.
        self.database = database

    @classmethod
    def from_database(cls, database: Any, registry: Any) -> ProgrammeStage:
        from fmd.db.repositories import EntitiesRepo, ProgrammesRepo

        return cls(
            programmes=ProgrammesRepo(database),
            entities=EntitiesRepo(database),
            registry=registry,
            sources=getattr(getattr(registry, "sources", None), "sources", ()) or (),
            database=database,
        )

    def mapping(self) -> ProgrammeMapping:
        if self._mapping is not None:
            return self._mapping
        source = self._institution_source()
        if source is None:
            # No registry: use the committed defaults (they are data, not logic).
            return ProgrammeMapping.from_params(None)
        return ProgrammeMapping.from_source(source)

    def _institution_source(self) -> Any | None:
        source = next(
            (
                candidate
                for candidate in self.sources.values()
                if getattr(candidate, "adapter", None) == INSTITUTION_ADAPTER
            ),
            None,
        )
        if source is not None:
            return source
        if self.registry is None:
            return None
        return next(
            (
                candidate
                for candidate in self.registry.sources.sources
                if getattr(candidate, "adapter", None) == INSTITUTION_ADAPTER
            ),
            None,
        )

    def run(self, *, summary: RunSummary) -> list[Any]:
        """Materialise through the shared implementation (``fmd.ingest.materialise``).

        The ``programmes`` pipeline stage runs ``fmd programmes materialise``,
        which calls the very same code against the same claim set, so claims
        discovered outside a crawl become programme rows too. ``force=True``
        keeps this stage's historical semantics: every draft is rewritten on
        every run, so an attribute whose claim disappeared cannot linger.
        """
        from fmd.ingest.materialise import materialise_stage_run

        return materialise_stage_run(self, summary=summary)


def _is_inventory_status_claim(claim: Any) -> bool:
    """Was this recognition claim written from a structured inventory row?"""
    qualifier = getattr(claim, "qualifier", None) or {}
    return str(qualifier.get("inventory_field", "")) == INVENTORY_STATUS_FIELD


def _review_requested(claim: Any) -> bool:
    """Did the reconciler ask a human to adjudicate this claim?"""
    notes = getattr(claim, "verification_notes", None) or {}
    marker = notes.get(RECONCILER)
    return isinstance(marker, dict) and marker.get("decision") == "needs_review"


def _text(value: Any) -> str | None:
    text = " ".join(str(value or "").split())
    return text or None


def _safe_counts(repo: Any) -> dict[str, int]:
    counter = getattr(repo, "counts_by_state", None)
    if counter is None:
        return {}
    try:
        return dict(counter())
    except Exception:  # pragma: no cover - observability only
        return {}


def _source_metrics(outcomes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-source parsed / unaligned / skipped metrics, derived from outcomes.

    One document can produce several outcomes (a payload whose claim span did
    not resolve is *unaligned*, not a skipped document), so each outcome
    declares its own kind and the metrics sum them instead of counting the file
    once under the loudest verdict. ``skip_reasons`` keeps the exact reason, so
    "skipped: 15" is never the only thing a run says.
    """
    metrics: dict[str, dict[str, Any]] = {}
    documents: dict[str, set[Any]] = {}
    for outcome in outcomes:
        source_id = str(outcome.get("source_id") or "unknown")
        row = metrics.setdefault(
            source_id,
            {
                "documents": 0,
                "parsed": 0,
                "unaligned": 0,
                "skipped": 0,
                "skip_reasons": {},
                "entities_created": 0,
                "entities_matched": 0,
                "domains": 0,
                "claims": 0,
                "fields": {},
            },
        )
        document_id = outcome.get("document_id")
        if document_id is not None:
            documents.setdefault(source_id, set()).add(document_id)
        kind = outcome.get("outcome")
        if kind in {"inventory", "college_list"}:
            row["parsed"] += int(outcome.get("parsed") or 0)
            row["unaligned"] += int(outcome.get("unaligned") or 0)
            row["entities_created"] += int(outcome.get("entities_created") or 0)
            row["entities_matched"] += int(outcome.get("entities_matched") or 0)
            row["domains"] += int(outcome.get("domains") or 0)
            row["claims"] += int(outcome.get("claims") or 0)
            for name, count in (outcome.get("fields") or {}).items():
                row["fields"][name] = row["fields"].get(name, 0) + int(count or 0)
        elif kind == "recognition_unaligned":
            row["unaligned"] += 1
        elif kind in {"skipped", "not_applicable", "rejected"}:
            row["skipped"] += 1
            reason = str(outcome.get("reason") or kind)
            row["skip_reasons"][reason] = row["skip_reasons"].get(reason, 0) + 1
    for source_id, row in metrics.items():
        row["documents"] = len(documents.get(source_id, ()))
    return metrics


__all__ = ["INSTITUTION_ADAPTER", "InventoryStage", "ProgrammeStage"]
