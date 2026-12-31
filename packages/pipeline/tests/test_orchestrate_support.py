"""Offline fakes for orchestration tests (no network, no Postgres).

Kept in a ``test_orchestrate*.py`` module so it ships with the orchestration
tests. The fakes implement the repository methods the orchestrator calls, using
the real record models so a schema/type change breaks the fake too.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from fmd.db.repositories import (
    ClaimCreate,
    ClaimRecord,
    DocumentRecord,
    DocumentUpsert,
    EntityCreate,
    EntityRecord,
    ExtractionCreate,
    ExtractionRecord,
    FrontierRecord,
    IngestMarkCreate,
    IngestMarkRecord,
    ProgrammeFilter,
    ProgrammeRecord,
    RetryStateRecord,
    ScoreCreate,
    ScoreRecord,
    SnapshotCreate,
    SnapshotRecord,
)
from fmd.discover.base import DocumentRef
from fmd.fetch.politeness import registrable_domain
from fmd.fetch.types import FetchRequest, FetchResult
from fmd.frontier.queue import Frontier, InMemoryCrawlStats, InMemoryFrontierRepo
from fmd.frontier.state import InMemoryDomainStateStore
from fmd.identifiers import compact_aishe_code


class FakeClock:
    def __init__(self) -> None:
        self._now = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return 0.0

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


def make_frontier(*, clock: FakeClock | None = None, **kwargs: Any) -> Frontier:
    clock = clock or FakeClock()
    return Frontier(
        InMemoryFrontierRepo(),
        stats=InMemoryCrawlStats(),
        domain_state=InMemoryDomainStateStore(),
        clock=clock,
        **kwargs,
    )


@dataclass
class FakeSource:
    id: str
    adapter: str = "institution_site"
    kind: str = "institution"
    enabled: bool = True
    seeds: list[str] = field(default_factory=list)
    params: dict[str, Any] | None = None
    base_url: str | None = None


class FakeAdapter:
    def __init__(
        self, refs: Iterable[DocumentRef] | None = None, *, error: Exception | None = None
    ):
        self.refs = list(refs or [])
        self.error = error
        self.calls = 0

    def fetch(
        self,
        *,
        domains: Iterable[str] | None = None,
        domain_provider: Any = None,
    ) -> list[DocumentRef]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        if domain_provider is not None:
            # A discovery-only stand-in has no per-seed walk: it takes every
            # domain the caller admits while its budget lasts.
            while domain_provider() is not None:
                pass
        return list(self.refs)


class FakeFetcher:
    """Deterministic fetch ladder stand-in keyed by URL."""

    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.requests: list[FetchRequest] = []

    def fetch(self, request: FetchRequest | str) -> FetchResult:
        req = request if isinstance(request, FetchRequest) else FetchRequest(url=str(request))
        self.requests.append(req)
        value = self.responses.get(req.url)
        if value is None:
            return FetchResult(url=req.url, final_url=req.url, status=0, error="no_fake_response")
        if callable(value):
            value = value(req)
        if isinstance(value, bytes):
            return FetchResult(url=req.url, final_url=req.url, status=200, body=value)
        return value


class ProbeFetcher:
    """Thread-safe fetch spy: overlap per domain and overall, in call order.

    The crawl drain runs distinct domains in parallel, so a test must be able
    to prove real overlap: with a ``gate`` barrier the fetches only pass when
    the expected ones are in flight together, and ``max_running`` records the
    observed per-domain overlap either way.
    """

    def __init__(self, *, gate: threading.Barrier | None = None) -> None:
        self.gate = gate
        self._lock = threading.Lock()
        self.calls: list[str] = []
        self.running: dict[str, int] = {}
        self.max_running: dict[str, int] = {}
        self.max_total = 0
        self._total = 0

    def fetch(self, request: FetchRequest) -> FetchResult:
        domain = registrable_domain(request.url)
        with self._lock:
            self.calls.append(request.url)
            self.running[domain] = self.running.get(domain, 0) + 1
            self.max_running[domain] = max(self.max_running.get(domain, 0), self.running[domain])
            self._total += 1
            self.max_total = max(self.max_total, self._total)
        try:
            if self.gate is not None:
                # Bounded: a serial run breaks the barrier instead of hanging.
                self.gate.wait(timeout=5)
            return response(
                request.url, body=f"body {request.url}", headers={"content-type": "text/plain"}
            )
        finally:
            with self._lock:
                self.running[domain] -= 1
                self._total -= 1


def response(
    url: str,
    *,
    body: bytes | str = b"",
    status: int = 200,
    headers: dict[str, str] | None = None,
    tier: str = "httpx",
) -> FetchResult:
    payload = body.encode("utf-8") if isinstance(body, str) else body
    return FetchResult(
        url=url,
        final_url=url,
        status=status,
        headers=dict(headers or {}),
        body=payload,
        fetcher_tier=tier,
    )


def memory_record_retry(
    rows: dict[tuple[str, int, str], RetryStateRecord],
    subject_kind: str,
    subject_id: int,
    *,
    stage: str,
    reason: str | None,
    max_attempts: int,
    backoff_s: int,
    max_backoff_s: int,
) -> RetryStateRecord:
    """In-memory mirror of the ``retry_state`` upsert (same backoff formula)."""
    key = (subject_kind, subject_id, stage)
    prior = rows.get(key)
    attempts = (prior.attempts if prior is not None else 0) + 1
    delay = min(backoff_s * (2 ** (attempts - 1)), max_backoff_s)
    now = datetime.now(UTC)
    record = RetryStateRecord(
        subject_kind=subject_kind,
        subject_id=subject_id,
        stage=stage,
        attempts=attempts,
        max_attempts=max_attempts,
        next_retry_at=now + timedelta(seconds=delay),
        last_reason=reason,
        last_attempt_at=now,
        updated_at=now,
        # A new failure re-arms a settled verdict, exactly like the SQL upsert.
        terminal=False,
    )
    rows[key] = record
    return record


class MemoryDocuments:
    def __init__(self) -> None:
        self.rows: dict[str, DocumentRecord] = {}
        self._next = 1
        self.retries: dict[tuple[str, int, str], RetryStateRecord] = {}
        #: Ingest markers keyed on (document id, extractor), like document_ingests.
        self.ingest_marks: dict[tuple[int, str], IngestMarkRecord] = {}
        #: Documents a human ever reviewed (the real repo reads review_audit).
        self.human_reviews: set[int] = set()
        #: Snapshot rows for duplicate-identity lookups (the real repo joins
        #: ``snapshots``); wired by the harness, ``None`` disables the lookup.
        self.snapshots: MemorySnapshots | None = None

    def record_retry(
        self,
        document_id: int,
        *,
        stage: str,
        reason: str | None,
        max_attempts: int,
        backoff_s: int,
        max_backoff_s: int,
    ) -> RetryStateRecord:
        return memory_record_retry(
            self.retries,
            "document",
            document_id,
            stage=stage,
            reason=reason,
            max_attempts=max_attempts,
            backoff_s=backoff_s,
            max_backoff_s=max_backoff_s,
        )

    def settle_retry(
        self, document_id: int, *, stage: str, reason: str | None = None
    ) -> RetryStateRecord:
        """In-memory mirror of the terminal upsert (idempotent, no attempt)."""
        key = ("document", document_id, stage)
        prior = self.retries.get(key)
        now = datetime.now(UTC)
        record = RetryStateRecord(
            subject_kind="document",
            subject_id=document_id,
            stage=stage,
            attempts=prior.attempts if prior is not None else 0,
            max_attempts=prior.max_attempts if prior is not None else 1,
            next_retry_at=prior.next_retry_at if prior is not None else now,
            last_reason=reason or (prior.last_reason if prior is not None else None),
            last_attempt_at=prior.last_attempt_at if prior is not None else None,
            updated_at=now,
            terminal=True,
        )
        self.retries[key] = record
        return record

    def clear_retry(self, document_id: int, *, stage: str) -> int:
        return 1 if self.retries.pop(("document", document_id, stage), None) else 0

    def get_retry(self, document_id: int, *, stage: str) -> RetryStateRecord | None:
        return self.retries.get(("document", document_id, stage))

    def list_exhausted_retries(
        self, *, stages: tuple[str, ...] = ("acquire", "plan"), limit: int = 500
    ) -> list[RetryStateRecord]:
        """Mirror of the legacy repair scan: spent rows not yet settled."""
        rows = [
            record
            for (kind, _subject_id, stage), record in self.retries.items()
            if kind == "document"
            and stage in stages
            and not record.terminal
            and record.attempts >= record.max_attempts
        ]
        rows.sort(
            key=lambda record: (
                record.updated_at or datetime.min.replace(tzinfo=UTC),
                record.subject_id,
                record.stage,
            )
        )
        return rows[:limit]

    def get_ingest_mark(self, document_id: int, *, extractor: str) -> IngestMarkRecord | None:
        return self.ingest_marks.get((document_id, extractor))

    def record_ingest_mark(self, mark: IngestMarkCreate) -> IngestMarkRecord:
        record = IngestMarkRecord(**mark.model_dump(), ingested_at=datetime.now(UTC))
        self.ingest_marks[(mark.document_id, mark.extractor)] = record
        return record

    def has_human_review(self, document_id: int) -> bool:
        return document_id in self.human_reviews

    def upsert(self, document: DocumentUpsert) -> DocumentRecord:
        existing = self.rows.get(document.url)
        if existing is None:
            data = document.model_dump()
            data["first_seen"] = data.get("first_seen") or datetime.now(UTC)
            data["last_seen"] = data.get("last_seen") or datetime.now(UTC)
            record = DocumentRecord(**data, id=self._next)
            self._next += 1
            self.rows[document.url] = record
            return record
        updates: dict[str, Any] = {}
        for key, value in document.model_dump().items():
            if value is not None:
                updates[key] = value
        merged = existing.model_copy(update=updates)
        self.rows[document.url] = merged
        return merged

    def get(self, document_id: int) -> DocumentRecord | None:
        return next((row for row in self.rows.values() if row.id == document_id), None)

    def get_by_url(self, url: str) -> DocumentRecord | None:
        return self.rows.get(url)

    def duplicate_canonical(self, document_id: int) -> int | None:
        """Mirror of ``DocumentsRepo.duplicate_canonical`` over the fake rows."""
        if self.snapshots is None:
            return None
        mine = self.snapshots.latest_for_document(document_id)
        if mine is None:
            return None
        group = []
        for row in self.rows.values():
            if (row.role or "evidence") != "evidence":
                continue
            latest = self.snapshots.latest_for_document(row.id)
            if latest is not None and latest.sha256 == mine.sha256:
                group.append(row.id)
        return min(group) if group else None

    def set_plan(
        self,
        document_id: int,
        *,
        source_id: str | None = None,
        extraction_family: str | None,
        entity_id: int | None,
        plan_state: str,
        plan_confidence: float | None = None,
        plan_reason: str | None = None,
        role: str | None = None,
        kind: str | None = None,
    ) -> DocumentRecord | None:
        record = self.get(document_id)
        if record is None:
            return None
        updates: dict[str, Any] = {
            "extraction_family": extraction_family,
            "entity_id": entity_id,
            "plan_state": plan_state,
            "plan_confidence": plan_confidence,
            "plan_reason": plan_reason,
        }
        if source_id is not None:
            updates["source_id"] = source_id
        if role is not None:
            updates["role"] = role
        if kind is not None:
            updates["kind"] = kind
        merged = record.model_copy(update=updates)
        self.rows[merged.url] = merged
        return merged

    def list_by_role(self, role: str, *, limit: int = 100) -> list[DocumentRecord]:
        return [row for row in self.rows.values() if (row.role or "evidence") == role][:limit]

    def count_unplanned(self) -> dict[str, int]:
        """Mirror of the repo's partition: actionable backlog vs settled/parked."""
        counts: dict[str, int] = {}
        for row in self.rows.values():
            if (row.role or "evidence") != "evidence":
                reason = "not_applicable"
            elif (row.plan_reason or "").startswith("duplicate_of:"):
                reason = "duplicate"
            else:
                record = self.retries.get(("document", row.id, "plan"))
                settled = record is not None and (
                    bool(record.terminal) or record.attempts >= record.max_attempts
                )
                if (
                    row.extraction_family is not None
                    and row.entity_id is not None
                    and row.plan_state != "needs_review"
                ):
                    continue
                if row.plan_state == "needs_review":
                    reason = "parked" if settled else "needs_review"
                elif settled:
                    reason = "settled"
                elif row.extraction_family is None:
                    reason = "missing_family"
                elif row.entity_id is None:
                    reason = "unresolved_entity"
                else:
                    reason = "settled"
            counts[reason] = counts.get(reason, 0) + 1
        return counts

    def counts_by_role(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.rows.values():
            role = row.role or "evidence"
            counts[role] = counts.get(role, 0) + 1
        return counts

    def list_missing_entity(self, *, after_id: int = 0, limit: int = 500) -> list[DocumentRecord]:
        """Mirror of the entity-hint backfill scan (evidence rows, keyset on id)."""
        rows = sorted(self.rows.values(), key=lambda row: row.id)
        return [
            row
            for row in rows
            if row.entity_id is None
            and (row.role or "evidence") == "evidence"
            and row.id > after_id
        ][:limit]

    def set_entity_hint(self, document_id: int, entity_id: int) -> bool:
        """Mirror of the conditional fill: never overwrites a stored entity."""
        record = self.get(document_id)
        if record is None or record.entity_id is not None:
            return False
        self.rows[record.url] = record.model_copy(update={"entity_id": int(entity_id)})
        return True

    def list_terminal_plan_retries(
        self, limit: int = 5000, *, after_id: int = 0
    ) -> list[tuple[Any, str | None]]:
        """Mirror of the terminal-verdict scan (human decisions, non-evidence, dead URLs out)."""
        rows = sorted(self.rows.values(), key=lambda row: row.id)
        result: list[tuple[Any, str | None]] = []
        for row in rows:
            if row.id <= after_id:
                continue
            record = self.retries.get(("document", row.id, "plan"))
            if record is None or not record.terminal:
                continue
            if row.id in self.human_reviews or row.http_status in (404, 410):
                continue
            if (row.role or "evidence") != "evidence":
                continue
            result.append((row, record.last_reason))
        return result[:limit]


class MemorySnapshots:
    def __init__(
        self,
        extractions: MemoryExtractions | None = None,
        documents: MemoryDocuments | None = None,
    ) -> None:
        self.rows: list[SnapshotRecord] = []
        self.extractions = extractions
        self.documents = documents
        self._next = 1
        self.retries: dict[tuple[str, int, str], RetryStateRecord] = {}

    def record_retry(
        self,
        snapshot_id: int,
        *,
        stage: str,
        reason: str | None,
        max_attempts: int,
        backoff_s: int,
        max_backoff_s: int,
    ) -> RetryStateRecord:
        return memory_record_retry(
            self.retries,
            "snapshot",
            snapshot_id,
            stage=stage,
            reason=reason,
            max_attempts=max_attempts,
            backoff_s=backoff_s,
            max_backoff_s=max_backoff_s,
        )

    def clear_retry(self, snapshot_id: int, *, stage: str) -> int:
        return 1 if self.retries.pop(("snapshot", snapshot_id, stage), None) else 0

    def get_retry(self, snapshot_id: int, *, stage: str) -> RetryStateRecord | None:
        return self.retries.get(("snapshot", snapshot_id, stage))

    def create(self, snapshot: SnapshotCreate) -> SnapshotRecord:
        for row in self.rows:
            if row.document_id == snapshot.document_id and row.sha256 == snapshot.sha256:
                return row
        record = SnapshotRecord(**snapshot.model_dump(), id=self._next)
        self._next += 1
        self.rows.append(record)
        return record

    def get(self, snapshot_id: int) -> SnapshotRecord | None:
        return next((row for row in self.rows if row.id == snapshot_id), None)

    def latest_for_document(self, document_id: int) -> SnapshotRecord | None:
        matches = [row for row in self.rows if row.document_id == document_id]
        return max(matches, key=lambda row: row.id) if matches else None

    def find_by_sha256(
        self,
        sha256: str,
        *,
        exclude_document_id: int | None = None,
        evidence_only: bool = False,
    ) -> SnapshotRecord | None:
        """Mirror of ``SnapshotsRepo.find_by_sha256``: earliest row wins."""
        for row in self.rows:
            if row.sha256 != sha256:
                continue
            if exclude_document_id is not None and row.document_id == exclude_document_id:
                continue
            if evidence_only and self.documents is not None:
                document = self.documents.get(row.document_id)
                if document is not None and (document.role or "evidence") != "evidence":
                    continue
            return row
        return None

    def list_for_document(self, document_id: int) -> list[SnapshotRecord]:
        return [row for row in self.rows if row.document_id == document_id]

    def list_without_extraction(
        self,
        tool_version: str | None = None,
        limit: int = 100,
        *,
        prompt_versions: list[str] | None = None,
        model: str | None = None,
        prefer_unprocessed: bool = False,
        derivation_version: str | None = None,
        schema_versions: list[str] | None = None,
    ) -> list[SnapshotRecord]:
        rows = list(self.rows)
        if self.extractions is not None:
            # Mirror the SQL: with no key field supplied there is no resume
            # filter at all (--force sees every snapshot).
            if (
                tool_version is not None
                or prompt_versions
                or model is not None
                or derivation_version is not None
                or schema_versions
            ):
                done_ids: set[int] = set()
                for existing in self.extractions.rows:
                    if tool_version is not None and existing.tool_version != tool_version:
                        continue
                    if prompt_versions and existing.prompt_version not in prompt_versions:
                        continue
                    if model is not None and existing.model != model:
                        continue
                    if schema_versions:
                        schema_value = existing.schema_version or (
                            (existing.structure or {}).get("schema_version")
                        )
                        if schema_value not in schema_versions:
                            continue
                    if derivation_version is not None and (
                        (existing.structure or {}).get("derivation_version") != derivation_version
                    ):
                        continue
                    done_ids.add(existing.snapshot_id)
                rows = [row for row in rows if row.id not in done_ids]
            if prefer_unprocessed:
                processed = {row.snapshot_id for row in self.extractions.rows}
                rows.sort(key=lambda row: (row.id in processed, row.id))
                return rows[:limit]
        rows.sort(key=lambda row: row.id)
        return rows[:limit]

    def list_extractable(
        self,
        tool_version: str | None = None,
        limit: int = 100,
        *,
        prompt_versions: list[str] | None = None,
        model: str | None = None,
        prefer_unprocessed: bool = False,
        derivation_version: str | None = None,
        schema_versions: list[str] | None = None,
    ) -> list[SnapshotRecord]:
        rows = self.list_without_extraction(
            tool_version,
            len(self.rows) or 1,
            prompt_versions=prompt_versions,
            model=model,
            prefer_unprocessed=prefer_unprocessed,
            derivation_version=derivation_version,
            schema_versions=schema_versions,
        )
        if self.documents is None:
            return rows[:limit]
        planned = []
        for row in rows:
            document = self.documents.get(row.document_id)
            if document is None:
                continue
            if document.extraction_family is None or document.entity_id is None:
                continue
            if document.plan_state == "needs_review":
                continue
            if (document.plan_reason or "").startswith("duplicate_of:"):
                # Byte-identical alias: its canonical owns the bytes.
                continue
            if tool_version is not None and (document.plan_reason or "").startswith(
                ("not_mlt_relevant", "no_mlt_programme")
            ):
                # Terminal admission refusal (mirror of the SQL): --force
                # (tool_version None) still re-reads on request.
                continue
            planned.append(row)
        return planned[:limit]


class MemoryExtractions:
    def __init__(self) -> None:
        self.rows: list[ExtractionRecord] = []
        self._next = 1
        #: Extraction runs in a bounded pool: id allocation must not race.
        self._lock = threading.Lock()

    def create(self, extraction: ExtractionCreate) -> ExtractionRecord:
        with self._lock:
            record = ExtractionRecord(**extraction.model_dump(), id=self._next)
            self._next += 1
            self.rows.append(record)
            return record

    def get(self, extraction_id: int) -> ExtractionRecord | None:
        return next((row for row in self.rows if row.id == extraction_id), None)

    def list_for_snapshot(self, snapshot_id: int) -> list[ExtractionRecord]:
        return [row for row in self.rows if row.snapshot_id == snapshot_id]


class MemoryClaims:
    def __init__(self, extractions: MemoryExtractions | None = None) -> None:
        self.rows: list[ClaimRecord] = []
        self._next = 1
        #: Needed to scope supersession to one snapshot; when absent the fake
        #: assumes a single-snapshot test (the common case).
        self.extractions = extractions
        #: Mirror of ClaimsRepo.last_superseded_without_successor (v10).
        self.last_superseded_without_successor = 0

    def create(self, claim: ClaimCreate) -> ClaimRecord:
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
        """Same rule as ClaimsRepo.supersede_previous, in memory.

        The attempted-field rule (derivation v6) needs derivation stamps, which
        only exist when this fake was wired to its extractions fake; without
        that wiring it stays on the emit-only rule.
        """
        snapshot_extractions = None
        if self.extractions is not None:
            snapshot_extractions = {
                row.id for row in self.extractions.rows if row.snapshot_id == snapshot_id
            }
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
            if snapshot_extractions is not None and row.extraction_id not in snapshot_extractions:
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
                and (snapshot_extractions is None or row.extraction_id in snapshot_extractions)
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

    def list_for_entity(self, entity_id: int, **_: Any) -> list[ClaimRecord]:
        return [row for row in self.rows if row.entity_id == entity_id]

    def list_publishable_for_entity(self, entity_id: int, **_: Any) -> list[ClaimRecord]:
        """Mirror ClaimsRepo.list_publishable_for_entity (supported/live/extracted)."""
        from fmd.score.evidence import claim_view, publishable_exclusion_reason

        return [
            row
            for row in self.rows
            if row.entity_id == entity_id and publishable_exclusion_reason(claim_view(row)) is None
        ]

    def list_excluded_for_entity(self, entity_id: int, **_: Any) -> list[dict[str, Any]]:
        """Mirror ClaimsRepo.list_excluded_for_entity (exclusion summaries)."""
        from fmd.score.evidence import claim_view, publishable_exclusion_reason

        summaries = []
        for row in self.rows:
            if row.entity_id != entity_id:
                continue
            view = claim_view(row)
            reason = publishable_exclusion_reason(view)
            if reason is not None:
                summaries.append(
                    {
                        "claim_id": view.claim_id,
                        "predicate": view.predicate,
                        "verification_status": view.verification_status,
                        "reason": reason,
                    }
                )
        return summaries

    def list_for_extraction(self, extraction_id: int) -> list[ClaimRecord]:
        return [row for row in self.rows if row.extraction_id == extraction_id]

    def list_unverified(self, limit: int = 500) -> list[ClaimRecord]:
        pending = [row for row in self.rows if row.verification_status == "unverified"]
        return sorted(pending, key=lambda row: row.id)[:limit]

    def record_verification(self, claim_id: int, verification: Any) -> ClaimRecord:
        for index, row in enumerate(self.rows):
            if row.id != claim_id:
                continue
            updated = row.model_copy(
                update={
                    "verification_status": verification.status,
                    "verified_by": verification.verified_by,
                    "verified_at": verification.verified_at,
                    "verification_notes": verification.notes,
                }
            )
            self.rows[index] = updated
            return updated
        raise ValueError(f"claim {claim_id} does not exist")


class MemoryEntities:
    def __init__(self, rows: Iterable[EntityRecord] | None = None) -> None:
        self.rows = list(rows or [])
        self._next = max((row.id for row in self.rows), default=0) + 1
        #: Recorded source bindings per entity id (the alias/domain/claim
        #: ``source_id`` rows the DB repo reads). Tests set these directly.
        self.provenance: dict[int, set[str]] = {}

    def reclassify_kind_from_provenance(
        self,
        *,
        clinical_source_ids: list[str],
        institution_source_ids: list[str],
        from_kind: str = "institution",
        to_kind: str = "hospital",
    ) -> dict[str, int]:
        """Mirror of ``EntitiesRepo.reclassify_kind_from_provenance``."""
        result = {"reclassified": 0, "skipped_conflicted": 0, "skipped_duplicate": 0}
        clinical = {str(source_id) for source_id in clinical_source_ids}
        if not clinical:
            return result
        institution = {str(source_id) for source_id in institution_source_ids}
        hospital_names = {
            row.normalised_name for row in self.rows if row.kind == to_kind and row.normalised_name
        }
        for row in list(self.rows):
            if row.kind != from_kind or row.merged_into_entity_id is not None:
                continue
            bound = self.provenance.get(row.id, set())
            if not bound & clinical:
                continue
            if bound & institution:
                result["skipped_conflicted"] += 1
                continue
            if row.normalised_name and row.normalised_name in hospital_names:
                result["skipped_duplicate"] += 1
                continue
            merged = row.model_copy(update={"kind": to_kind})
            self.rows = [merged if current.id == row.id else current for current in self.rows]
            result["reclassified"] += 1
        return result

    def find(self, kind: str, canonical_name: str) -> EntityRecord | None:
        return next(
            (row for row in self.rows if row.kind == kind and row.canonical_name == canonical_name),
            None,
        )

    def find_normalised(self, kind: str, normalised_name: str) -> EntityRecord | None:
        return next(
            (
                row
                for row in self.rows
                if row.kind == kind and row.normalised_name == normalised_name
            ),
            None,
        )

    def get(self, entity_id: int) -> EntityRecord | None:
        return next((row for row in self.rows if row.id == entity_id), None)

    def find_by_aishe_code(self, aishe_code: str) -> list[int]:
        key = compact_aishe_code(aishe_code)
        if key is None:
            return []
        found: set[int] = set()
        for row in self.rows:
            if row.aishe_code is None or compact_aishe_code(row.aishe_code) != key:
                continue
            found.add(row.merged_into_entity_id or row.id)
        return sorted(found)

    def create(self, create: EntityCreate) -> EntityRecord:
        record = EntityRecord(**create.model_dump(), id=self._next)
        self._next += 1
        self.rows.append(record)
        return record

    def update_details(
        self,
        entity_id: int,
        *,
        state: str | None = None,
        city: str | None = None,
        institution_type: str | None = None,
        website_url: str | None = None,
        normalised_name: str | None = None,
        blocking_key: str | None = None,
        aishe_code: str | None = None,
    ) -> EntityRecord | None:
        record = self.get(entity_id)
        if record is None:
            return None
        updates = {
            key: value
            for key, value in {
                "state": state,
                "city": city,
                "institution_type": institution_type,
                "website_url": website_url,
                "normalised_name": normalised_name or record.normalised_name,
                "blocking_key": blocking_key or record.blocking_key,
                "aishe_code": aishe_code or record.aishe_code,
            }.items()
            if value is not None
        }
        merged = record.model_copy(update=updates)
        self.rows = [merged if row.id == entity_id else row for row in self.rows]
        return merged


class MemoryProgrammes:
    def __init__(self, rows: Iterable[ProgrammeRecord] | None = None) -> None:
        self.rows = list(rows or [])

    def list(self, filters: ProgrammeFilter) -> list[ProgrammeRecord]:
        rows = self.rows
        if filters.in_scope is not None:
            rows = [row for row in rows if row.in_scope is filters.in_scope]
        if filters.needs_review is not None:
            rows = [row for row in rows if row.needs_review is filters.needs_review]
        if filters.after_id is not None:
            rows = [row for row in rows if row.id > filters.after_id]
        return rows[filters.offset : filters.offset + filters.limit]


class MemoryScores:
    def __init__(self) -> None:
        self.rows: list[ScoreRecord] = []
        self._next = 1

    def create(self, score: ScoreCreate) -> ScoreRecord:
        record = ScoreRecord(**score.model_dump(), id=self._next)
        self._next += 1
        self.rows.append(record)
        return record

    def latest_for_entity(self, entity_id: int) -> ScoreRecord | None:
        matches = [row for row in self.rows if row.entity_id == entity_id]
        return max(matches, key=lambda row: row.id) if matches else None


def frontier_rows(frontier: Frontier) -> list[FrontierRecord]:
    repo = frontier.repo
    return list(getattr(repo, "_items", {}).values())
