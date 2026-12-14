"""Resumable crawl-enumeration cursors: the store seam.

The institution-site sweep is a long, depth-bounded BFS over every discovered
domain. Its state must survive a killed crawl stage, so the adapter checkpoints
after every walked page and the next cycle resumes from the cursor. This module
holds the store interface and the in-memory implementation used by offline
runs/tests; :class:`fmd.db.repositories.CrawlEnumerationRepo` is the Postgres
implementation of the same four methods (migration 0023).

Keeping the interface here (not in the adapter) is deliberate: an adapter never
touches the database. It receives a ``checkpoint`` callback and an opaque
``resume`` mapping from the crawler, and only the crawler knows how to persist
them.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

from fmd.db.repositories import CrawlEnumerationRecord, CrawlEnumerationUpsert


class EnumerationStore(Protocol):
    """Durable per-(source, seed) enumeration cursor (Postgres or memory)."""

    def get(  # pragma: no cover - protocol
        self, source_id: str, seed_url: str
    ) -> CrawlEnumerationRecord | None: ...

    def save(  # pragma: no cover - protocol
        self, item: CrawlEnumerationUpsert
    ) -> CrawlEnumerationRecord: ...

    def list_incomplete(  # pragma: no cover - protocol
        self, source_id: str | None = None, limit: int = 500
    ) -> list[CrawlEnumerationRecord]: ...

    def has_incomplete(  # pragma: no cover - protocol
        self, source_id: str | None = None
    ) -> bool: ...


class InMemoryEnumerationStore:
    """Deterministic stand-in for ``CrawlEnumerationRepo`` in offline tests.

    It stores the same pydantic records so a model change breaks the fake too,
    and it is per-orchestrator, not global: a test that wants to simulate a
    restart injects one instance into both orchestrators.
    """

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], CrawlEnumerationRecord] = {}

    def get(self, source_id: str, seed_url: str) -> CrawlEnumerationRecord | None:
        return self._items.get((source_id, seed_url))

    def save(self, item: CrawlEnumerationUpsert) -> CrawlEnumerationRecord:
        record = CrawlEnumerationRecord(
            **item.model_dump(),
            updated_at=datetime.now(UTC),
        )
        self._items[(item.source_id, item.seed_url)] = record
        return record

    def list_incomplete(
        self, source_id: str | None = None, limit: int = 500
    ) -> list[CrawlEnumerationRecord]:
        rows = [
            record
            for (stored_source, _seed), record in self._items.items()
            if record.state != "done" and (source_id is None or stored_source == source_id)
        ]
        rows.sort(
            key=lambda record: (
                record.updated_at or datetime.min.replace(tzinfo=UTC),
                record.source_id,
                record.seed_url,
            )
        )
        return rows[:limit]

    def has_incomplete(self, source_id: str | None = None) -> bool:
        return any(
            record.state != "done" and (source_id is None or record.source_id == source_id)
            for record in self._items.values()
        )
