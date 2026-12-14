"""crawl_enumeration cursor repository against Postgres (migration 0023)."""

from __future__ import annotations

from fmd.db.repositories import CrawlEnumerationRepo, CrawlEnumerationUpsert

SOURCE = "institution_sites"
SEED = "https://mtct.ac.in/"


def test_cursor_round_trip_upsert_and_incomplete_probe(pg_database) -> None:
    repo = CrawlEnumerationRepo(pg_database)

    assert repo.get(SOURCE, SEED) is None
    assert repo.has_incomplete(SOURCE) is False

    cursor = {
        "queue": [[-5, 1, "https://mtct.ac.in/iqac/"]],
        "visited": [SEED],
        "docs": {},
        "yielded": [],
        "pages": 2,
        "done": False,
    }
    saved = repo.save(
        CrawlEnumerationUpsert(
            source_id=SOURCE,
            seed_url=SEED,
            state="in_progress",
            pages_read=2,
            cursor=cursor,
        )
    )
    assert saved.state == "in_progress"
    assert saved.pages_read == 2

    loaded = repo.get(SOURCE, SEED)
    assert loaded is not None
    assert loaded.cursor == cursor  # JSONB round-trips the adapter state verbatim
    assert loaded.updated_at is not None
    assert repo.has_incomplete(SOURCE) is True

    # Upsert by (source_id, seed_url): a checkpoint overwrites, never duplicates.
    repo.save(
        CrawlEnumerationUpsert(
            source_id=SOURCE,
            seed_url=SEED,
            state="in_progress",
            pages_read=3,
            cursor={**cursor, "pages": 3},
        )
    )
    rows = repo.list_incomplete(SOURCE)
    assert len(rows) == 1
    assert rows[0].pages_read == 3
    assert rows[0].cursor["pages"] == 3

    # A finished walk leaves the drain probe: a recrawl starts a fresh cursor.
    repo.save(
        CrawlEnumerationUpsert(
            source_id=SOURCE,
            seed_url=SEED,
            state="done",
            pages_read=5,
            cursor={**cursor, "pages": 5, "done": True},
        )
    )
    assert repo.has_incomplete(SOURCE) is False
    assert repo.list_incomplete(SOURCE) == []
    assert repo.get(SOURCE, SEED).state == "done"


def test_incomplete_probe_is_source_scoped(pg_database) -> None:
    repo = CrawlEnumerationRepo(pg_database)
    repo.save(
        CrawlEnumerationUpsert(
            source_id="other_source", seed_url="https://other.ac.in/", state="in_progress"
        )
    )
    assert repo.has_incomplete("other_source") is True
    assert repo.has_incomplete("institution_sites") is False
    assert repo.has_incomplete() is True
