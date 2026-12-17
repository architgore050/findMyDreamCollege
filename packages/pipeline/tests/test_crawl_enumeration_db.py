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


def test_incomplete_probe_ignores_cursors_of_terminal_domains(pg_database) -> None:
    """A cursor of a planned/skipped domain is not pending work.

    The domain is not walked again until a recrawl requeues it, so counting
    its stale in_progress row keeps --until-drained cycling forever. The
    source id is unique because ``pg_database`` is session-scoped.
    """
    import uuid

    from fmd.db.repositories import InstitutionDomainSeed, InstitutionDomainsRepo

    repo = CrawlEnumerationRepo(pg_database)
    domains = InstitutionDomainsRepo(pg_database)
    source = f"enum_terminal_{uuid.uuid4().hex[:8]}"
    domain = f"sweep-{uuid.uuid4().hex[:8]}.ac.in"
    seed = f"https://{domain}/"
    repo.save(
        CrawlEnumerationUpsert(
            source_id=source,
            seed_url=seed,
            state="in_progress",
            pages_read=1,
            cursor={"queue": [[0, 1, f"{seed}iqac/"]], "done": False},
        )
    )
    assert repo.has_incomplete(source) is True

    row = domains.upsert(InstitutionDomainSeed(domain=domain, seed_url=seed))
    domains.mark([row.domain], "planned")
    assert repo.has_incomplete(source) is False

    # Requeued for a recrawl: the same cursor is resumable work again.
    domains.mark([row.domain], "queued")
    assert repo.has_incomplete(source) is True

    # Skipped is terminal too (robots/unreachable/HTTP error).
    domains.mark([row.domain], "skipped", reason="robots_disallow")
    assert repo.has_incomplete(source) is False

    # And a done cursor never counts, whatever the domain state.
    repo.save(
        CrawlEnumerationUpsert(source_id=source, seed_url=seed, state="done", cursor={"done": True})
    )
    assert repo.has_incomplete(source) is False


def test_incomplete_probe_ignores_cursors_of_cooling_domains(pg_database) -> None:
    """A cooling domain is not pending work now; it is again after the cooldown.

    The queue admission and the drain probe must agree: if the cursor still
    counted while ``retry_after`` runs, ``--until-drained`` would keep cycling
    on a domain that cannot be admitted (migration 0028).
    """
    import uuid

    from fmd.db.repositories import InstitutionDomainSeed, InstitutionDomainsRepo

    repo = CrawlEnumerationRepo(pg_database)
    domains = InstitutionDomainsRepo(pg_database)
    source = f"enum_cooldown_{uuid.uuid4().hex[:8]}"
    domain = f"cooling-{uuid.uuid4().hex[:8]}.ac.in"
    seed = f"https://{domain}/"
    repo.save(
        CrawlEnumerationUpsert(
            source_id=source,
            seed_url=seed,
            state="in_progress",
            pages_read=1,
            cursor={"queue": [[0, 1, f"{seed}iqac/"]], "done": False},
        )
    )
    row = domains.upsert(InstitutionDomainSeed(domain=domain, seed_url=seed))
    domains.mark([row.domain], "queued")
    assert repo.has_incomplete(source) is True

    domains.record_turn_failure(
        [row.domain],
        reason="adapter_no_progress:unreachable",
        max_attempts=3,
        cooldown_s=3600,
    )
    assert repo.has_incomplete(source) is False

    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE institution_domains SET retry_after = now() - interval '1 second' "
            "WHERE domain = %s",
            (row.domain,),
        )
    assert repo.has_incomplete(source) is True
    # Leave the shared schema's queue as found (skipped is terminal for every
    # probe; a planned row would come back through the recrawl policy).
    domains.mark([row.domain], "skipped", reason="test_cleanup")
