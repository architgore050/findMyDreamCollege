from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from fmd.db import (
    AliasCreate,
    AliasesRepo,
    ClaimCreate,
    ClaimsRepo,
    CostItemCreate,
    CostItemsRepo,
    CountriesRepo,
    CountrySeed,
    CrawlFrontierRepo,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExamSeed,
    ExamsRepo,
    ExtractionCreate,
    ExtractionsRepo,
    FinancingOptionCreate,
    FinancingOptionsRepo,
    FrontierUpsert,
    LLMCallLog,
    LLMCallsRepo,
    ProgrammeCreate,
    ProgrammeFilter,
    ProgrammesRepo,
    ScoreCreate,
    ScoresRepo,
    SnapshotCreate,
    SnapshotsRepo,
    SourceExclusionSeed,
    SourceExclusionsRepo,
    SourceSeed,
    SourcesRepo,
    applied_migrations,
    discover_migrations,
    run_migrations,
)
from fmd.db.repositories import (
    ClaimVerification,
    DomainPolitenessRecord,
    GapfillRepo,
    InstitutionDomainSeed,
    InstitutionDomainsRepo,
)
from fmd.fetch.types import FetchRequest, http_date

pytestmark = pytest.mark.usefixtures("pg_database")


def _suffix() -> str:
    return uuid.uuid4().hex[:12]


def _country(database) -> None:
    CountriesRepo(database).upsert(
        CountrySeed(
            code="IN",
            name="India",
            enabled=True,
            currency="INR",
            tier="A",
            languages=["en", "hi"],
            capabilities={"programme_inventory": True},
        )
    )


def test_migrations_are_idempotent_and_match_the_files_on_disk(pg_database) -> None:
    assert run_migrations(pg_database) == []
    applied = applied_migrations(pg_database)
    on_disk = {migration.version: migration.checksum for migration in discover_migrations()}
    # Never assert a migration *count*: every new forward-only file would fail it
    # and the quickest fix would be to stop checking the schema at all.
    assert applied == on_disk


def test_evidence_and_claim_supersede_roundtrip(pg_database) -> None:
    _country(pg_database)
    suffix = _suffix()
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Test Institute {suffix}",
            country="IN",
            state="MH",
            city="Pune",
        )
    )
    alias = AliasesRepo(pg_database).create(
        AliasCreate(entity_id=entity.id, alias=f"TI{suffix}", alias_type="acronym")
    )
    assert alias.entity_id == entity.id

    url = f"https://example.ac.in/placement/{suffix}.pdf"
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(url=url, domain="example.ac.in", kind="placement_report")
    )
    data = b"%PDF-1.4 fake evidence"
    digest = hashlib.sha256(data).hexdigest()
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            fetcher_tier="httpx",
            content_type="application/pdf",
        )
    )
    text = "Internship-to-offer conversion was 60% (n=120) in 2025."
    extraction = ExtractionsRepo(pg_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="test",
            text=text,
            prompt_version="v1",
        )
    )
    start = text.index("60%")
    claims = ClaimsRepo(pg_database)
    original = claims.create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity.id,
            predicate="internship_to_offer_conversion_12m",
            value={"rate": 0.6},
            unit="ratio",
            qualifier={"denominator": 120},
            quote=text[start : start + 3],
            char_start=start,
            char_end=start + 3,
            confidence=0.8,
        )
    )
    replacement = claims.create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity.id,
            predicate="internship_to_offer_conversion_12m",
            value={"rate": 0.6},
            unit="ratio",
            qualifier={"denominator": 120},
            quote=text[start : start + 3],
            char_start=start,
            char_end=start + 3,
            confidence=0.9,
            method="derived",
        )
    )
    superseded = claims.supersede(original.id, replacement.id)
    assert superseded.superseded_by == replacement.id
    assert superseded.quote == original.quote  # never mutated

    current = claims.list_for_entity(entity.id)
    assert [row.id for row in current] == [replacement.id]
    assert claims.count_for_entity(entity.id) == 1
    claims.record_verification(
        replacement.id, ClaimVerification(status="supported", verified_by="fixture")
    )
    assert entity.id in claims.entity_ids_for_predicates(["internship_to_offer_conversion_12m"])
    assert claims.entity_ids_for_predicates([]) == []

    page = claims.evidence_page(entity.id)
    assert page.total == 1
    assert page.items[0].url == url
    assert page.items[0].sha256 == digest
    assert page.items[0].snapshot_id == snapshot.id


def test_supersede_previous_retires_only_matching_old_claims(pg_database) -> None:
    """Re-extraction links old claims for the same (entity, predicate) to the
    new extraction's claims; other predicates and other snapshots stay active,
    and no value is ever mutated."""
    _country(pg_database)
    suffix = _suffix()
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution", canonical_name=f"Supersede Institute {suffix}", country="IN"
        )
    )
    documents = DocumentsRepo(pg_database)
    snapshots = SnapshotsRepo(pg_database)
    extractions = ExtractionsRepo(pg_database)
    claims = ClaimsRepo(pg_database)

    def snapshot(index: int):
        document = documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/supersede/{suffix}-{index}.pdf",
                domain="example.ac.in",
                kind="fee_structure",
            )
        )
        return snapshots.create(
            SnapshotCreate(
                document_id=document.id,
                sha256=f"{index}{suffix}"[:64].ljust(64, "0"),
                bytes_path=f"objects/{index}",
                content_type="application/pdf",
            )
        )

    first_snapshot = snapshot(1)
    other_snapshot = snapshot(2)

    def extraction(snap, prompt: str):
        return extractions.create(
            ExtractionCreate(
                snapshot_id=snap.id,
                tool="test",
                tool_version="1.0.0",
                model="m",
                prompt_version=prompt,
                text="Tuition 50000",
            )
        )

    def claim(extraction_row, predicate: str, value: int):
        return claims.create(
            ClaimCreate(
                extraction_id=extraction_row.id,
                entity_id=entity.id,
                predicate=predicate,
                value=value,
                quote="Tuition 50000",
                char_start=0,
                char_end=8,
            )
        )

    old = extraction(first_snapshot, "fee_structure@v1")
    old_fee = claim(old, "fee.tuition", 50000)
    old_seats = claim(old, "seats.total", 60)
    # A claim of the same entity+predicate on a DIFFERENT snapshot is not ours.
    other = extraction(other_snapshot, "fee_structure@v1")
    other_fee = claim(other, "fee.tuition", 70000)

    new = extraction(first_snapshot, "fee_structure@v2")
    new_fee = claim(new, "fee.tuition", 55000)

    superseded = claims.supersede_previous(first_snapshot.id, new.id)

    assert superseded == [old_fee.id]
    assert claims.get(old_fee.id).superseded_by == new_fee.id
    assert claims.get(old_fee.id).value == old_fee.value  # linked, never mutated
    assert claims.get(old_seats.id).superseded_by is None
    assert claims.get(other_fee.id).superseded_by is None
    # A reused extraction lists exactly its own claims (focused re-ask dedupe).
    assert [row.id for row in claims.list_for_extraction(new.id)] == [new_fee.id]
    assert [row.id for row in claims.list_for_extraction(old.id)] == [old_fee.id, old_seats.id]
    assert claims.list_for_extraction(999_999) == []


def test_supersede_previous_attempted_retires_stale_predecessors(pg_database) -> None:
    """Derivation-v6 attempted-field rule (claim 2346 shape): a stale
    predecessor for a predicate the new extraction ATTEMPTED but did not emit
    retires onto the first claim the new extraction minted for the entity;
    same-derivation predecessors and not-attempted predicates stay live."""
    _country(pg_database)
    suffix = _suffix()
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution", canonical_name=f"Attempted Institute {suffix}", country="IN"
        )
    )
    documents = DocumentsRepo(pg_database)
    snapshots = SnapshotsRepo(pg_database)
    extractions = ExtractionsRepo(pg_database)
    claims = ClaimsRepo(pg_database)

    document = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/attempted/{suffix}.pdf",
            domain="example.ac.in",
            kind="exam_notification",
        )
    )
    snapshot = snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            # Hex-only: snapshots_sha256_check requires ^[0-9a-f]{64}$.
            sha256=f"{suffix}".ljust(64, "0")[:64],
            bytes_path="objects/attempted",
            content_type="application/pdf",
        )
    )

    def extraction(derivation: str | None):
        structure = {"derivation_version": derivation} if derivation is not None else {}
        return extractions.create(
            ExtractionCreate(
                snapshot_id=snapshot.id,
                tool="test",
                tool_version="1.0.0",
                model="m",
                prompt_version="exam_notification@v6",
                text="window 10.10.2026 to 18.10.2026",
                structure=structure,
            )
        )

    def claim(extraction_row, predicate: str, value):
        return claims.create(
            ClaimCreate(
                extraction_id=extraction_row.id,
                entity_id=entity.id,
                predicate=predicate,
                value=value,
                quote="window 10.10.2026 to 18.10.2026",
                char_start=0,
                char_end=8,
            )
        )

    # Stale (pre-v6) extraction: the WRONG closes value (the opens date).
    stale = extraction("5")
    stale_closes = claim(stale, "exam.registration_closes", "2026-10-10")
    stale_name = claim(stale, "exam.name", "NEET UG 2026")
    stale_fee = claim(stale, "exam.fee", 500)
    # Same-derivation extraction: its closes must survive the attempted rule.
    current_old = extraction("6")
    current_closes = claim(current_old, "exam.registration_closes", "2026-10-18")

    # New extraction: attempts closes (rejected ambiguous downstream, so no
    # closes claim is minted) and fee (also unemitted); emits only exam.name.
    new = extraction("6")
    new_name = claim(new, "exam.name", "NEET UG 2026")

    superseded = claims.supersede_previous(
        snapshot.id,
        new.id,
        attempted_predicates=["exam.registration_closes", "exam.fee"],
        current_derivation_version="6",
    )

    # Stale closes + stale fee retired with no successor (derivation v10):
    # the pointer stays NULL — never a cross-predicate target — and
    # retired_at marks the retirement; stale name retired by the ordinary
    # emit rule onto the same-predicate new name.
    assert set(superseded) == {stale_closes.id, stale_fee.id, stale_name.id}
    assert claims.get(stale_closes.id).superseded_by is None
    assert claims.get(stale_closes.id).retired_at is not None
    assert claims.get(stale_closes.id).value == "2026-10-10"  # linked, never mutated
    assert claims.get(stale_fee.id).superseded_by is None
    assert claims.get(stale_fee.id).retired_at is not None
    assert claims.get(stale_name.id).superseded_by == new_name.id
    assert claims.last_superseded_without_successor == 2
    # No live stale closes remains; the same-derivation closes stays live.
    assert claims.get(current_closes.id).superseded_by is None
    live_closes = [
        row
        for row in claims.list_for_entity(entity.id)
        if row.predicate == "exam.registration_closes"
    ]
    assert [row.id for row in live_closes] == [current_closes.id]


def test_supersede_previous_same_predicate_preferred_else_retires_in_place(pg_database) -> None:
    """Derivation-v10 targeting: a stale predecessor points at the
    same-predicate claim the superseding extraction minted (never another
    predicate's claim); when the superseding extraction minted nothing at
    all it retires in place (retired_at set, pointer NULL, FK intact)
    instead of failing fast, and the retirement counts."""
    _country(pg_database)
    suffix = _suffix()
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name=f"Retire Institute {suffix}", country="IN")
    )
    documents = DocumentsRepo(pg_database)
    snapshots = SnapshotsRepo(pg_database)
    extractions = ExtractionsRepo(pg_database)
    claims = ClaimsRepo(pg_database)
    document = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/retire/{suffix}.pdf",
            domain="example.ac.in",
            kind="exam_notification",
        )
    )
    snapshot = snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=f"9{suffix}"[:64].ljust(64, "0"),
            bytes_path="objects/retire",
            content_type="application/pdf",
        )
    )

    def extraction(stamp: str, text: str = "window 10.10.2026"):
        return extractions.create(
            ExtractionCreate(
                snapshot_id=snapshot.id,
                tool="test",
                tool_version="1.0.0",
                model="m",
                prompt_version="exam_notification@v6",
                text=text,
                structure={"derivation_version": stamp},
            )
        )

    def claim(row, predicate: str, value):
        return claims.create(
            ClaimCreate(
                extraction_id=row.id,
                entity_id=entity.id,
                predicate=predicate,
                value=value,
                quote="window 10.10.2026",
                char_start=0,
                char_end=8,
            )
        )

    stale = extraction("5")
    stale_fee = claim(stale, "exam.fee", 500)
    stale_closes = claim(stale, "exam.registration_closes", "2026-10-10")

    # New extraction mints an unrelated claim + the same-predicate fee:
    # the fee predecessor must point at the FEE successor, and the closes
    # (attempted, unemitted, no successor) retires in place.
    new = extraction("10")
    new_name = claim(new, "exam.name", "NEET UG 2026")
    new_fee = claim(new, "exam.fee", 800)
    superseded = claims.supersede_previous(
        snapshot.id,
        new.id,
        attempted_predicates=["exam.fee", "exam.registration_closes"],
        current_derivation_version="10",
    )

    assert set(superseded) == {stale_fee.id, stale_closes.id}
    assert claims.get(stale_fee.id).superseded_by == new_fee.id
    assert claims.get(stale_fee.id).superseded_by != new_name.id
    assert claims.get(stale_closes.id).superseded_by is None
    assert claims.get(stale_closes.id).retired_at is not None
    assert claims.last_superseded_without_successor == 1
    # Retired rows are not live for consumers.
    live = [row.id for row in claims.list_for_entity(entity.id)]
    assert stale_closes.id not in live
    assert stale_fee.id not in live

    # An extraction that minted nothing still retires its stale
    # predecessors in place (previously: fail-fast ValueError).
    empty = extraction("10", text="nothing emitted")
    superseded = claims.supersede_previous(
        snapshot.id,
        empty.id,
        attempted_predicates=["exam.registration_closes", "exam.fee"],
        current_derivation_version="10",
    )
    # new_fee is same-derivation (stamp 10) so the attempted rule leaves it;
    # nothing else stale remains, so this pass retires nothing.
    assert superseded == []
    assert claims.last_superseded_without_successor == 0
    assert claims.get(new_fee.id).superseded_by is None
    assert claims.get(new_fee.id).retired_at is None


def test_programme_scores_costs_financing_exams(pg_database) -> None:
    _country(pg_database)
    suffix = _suffix()
    institution = EntitiesRepo(pg_database).create(
        EntityCreate(
            kind="institution",
            canonical_name=f"Institute {suffix}",
            country="IN",
            state="KA",
        )
    )
    university = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name=f"University {suffix}", country="IN")
    )
    programme = ProgrammesRepo(pg_database).create(
        ProgrammeCreate(
            institution_id=institution.id,
            name=f"BSc MLT {suffix}",
            credential_level="degree",
            duration_months=48,
            internship_months=12,
            affiliated_university_id=university.id,
            recognition_status="recognised",
            seats=60,
            medium="English",
        )
    )
    listed = ProgrammesRepo(pg_database).list(
        ProgrammeFilter(state="KA", credential_level="degree", query="BSc MLT")
    )
    assert any(row.id == programme.id for row in listed)
    assert ProgrammesRepo(pg_database).count(ProgrammeFilter(institution_id=institution.id)) == 1
    assert institution.id in ProgrammesRepo(pg_database).in_scope_institution_ids()
    facets = ProgrammesRepo(pg_database).facets(ProgrammeFilter(state="KA"))
    assert facets["credential_level"]["degree"] >= 1

    cost = CostItemsRepo(pg_database).create(
        CostItemCreate(
            programme_id=programme.id,
            category="tuition",
            label="Year 1 tuition",
            amount=100000,
            currency="INR",
            period="per_year",
        )
    )
    assert cost.amount == 100000
    assert len(CostItemsRepo(pg_database).list_for_programme(programme.id)) == 1

    financing = FinancingOptionsRepo(pg_database).create(
        FinancingOptionCreate(
            scope="domestic",
            lender="Example Bank",
            scheme="iba_model_scheme",
            rate_min=8.5,
            rate_max=10.5,
            tenure_months=180,
        )
    )
    assert financing.id
    assert FinancingOptionsRepo(pg_database).list("domestic")

    score = ScoresRepo(pg_database).create(
        ScoreCreate(
            entity_id=institution.id,
            scorer_version="0.1.0",
            weights_version="test",
            claims_hash="a" * 64,
            sub_scores={"outcomes": {"point": 50, "lo": 20, "hi": 80}},
            composite=50,
            composite_lo=20,
            composite_hi=80,
            evidence_tier="thin",
        )
    )
    latest = ScoresRepo(pg_database).latest_for_entity(institution.id)
    assert latest is not None and latest.id == score.id

    exam = ExamsRepo(pg_database).upsert(
        ExamSeed(
            id=f"exam_{suffix}",
            name="Test Entrance",
            country="IN",
            scope="state",
            provider="Test Board",
            requires_travel=True,
        )
    )
    assert exam.id == f"exam_{suffix}"
    assert ExamsRepo(pg_database).list(country="IN")


def test_source_registry_and_llm_audit_and_frontier(pg_database) -> None:
    _country(pg_database)
    suffix = _suffix()
    sources = SourcesRepo(pg_database)
    source_id = f"source_{suffix}"
    source = sources.upsert(
        SourceSeed(
            id=source_id,
            name="Test source",
            base_url="https://example.ac.in",
            kind="inventory",
            format="html",
            cadence_days=30,
            trust="high",
            adapter="ugc",
            enabled=True,
            notes="fixture",
            config={"custom": 1},
        )
    )
    assert source.id == source_id
    assert sources.get(source_id) is not None
    SourceExclusionsRepo(pg_database).append(
        SourceExclusionSeed(id=f"ex_{suffix}", name="Login wall", reason="auth required")
    )

    llm = LLMCallsRepo(pg_database)
    call_id = llm.record(
        LLMCallLog(
            purpose="bulk_extract",
            prompt_sha256="b" * 64,
            prompt_path="prompts/extract/v1.md",
            model="mock",
            provider="mock",
            params={"guided_json": True},
            raw_response='{"value": 1}',
            tokens_in=10,
            tokens_out=5,
            latency_ms=12,
            cost_usd=0.0,
            cache_hit=False,
        )
    )
    assert call_id > 0
    assert llm.list_for_purpose("bulk_extract")
    assert llm.spend_since(datetime(2000, 1, 1, tzinfo=UTC)) == 0

    frontier = CrawlFrontierRepo(pg_database)
    url = f"https://example.ac.in/{suffix}"
    frontier.enqueue(
        FrontierUpsert(
            url=url,
            domain="example.ac.in",
            priority=5,
            source_id=source_id,
            document_role="inventory",
        )
    )
    other = f"https://other.ac.in/{suffix}"
    frontier.enqueue(
        FrontierUpsert(url=other, domain="other.ac.in", priority=99, source_id="other_source")
    )
    due = frontier.list_due(datetime.now(UTC))
    assert any(row.url == url for row in due)
    assert [row.url for row in frontier.list_due(datetime.now(UTC), source_ids=[source_id])] == [
        url
    ]
    assert frontier.get(url).document_role == "inventory"
    updated = frontier.set_state(url, "done", tier_used="httpx", attempts=1)
    assert updated is not None and updated.state == "done"
    assert frontier.count_by_state().get("done", 0) >= 1


def test_frontier_list_due_is_deterministic_for_equal_priority_and_due_time(pg_database) -> None:
    """Same priority, same due time: URL order is the tiebreak, every time."""
    suffix = _suffix()
    domain = f"tie-{suffix}.ac.in"
    repo = CrawlFrontierRepo(pg_database)
    when = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    urls = [f"https://{domain}/{name}-{suffix}.pdf" for name in ("zulu", "alpha", "mike")]
    # Insert out of URL order: the query, not insertion order, must decide.
    for url, priority in ((urls[0], 5), (urls[1], 5), (urls[2], 0)):
        repo.enqueue(
            FrontierUpsert(url=url, domain=domain, priority=priority, next_allowed_at=when)
        )

    expected = [urls[1], urls[0], urls[2]]
    for _ in range(3):
        assert [row.url for row in repo.list_due(when, limit=3)] == expected


def test_frontier_list_due_rotates_sources(pg_database) -> None:
    """The SQL window mirrors the in-memory rotation, per source."""
    suffix = _suffix()
    repo = CrawlFrontierRepo(pg_database)
    when = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    for index in range(3):
        repo.enqueue(
            FrontierUpsert(
                url=f"https://bulk-{suffix}.ac.in/{index}.pdf",
                domain=f"bulk-{suffix}.ac.in",
                source_id="bulk",
                next_allowed_at=when,
            )
        )
    for index in range(2):
        repo.enqueue(
            FrontierUpsert(
                url=f"https://small-{suffix}.ac.in/{index}.pdf",
                domain=f"small-{suffix}.ac.in",
                source_id="small",
                next_allowed_at=when,
            )
        )

    try:
        # pg_database is session-scoped and shared with the other frontier
        # tests, so scope the claim and assert the backlog as a subset.
        assert [
            row.source_id for row in repo.list_due(when, limit=5, source_ids=["bulk", "small"])
        ] == ["bulk", "small", "bulk", "small", "bulk"]
        counts = repo.count_due_by_source(when)
        assert (counts.get("bulk"), counts.get("small")) == (3, 2)
    finally:
        # Leave the shared schema as found: a due row would be pending work
        # for every later probe.
        for record in repo.list_due(when, limit=10, source_ids=["bulk", "small"]):
            repo.set_state(record.url, "done")


def test_frontier_list_due_excludes_domains_and_sources(pg_database) -> None:
    """The drain's cursor filters in SQL: busy/excluded rows never enter a page."""
    suffix = _suffix()
    repo = CrawlFrontierRepo(pg_database)
    when = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    alpha = f"alpha-{suffix}.ac.in"
    beta = f"beta-{suffix}.ac.in"
    source = f"unit-{suffix}"
    bulk = f"bulk-{suffix}"
    for url, domain, source_id in (
        (f"https://{alpha}/1.pdf", alpha, source),
        (f"https://{alpha}/2.pdf", alpha, source),
        (f"https://{beta}/1.pdf", beta, source),
        (f"https://bulk-{suffix}.ac.in/1.pdf", f"bulk-{suffix}.ac.in", bulk),
    ):
        repo.enqueue(
            FrontierUpsert(url=url, domain=domain, source_id=source_id, next_allowed_at=when)
        )
    try:
        excluded = repo.list_due(when, limit=10, source_ids=[source], exclude_domains=[alpha])
        assert [row.url for row in excluded] == [f"https://{beta}/1.pdf"]
        excluded = repo.list_due(when, limit=10, exclude_source_ids=[bulk])
        assert all(row.source_id != bulk for row in excluded)
        assert any(row.url == f"https://{alpha}/1.pdf" for row in excluded)
        # Nothing was consumed: an exclusion only hides rows from this query.
        assert len(repo.list_due(when, limit=10, source_ids=[source, bulk])) == 4
    finally:
        for record in repo.list_due(when, limit=10, source_ids=[source, bulk]):
            repo.set_state(record.url, "done")


def test_frontier_repo_backoff_and_domain_accounting(pg_database) -> None:
    domain = f"page-{_suffix()}.ac.in"
    url = f"https://{domain}/report.pdf"
    repo = CrawlFrontierRepo(pg_database)
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)

    repo.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=start))
    retry_at = start + timedelta(minutes=5)
    moved = repo.set_next_allowed_at(url, retry_at)
    assert moved is not None and moved.next_allowed_at == retry_at

    # Dedupe picks the earlier of the two times; it never pushes a URL later.
    duplicate = repo.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=start))
    assert duplicate.next_allowed_at == start

    bumped = repo.bump_attempts(url)
    assert bumped is not None and bumped.attempts == 1

    repo.set_state(url, "done", tier_used="curl_cffi")
    repo.record_tier(domain, "playwright_mcp")
    assert repo.tier_stats(domain) == {"playwright_mcp": 1}

    # Yield is page-weighted over the fetched rows (parity with
    # InMemoryCrawlStats), recorded on each fetched URL, never on the latest
    # row of the domain: 4 budgeted pages contribute 1 valuable page total.
    for index in range(4):
        fetched = url if index == 0 else f"https://{domain}/weighted-{index}.pdf"
        if index:
            repo.enqueue(FrontierUpsert(url=fetched, domain=domain, next_allowed_at=start))
            repo.set_state(fetched, "done")
        repo.update_yield(domain, fetched, pages=1, valuable_pages=0.25)
    assert repo.yield_for_domain(domain) == (4, 1.0)
    # One frontier row = one budgeted page: a multi-page or out-of-range
    # contribution fails fast instead of silently summing fractions or clamping.
    with pytest.raises(ValueError, match="one budgeted page"):
        repo.update_yield(domain, url, pages=4, valuable_pages=1.0)
    with pytest.raises(ValueError, match="one budgeted page"):
        repo.update_yield(domain, url, pages=1, valuable_pages=2.0)
    assert repo.yield_for_domain(domain) == (4, 1.0)

    until = datetime.now(UTC) + timedelta(hours=6)
    assert repo.is_quarantined(domain) is False
    repo.quarantine(domain, until)
    assert repo.is_quarantined(domain) is True
    record = repo.get_politeness(domain)
    assert record is not None and record.quarantined_until == until
    repo.upsert_politeness(
        DomainPolitenessRecord(
            domain=domain,
            rps=2.0,
            crawl_delay=1.5,
            robots={"text": "User-agent: *", "status": 200},
            robots_fetched_at=start,
            quarantined_until=None,
        )
    )
    saved = repo.get_politeness(domain)
    assert saved is not None
    assert (saved.rps, saved.crawl_delay) == (2.0, 1.5)
    assert saved.robots is not None and saved.robots["status"] == 200


def test_frontier_failed_rows_are_revived_after_the_recheck_stamp(pg_database) -> None:
    domain = f"revive-{_suffix()}.ac.in"
    url = f"https://{domain}/dead.pdf"
    repo = CrawlFrontierRepo(pg_database)
    now = datetime.now(UTC)

    repo.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=now))
    parked_until = now + timedelta(days=7)
    repo.set_next_allowed_at(url, parked_until)
    failed = repo.set_state(url, "failed", attempts=5)
    assert failed is not None and failed.state == "failed"

    # Re-discovery keeps the failed state and the later recheck stamp.
    again = repo.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=now))
    assert again.state == "failed"
    assert again.next_allowed_at == parked_until

    assert repo.revive_failed(now) == 0
    assert repo.get(url).state == "failed"
    assert repo.revive_failed(parked_until + timedelta(seconds=1)) == 1
    assert repo.get(url).state == "queued"


def test_frontier_expired_rows_are_revived_after_the_recheck_stamp(pg_database) -> None:
    domain = f"expired-{_suffix()}.ac.in"
    url = f"https://{domain}/gone.pdf"
    repo = CrawlFrontierRepo(pg_database)
    now = datetime.now(UTC)

    repo.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=now))
    recheck = now + timedelta(days=90)
    expired = repo.expire(url, recheck, tier="httpx")
    assert expired is not None
    assert expired.state == "done"
    assert expired.expired_at == recheck
    assert expired.tier_used == "httpx"
    assert expired.attempts == 1

    # A normally completed row (same state, past stamp) is not an expired row:
    # only the marker makes it eligible, so it is never re-crawled.
    plain = f"https://{domain}/done.pdf"
    repo.enqueue(FrontierUpsert(url=plain, domain=domain, next_allowed_at=now))
    repo.set_state(plain, "done")

    assert repo.revive_expired(now) == 0
    assert repo.get(url).state == "done"
    assert repo.revive_expired(recheck + timedelta(seconds=1)) == 1
    revived = repo.get(url)
    assert revived.state == "queued"
    assert revived.expired_at is None


def test_revive_expired_honours_the_per_run_cap(pg_database) -> None:
    repo = CrawlFrontierRepo(pg_database)
    now = datetime.now(UTC)
    domain = f"expcap-{_suffix()}.ac.in"
    urls = [f"https://{domain}/{index}.pdf" for index in range(3)]
    for url in urls:
        repo.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=now))
        repo.expire(url, now - timedelta(seconds=1))

    assert repo.revive_expired(now, limit=2) == 2
    assert sum(1 for url in urls if repo.get(url).state == "queued") == 2
    assert repo.revive_expired(now, limit=2) == 1


def test_conditional_get_roundtrip_preserves_validators_and_bumps_last_seen(pg_database) -> None:
    documents = DocumentsRepo(pg_database)
    snapshots = SnapshotsRepo(pg_database)
    url = f"https://example.ac.in/conditional/{_suffix()}.pdf"
    first_seen = datetime(2020, 1, 1, tzinfo=UTC)

    stored = documents.upsert(
        DocumentUpsert(
            url=url,
            domain="example.ac.in",
            etag='"v1"',
            last_modified=first_seen,
            last_seen=first_seen,
        )
    )
    assert stored.etag == '"v1"'

    request = FetchRequest.revalidate(
        stored.url, etag=stored.etag, last_modified=stored.last_modified
    )
    assert request.etag == '"v1"'
    assert request.last_modified == http_date(first_seen)

    # A 304 writes no snapshot; the caller records the revalidation instead.
    revalidated = documents.upsert(DocumentUpsert(url=url, domain="example.ac.in", http_status=304))
    assert revalidated.id == stored.id
    assert revalidated.etag == '"v1"'
    assert revalidated.http_status == 304
    assert revalidated.last_seen is not None
    assert revalidated.last_seen > first_seen
    assert snapshots.list_for_document(revalidated.id) == []


def test_find_by_sha256_returns_the_earliest_owner_and_can_skip_non_evidence(
    pg_database,
) -> None:
    documents = DocumentsRepo(pg_database)
    snapshots = SnapshotsRepo(pg_database)
    suffix = _suffix()
    sha = suffix.ljust(64, "0")
    navigation = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/nav-{suffix}.html",
            domain="example.ac.in",
            role="navigation",
        )
    )
    evidence = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/notice-{suffix}.pdf",
            domain="example.ac.in",
            role="evidence",
        )
    )
    for index, document in enumerate((navigation, evidence)):
        snapshots.create(
            SnapshotCreate(
                document_id=document.id,
                sha256=sha,
                bytes_path=f"objects/{index}",
            )
        )

    # The earliest row is the canonical owner ...
    assert snapshots.find_by_sha256(sha).document_id == navigation.id
    # ... but a navigation row must never shadow evidence bytes.
    assert snapshots.find_by_sha256(sha, evidence_only=True).document_id == evidence.id
    assert (
        snapshots.find_by_sha256(sha, evidence_only=True, exclude_document_id=evidence.id) is None
    )


def test_seed_projects_registry(pg_database, registry) -> None:
    from fmd.seed import seed_database

    counts = seed_database(pg_database, registry)
    assert counts["countries"] == len(registry.countries.countries)
    assert counts["sources"] == len(registry.sources.sources)
    assert counts["exams"] == len(registry.exams.exams)
    assert CountriesRepo(pg_database).get("IN") is not None
    assert SourcesRepo(pg_database).get(registry.sources.sources[0].id) is not None
    assert ExamsRepo(pg_database).get(registry.exams.exams[0].id) is not None


def test_post_request_shape_is_replayable_on_documents_and_frontier(pg_database) -> None:
    suffix = _suffix()
    documents = DocumentsRepo(pg_database)
    url = f"https://nabh.example/admin-ajax.php?t={suffix}"
    body = {"action": "hospitals", "page": 2}
    stored = documents.upsert(
        DocumentUpsert(
            url=url,
            domain="nabh.example",
            kind="directory",
            http_method="POST",
            http_body=body,
            request_headers={"content-type": "application/x-www-form-urlencoded"},
        )
    )
    assert stored.http_method == "POST"
    assert stored.http_body == body
    assert stored.request_headers is not None
    # A later conditional revalidation written as a bare GET must not erase the
    # POST shape that makes the source replayable.
    revalidated = documents.upsert(DocumentUpsert(url=url, domain="nabh.example", http_status=304))
    assert revalidated.http_method == "POST"
    assert revalidated.http_body == body

    frontier = CrawlFrontierRepo(pg_database)
    record = frontier.enqueue(
        FrontierUpsert(
            url=f"https://nabh.example/page/{suffix}",
            domain="nabh.example",
            http_method="POST",
            http_body=body,
        )
    )
    assert record.http_method == "POST"
    assert record.http_body == body
    again = frontier.enqueue(FrontierUpsert(url=record.url, domain="nabh.example"))
    assert again.http_method == "POST"
    assert again.http_body == body


def test_document_upsert_can_be_built_from_a_document_ref(pg_database) -> None:
    from fmd.discover.base import DocumentRef

    suffix = _suffix()
    ref = DocumentRef(
        url=f"https://nabh.example/admin-ajax.php?d={suffix}",
        metadata={"request_method": "POST", "request_body": {"action": "states"}},
    )
    upsert = DocumentUpsert.from_document_ref(ref)
    assert upsert.domain == "nabh.example"
    assert upsert.http_method == "POST"
    assert upsert.http_body == {"action": "states"}
    saved = DocumentsRepo(pg_database).upsert(upsert)
    assert saved.http_body == {"action": "states"}

    frontier_upsert = FrontierUpsert.from_document_ref(ref)
    assert frontier_upsert.domain == "nabh.example"
    assert frontier_upsert.http_method == "POST"
    frontier_record = CrawlFrontierRepo(pg_database).enqueue(frontier_upsert)
    assert frontier_record.http_body == {"action": "states"}


def test_aishe_entity_lookup_is_exact_normalised_and_never_unique(pg_database) -> None:
    """The join key is exact after normalisation; duplicates stay visible."""
    suffix = _suffix()
    entities = EntitiesRepo(pg_database)
    college = entities.create(
        EntityCreate(
            kind="institution",
            canonical_name=f"AISHE College {suffix}",
            aishe_code="U-0523",
        )
    )
    duplicate = entities.create(
        EntityCreate(
            kind="institution",
            canonical_name=f"AISHE Duplicate {suffix}",
            aishe_code="U0523",
        )
    )
    other = entities.create(
        EntityCreate(
            kind="institution",
            canonical_name=f"AISHE Other {suffix}",
            aishe_code="C-12345",
        )
    )
    merged = entities.create(
        EntityCreate(
            kind="institution",
            canonical_name=f"AISHE Merged {suffix}",
            aishe_code="U-9999",
        )
    )
    survivor = entities.create(
        EntityCreate(kind="institution", canonical_name=f"AISHE Survivor {suffix}")
    )
    entities.merge(merged.id, survivor.id, score=1.0)

    # Case/separator differences are the same key; the two rows stay two
    # candidates (the caller must treat them as ambiguous, not pick one).
    assert entities.find_by_aishe_code("U-0523") == [college.id, duplicate.id]
    assert entities.find_by_aishe_code("u 0523") == [college.id, duplicate.id]
    assert entities.find_by_aishe_code("C12345") == [other.id]
    # A merged row resolves to its survivor.
    assert entities.find_by_aishe_code("U-9999") == [survivor.id]
    # Different digits and non-codes are never matched.
    assert entities.find_by_aishe_code("U-0524") == []
    assert entities.find_by_aishe_code("AISHE Code") == []


def test_alias_accepts_manual_and_evidence_span(pg_database) -> None:
    suffix = _suffix()
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name=f"Span Institute {suffix}")
    )
    manual = AliasesRepo(pg_database).create(
        AliasCreate(
            entity_id=entity.id,
            alias=f"Span Vishwavidyalaya {suffix}",
            alias_type="manual",
            span_start=4,
            span_end=31,
            quote=f"Span Vishwavidyalaya {suffix}",
            confirmed_by="reviewer@example.org",
            confirmed_at=datetime.now(UTC),
        )
    )
    assert manual.alias_type == "manual"
    assert (manual.span_start, manual.span_end) == (4, 31)
    assert manual.confirmed_by == "reviewer@example.org"
    listed = AliasesRepo(pg_database).list_manual_for_entity(entity.id)
    assert [row.id for row in listed] == [manual.id]


# --------------------------------------------------------------- merge integrity

CLAIM_CONTENT_COLUMNS = (
    "extraction_id",
    "predicate",
    "value_json",
    "unit",
    "qualifier_json",
    "quote",
    "char_start",
    "char_end",
    "confidence",
    "observed_at",
    "method",
    "superseded_by",
)


def _extraction(database, suffix: str) -> tuple[int, str]:
    url = f"https://example.ac.in/merge/{suffix}.pdf"
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(url=url, domain="example.ac.in", kind="fee_schedule")
    )
    text = f"Tuition for {suffix} is INR 100000 per year."
    data = text.encode()
    digest = hashlib.sha256(data).hexdigest()
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(document_id=document.id, sha256=digest, bytes_path=f"o/{digest}")
    )
    extraction = ExtractionsRepo(database).create(
        ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text)
    )
    return extraction.id, text


def _add_claim(database, entity_id: int, extraction_id: int, text: str, confidence: float = 0.9):
    return ClaimsRepo(database).create(
        ClaimCreate(
            extraction_id=extraction_id,
            entity_id=entity_id,
            predicate="tuition_per_year",
            value={"amount": 100000, "currency": "INR"},
            unit="INR",
            qualifier={"period": "per_year"},
            quote=text,
            char_start=0,
            char_end=len(text),
            confidence=confidence,
        )
    )


def _claim_rows(database, entity_id: int) -> dict[int, dict]:
    with database.connection() as conn:
        rows = conn.execute(
            "SELECT * FROM claims WHERE entity_id = %s ORDER BY id", (entity_id,)
        ).fetchall()
    return {int(row["id"]): dict(row) for row in rows}


def _score(database, entity_id: int, claims_hash: str) -> int:
    return (
        ScoresRepo(database)
        .create(
            ScoreCreate(
                entity_id=entity_id,
                scorer_version="0.1.0",
                weights_version="test",
                claims_hash=claims_hash,
                sub_scores={"fees": {"point": 1, "lo": 1, "hi": 1}},
                evidence_tier="thin",
            )
        )
        .id
    )


def test_merge_reparents_evidence_and_unmerge_restores_exactly(pg_database) -> None:
    suffix = _suffix()
    entities = EntitiesRepo(pg_database)
    source = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Source Institute {suffix}", country="IN")
    )
    target = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Target Institute {suffix}", country="IN")
    )
    extraction_id, text = _extraction(pg_database, suffix)
    source_claim = _add_claim(pg_database, source.id, extraction_id, text)
    target_claim = _add_claim(pg_database, target.id, extraction_id, text, confidence=0.7)

    aliases = AliasesRepo(pg_database)
    manual = aliases.create(
        AliasCreate(
            entity_id=source.id,
            alias=f"Source Vishwavidyalaya {suffix}",
            alias_type="manual",
            confirmed_by="reviewer@example.org",
            confirmed_at=datetime.now(UTC),
        )
    )
    acronym = aliases.create(
        AliasCreate(entity_id=source.id, alias=f"SI{suffix}", alias_type="acronym")
    )

    programme = ProgrammesRepo(pg_database).create(
        ProgrammeCreate(
            institution_id=source.id,
            name=f"BSc MLT {suffix}",
            credential_level="degree",
        )
    )
    cost = CostItemsRepo(pg_database).create(
        CostItemCreate(
            programme_id=programme.id,
            category="tuition",
            label="Year 1",
            amount=100000,
            currency="INR",
            period="per_year",
        )
    )
    financing = FinancingOptionsRepo(pg_database).create(
        FinancingOptionCreate(
            scope="domestic",
            lender="Example Bank",
            scheme=f"scheme-{suffix}",
            source_claim_id=source_claim.id,
        )
    )

    before = _claim_rows(pg_database, source.id)
    assert set(before) == {source_claim.id}

    _, audit = entities.merge(source.id, target.id, score=0.9, thresholds_version="er-v1")
    evidence = audit.features["evidence"]
    assert evidence["claims"] == [source_claim.id]
    assert set(evidence["aliases"]) == {manual.id, acronym.id}
    assert evidence["programmes"] == [programme.id]
    assert evidence["cost_items"] == [cost.id]
    assert evidence["financing_options"] == [financing.id]
    assert evidence["target_claims_before"] == [target_claim.id]

    # Evidence moved, content untouched.
    assert set(_claim_rows(pg_database, source.id)) == set()
    moved_rows = _claim_rows(pg_database, target.id)
    assert set(moved_rows) == {source_claim.id, target_claim.id}
    for column in CLAIM_CONTENT_COLUMNS:
        assert moved_rows[source_claim.id][column] == before[source_claim.id][column]
    assert ProgrammesRepo(pg_database).get(programme.id).institution_id == target.id

    moved_manual = AliasesRepo(pg_database).list_manual_for_entity(target.id)
    assert [(row.id, row.alias_type) for row in moved_manual] == [(manual.id, "manual")]

    result = entities.unmerge(source.id)
    assert result.ok and not result.conflict
    assert result.moved_back["claims"] == [source_claim.id]
    assert result.moved_back["programmes"] == [programme.id]

    restored = _claim_rows(pg_database, source.id)
    assert set(restored) == {source_claim.id}
    for column in CLAIM_CONTENT_COLUMNS:
        assert restored[source_claim.id][column] == before[source_claim.id][column]
    assert set(_claim_rows(pg_database, target.id)) == {target_claim.id}
    assert ProgrammesRepo(pg_database).get(programme.id).institution_id == source.id
    restored_manual = AliasesRepo(pg_database).list_manual_for_entity(source.id)
    assert [(row.id, row.alias_type) for row in restored_manual] == [(manual.id, "manual")]
    assert aliases.list_for_entity(target.id) == []
    history = entities.audit_for_pair(source.id, target.id)
    assert [row.band for row in history] == ["reject", "accept"]


def test_merge_never_alters_claim_content_and_hash_follows_membership(pg_database) -> None:
    suffix = _suffix()
    entities = EntitiesRepo(pg_database)
    source = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Hash Source {suffix}", country="IN")
    )
    target = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Hash Target {suffix}", country="IN")
    )
    blank = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Blank {suffix}", country="IN")
    )
    extraction_id, text = _extraction(pg_database, suffix)
    claims = ClaimsRepo(pg_database)
    source_claim = _add_claim(pg_database, source.id, extraction_id, text)
    target_claim = _add_claim(pg_database, target.id, extraction_id, text, confidence=0.55)

    source_hash_before = claims.claims_hash(source.id)
    target_hash_before = claims.claims_hash(target.id)
    content_before = {
        claim_id: {column: row[column] for column in CLAIM_CONTENT_COLUMNS}
        for claim_id, row in _claim_rows(pg_database, target.id).items()
    }
    content_before.update(
        {
            claim_id: {column: row[column] for column in CLAIM_CONTENT_COLUMNS}
            for claim_id, row in _claim_rows(pg_database, source.id).items()
        }
    )

    entities.merge(source.id, target.id, score=0.8, thresholds_version="er-v1")

    content_after = {
        claim_id: {column: row[column] for column in CLAIM_CONTENT_COLUMNS}
        for claim_id, row in _claim_rows(pg_database, target.id).items()
    }
    assert content_after == content_before

    # The source's hash changed only because its claim membership became empty;
    # the target's only because it gained the source's rows.
    assert claims.claims_hash(source.id) == claims.claims_hash(blank.id)
    assert claims.claims_hash(source.id) != source_hash_before
    assert claims.claims_hash(target.id) != target_hash_before
    assert set(content_after) == {source_claim.id, target_claim.id}


def test_merge_marks_scores_stale_without_deleting_them(pg_database) -> None:
    suffix = _suffix()
    entities = EntitiesRepo(pg_database)
    source = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Score Source {suffix}", country="IN")
    )
    target = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Score Target {suffix}", country="IN")
    )
    scores = ScoresRepo(pg_database)
    source_score = _score(pg_database, source.id, "a" * 64)
    target_score = _score(pg_database, target.id, "b" * 64)
    assert scores.latest_for_entity(source.id).id == source_score

    _, audit = entities.merge(source.id, target.id, score=0.95, thresholds_version="er-v1")
    assert audit.features["scores_invalidated"] == {
        "source": [source_score],
        "target": [target_score],
    }

    for entity_id, score_id in ((source.id, source_score), (target.id, target_score)):
        rows = scores.list_for_entity(entity_id)
        assert [(row.id, row.stale) for row in rows] == [(score_id, True)]
        # The stale row survives; it is never deleted.
        assert scores.latest_for_entity(entity_id) is None
        assert scores.latest_for_entity(entity_id, include_stale=True).id == score_id

    fresh = _score(pg_database, target.id, "c" * 64)
    latest = scores.latest_for_entity(target.id)
    assert latest is not None and latest.id == fresh and latest.stale is False


def test_unmerge_returns_a_conflict_when_the_evidence_has_drifted(pg_database) -> None:
    suffix = _suffix()
    entities = EntitiesRepo(pg_database)
    source = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Drift Source {suffix}", country="IN")
    )
    target = entities.create(
        EntityCreate(kind="institution", canonical_name=f"Drift Target {suffix}", country="IN")
    )
    extraction_id, text = _extraction(pg_database, suffix)
    source_claim = _add_claim(pg_database, source.id, extraction_id, text)
    entities.merge(source.id, target.id, score=0.9, thresholds_version="er-v1")

    intruder = _add_claim(pg_database, target.id, extraction_id, text, confidence=0.4)

    result = entities.unmerge(source.id)
    assert result.conflict and not result.ok
    assert result.audit is None
    assert any(str(intruder.id) in item for item in result.drift)

    # Nothing moved, the merge link is intact, and no decision was recorded.
    assert EntitiesRepo(pg_database).get(source.id).merged_into_entity_id == target.id
    assert set(_claim_rows(pg_database, target.id)) == {source_claim.id, intruder.id}
    assert [row.band for row in entities.audit_for_pair(source.id, target.id)] == ["accept"]


def test_frontier_keeps_post_shape_and_conditional_validators_across_the_queue(
    pg_database,
) -> None:
    from fmd.discover.base import DocumentRef
    from fmd.frontier.queue import Frontier

    suffix = _suffix()
    ref = DocumentRef(
        url=f"https://nabh.example/admin-ajax.php?t={suffix}",
        etag='"abc123"',
        last_modified="Tue, 13 Oct 2026 10:00:00 GMT",
        metadata={
            "request_method": "POST",
            "request_body": {"action": "hospitals"},
            "request_headers": {"X-Requested-With": "XMLHttpRequest"},
        },
    )
    frontier = Frontier.from_database(pg_database)
    queued = frontier.enqueue_ref(ref)
    assert queued.http_method == "POST"
    assert queued.http_body == {"action": "hospitals"}

    stored = CrawlFrontierRepo(pg_database).get(ref.url)
    assert stored is not None
    assert stored.request_headers is not None
    assert stored.request_headers["If-None-Match"] == '"abc123"'
    assert stored.request_headers["If-Modified-Since"] == "Tue, 13 Oct 2026 10:00:00 GMT"
    assert stored.request_headers["X-Requested-With"] == "XMLHttpRequest"


# ----------------------------------------------------------------- sections (W8)


def test_sections_repo_round_trip_and_breadcrumb(pg_database) -> None:
    suffix = _suffix()
    url = f"https://example.ac.in/outline/{suffix}.pdf"
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(url=url, domain="example.ac.in", kind="accreditation")
    )
    from fmd.db import SectionNodeCreate, SectionsRepo, SectionTreeWrite

    repo = SectionsRepo(pg_database)
    tree = SectionTreeWrite(
        document_id=document.id,
        extractor="heuristic",
        extractor_version="pdftext:1.2.3",
        nodes=[
            SectionNodeCreate(
                node_key=1,
                level=1,
                title="4. Fees",
                char_start=100,
                char_end=400,
                heading_char_start=100,
                heading_char_end=108,
                page_no=2,
                bbox=[10.0, 20.0, 300.0, 40.0],
            ),
            SectionNodeCreate(
                node_key=2,
                level=2,
                title="4.2 Hostel",
                char_start=140,
                char_end=400,
                heading_char_start=140,
                heading_char_end=150,
                page_no=2,
                parent_key=1,
            ),
        ],
    )
    assert repo.replace_for_document(tree) == 2

    rows = repo.list_for_document(document.id)
    assert [(row.node_key, row.title, row.level) for row in rows] == [
        (1, "4. Fees", 1),
        (2, "4.2 Hostel", 2),
    ]
    assert rows[1].parent_id == rows[0].id
    assert rows[0].bbox == [10.0, 20.0, 300.0, 40.0]

    # The breadcrumb lookup resolves the deepest section containing the span.
    found = repo.breadcrumb(document.id, 150, 160)
    assert found is not None
    assert found["node"].title == "4.2 Hostel"
    assert found["breadcrumb"] == ["4. Fees", "4.2 Hostel"]
    # A span before the first heading has no section.
    assert repo.breadcrumb(document.id, 0, 10) is None

    # A whole-tree write replaces (derived structure, never appended).
    smaller = SectionTreeWrite(
        document_id=document.id,
        extractor="docling",
        nodes=tree.nodes[:1],
    )
    repo.replace_for_document(smaller)
    assert [row.title for row in repo.list_for_document(document.id)] == ["4. Fees"]
    repo.delete_for_document(document.id)
    assert repo.list_for_document(document.id) == []


def test_migration_0009_is_registered_and_idempotent(pg_database) -> None:
    applied = applied_migrations(pg_database)
    assert "0009_document_sections" in applied
    # A re-apply is a no-op with the same checksum (never an error).
    versions = run_migrations(pg_database)
    assert versions == []


def test_revive_failed_honours_the_per_run_cap(pg_database) -> None:
    repo = CrawlFrontierRepo(pg_database)
    now = datetime.now(UTC)
    domain = f"cap-{_suffix()}.ac.in"
    urls = [f"https://{domain}/{index}.pdf" for index in range(3)]
    for url in urls:
        repo.enqueue(FrontierUpsert(url=url, domain=domain, next_allowed_at=now))
        repo.set_next_allowed_at(url, now - timedelta(seconds=1))
        repo.set_state(url, "failed", attempts=5)

    assert repo.revive_failed(now, limit=2) == 2
    assert sum(1 for url in urls if repo.get(url).state == "queued") == 2
    assert repo.revive_failed(now, limit=2) == 1


def test_robots_policy_persists_through_the_postgres_domain_store(pg_database) -> None:
    from fmd.fetch.ladder import FetchLadder
    from fmd.fetch.types import FetchResult
    from fmd.frontier.state import PostgresDomainStateStore

    class Tier:
        name = "httpx"

        def fetch(self, request: FetchRequest) -> FetchResult:
            return FetchResult(
                url=request.url,
                final_url=request.url,
                status=200,
                body=b"User-agent: *\nDisallow: /private\n",
            )

    domain = f"robots-{_suffix()}.ac.in"
    store = PostgresDomainStateStore(pg_database)
    ladder = FetchLadder(fetchers=[Tier()], domain_state=store)

    assert ladder.robots.decision(f"https://{domain}/public").allowed is True

    # Persisted robots policies are keyed by canonical origin, not registrable
    # domain (CR-54, fmd/fetch/robots.py:_origin_key); robots._cached/_store
    # and DomainStateStore.load all use that origin key.
    origin_key = f"https://{domain}"
    row = CrawlFrontierRepo(pg_database).get_politeness(origin_key)
    assert row is not None and row.robots is not None
    assert row.robots["case"] == "policy"
    # Bare registrable-domain row (rate-limit state) holds no per-origin
    # robots policy — proves the origin keys are isolated (CR-54).
    bare = CrawlFrontierRepo(pg_database).get_politeness(domain)
    assert bare is None or bare.robots is None


def test_set_plan_persists_the_planned_document_kind(pg_database) -> None:
    documents = DocumentsRepo(pg_database)
    url = f"https://kind-{_suffix()}.ac.in/NAAC-grade-sheet.pdf"
    document = documents.upsert(DocumentUpsert(url=url, domain="kind.ac.in"))
    assert document.kind is None
    updated = documents.set_plan(
        document.id,
        extraction_family="accreditation",
        entity_id=None,
        plan_state="abstained",
        kind="naac_grade_sheet",
    )
    assert updated is not None
    assert updated.kind == "naac_grade_sheet"
    # Omitting the kind keeps the stored one.
    kept = documents.set_plan(
        document.id, extraction_family="accreditation", entity_id=None, plan_state="abstained"
    )
    assert kept.kind == "naac_grade_sheet"


def test_institution_domains_are_requeued_on_cadence_and_on_a_cap_change(pg_database) -> None:
    repo = InstitutionDomainsRepo(pg_database)
    domain = f"recrawl-{_suffix()}.ac.in"
    repo.upsert(InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", priority=5))
    assert [row.domain for row in repo.list_candidates(10)] == [domain]

    repo.mark([domain], "planned", reason="adapter_planned", caps_version="v1")
    # Planned is one-shot without a recrawl policy...
    assert repo.list_candidates(10) == []
    # ...and stays done under the same caps while the crawl is fresh.
    assert repo.list_candidates(10, recrawl_after_days=90, caps_version="v1") == []
    # A cap change makes the old crawl stale immediately.
    due = repo.list_candidates(10, recrawl_after_days=90, caps_version="v2")
    assert [row.domain for row in due] == [domain]
    assert due[0].caps_version == "v1"
    assert due[0].last_crawled_at is not None
    # The unbounded form returns the same due row (whole backlog ranked).
    assert [
        row.domain for row in repo.list_candidates(None, recrawl_after_days=90, caps_version="v2")
    ] == [domain]

    # The cadence alone re-queues it once the last crawl is old enough.
    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE institution_domains SET last_crawled_at = now() - interval '91 days' "
            "WHERE domain = %s",
            (domain,),
        )
    assert [
        row.domain for row in repo.list_candidates(10, recrawl_after_days=90, caps_version="v1")
    ] == [domain]


def test_institution_domain_priority_only_rises_and_ranks_the_backlog(pg_database) -> None:
    """A name-aware targeting score is persisted and orders admission."""
    repo = InstitutionDomainsRepo(pg_database)
    suffix = _suffix()
    generic = f"generic-{suffix}.ac.in"
    health = f"health-{suffix}.ac.in"
    for domain in (generic, health):
        repo.upsert(
            InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", priority=15)
        )

    # A re-ingest knows only type/website and must not lower the targeting score.
    repo.upsert(InstitutionDomainSeed(domain=health, seed_url=f"https://{health}/", priority=5))
    repo.set_priority(health, 85, reason="name:health+30")

    rows = repo.list_candidates(None)  # no limit: the whole backlog is ranked
    assert [row.domain for row in rows if row.domain in {generic, health}] == [health, generic]
    assert next(row for row in rows if row.domain == health).reason == "name:health+30"
    # Leave the shared test schema's queue as found: this test only ordered rows.
    repo.mark([generic, health], "planned", reason="test_cleanup")


def test_institution_domains_promote_in_batches_and_admit_in_rotation(pg_database) -> None:
    """The pending backlog is promoted in bounded batches and rotates."""
    repo = InstitutionDomainsRepo(pg_database)
    suffix = _suffix()
    high = f"high-{suffix}.ac.in"
    low = f"low-{suffix}.ac.in"
    other = f"other-{suffix}.ac.in"
    for domain, priority in ((low, 1), (high, 9), (other, 5)):
        repo.upsert(
            InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", priority=priority)
        )

    # Highest priority first, bounded by the batch.
    assert repo.promote(1, reason="test_promote") == [high]
    assert repo.promote(1, reason="test_promote") == [other]
    assert [row.domain for row in repo.list_for_cycle(10)] == [high, other]
    assert {row.domain for row in repo.list_by_state("pending")} == {low}

    # Within one priority, finishing a crawl turn sends a domain behind the rest.
    first = f"first-{suffix}.ac.in"
    second = f"second-{suffix}.ac.in"
    for domain in (first, second):
        repo.upsert(InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", priority=3))
    repo.promote(2, reason="test_promote")
    # A plain re-mark (the ingest selecting it again) is not a turn: no move.
    repo.mark([first], "queued")
    assert [row.domain for row in repo.list_for_cycle(10) if row.priority == 3] == [
        first,
        second,
    ]
    repo.mark([first], "queued", admitted=True)
    assert [row.domain for row in repo.list_for_cycle(10) if row.priority == 3] == [
        second,
        first,
    ]
    # A bounded admission never returns more than the batch.
    assert len(repo.list_for_cycle(1)) == 1


def test_institution_domain_queued_remark_keeps_admission_time(pg_database) -> None:
    """Re-selecting an already-queued domain must not reset the rotation clock.

    The ingest marks the same top-N queued domains every cycle. Refreshing
    ``last_queued_at`` on that re-mark made every queued row share one timestamp
    again, so ``list_for_cycle`` returned the same batch forever (drained13s).
    Only entering the queue or finishing a crawl turn moves the clock.
    """
    repo = InstitutionDomainsRepo(pg_database)
    suffix = _suffix()
    names = [f"rot-{index}-{suffix}.ac.in" for index in range(3)]
    for domain in names:
        repo.upsert(InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", priority=5))
    # Queue the three rows with a known old timestamp: ordering must come from
    # the mark semantics, never from the shared backlog or clock resolution.
    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE institution_domains SET state = 'queued', "
            "last_queued_at = now() - interval '30 days' WHERE domain = ANY(%s)",
            (names,),
        )
    before = {
        row.domain: row.last_queued_at for row in repo.list_for_cycle(50) if row.domain in names
    }
    assert set(before) == set(names) and all(before.values())

    # The per-cycle ingest re-mark of already-queued rows is not an admission.
    repo.mark(names[:1], "queued", reason="selected_for_crawl")
    after = {
        row.domain: row.last_queued_at for row in repo.list_for_cycle(50) if row.domain in names
    }
    assert after == before
    assert [row.domain for row in repo.list_for_cycle(50) if row.domain in names] == names

    # A finished crawl turn rotates the admitted domain to the back.
    repo.mark(names[:1], "queued", admitted=True)
    rotated = [row.domain for row in repo.list_for_cycle(50) if row.domain in names]
    assert rotated == names[1:] + names[:1]

    # Leave the shared schema's queue as found.
    repo.mark(names, "planned", reason="test_cleanup")


def test_institution_domain_failed_turns_cool_down_then_park(pg_database) -> None:
    """A repeatedly failing domain leaves the admission batch (migration 0028).

    A partial walk that failed every later page stayed queued and was
    re-admitted every cycle. One failed turn sets a cooldown; after the attempt
    bound the domain is parked with its reason.
    """
    repo = InstitutionDomainsRepo(pg_database)
    domain = f"retry-{_suffix()}.ac.in"
    repo.upsert(InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", priority=5))
    repo.mark([domain], "queued", reason="test_queue")
    assert domain in [row.domain for row in repo.list_for_cycle(500)]

    outcome = repo.record_turn_failure(
        [domain], reason="adapter_no_progress:unreachable", max_attempts=2, cooldown_s=3600
    )
    assert outcome == {"cooled": [domain], "terminal": []}
    # Cooling: not admitted, and not a candidate for the ingest either.
    assert domain not in [row.domain for row in repo.list_for_cycle(500)]
    assert domain not in [row.domain for row in repo.list_candidates(None)]
    row = next(row for row in repo.list_by_state("queued") if row.domain == domain)
    assert row.attempts == 1 and row.retry_after is not None

    # The cooldown elapses: admissible again with the attempt kept.
    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE institution_domains SET retry_after = now() - interval '1 second' "
            "WHERE domain = %s",
            (domain,),
        )
    assert domain in [row.domain for row in repo.list_for_cycle(500)]

    # The second failed turn reaches the bound: parked, never admitted again.
    outcome = repo.record_turn_failure(
        [domain], reason="adapter_no_progress:unreachable", max_attempts=2, cooldown_s=3600
    )
    assert outcome == {"cooled": [], "terminal": [domain]}
    assert domain not in [row.domain for row in repo.list_for_cycle(500)]
    parked = next(row for row in repo.list_by_state("skipped") if row.domain == domain)
    assert parked.reason == "adapter_no_progress:unreachable"
    assert parked.retry_after is None


def test_institution_domain_resume_pending_is_admitted_first(pg_database) -> None:
    """An incomplete BFS cursor outranks a fresh domain in admission."""
    repo = InstitutionDomainsRepo(pg_database)
    suffix = _suffix()
    fresh = f"fresh-{suffix}.ac.in"
    resumable = f"resume-{suffix}.ac.in"
    for domain in (fresh, resumable):
        repo.upsert(InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", priority=1))
        repo.mark([domain], "queued", reason="test_queue")
    # ``fresh`` was admitted last: plain rotation would pick it first.
    with pg_database.connection() as conn:
        conn.execute(
            "UPDATE institution_domains SET last_queued_at = now() - interval '1 hour' "
            "WHERE domain = %s",
            (resumable,),
        )
        conn.execute(
            "UPDATE institution_domains SET last_queued_at = now() WHERE domain = %s",
            (fresh,),
        )
    repo.mark([resumable], "queued", resume=True)
    ordered = [row.domain for row in repo.list_for_cycle(500) if row.domain in {fresh, resumable}]
    assert ordered == [resumable, fresh]

    # A failed turn keeps the cursor resumable while cooling down; a finished
    # walk clears it and resets the retry budget.
    repo.record_turn_failure(
        [resumable], reason="adapter_no_progress:unreachable", max_attempts=3, cooldown_s=60
    )
    row = next(row for row in repo.list_by_state("queued") if row.domain == resumable)
    assert row.resume_pending is True and row.retry_after is not None
    repo.mark([resumable], "planned", reason="adapter_planned", caps_version="v1")
    row = next(row for row in repo.list_by_state("planned") if row.domain == resumable)
    assert row.attempts == 0
    assert row.retry_after is None
    assert row.resume_pending is False
    # Leave the shared schema's queue as found: skipped is terminal for the
    # admission and drain probes, so the leftover rows cannot leak into them.
    repo.mark([fresh, resumable], "skipped", reason="test_cleanup")


def test_institution_domain_entity_hint_matches_subdomains(pg_database) -> None:
    """A host belongs to the entity of its domain, exact or under it."""
    entity_id = (
        EntitiesRepo(pg_database)
        .create(
            EntityCreate(
                kind="institution", canonical_name=f"Hint University {_suffix()}", country="IN"
            )
        )
        .id
    )
    repo = InstitutionDomainsRepo(pg_database)
    domain = f"hint-{_suffix()}.ac.in"
    repo.upsert(
        InstitutionDomainSeed(domain=domain, seed_url=f"https://{domain}/", entity_id=entity_id)
    )

    assert repo.entity_for_host(domain) == entity_id
    assert repo.entity_for_host(f"files.{domain}") == entity_id
    assert repo.entity_for_host(f"www.{domain}") == entity_id
    assert repo.entity_for_host("unknown.example.org") is None
    # Whole labels only: a longer word or a parent domain is not this site.
    assert repo.entity_for_host(f"evilsite-{domain}") is None
    assert repo.entity_for_host(f"{domain}.evil.com") is None


def test_institution_domain_entity_hint_matches_a_www_seed_host(pg_database) -> None:
    """The queue stores the printed seed host (``www.``) while documents store
    the registrable domain: both sides normalise to the same host."""
    entity_id = (
        EntitiesRepo(pg_database)
        .create(
            EntityCreate(
                kind="institution", canonical_name=f"Seed Host University {_suffix()}", country="IN"
            )
        )
        .id
    )
    repo = InstitutionDomainsRepo(pg_database)
    domain = f"seed-{_suffix()}.ac.in"
    repo.upsert(
        InstitutionDomainSeed(
            domain=f"www.{domain}", seed_url=f"https://www.{domain}/", entity_id=entity_id
        )
    )

    assert repo.entity_for_host(domain) == entity_id
    assert repo.entity_for_host(f"files.{domain}") == entity_id
    assert repo.entity_for_host(f"evilsite-{domain}") is None


def test_extraction_producer_stamp_roundtrip_legacy_unstamped_and_surfaces(pg_database) -> None:
    """Migration 0033: new rows carry the stamp; legacy rows read unstamped.

    The stamp surfaces in the read paths verify/gapfill materialise from
    (``ExtractionRecord``, ``extraction_context``, ``list_latest_extractions``)
    and a row written with no stamp keeps ``None`` -- never a guessed value.
    """
    suffix = _suffix()
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/stamp/{suffix}.pdf",
            domain="example.ac.in",
            kind="fee_structure",
        )
    )
    digest = hashlib.sha256(f"stamp-fixture-{suffix}".encode()).hexdigest()
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="application/pdf",
        )
    )
    extractions = ExtractionsRepo(pg_database)
    text = "Tuition fee INR 50000 per year."
    schema_version = "a" * 64
    stamped = extractions.create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            tool_version="1.0.0",
            model="test-model",
            prompt_version="fee_structure@v7",
            schema_name="fee_structure",
            schema_version=schema_version,
            text=text,
        )
    )

    fetched = extractions.get(stamped.id)
    assert fetched is not None
    assert fetched.tool == "fmd.extract"
    assert fetched.tool_version == "1.0.0"
    assert fetched.model == "test-model"
    assert fetched.prompt_version == "fee_structure@v7"
    assert fetched.schema_name == "fee_structure"
    assert fetched.schema_version == schema_version
    assert fetched.text == text  # provenance text round-trips unchanged
    assert [row.id for row in extractions.list_for_snapshot(snapshot.id)] == [stamped.id]

    gapfill = GapfillRepo(pg_database)
    context = gapfill.extraction_context(stamped.id)
    assert context is not None
    assert context["schema_name"] == "fee_structure"
    assert context["schema_version"] == schema_version
    assert context["prompt_version"] == "fee_structure@v7"
    latest = next(
        row for row in gapfill.list_latest_extractions(100) if row["snapshot_id"] == snapshot.id
    )
    assert latest["extraction_id"] == stamped.id
    assert latest["schema_name"] == "fee_structure"
    assert latest["schema_version"] == schema_version

    # A legacy-shaped row (written before the stamp existed) stays honestly
    # unstamped: ``None`` everywhere, never backfilled.
    legacy = extractions.create(ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text))
    legacy_fetched = extractions.get(legacy.id)
    assert legacy_fetched is not None
    assert legacy_fetched.schema_name is None
    assert legacy_fetched.schema_version is None
    assert legacy_fetched.tool_version is None
    assert legacy_fetched.prompt_version is None
    legacy_context = gapfill.extraction_context(legacy.id)
    assert legacy_context is not None
    assert legacy_context["schema_name"] is None
    assert legacy_context["schema_version"] is None
