"""Migration 0004 and inventory ingest against Postgres (skipped without DATABASE_URL).

No network, no model calls. The schema is created in a throwaway Postgres schema
so the test never mutates another run's data.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import psycopg
import pytest

from fmd.db import (
    Database,
    DocumentsRepo,
    DocumentUpsert,
    SnapshotCreate,
    SnapshotsRepo,
    run_migrations,
)
from fmd.db.repositories import (
    AliasCreate,
    AliasesRepo,
    ClaimCreate,
    ClaimsRepo,
    ClaimVerification,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    InstitutionDomainsRepo,
)
from fmd.ingest.inventory import JsonRowIndex
from fmd.orchestrate.ingest import DEDUPE_ALIAS_EXTRACTOR, InventoryStage
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.seed import seed_database
from fmd.store import SnapshotStore

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS = REPO_ROOT / "db" / "migrations"
UGC_PAYLOAD = (
    Path(__file__).parent / "fixtures" / "ingest" / "ugc_university_details.json"
).read_text(encoding="utf-8")
ESCAPED_UGC_PAYLOAD = (
    Path(__file__).parent / "fixtures" / "ingest" / "ugc_university_details_escaped.json"
).read_text(encoding="utf-8")
NABH_PAYLOAD = (Path(__file__).parent / "fixtures" / "ingest" / "nabh_hospitals.json").read_text(
    encoding="utf-8"
)

#: The UGC inventory repeats an institution with different recognition
#: statuses. Delta: 2(f) + 2(f) & 12B. Epsilon: 2(f) + Section-III +
#: Section-III & 12B. Zeta: one name in two states (an ER merge to review).
RECOGNITION_DUPLICATES_PAYLOAD = json.dumps(
    {
        "m": "Data filled.",
        "c": "success",
        "List": [
            {
                "ID": 1,
                "uni_name": "Delta Institute of Technology",
                "state": "Delhi",
                "status": "2(f)",
                "uni_type": "State",
                "url": "https://delta.example.ac.in",
                "AIshe_code": "U-1001",
            },
            {
                "ID": 2,
                "uni_name": "Delta Institute of Technology",
                "state": "Delhi",
                "status": "2(f) & 12B",
                "uni_type": "State",
                "url": "https://delta.example.ac.in",
                "AIshe_code": "U-1001",
            },
            {
                "ID": 3,
                "uni_name": "Epsilon Institute of Technology",
                "state": "Kerala",
                "status": "2(f)",
                "uni_type": "Deemed",
                "url": "https://epsilon.example.ac.in",
            },
            {
                "ID": 4,
                "uni_name": "Epsilon Institute of Technology",
                "state": "Kerala",
                "status": "Section-III",
                "uni_type": "Deemed",
                "url": "https://epsilon.example.ac.in",
            },
            {
                "ID": 5,
                "uni_name": "Epsilon Institute of Technology",
                "state": "Kerala",
                "status": "Section-III & 12B",
                "uni_type": "Deemed",
                "url": "https://epsilon.example.ac.in",
            },
            {
                "ID": 6,
                "uni_name": "Zeta Institute",
                "state": "Assam",
                "status": "2(f)",
                "uni_type": "State",
                "url": "https://zeta.example.ac.in",
            },
            {
                "ID": 7,
                "uni_name": "Zeta Institute",
                "state": "Bihar",
                "status": "2(f) & 12B",
                "uni_type": "State",
                "url": "https://zeta.example.ac.in",
            },
        ],
    }
)


@pytest.fixture
def schema_database(pg_url: str):
    schema = "test_role_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=3)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def db(schema_database):
    run_migrations(schema_database)
    return schema_database


def test_0004_adds_roles_and_the_institution_domain_queue(schema_database, tmp_path) -> None:
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    for name in (
        "0001_init.sql",
        "0002_er_audit_and_replay.sql",
        "0003_document_plans_and_pipeline_runs.sql",
    ):
        shutil.copy(MIGRATIONS / name, legacy / name)

    assert run_migrations(schema_database, legacy) == [
        "0001_init",
        "0002_er_audit_and_replay",
        "0003_document_plans_and_pipeline_runs",
    ]
    assert run_migrations(schema_database) == [
        "0004_document_roles_and_inventory_targets",
        "0005_claim_verification",
        "0006_programme_materialisation",
        "0007_dedupe_basis",
        "0008_review_actions",
        "0009_document_sections",
        "0010_programme_scoping",
        "0011_document_parses",
        "0012_extract_batched_stage",
        "0013_pipeline_runs_full_stage_set",
        "0014_pipeline_run_quality",
        "0015_retry_state",
        "0016_accreditation_source_capture",
        "0017_aishe_join_index",
        "0017_frontier_document_role",
        "0018_frontier_expired_recheck",
        "0019_snapshot_sha_index",
        "0020_gapfill_requests",
        "0021_gapfill_pipeline_stage",
        "0022_gapfill_request_attempts",
        "0023_crawl_enumeration",
        "0024_document_ingests",
        "0025_retry_terminal",
        "0026_programme_credential_levels",
        "0027_gapfill_gap_cooldowns",
        "0028_institution_domain_retry",
        "0029_retry_missing_parse_acquire",
        "0030_programme_scope_attempts",
        "0031_gapfill_missing_parse_repair",
        "0032_cost_items_institution_scope",
        "0033_extraction_schema_stamp",
        "0034_score_result_json",
        "0035_claim_retirement",
        "0036_score_identity_unique",
        "0037_cost_items_food_topup_method",
        "0038_frontier_parity_and_append_only",
    ]
    assert run_migrations(schema_database) == []

    with schema_database.connection() as conn:
        columns = {
            f"{row['table_name']}.{row['column_name']}"
            for row in conn.execute(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name IN ('documents', 'entities', 'institution_domains')"
            ).fetchall()
        }
        indexes = {
            row["indexname"]
            for row in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
            ).fetchall()
        }
        # Existing rows become evidence: the migration is safe over a live corpus.
        conn.execute(
            "INSERT INTO documents (url, domain) VALUES "
            "('https://legacy.ac.in/a.pdf', 'legacy.ac.in')"
        )
        role = conn.execute(
            "SELECT role FROM documents WHERE url = 'https://legacy.ac.in/a.pdf'"
        ).fetchone()["role"]

    assert "documents.role" in columns
    assert "entities.website_url" in columns
    assert "entities.institution_type" in columns
    assert "documents_role_idx" in indexes
    assert role == "evidence"

    with schema_database.connection() as conn:
        conn.execute(
            "UPDATE documents SET plan_state = 'not_applicable' "
            "WHERE url = 'https://legacy.ac.in/a.pdf'"
        )
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "UPDATE documents SET role = 'listing' WHERE url = 'https://legacy.ac.in/a.pdf'"
            )


def test_ingest_is_idempotent_and_list_extractable_is_evidence_only(db, registry, tmp_path) -> None:
    seed_database(db, registry)  # alias provenance points at a real sources row
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")

    payload = UGC_PAYLOAD.encode("utf-8")
    digest = store.put(payload)
    assert hashlib.sha256(payload).hexdigest() == digest
    inventory_url = "https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1"
    inventory = documents.upsert(
        DocumentUpsert(
            url=inventory_url,
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=inventory.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )
    navigation = documents.upsert(
        DocumentUpsert(
            url="https://alpha-med.example.ac.in/",
            domain="alpha-med.example.ac.in",
            role="navigation",
            plan_state="not_applicable",
        )
    )
    snapshots.create(
        SnapshotCreate(document_id=navigation.id, sha256="c" * 64, bytes_path="objects/c")
    )

    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=EntitiesRepo(db),
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[registry.sources.by_id("ugc_university_list")],
        registry=registry,
    )
    first = RunSummary(run_id="ingest-1", stage="ingest", started_at=utcnow())
    selected = stage.run(summary=first)

    assert first.counts["inventory_documents"] == 1
    assert first.counts["entities_created"] == 3
    assert first.counts["domains_discovered"] == 2
    assert len(selected) == 2  # config max_domains_per_run=25, only 2 exist

    entities = EntitiesRepo(db)
    alpha = entities.find_normalised("institution", "alpha medical sciences")
    assert alpha is not None
    assert alpha.kind == "institution"
    assert alpha.state == "Delhi"
    assert alpha.institution_type == "Central"
    assert alpha.website_url == "http://www.alpha-med.example.ac.in"
    assert AliasesRepo(db).list_for_entity(alpha.id)  # acronym alias

    domains = InstitutionDomainsRepo(db)
    assert domains.counts_by_state() == {"queued": 2}
    assert {row.domain for row in domains.list_by_state("queued")} == {
        "www.alpha-med.example.ac.in",
        "beta-health.example.ac.in",
    }

    # A re-run is a no-op: the marker proves this snapshot was fully ingested,
    # so nothing is re-parsed and no row/alias is duplicated.
    alias_count = len(AliasesRepo(db).list_for_entity(alpha.id))
    second = RunSummary(run_id="ingest-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)
    assert second.counts["skipped_already_ingested"] == 1
    assert second.counts["inventory_documents"] == 0
    assert second.counts.get("entities_matched", 0) == 0
    assert entities.find_normalised("institution", "alpha medical sciences").id == alpha.id
    assert len(AliasesRepo(db).list_for_entity(alpha.id)) == alias_count
    assert domains.counts_by_state() == {"queued": 2}
    mark = documents.get_ingest_mark(inventory.id, extractor="fmd.ingest.inventory")
    assert mark is not None and mark.snapshot_sha256 == digest

    # Extraction never sees inventory/navigation; only evidence is extractable.
    assert snapshots.list_extractable(None, limit=50) == []
    assert documents.count_unplanned() == {"not_applicable": 2}
    assert documents.counts_by_role() == {"inventory": 1, "navigation": 1}


def test_orchestrator_ingest_stage_populates_a_fresh_database(db, registry, tmp_path) -> None:
    """The chain's ingest stage is the same `Orchestrator.ingest` the worker runs.

    A fresh database used to have no entities, aliases or domain queue because
    ingest was reachable only from the worker loop: the e2e chain planned with
    an empty candidate universe.
    """
    from fmd.orchestrate import Orchestrator

    seed_database(db, registry)
    store = SnapshotStore(tmp_path / "snapshots")
    payload = UGC_PAYLOAD.encode("utf-8")
    digest = store.put(payload)
    documents = DocumentsRepo(db)
    inventory_url = "https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1"
    inventory = documents.upsert(
        DocumentUpsert(
            url=inventory_url,
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    SnapshotsRepo(db).create(
        SnapshotCreate(
            document_id=inventory.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )

    orchestrator = Orchestrator(registry=registry, database=db, store=store)
    try:
        summary = orchestrator.ingest(limit=10)
    finally:
        orchestrator.close()

    assert summary.counts["inventory_documents"] == 1
    assert summary.counts["entities_created"] == 3
    assert summary.counts["domains_queued"] == 2
    assert summary.failed is False
    assert EntitiesRepo(db).find_normalised("institution", "alpha medical sciences") is not None
    assert InstitutionDomainsRepo(db).counts_by_state() == {"queued": 2}


def test_ugc_status_is_a_sourced_claim_and_aishe_is_the_join_key(db, registry, tmp_path) -> None:
    """2(f)/12(B) used to be parsed and dropped; AISHE used to have no home."""
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    payload = UGC_PAYLOAD.encode("utf-8")
    digest = store.put(payload)
    inventory = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=0",
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=inventory.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )

    entities = EntitiesRepo(db)
    claims = ClaimsRepo(db)
    extractions = ExtractionsRepo(db)
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=entities,
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[registry.sources.by_id("ugc_university_list")],
        registry=registry,
        extractions=extractions,
        claims=claims,
    )
    summary = RunSummary(run_id="recognition-1", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    assert summary.counts["recognition_claims"] == 3
    alpha = entities.find_normalised("institution", "alpha medical sciences")
    assert alpha is not None
    assert alpha.aishe_code == "U-0001"  # the AISHE join key is persisted
    rows = claims.list_for_entity(
        alpha.id, predicate="accreditation.institution_recognition_status"
    )
    assert len(rows) == 1
    claim = rows[0]
    # The value is the scoring vocabulary; the printed status stays in the
    # qualifier for ranking, re-ingest idempotency and provenance.
    assert claim.value == "recognised"
    assert claim.qualifier["raw_value"] == "2(f) & 12B"
    assert claim.qualifier["recognition_components"] == ["12b", "2f"]
    assert claim.method == "extracted"
    assert claim.verification_status == "supported"
    extraction = extractions.get(claim.extraction_id)
    assert extraction is not None
    assert extraction.text[claim.char_start : claim.char_end] == claim.quote
    assert claim.quote == '"status": "2(f) & 12B"'

    # Two institutions print the same status text, but each claim points at its
    # own row: the spans are distinct.
    beta = entities.find_normalised("institution", "beta health")
    beta_rows = claims.list_for_entity(
        beta.id, predicate="accreditation.institution_recognition_status"
    )
    assert len(beta_rows) == 1
    assert beta_rows[0].char_start != claim.char_start

    # Gamma prints a different status and its span sits in Gamma's JSON row.
    gamma = entities.find_normalised("institution", "gamma paramedical")
    gamma_rows = claims.list_for_entity(
        gamma.id, predicate="accreditation.institution_recognition_status"
    )
    assert len(gamma_rows) == 1
    gamma_claim = gamma_rows[0]
    assert gamma_claim.value == "recognised"
    assert gamma_claim.qualifier["raw_value"] == "2(f)"
    gamma_text = extractions.get(gamma_claim.extraction_id).text
    assert gamma_text[gamma_claim.char_start : gamma_claim.char_end] == gamma_claim.quote
    assert gamma_text.rfind("Gamma Paramedical University", 0, gamma_claim.char_start) != -1

    # Re-ingest is a no-op: the marker proves this snapshot was ingested.
    snapshot_id = snapshots.latest_for_document(inventory.id).id
    extraction_count = len(extractions.list_for_snapshot(snapshot_id))
    second = RunSummary(run_id="recognition-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)
    assert second.counts["skipped_already_ingested"] == 1
    assert second.counts.get("recognition_claims", 0) == 0
    alpha_claims = claims.list_for_entity(
        alpha.id, predicate="accreditation.institution_recognition_status"
    )
    assert len(alpha_claims) == 1
    assert len(extractions.list_for_snapshot(snapshot_id)) == extraction_count


def test_duplicate_recognition_rows_reconcile_to_one_current_claim(db, registry, tmp_path) -> None:
    """Duplicate UGC rows: strongest status current, the rest superseded.

    Append-only: a superseded row keeps its extraction span and stays
    resolvable to URL + fetched_at + sha256. Rows that disagree on the
    institution's state are an ER merge, so they go to review instead.
    """
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    payload = RECOGNITION_DUPLICATES_PAYLOAD.encode("utf-8")
    digest = store.put(payload)
    inventory = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=0",
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=inventory.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )

    entities = EntitiesRepo(db)
    claims = ClaimsRepo(db)
    extractions = ExtractionsRepo(db)
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=entities,
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[registry.sources.by_id("ugc_university_list")],
        registry=registry,
        extractions=extractions,
        claims=claims,
    )
    summary = RunSummary(run_id="recognition-dup-1", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    assert summary.counts["recognition_claims"] == 7
    assert summary.counts["recognition_claims_reconciled"] == 2
    assert summary.counts["recognition_claims_superseded"] == 3
    assert summary.counts["recognition_claims_needs_review"] == 2

    predicate = "accreditation.institution_recognition_status"

    # Delta: 2(f) & 12B wins over 2(f); the loser keeps its span and provenance.
    delta = entities.find_normalised("institution", "delta technology")
    assert delta is not None
    delta_current = claims.list_for_entity(delta.id, predicate=predicate)
    assert [claim.qualifier["raw_value"] for claim in delta_current] == ["2(f) & 12B"]
    delta_all = {
        claim.qualifier["raw_value"]: claim
        for claim in claims.list_for_entity(delta.id, predicate=predicate, include_superseded=True)
    }
    assert set(delta_all) == {"2(f)", "2(f) & 12B"}
    loser = delta_all["2(f)"]
    assert loser.superseded_by == delta_all["2(f) & 12B"].id
    loser_text = extractions.get(loser.extraction_id).text
    assert loser_text[loser.char_start : loser.char_end] == loser.quote
    provenance = claims.evidence_with_provenance(loser.id)
    assert provenance is not None
    assert provenance.url.endswith("unitypeID=0")
    assert provenance.sha256 == digest
    assert provenance.fetched_at is not None

    # Epsilon: Section-III & 12B > Section-III > 2(f).
    epsilon = entities.find_normalised("institution", "epsilon technology")
    assert epsilon is not None
    epsilon_current = claims.list_for_entity(epsilon.id, predicate=predicate)
    assert [claim.qualifier["raw_value"] for claim in epsilon_current] == ["Section-III & 12B"]
    epsilon_all = claims.list_for_entity(epsilon.id, predicate=predicate, include_superseded=True)
    assert len(epsilon_all) == 3
    winner_id = epsilon_current[0].id
    retired = [claim for claim in epsilon_all if claim.id != winner_id]
    assert {claim.superseded_by for claim in retired} == {winner_id}
    for claim in retired:
        text = extractions.get(claim.extraction_id).text
        assert text[claim.char_start : claim.char_end] == claim.quote

    # Zeta: same name, two states -> nothing is picked, both rows queue.
    zeta = entities.find_normalised("institution", "zeta")
    assert zeta is not None
    zeta_current = claims.list_for_entity(zeta.id, predicate=predicate)
    assert len(zeta_current) == 2
    for claim in zeta_current:
        assert claim.superseded_by is None
        # The ambiguity is between claims, so the content verdict is kept: the
        # row stays supported (and keeps its verifier) with a review request.
        assert claim.verification_status == "supported"
        assert claim.verified_by == "ugc_inventory_json"
        # New structured rows carry the ingest verifier version stamp (Fix 4).
        assert claim.verification_notes["structured_version"] == "ugc_inventory_v1"
        assert claim.verification_notes["verifier"] == "structured_inventory"
        marker = claim.verification_notes["recognition_reconcile"]
        assert marker["decision"] == "needs_review"
        assert marker["reason"] == "state_conflict"
        assert marker["previous"]["verification_status"] == "supported"
        # The verifier never re-verifies a claim a human was asked about...
        assert claim.id not in {row.id for row in claims.list_unverified(limit=10_000)}
        # ...and the request is visible in the human queue.
        assert claim.id in {row.id for row in claims.review_queue(limit=1_000).items}

    # Idempotent re-run: the marker skips the document and the reconcile pass
    # has nothing left to change.
    second = RunSummary(run_id="recognition-dup-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)
    assert second.counts["skipped_already_ingested"] == 1
    for key in (
        "recognition_claims",
        "recognition_claims_reconciled",
        "recognition_claims_superseded",
        "recognition_claims_needs_review",
    ):
        assert second.counts.get(key, 0) == 0
    assert len(claims.list_for_entity(zeta.id, predicate=predicate)) == 2


def test_legacy_recognition_rows_recover_identity_from_their_span(db, registry, tmp_path) -> None:
    """Rows written before the qualifier carried the row identity still review.

    The inventory JSON is the provenance: the row name/state are read back from
    the exact claim span, so two claims that disagree on state are routed to a
    human instead of being merged by status ranking.
    """
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    payload = json.dumps(
        {
            "m": "Data filled.",
            "c": "success",
            "List": [
                {
                    "ID": 1,
                    "uni_name": "Zeta Institute",
                    "state": "Assam",
                    "status": "2(f)",
                    "url": "https://zeta.example.ac.in",
                },
                {
                    "ID": 2,
                    "uni_name": "Zeta Institute",
                    "state": "Bihar",
                    "status": "2(f) & 12B",
                    "url": "https://zeta.example.ac.in",
                },
            ],
        }
    )
    digest = store.put(payload.encode("utf-8"))
    inventory = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=0",
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    snapshot = snapshots.create(
        SnapshotCreate(
            document_id=inventory.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )
    entities = EntitiesRepo(db)
    entity = entities.create(
        EntityCreate(
            kind="institution",
            canonical_name="Zeta Institute",
            normalised_name="zeta institute",
            state="Assam",
        )
    )
    extractions = ExtractionsRepo(db)
    extraction = extractions.create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.ingest.inventory",
            tool_version="1.0.0",
            text=payload,
        )
    )
    index = JsonRowIndex.build(payload)
    claims = ClaimsRepo(db)
    predicate = "accreditation.institution_recognition_status"
    for status in ("2(f)", "2(f) & 12B"):
        quote, start, end = index.row_member_span(
            name_field="uni_name",
            name="Zeta Institute",
            value_field="status",
            value=status,
        )
        claim = claims.create(
            ClaimCreate(
                extraction_id=extraction.id,
                entity_id=entity.id,
                predicate=predicate,
                value=status,
                unit="text",
                # The pre-identity qualifier shape: no institution_name/state.
                qualifier={"source_id": "ugc_university_list", "inventory_field": "status"},
                quote=quote,
                char_start=start,
                char_end=end,
                confidence=1.0,
                method="extracted",
            )
        )
        claims.record_verification(
            claim.id,
            ClaimVerification(status="supported", verified_by="ugc_inventory_json"),
        )

    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=entities,
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[registry.sources.by_id("ugc_university_list")],
        registry=registry,
        extractions=extractions,
        claims=claims,
    )
    summary = RunSummary(run_id="recognition-legacy-1", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    assert summary.counts["recognition_claims_needs_review"] == 2
    assert summary.counts.get("recognition_claims_superseded", 0) == 0
    current = claims.list_for_entity(entity.id, predicate=predicate)
    assert len(current) == 2
    assert {claim.superseded_by for claim in current} == {None}
    # The printed status is still the evidence (the normalised value and its
    # raw wording agree here), and the content verdict is untouched.
    assert {claim.verified_by for claim in current} == {"ugc_inventory_json"}
    assert {claim.verification_status for claim in current} == {"supported"}
    assert {claim.verification_notes["recognition_reconcile"]["reason"] for claim in current} == {
        "state_conflict"
    }


def test_health_college_list_feeds_entities_and_institution_domains(db, registry, tmp_path) -> None:
    """A health university's college list is inventory: entities + crawl seeds."""
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    html = """
    <html><body>
      <select>
        <option value="">Select College</option>
        <option value="1">Stanley Medical College</option>
        <option value="2">Stanley Dental College</option>
        <option value="3">Madurai Medical College</option>
      </select>
      <a href="https://stanley.example.ac.in/">Stanley Medical College</a>
      <a href="https://stanley.example.ac.in/dental">Stanley Dental College</a>
      <a href="https://madurai.example.ac.in/">Madurai Medical College</a>
    </body></html>
    """
    digest = store.put(html.encode("utf-8"))
    url = "https://www.tnmgrmu.ac.in/affiliated-colleges-institutions/"
    document = documents.upsert(
        DocumentUpsert(
            url=url,
            domain="tnmgrmu.ac.in",
            source_id="state_health_universities",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )
    source = registry.sources.by_id("state_health_universities")
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=EntitiesRepo(db),
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[source],
        registry=registry,
    )

    first = RunSummary(run_id="college-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first)

    entities = EntitiesRepo(db)
    stanley = entities.find_normalised("institution", "stanley medical")
    assert stanley is not None
    assert stanley.country == "IN"  # registry college_list.country
    assert stanley.website_url == "https://stanley.example.ac.in/"
    # The name prints the type and the source (TNMGRMU) is in Tamil Nadu.
    assert stanley.institution_type == "medical"
    assert stanley.state == "Tamil Nadu"
    dental = entities.find_normalised("institution", "stanley dental")
    assert dental is not None and dental.institution_type == "dental"
    outcome = next(row for row in first.outcomes if row.get("outcome") == "college_list")
    assert outcome["fields"] == {"institution_type": 3, "state": 3, "website": 3}
    domains = InstitutionDomainsRepo(db)
    assert domains.counts_by_state() == {"queued": 2}  # one host, two colleges
    assert {row.domain for row in domains.list_by_state("queued")} == {
        "stanley.example.ac.in",
        "madurai.example.ac.in",
    }
    assert first.counts["domains_deduped"] == 1

    second = RunSummary(run_id="college-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)
    assert second.counts["skipped_already_ingested"] == 1
    assert second.counts.get("entities_created", 0) == 0
    assert second.counts.get("entities_matched", 0) == 0
    assert domains.counts_by_state() == {"queued": 2}


def test_ugc_status_spans_resolve_on_the_escaped_payload(db, registry, tmp_path) -> None:
    """The raw payload escapes `&` and pads names; every claim still resolves."""
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    payload = ESCAPED_UGC_PAYLOAD.encode("utf-8")
    digest = store.put(payload)
    document = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=0",
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )
    entities = EntitiesRepo(db)
    claims = ClaimsRepo(db)
    extractions = ExtractionsRepo(db)
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=entities,
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[registry.sources.by_id("ugc_university_list")],
        registry=registry,
        extractions=extractions,
        claims=claims,
    )
    summary = RunSummary(run_id="escaped-1", stage="ingest", started_at=utcnow())
    stage.run(summary=summary)

    assert summary.counts["recognition_claims"] == 3
    assert summary.counts.get("recognition_unaligned", 0) == 0
    alpha = entities.find_normalised("institution", "delta allied health sciences")
    assert alpha is not None
    claim = claims.list_for_entity(
        alpha.id, predicate="accreditation.institution_recognition_status"
    )[0]
    extraction = extractions.get(claim.extraction_id)
    assert extraction.text[claim.char_start : claim.char_end] == claim.quote
    # The quote is the raw fragment (escaped ampersand), not a re-serialisation
    # that would no longer resolve in the stored text.
    assert "\\u0026" in claim.quote


def test_nabh_hospital_directory_feeds_entities_without_guessed_domains(
    db, registry, tmp_path
) -> None:
    """A JSON directory maps the columns it publishes; no website, no seed."""
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    payload = NABH_PAYLOAD.encode("utf-8")
    digest = store.put(payload)
    document = documents.upsert(
        DocumentUpsert(
            url="https://nabh.co/wp-admin/admin-ajax.php?action=get_hospitals&page=1",
            domain="nabh.co",
            source_id="nabh_hospitals",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
        )
    )
    entities = EntitiesRepo(db)
    domains = InstitutionDomainsRepo(db)
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=entities,
        aliases=AliasesRepo(db),
        domains=domains,
        sources=[registry.sources.by_id("nabh_hospitals")],
        registry=registry,
    )

    first = RunSummary(run_id="nabh-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first)

    assert first.counts["records"] == 3
    assert first.counts["entities_created"] == 3
    assert first.counts.get("domains_discovered", 0) == 0
    hospital = entities.find_normalised("hospital", "sgk hospital research centre")
    assert hospital is not None
    assert hospital.kind == "hospital"
    # A hospital is not a degree-granting institution: it must never appear in
    # the institution namespace (where it would pollute ER and targeting).
    assert entities.find_normalised("institution", "sgk hospital research centre") is None
    # The directory publishes no website, state or type: UNKNOWN stays UNKNOWN.
    assert hospital.website_url is None
    assert hospital.state is None
    assert hospital.institution_type is None
    # Nothing may be queued for crawl.
    assert domains.counts_by_state() == {}
    metrics = first.metadata["ingest"]["sources"]["nabh_hospitals"]
    assert metrics["parsed"] == 3
    assert metrics["unaligned"] == 0
    assert metrics["skipped"] == 0

    second = RunSummary(run_id="nabh-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)
    assert second.counts["skipped_already_ingested"] == 1
    assert second.counts.get("entities_created", 0) == 0


def test_kind_backfill_reclassifies_provenance_bound_hospitals_only(db, registry, tmp_path) -> None:
    """Pre-fix clinical entities become hospitals from recorded provenance only.

    The hospital was persisted as ``institution`` before the source-kind
    mapping, with its acronym alias carrying ``source_id='nabh_hospitals'``.
    The backfill must reclassify exactly that row (and no other): a
    hospital-sounding institution with no provenance binding, an entity bound
    to both clinical and institution inventories, and an institution-inventory
    entity all stay ``institution``. Alias rows are left in place -- the
    kind-scoped universes exclude them from institution resolution.
    """
    seed_database(db, registry)
    entities = EntitiesRepo(db)
    aliases = AliasesRepo(db)
    suffix = uuid.uuid4().hex[:8]

    def _institution(name: str, normalised: str):
        return entities.create(
            EntityCreate(
                kind="institution",
                canonical_name=name,
                country="IN",
                normalised_name=normalised,
            )
        )

    hospital = _institution(f"SGK Hospital {suffix}", f"sgk hospital {suffix}")
    aliases.create(
        AliasCreate(
            entity_id=hospital.id,
            alias=f"sh{suffix}",
            alias_type="acronym",
            source_id="nabh_hospitals",
            confidence=0.8,
        )
    )
    lookalike = _institution(f"Virat Hospitals {suffix}", f"virat hospitals {suffix}")
    both_bound = _institution(f"Kare Heart Center {suffix}", f"kare heart center {suffix}")
    aliases.create(
        AliasCreate(
            entity_id=both_bound.id,
            alias=f"khc{suffix}",
            alias_type="acronym",
            source_id="nabh_hospitals",
            confidence=0.8,
        )
    )
    aliases.create(
        AliasCreate(
            entity_id=both_bound.id,
            alias=f"khcu{suffix}",
            alias_type="acronym",
            source_id="ugc_university_list",
            confidence=0.8,
        )
    )
    institution_only = _institution(f"Alpha Institute {suffix}", f"alpha institute {suffix}")
    aliases.create(
        AliasCreate(
            entity_id=institution_only.id,
            alias=f"ai{suffix}",
            alias_type="acronym",
            source_id="ugc_university_list",
            confidence=0.8,
        )
    )

    stage = InventoryStage(
        documents=DocumentsRepo(db),
        snapshots=SnapshotsRepo(db),
        store=SnapshotStore(tmp_path / "snapshots"),
        entities=entities,
        aliases=aliases,
        domains=InstitutionDomainsRepo(db),
        sources=[
            registry.sources.by_id("nabh_hospitals"),
            registry.sources.by_id("ugc_university_list"),
        ],
        registry=registry,
    )

    first = RunSummary(run_id="kind-db-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first)

    assert first.counts["entities_reclassified_hospital"] == 1
    assert first.counts["entities_kind_skipped_conflicted"] == 1
    assert first.counts["entities_kind_skipped_duplicate"] == 0
    assert entities.find_normalised("institution", f"sgk hospital {suffix}") is None
    reclassified = entities.find_normalised("hospital", f"sgk hospital {suffix}")
    assert reclassified is not None and reclassified.id == hospital.id
    # The alias row itself is untouched evidence; exclusion from institution
    # resolution follows from the kind-scoped universes, not from deletion.
    assert [row.alias for row in aliases.list_for_entity(hospital.id)] == [f"sh{suffix}"]
    assert entities.get(lookalike.id).kind == "institution"
    assert entities.get(both_bound.id).kind == "institution"
    assert entities.get(institution_only.id).kind == "institution"

    second = RunSummary(run_id="kind-db-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second)
    assert second.counts["entities_reclassified_hospital"] == 0
    assert entities.find_normalised("hospital", f"sgk hospital {suffix}") is not None


def test_dedupe_alias_without_a_snapshot_is_terminal_and_does_not_starve(
    db, registry, tmp_path
) -> None:
    """A dropped duplicate owns no bytes: it is marked once and spends no budget."""
    seed_database(db, registry)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    source = registry.sources.by_id("ugc_university_list")
    payload = UGC_PAYLOAD.encode("utf-8")
    digest = store.put(payload)

    canonical = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=1",
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=canonical.id, sha256=digest, bytes_path=str(store.path_for(digest))
        )
    )
    alias = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/mirror",
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
            dedupe_mode="simhash",
            dedupe_basis="extracted_text",
            dedupe_compared_document_id=canonical.id,
        )
    )
    later = documents.upsert(
        DocumentUpsert(
            url="https://www.ugc.gov.in/universitydetails/Getuniversity_details?unitypeID=2",
            domain="ugc.gov.in",
            source_id="ugc_university_list",
            role="inventory",
        )
    )
    snapshots.create(
        SnapshotCreate(document_id=later.id, sha256=digest, bytes_path=str(store.path_for(digest)))
    )
    stage = InventoryStage(
        documents=documents,
        snapshots=snapshots,
        store=store,
        entities=EntitiesRepo(db),
        aliases=AliasesRepo(db),
        domains=InstitutionDomainsRepo(db),
        sources=[source],
        registry=registry,
    )

    first = RunSummary(run_id="alias-1", stage="ingest", started_at=utcnow())
    stage.run(summary=first, limit=1)
    assert first.counts["inventory_documents"] == 1  # the canonical

    second = RunSummary(run_id="alias-2", stage="ingest", started_at=utcnow())
    stage.run(summary=second, limit=1)

    # The alias is settled without work, so the slot goes to `later`.
    assert second.counts["skipped_dedupe_alias"] == 1
    assert second.counts["inventory_documents"] == 1
    with db.connection() as conn:
        marks = {
            (row["document_id"], row["extractor"]): row["snapshot_sha256"]
            for row in conn.execute(
                "SELECT document_id, extractor, snapshot_sha256 FROM document_ingests"
            ).fetchall()
        }
    assert marks == {
        (canonical.id, "fmd.ingest.inventory"): digest,
        (alias.id, DEDUPE_ALIAS_EXTRACTOR): digest,
        (later.id, "fmd.ingest.inventory"): digest,
    }

    third = RunSummary(run_id="alias-3", stage="ingest", started_at=utcnow())
    stage.run(summary=third, limit=1)
    assert third.counts["inventory_documents"] == 0
    assert third.counts["skipped_dedupe_alias"] == 1
    with db.connection() as conn:
        total = conn.execute("SELECT count(*) AS n FROM document_ingests").fetchone()["n"]
    assert total == 3  # the terminal marker is reused, not appended
