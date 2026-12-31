"""Planner persistence and migration-0003 tests (Postgres only).

Skipped cleanly when ``DATABASE_URL`` is unset or unreachable (``pg_url``).
No network, no model calls.
"""

from __future__ import annotations

import shutil
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import psycopg
import pytest

from fmd.db import (
    AliasCreate,
    AliasesRepo,
    ClaimCreate,
    ClaimsRepo,
    Database,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    ProgrammeCreate,
    ProgrammesRepo,
    SnapshotCreate,
    SnapshotsRepo,
    applied_migrations,
    discover_migrations,
    run_migrations,
)
from fmd.db.repositories import (
    InstitutionDomainSeed,
    InstitutionDomainsRepo,
    ReviewAuditCreate,
    ReviewAuditRepo,
)
from fmd.er import ERConfig
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.plan import PlanningPass, PlanStage, programme_evidence_provider
from fmd.orchestrate.retry import RetryPolicy
from fmd.plan import DocumentPlanner, persist_plan
from fmd.plan.gates import RelevanceRules, mlt_programme_verdict
from fmd.store import SnapshotStore

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS = REPO_ROOT / "db" / "migrations"


def _config() -> ERConfig:
    return ERConfig.from_mapping(
        {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
    )


@pytest.fixture
def schema_database(pg_url: str):
    """An empty schema; the caller decides which migrations to apply."""
    schema = "test_plan_" + uuid.uuid4().hex[:10]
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


def _planner(database) -> DocumentPlanner:
    return DocumentPlanner(
        entities=EntitiesRepo(database),
        aliases=AliasesRepo(database),
        er_config=_config(),
    )


def _entity(database, name: str, state: str = "Delhi") -> int:
    return (
        EntitiesRepo(database)
        .create(EntityCreate(kind="institution", canonical_name=name, country="IN", state=state))
        .id
    )


def _document(database, url: str, *, domain: str = "example.ac.in", **fields) -> int:
    return DocumentsRepo(database).upsert(DocumentUpsert(url=url, domain=domain, **fields)).id


# ------------------------------------------------------------------ migration 0003


def test_0003_applies_over_0001_and_0002_and_is_idempotent(schema_database, tmp_path) -> None:
    legacy = tmp_path / "legacy_migrations"
    legacy.mkdir()
    for name in ("0001_init.sql", "0002_er_audit_and_replay.sql"):
        shutil.copy(MIGRATIONS / name, legacy / name)

    assert run_migrations(schema_database, legacy) == [
        "0001_init",
        "0002_er_audit_and_replay",
    ]
    # The applied set is exactly the files on disk, checksum for checksum.
    assert applied_migrations(schema_database) == {
        migration.version: migration.checksum for migration in discover_migrations(legacy)
    }

    assert run_migrations(schema_database) == [
        "0003_document_plans_and_pipeline_runs",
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
    assert applied_migrations(schema_database) == {
        migration.version: migration.checksum for migration in discover_migrations()
    }

    with schema_database.connection() as conn:
        columns = {
            f"{row['table_name']}.{row['column_name']}"
            for row in conn.execute(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                "AND table_name IN ('documents', 'crawl_frontier', 'pipeline_runs')"
            ).fetchall()
        }
        indexes = {
            row["indexname"]
            for row in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
            ).fetchall()
        }
        run_columns = {
            row["column_name"]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'pipeline_runs'"
            ).fetchall()
        }
    assert {
        "documents.source_id",
        "documents.extraction_family",
        "documents.entity_id",
        "documents.plan_state",
        "crawl_frontier.source_id",
    } <= columns
    assert {
        "documents_source_idx",
        "documents_family_idx",
        "documents_entity_idx",
        "crawl_frontier_source_idx",
    } <= indexes
    assert {
        "run_id",
        "stage",
        "started_at",
        "finished_at",
        "counts_json",
        "errors_json",
        "status",
    } == run_columns


# ------------------------------------------------------------------ planner persistence


def test_programme_evidence_provider_reads_the_institution_graph(db) -> None:
    """The gate's evidence is the same graph targeting trusts, read from the DB."""
    suffix = uuid.uuid4().hex[:6]
    mlt = _entity(db, f"MLT Institute {suffix}")
    other = _entity(db, f"Auro University {suffix}")
    ProgrammesRepo(db).create(
        ProgrammeCreate(
            institution_id=mlt,
            name=f"B.Sc. Medical Laboratory Technology {suffix}",
            credential_level="degree",
        )
    )
    ProgrammesRepo(db).create(
        ProgrammeCreate(
            institution_id=other,
            name=f"B.Sc. Nursing {suffix}",
            credential_level="degree",
        )
    )

    provider = programme_evidence_provider(
        programmes=ProgrammesRepo(db),
        claims=ClaimsRepo(db),
        entities=EntitiesRepo(db),
        seat_matrix_predicates=("seats.intake",),
    )

    assert provider is not None
    assert provider(mlt) is not None
    assert any("Medical Laboratory" in name for name in provider(mlt).programme_names)
    # A programme row that is not MLT is not programme evidence: the name has
    # to carry MLT vocabulary (or a seat matrix / printed MLT line must exist).
    assert provider(other).programme_names == (f"B.Sc. Nursing {suffix}",)
    assert provider(other).seat_matrix is False
    verdict = mlt_programme_verdict(provider(other))
    assert verdict.has_mlt is False


def test_fresh_institution_keeps_the_programme_gate_advisory(db) -> None:
    """Bootstrap loop: advisory while fresh, enforced after a programme row.

    Extraction is the only producer of programme name claims, so the
    institution-level gate cannot block every document of an institution that
    has no programme row yet. The first MLT-relevant document is allowed with
    ``programme_gate=advisory_fresh``; once a programme row exists (written by
    materialisation from exactly such an extraction) the gate answers normally.
    """
    suffix = uuid.uuid4().hex[:6]
    institution = _entity(db, f"Fresh Institute {suffix}")
    document = DocumentsRepo(db).get(_document(db, f"https://example.ac.in/{suffix}.pdf"))
    # MLT-relevant through the relevance-only vocabulary ("lab technology"),
    # but it names no MLT programme: only the institution graph could supply
    # that evidence.
    text = "Lab Technology\nPlacement Report 2024-25\nStudents placed: 20\n"

    def planner() -> DocumentPlanner:
        evidence = programme_evidence_provider(
            programmes=ProgrammesRepo(db),
            claims=ClaimsRepo(db),
            entities=EntitiesRepo(db),
            seat_matrix_predicates=("seats.intake",),
        )
        made = DocumentPlanner(
            entities=EntitiesRepo(db),
            aliases=AliasesRepo(db),
            er_config=_config(),
            programme_evidence=evidence,
        )
        made.thresholds = replace(made.thresholds, relevance=RelevanceRules(enabled=True))
        return made

    first = planner().plan(
        document,
        family_hint="placement_report",
        entity_id_hint=institution,
        text_sample=text,
        phase="b",
    )
    assert first.state == "linked"
    assert first.abstain_reason is None
    assert first.signals["mlt_programme"] == 0
    assert first.signals["programme_gate"] == "advisory_fresh"
    assert first.signals["programme_gate_reason"] == "no_programme_evidence_yet"

    # The row an advisory extraction is meant to produce (a non-MLT name keeps
    # the verdict negative, so the gate has something to disagree with).
    ProgrammesRepo(db).create(
        ProgrammeCreate(
            institution_id=institution,
            name=f"B.Sc. Nursing {suffix}",
            credential_level="degree",
        )
    )

    second = planner().plan(
        document,
        family_hint="placement_report",
        entity_id_hint=institution,
        text_sample=text,
        phase="b",
    )
    assert second.state == "abstained"
    assert second.abstain_reason == "no_mlt_programme"
    assert "programme_gate" not in second.signals


def test_single_confident_candidate_is_persisted_on_the_document(db) -> None:
    name = f"Fixture Institute of Health Sciences {uuid.uuid4().hex[:6]}"
    entity_id = _entity(db, name)
    document_id = _document(db, f"https://example.ac.in/{uuid.uuid4().hex}.pdf")
    text = f"{name}\nPlacement Report 2024-25\nStudents placed: 96\n"

    document = DocumentsRepo(db).get(document_id)
    plan = _planner(db).plan(document, family_hint="placement_report", text_sample=text)
    stored = persist_plan(DocumentsRepo(db), document, plan)

    assert stored is not None
    assert stored.entity_id == entity_id
    assert stored.extraction_family == "placement_report"
    assert stored.plan_state == "linked"
    assert stored.plan_confidence is not None and stored.plan_confidence > 0
    assert DocumentsRepo(db).list_needs_review() == []


def test_ambiguous_entity_leaves_null_and_marks_needs_review(db) -> None:
    name = f"Twin Institute of Health Sciences {uuid.uuid4().hex[:6]}"
    first = _entity(db, name)
    second = _entity(db, name)
    document_id = _document(db, f"https://example.ac.in/{uuid.uuid4().hex}.pdf")
    text = f"{name}\nPlacement Report 2024-25\n"

    document = DocumentsRepo(db).get(document_id)
    plan = _planner(db).plan(document, family_hint="placement_report", text_sample=text)
    stored = persist_plan(DocumentsRepo(db), document, plan)

    assert plan.abstain_reason == "entity_ambiguous"
    assert stored.entity_id is None
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "entity_ambiguous"
    queued = DocumentsRepo(db).list_needs_review()
    assert [row.id for row in queued] == [document_id]
    assert {first, second} == {
        item.entity_id for item in plan.entity_candidates if item.entity_id is not None
    }


def test_entity_past_the_old_500_row_window_resolves(db) -> None:
    """The candidate universe is the whole institution table, not its first 500 ids.

    The observed defect: the planner fetched ``EntitiesRepo.list(limit=500)``
    (ordered by id), so a verbatim letterhead mention of an institution created
    after the 500th row blocked to nothing and the document abstained as
    ``entity_unresolved``.
    """
    entities = EntitiesRepo(db)
    for index in range(510):
        entities.create(
            EntityCreate(
                kind="institution", canonical_name=f"Filler Institute {index}", country="IN"
            )
        )
    target_name = "Rajasthan University of Health Sciences"
    target_id = _entity(db, target_name, state="Rajasthan")
    assert target_id > 500

    document_id = _document(db, f"https://ruhsraj.org/{uuid.uuid4().hex}.pdf", domain="ruhsraj.org")
    text = "Rajasthan University Of Health Sciences\nOffice Order\n"

    document = DocumentsRepo(db).get(document_id)
    plan = _planner(db).plan(document, family_hint="accreditation", text_sample=text)

    assert plan.entity_id == target_id
    assert plan.state == "linked"
    assert plan.abstain_reason is None


def test_institution_domain_hint_steers_state_conflict(db) -> None:
    """The domain's entity gives the mention its state, so a twin is not a tie."""
    name = f"Twin Institute of Health Sciences {uuid.uuid4().hex[:6]}"
    delhi = _entity(db, name, state="Delhi")
    _entity(db, name, state="Kerala")
    InstitutionDomainsRepo(db).upsert(
        InstitutionDomainSeed(
            domain="example.ac.in", seed_url="https://example.ac.in/", entity_id=delhi
        )
    )
    document_id = _document(db, f"https://example.ac.in/{uuid.uuid4().hex}.pdf")
    document = DocumentsRepo(db).get(document_id)
    text = f"{name}\nPlacement Report 2024-25\n"

    # Without context the two identical names tie: never guessed.
    plain = _planner(db).plan(document, family_hint="placement_report", text_sample=text)
    assert plain.entity_id is None
    assert plain.abstain_reason == "entity_ambiguous"

    hinted = DocumentPlanner(
        entities=EntitiesRepo(db),
        aliases=AliasesRepo(db),
        institution_domains=InstitutionDomainsRepo(db),
        er_config=_config(),
    ).plan(document, family_hint="placement_report", text_sample=text)
    assert hinted.entity_id == delhi
    assert hinted.state == "linked"


def test_institution_domain_hint_matches_a_www_seed_host(db) -> None:
    """The inventory stores ``www.ruhsraj.org``; documents live at ``ruhsraj.org``.

    The host comparison used to be exact-or-subdomain on the raw strings, so a
    ``www.``-prefixed seed row never matched the registrable domain of its own
    documents. With the shared normalisation the twin institution is
    disambiguated by the hinted entity's state.
    """
    name = f"Twin Institute of Health Sciences {uuid.uuid4().hex[:6]}"
    delhi = _entity(db, name, state="Delhi")
    _entity(db, name, state="Kerala")
    InstitutionDomainsRepo(db).upsert(
        InstitutionDomainSeed(
            domain="www.example.ac.in",
            seed_url="https://www.example.ac.in/",
            entity_id=delhi,
        )
    )
    document_id = _document(
        db, f"https://example.ac.in/{uuid.uuid4().hex}.pdf", domain="example.ac.in"
    )
    document = DocumentsRepo(db).get(document_id)

    plan = DocumentPlanner(
        entities=EntitiesRepo(db),
        aliases=AliasesRepo(db),
        institution_domains=InstitutionDomainsRepo(db),
        er_config=_config(),
    ).plan(
        document,
        family_hint="placement_report",
        text_sample=f"{name}\nPlacement Report 2024-25\n",
    )

    assert plan.entity_id == delhi
    assert plan.state == "linked"
    assert plan.signals["entity_hint_source"] == "institution_domains"
    assert plan.signals["entity_hint_accepted"] is True


def test_entity_hint_backfill_and_terminal_scan_read_the_institution_graph(db) -> None:
    """The durable hint fill and the terminal-verdict scan, on real SQL.

    The planning pass writes the institution graph's answer onto the document
    (never over a stored entity) and reviews settled verdicts by the reason
    they were settled on. Human decisions and dead URLs must never surface.
    """
    documents = DocumentsRepo(db)
    domains = InstitutionDomainsRepo(db)
    suffix = uuid.uuid4().hex
    domain = f"hint-{suffix}.ac.in"
    entity = _entity(db, f"Hint Institute {suffix}")
    other = _entity(db, f"Other Institute {suffix}")
    domains.upsert(
        InstitutionDomainSeed(
            domain=f"www.{domain}",
            seed_url=f"https://www.{domain}/",
            entity_id=entity,
        )
    )
    gap = _document(db, f"https://{domain}/gap.pdf", domain=domain)
    decided = _document(db, f"https://{domain}/decided.pdf", domain=domain, entity_id=other)

    # The batch host map keeps the www. spelling; matching normalises it.
    assert domains.entity_hints()[f"www.{domain}"] == entity
    assert [row.id for row in documents.list_missing_entity()] == [gap]
    assert documents.set_entity_hint(gap, entity) is True
    # A stored entity is an answer: the hint never overwrites it.
    assert documents.set_entity_hint(gap, other) is False
    assert documents.get(gap).entity_id == entity
    assert documents.get(decided).entity_id == other

    documents.settle_retry(gap, stage="plan", reason="not_mlt_relevant")
    documents.settle_retry(decided, stage="plan", reason="plan_v5")
    gone = _document(db, f"https://{domain}/gone.pdf", domain=domain, http_status=404)
    documents.settle_retry(gone, stage="plan", reason="http_404")
    reviewed = _document(db, f"https://{domain}/reviewed.pdf", domain=domain)
    documents.settle_retry(reviewed, stage="plan", reason="not_mlt_relevant")
    ReviewAuditRepo(db).record(
        ReviewAuditCreate(kind="document", subject_id=reviewed, action="link_entity")
    )

    scanned = documents.list_terminal_plan_retries()
    assert [(row.id, reason) for row, reason in scanned] == [
        (gap, "not_mlt_relevant"),
        (decided, "plan_v5"),
    ]


def test_manual_alias_resolves_even_when_another_name_scores_higher(db) -> None:
    suffix = uuid.uuid4().hex[:6]
    exact_name = f"Exact Institute {suffix}"
    manual_target = _entity(db, f"Renamed Health University {suffix}")
    _entity(db, exact_name)
    AliasesRepo(db).create(
        AliasCreate(entity_id=manual_target, alias=exact_name, alias_type="manual")
    )
    document_id = _document(db, f"https://example.ac.in/{suffix}.pdf")
    text = f"{exact_name}\nPlacement Report 2024-25\n"

    document = DocumentsRepo(db).get(document_id)
    plan = _planner(db).plan(document, family_hint="placement_report", text_sample=text)

    assert plan.entity_id == manual_target
    assert plan.state == "linked"


def test_hospital_entities_and_aliases_stay_out_of_institution_er(db) -> None:
    """A hospital is not a degree-granting institution: never an ER candidate."""
    suffix = uuid.uuid4().hex[:6]
    institution = _entity(db, f"Institution {suffix}")
    hospital = (
        EntitiesRepo(db)
        .create(
            EntityCreate(
                kind="hospital",
                canonical_name=f"Hospital {suffix}",
                country="IN",
                state="Delhi",
            )
        )
        .id
    )
    aliases = AliasesRepo(db)
    aliases.create(
        AliasCreate(
            entity_id=institution,
            alias=f"Institution Alias {suffix}",
            alias_type="acronym",
        )
    )
    aliases.create(
        AliasCreate(
            entity_id=hospital,
            alias=f"Hospital Alias {suffix}",
            alias_type="acronym",
        )
    )

    candidates = _planner(db)._candidate_universe()

    assert [candidate.entity_id for candidate in candidates] == [institution]
    # Only the institution's own aliases are attached: the hospital alias text
    # can never become an institution name match.
    assert [alias.alias for alias in candidates[0].aliases] == [f"Institution Alias {suffix}"]


def test_list_plan_candidates_retry_returns_shaped_abstentions_only(db) -> None:
    documents = DocumentsRepo(db)
    suffix = uuid.uuid4().hex[:6]
    entity_id = _entity(db, f"Retry Institute {suffix}")

    def _doc(name: str, **fields) -> Any:
        return documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/retry-{name}-{suffix}.pdf",
                domain="example.ac.in",
                **fields,
            )
        )

    current_stamp = _doc("current", plan_state="abstained", plan_reason="family_undetected|plan_v1")
    crawl_era = _doc("crawl", plan_state="needs_review", plan_reason="entity_ambiguous")
    linked = _doc(
        "linked",
        extraction_family="placement_report",
        entity_id=entity_id,
        plan_state="linked",
        plan_reason="plan_v1",
    )
    human = _doc(
        "human", plan_state="needs_review", plan_reason="resolved by human review (keep entity)"
    )
    # A parked entity ambiguity whose bounded retry budget is spent: the
    # exhausted row is what keeps it out of every later --retry-abstained run.
    exhausted = _doc("exhausted", plan_state="needs_review", plan_reason="entity_ambiguous")
    for _ in range(2):
        documents.record_retry(
            exhausted.id,
            stage="plan",
            reason="entity_ambiguous",
            max_attempts=2,
            backoff_s=0,
            max_backoff_s=0,
        )

    retries = documents.list_plan_candidates(limit=100, retry_abstained=True)

    # Same-version abstentions are retried (the inputs may have changed); human
    # prose, non-abstained decisions and exhausted retry rows are never returned.
    assert {row.id for row in retries} == {current_stamp.id, crawl_era.id}
    assert linked.id not in {row.id for row in retries}
    assert human.id not in {row.id for row in retries}
    assert exhausted.id not in {row.id for row in retries}
    # bounded per run
    assert len(documents.list_plan_candidates(limit=1, retry_abstained=True)) == 1


def test_extract_queue_only_returns_planned_documents(db) -> None:
    name = f"Queue Institute {uuid.uuid4().hex[:6]}"
    entity_id = _entity(db, name)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)

    linked = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/linked-{uuid.uuid4().hex}.pdf",
            domain="example.ac.in",
            extraction_family="placement_report",
            entity_id=entity_id,
            plan_state="linked",
        )
    )
    review = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/review-{uuid.uuid4().hex}.pdf",
            domain="example.ac.in",
            extraction_family="placement_report",
            plan_state="needs_review",
        )
    )
    for index, document in enumerate((linked, review)):
        snapshots.create(
            SnapshotCreate(
                document_id=document.id,
                sha256=("a" if index == 0 else "b") * 64,
                bytes_path=f"objects/{index}",
            )
        )

    pending = snapshots.list_extractable("1.0.0", limit=10)

    assert [row.document_id for row in pending] == [linked.id]


def test_extract_queue_skips_terminal_refusals_unless_forced(db) -> None:
    """A document refused by the admission gates is answered, not retried forever.

    The refusal is written as ``plan_state='abstained'`` + the gate's reason, so
    the queue (and the acquire stage reading it) stops selecting it on every
    run; ``--force`` still re-reads it on request. An inventory document is
    never an extraction candidate whatever its reason says.
    """
    entity_id = _entity(db, f"Refusal Institute {uuid.uuid4().hex[:6]}")
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    suffix = uuid.uuid4().hex

    def _document(name: str, **fields: Any) -> Any:
        return documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/{name}-{suffix}.pdf",
                domain="example.ac.in",
                **fields,
            )
        )

    refused = _document(
        "refused",
        extraction_family="curriculum",
        entity_id=entity_id,
        plan_state="abstained",
        plan_reason="not_mlt_relevant",
    )
    stamped = _document(
        "stamped",
        extraction_family="curriculum",
        entity_id=entity_id,
        plan_state="abstained",
        plan_reason="no_mlt_programme|plan_v5",
    )
    inventory = _document(
        "inventory",
        role="inventory",
        extraction_family="curriculum",
        entity_id=entity_id,
        plan_state="linked",
    )
    linked = _document(
        "linked",
        extraction_family="placement_report",
        entity_id=entity_id,
        plan_state="linked",
    )
    for index, document in enumerate((refused, stamped, inventory, linked)):
        snapshots.create(
            SnapshotCreate(
                document_id=document.id,
                sha256=format(index + 1, "x") * 64,
                bytes_path=f"objects/{index}",
            )
        )

    pending = snapshots.list_extractable("1.0.0", limit=10)
    assert [row.document_id for row in pending] == [linked.id]

    # --force drops only the resume key: abstained rows are answers (labelled,
    # never dropped and never re-extracted), and the role guard still holds.
    forced = snapshots.list_extractable(None, limit=10)
    assert {row.document_id for row in forced} == {linked.id}


def test_byte_identical_documents_share_one_plan_and_one_extraction(db) -> None:
    """Three URLs, same bytes: one canonical plan, aliases kept for provenance."""
    name = f"Duplicate Institute {uuid.uuid4().hex[:6]}"
    entity_id = _entity(db, name)
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    suffix = uuid.uuid4().hex[:6]
    rows = [
        documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/office-notice-{index}-{suffix}.pdf",
                domain="example.ac.in",
            )
        )
        for index in range(3)
    ]
    sha = uuid.uuid4().hex * 2  # 64 hex chars: one page under three URLs
    for row in rows:
        snapshots.create(
            SnapshotCreate(document_id=row.id, sha256=sha, bytes_path=f"objects/{sha}")
        )

    text = f"{name}\nPlacement Report 2024-25\nPlacement rate: 80%\n"
    planner = _planner(db)
    for index, row in enumerate(rows):
        document = documents.get(row.id)
        assert document is not None
        # The third URL claims a different family: bytes must outrank the URL.
        hint = "curriculum" if index == 2 else "placement_report"
        persist_plan(
            documents,
            document,
            planner.plan(document, family_hint=hint, text_sample=text),
        )

    canonical, *aliases = rows
    stored_canonical = documents.get(canonical.id)
    assert stored_canonical is not None
    assert stored_canonical.plan_state == "linked"
    assert stored_canonical.extraction_family == "placement_report"
    assert stored_canonical.entity_id == entity_id
    assert documents.duplicate_canonical(canonical.id) == canonical.id
    for alias in aliases:
        stored = documents.get(alias.id)
        assert stored is not None
        assert documents.duplicate_canonical(alias.id) == canonical.id
        assert stored.plan_state == "not_applicable"
        assert (stored.plan_reason or "").startswith(f"duplicate_of:{canonical.id}")
        # Family assignment never disagrees across aliases of the same bytes.
        assert stored.extraction_family == stored_canonical.extraction_family
        assert stored.entity_id == stored_canonical.entity_id

    # One extraction: the aliases share the plan but are never selected.
    pending = snapshots.list_extractable("1.0.0", limit=10)
    assert [row.document_id for row in pending] == [canonical.id]

    # Provenance still resolves: the claim joins to the canonical URL, and the
    # alias URL still maps to the same snapshot bytes (no row was deleted).
    extraction = ExtractionsRepo(db).create(
        ExtractionCreate(snapshot_id=pending[0].id, tool="test", text=text)
    )
    claim = ClaimsRepo(db).create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity_id,
            predicate="placement_rate",
            value=80,
            unit="percent",
            quote="Placement rate: 80%",
            char_start=text.index("Placement rate: 80%"),
            char_end=text.index("Placement rate: 80%") + len("Placement rate: 80%"),
        )
    )
    evidence = ClaimsRepo(db).evidence_with_provenance(claim.id)
    assert evidence is not None
    assert evidence.url == canonical.url
    assert evidence.sha256 == sha
    alias_document = documents.get_by_url(aliases[0].url)
    assert alias_document is not None
    assert [row.sha256 for row in snapshots.list_for_document(alias_document.id)] == [sha]


def test_extract_queue_uses_the_full_resume_key_and_puts_fresh_work_first(db) -> None:
    """Selection and the extractor's skip predicate share one key:
    (tool_version, prompt_version, model). --force drops the key but returns
    never-extracted snapshots before already-done ones."""
    entity_id = _entity(db, f"Resume Institute {uuid.uuid4().hex[:6]}")
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    extractions = ExtractionsRepo(db)
    rows = []
    for index in range(3):
        document = documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/resume-{index}-{uuid.uuid4().hex}.pdf",
                domain="example.ac.in",
                extraction_family="placement_report",
                entity_id=entity_id,
                plan_state="linked",
            )
        )
        rows.append(
            snapshots.create(
                SnapshotCreate(
                    document_id=document.id,
                    sha256=format(index + 1, "x") * 64,
                    bytes_path=f"objects/{index}",
                )
            )
        )
    # Snapshot 1 is done at the current key; snapshot 2 only at an older prompt.
    extractions.create(
        ExtractionCreate(
            snapshot_id=rows[0].id,
            tool="test",
            tool_version="1.0.0",
            model="current-model",
            prompt_version="placement_report@v3",
            text="",
        )
    )
    extractions.create(
        ExtractionCreate(
            snapshot_id=rows[1].id,
            tool="test",
            tool_version="1.0.0",
            model="current-model",
            prompt_version="placement_report@v2",
            text="",
        )
    )

    pending = snapshots.list_extractable(
        "1.0.0", limit=10, prompt_versions=["placement_report@v3"], model="current-model"
    )
    # A different prompt is not done; a never-extracted snapshot is pending.
    assert [row.id for row in pending] == [rows[1].id, rows[2].id]

    # A model change re-opens even the row that matched tool + prompt.
    model_bumped = snapshots.list_extractable(
        "1.0.0", limit=10, prompt_versions=["placement_report@v3"], model="next-model"
    )
    assert [row.id for row in model_bumped] == [rows[0].id, rows[1].id, rows[2].id]

    # --force: no key filter, but the fresh snapshot precedes the done ones
    # (id 2 was extracted at a stale prompt, id 1 at the current one).
    forced = snapshots.list_extractable(None, limit=10, prefer_unprocessed=True)
    assert [row.id for row in forced] == [rows[2].id, rows[0].id, rows[1].id]


def test_extract_queue_resume_key_includes_derivation_and_schema(db) -> None:
    """Phase-2 Fix 1: a derivation/schema change re-opens the snapshot in SQL.

    Snapshot 1 is done at the full current key; snapshot 2 only at an older
    derivation; snapshot 3 only at an older schema digest; snapshot 4 is a
    legacy row with no stamp at all. All but the first stay selected.
    """
    from fmd.extract.schemas import schema_for
    from fmd.extract.validate import DERIVATION_VERSION

    schema_version = schema_for("placement_report").schema_version()
    entity_id = _entity(db, f"Derivation Institute {uuid.uuid4().hex[:6]}")
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    extractions = ExtractionsRepo(db)
    rows = []
    for index in range(4):
        document = documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/derivation-{index}-{uuid.uuid4().hex}.pdf",
                domain="example.ac.in",
                extraction_family="placement_report",
                entity_id=entity_id,
                plan_state="linked",
            )
        )
        rows.append(
            snapshots.create(
                SnapshotCreate(
                    document_id=document.id,
                    sha256=format(11 + index, "x") * 64,
                    bytes_path=f"objects/deriv-{index}",
                )
            )
        )

    def _done(snapshot_id: int, *, derivation, schema) -> None:
        extractions.create(
            ExtractionCreate(
                snapshot_id=snapshot_id,
                tool="test",
                tool_version="1.0.0",
                model="current-model",
                prompt_version="placement_report@v3",
                schema_name="placement_report" if schema is not None else None,
                schema_version=schema,
                text="",
                structure={"derivation_version": derivation} if derivation else {},
            )
        )

    _done(rows[0].id, derivation=DERIVATION_VERSION, schema=schema_version)
    _done(rows[1].id, derivation="1", schema=schema_version)
    _done(rows[2].id, derivation=DERIVATION_VERSION, schema="0" * 64)
    _done(rows[3].id, derivation=None, schema=None)

    pending = snapshots.list_extractable(
        "1.0.0",
        limit=10,
        prompt_versions=["placement_report@v3"],
        model="current-model",
        derivation_version=DERIVATION_VERSION,
        schema_versions=[schema_version],
    )
    assert [row.id for row in pending] == [rows[1].id, rows[2].id, rows[3].id]


def test_acquire_selection_matches_the_extract_queue_resume_key(db) -> None:
    """The acquisition queue is the extract queue: acquire must not skip it.

    With tool_version alone, a snapshot extracted under an older prompt/model
    is excluded from acquire (which then never makes its parse) while extract
    still selects it. The stage now forwards the same resume key, so the two
    selections agree.
    """
    entity_id = _entity(db, f"Agree Institute {uuid.uuid4().hex[:6]}")
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    document = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/agree-{uuid.uuid4().hex}.pdf",
            domain="example.ac.in",
            extraction_family="placement_report",
            entity_id=entity_id,
            plan_state="linked",
        )
    )
    snapshot = snapshots.create(
        SnapshotCreate(document_id=document.id, sha256="d" * 64, bytes_path="objects/d")
    )
    ExtractionsRepo(db).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="test",
            tool_version="1.0.0",
            model="old-model",
            prompt_version="placement_report@v1",
            text="",
        )
    )

    # The old tool-version-only selection skipped real extract work.
    assert snapshots.list_extractable("1.0.0", limit=10) == []
    # The extractor's full key selects it, and acquire now uses that key.
    ready = snapshots.list_extractable(
        "1.0.0", limit=10, prompt_versions=["placement_report@v9"], model="new-model"
    )
    assert [row.id for row in ready] == [snapshot.id]


# ------------------------------------------------------------------ planning-pass queue


def test_list_plan_candidates_returns_unplanned_and_deferred_only(db) -> None:
    documents = DocumentsRepo(db)
    suffix = uuid.uuid4().hex[:6]
    entity_id = _entity(db, f"Candidate Institute {suffix}")

    never_planned = documents.upsert(
        DocumentUpsert(url=f"https://example.ac.in/recovered-{suffix}.pdf", domain="example.ac.in")
    )
    deferred = documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/deferred-{suffix}.pdf",
            domain="example.ac.in",
            plan_state="planned",
            plan_reason="defer_for_text",
        )
    )
    documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/linked-{suffix}.pdf",
            domain="example.ac.in",
            extraction_family="placement_report",
            entity_id=entity_id,
            plan_state="linked",
            plan_reason="plan_v1",
        )
    )
    documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/na-{suffix}.json",
            domain="example.ac.in",
            role="inventory",
            plan_state="not_applicable",
            plan_reason="plan_v1",
        )
    )

    candidates = documents.list_plan_candidates(limit=100)

    assert [row.id for row in candidates] == sorted([never_planned.id, deferred.id])


def test_list_plan_candidates_force_skips_current_stamps_and_human_prose(db) -> None:
    documents = DocumentsRepo(db)
    suffix = uuid.uuid4().hex[:6]
    entity_id = _entity(db, f"Stale Institute {suffix}")

    def _linked(name: str, **fields) -> Any:
        return documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/{name}-{suffix}.pdf",
                domain="example.ac.in",
                extraction_family="placement_report",
                entity_id=entity_id,
                plan_state="linked",
                **fields,
            )
        )

    stale_stamp = _linked("stale", plan_reason="family_undetected|plan_v0")
    crawl_era = _linked("crawl", plan_reason=None)
    plain_code = _linked("plain", plan_reason="entity_unresolved")
    current_stamp = _linked("current", plan_reason="plan_v1")
    human = _linked("human", plan_reason="resolved by human review (link_entity)")

    stale = documents.list_plan_candidates(limit=100, force=True, planner_version="1")

    assert {row.id for row in stale} == {stale_stamp.id, crawl_era.id, plain_code.id}
    assert current_stamp.id not in {row.id for row in stale}
    assert human.id not in {row.id for row in stale}

    # Without the version the coarse queue still returns every planner-shaped row.
    coarse = documents.list_plan_candidates(limit=100, force=True)
    assert {row.id for row in coarse} >= {stale_stamp.id, crawl_era.id, plain_code.id}


def test_list_plan_candidates_force_excludes_other_decided_states(db) -> None:
    documents = DocumentsRepo(db)
    suffix = uuid.uuid4().hex[:6]
    documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/na-{suffix}.json",
            domain="example.ac.in",
            role="inventory",
            plan_state="not_applicable",
            plan_reason="resolved by human review (mark_not_applicable)",
        )
    )
    documents.upsert(
        DocumentUpsert(
            url=f"https://example.ac.in/review-{suffix}.pdf",
            domain="example.ac.in",
            plan_state="needs_review",
            plan_reason="entity_ambiguous",
        )
    )

    stale = documents.list_plan_candidates(limit=100, force=True, planner_version="1")

    assert [row.plan_state for row in stale] == ["needs_review"]


# ------------------------------------------------- Phase B plausibility gate


def test_phase_b_gate_parks_an_implausible_deferral_with_a_terminal_row(db, tmp_path) -> None:
    """No source/URL/T0 family signal: no conversion, one terminal park, no backoff.

    Exercises the durable path (real ``retry_state`` and the ``needs_review``
    park) rather than the in-memory mirror.
    """
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    digest = store.put(b"")
    document_id = _document(
        db,
        "https://example.ac.in/uploads/hostel-rules.pdf",
        plan_state="planned",
        plan_reason="defer_for_text",
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document_id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
            content_type="text/plain",
        )
    )
    stage = PlanStage(
        planner=_planner(db),
        documents=documents,
        snapshots=snapshots,
        store=store,
        retry_policy=RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0),
    )

    first = RunSummary(run_id="gate-db-1", stage="extract", started_at=utcnow())
    stage.run(summary=first)

    row = documents.get(document_id)
    assert row.plan_state == "needs_review"
    assert row.plan_reason == "no_plausible_family"
    assert first.counts["plan.phase_b.skipped_not_plausible.no_plausible_family"] == 1
    assert first.counts["plan.phase_b.parked"] == 1
    # A resolved verdict settles the ledger: the row stays terminal (so the
    # queue cannot re-arm it as "never retried"), with no backoff to burn.
    retry = documents.get_retry(document_id, stage="plan")
    assert retry is not None and retry.terminal is True

    second = RunSummary(run_id="gate-db-2", stage="extract", started_at=utcnow())
    stage.run(summary=second)

    # Parked is terminal: the same bytes are never selected again.
    assert second.counts.get("plan.deferred", 0) == 0
    assert second.counts.get("plan.phase_b.parked", 0) == 0


# ------------------------------------------------------ terminal HTTP documents


def test_terminal_http_documents_leave_the_queues_and_the_retry_ledger(db) -> None:
    """404/410 is the URL saying it is gone: rejected once, never re-planned.

    The plan queues (default, --force, --retry-abstained) exclude it and the
    retry rows of both the document and its snapshots are dropped. Idempotent.
    """
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    suffix = uuid.uuid4().hex

    def _row(name: str, status: int, **fields: Any) -> Any:
        return documents.upsert(
            DocumentUpsert(
                url=f"https://example.ac.in/{name}-{suffix}.pdf",
                domain="example.ac.in",
                http_status=status,
                **fields,
            )
        )

    gone = _row("gone", 404, plan_state="planned", plan_reason="defer_for_text")
    absent = _row("absent", 410, plan_state="abstained", plan_reason="no_mlt_programme")
    alive = _row("alive", 200, plan_state="planned", plan_reason="defer_for_text")
    snapshot = snapshots.create(
        SnapshotCreate(document_id=gone.id, sha256=suffix * 2, bytes_path="objects/gone")
    )
    for row in (gone, absent, alive):
        documents.record_retry(
            row.id,
            stage="plan",
            reason="defer_for_text",
            max_attempts=5,
            backoff_s=0,
            max_backoff_s=0,
        )
    snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=0,
        max_backoff_s=0,
    )

    # Every queue mode skips a dead URL; a live one is still selected.
    assert gone.id not in {row.id for row in documents.list_plan_candidates(limit=100)}
    assert alive.id in {row.id for row in documents.list_plan_candidates(limit=100)}
    assert absent.id not in {
        row.id for row in documents.list_plan_candidates(limit=100, retry_abstained=True)
    }
    assert absent.id not in {
        row.id for row in documents.list_plan_candidates(limit=100, force=True, planner_version="1")
    }

    settled = documents.settle_terminal_http()

    assert settled == {"rejected": 2, "retries_cleared": 3}
    assert documents.get(gone.id).plan_state == "not_applicable"
    assert documents.get(gone.id).plan_reason == "http_404"
    assert documents.get(absent.id).plan_reason == "http_410"
    assert documents.get_retry(gone.id, stage="plan") is None
    assert snapshots.get_retry(snapshot.id, stage="extract") is None
    # The live document keeps its plan and its retry row.
    assert documents.get(alive.id).plan_state == "planned"
    assert documents.get_retry(alive.id, stage="plan") is not None

    # Idempotent: nothing is rewritten, no row is left to clear.
    assert documents.settle_terminal_http() == {"rejected": 0, "retries_cleared": 0}


# ------------------------------------------------ plan limbo: settled != backlog


def _text_pass(database, store):
    return PlanningPass(
        planner=_planner(database),
        documents=DocumentsRepo(database),
        snapshots=SnapshotsRepo(database),
        store=store,
        text_sample_chars=4000,
        version="1",
        retry_policy=RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0),
    )


def test_corpus_unplanned_does_not_grow_with_the_settled_backlog(db, tmp_path) -> None:
    """Two cycles over a growing corpus: the actionable tally stays flat.

    Cycle 1 decides one opaque document and records its bounded family attempt.
    Cycle 2 adds a second document and spends the first one's family bound: the
    first becomes a terminal ``settled`` row, the second is the one pending row.
    The unplanned count is what cycle 1 had even though the corpus grew by one,
    because a settled verdict is an answer, not backlog.
    """
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    entity_id = _entity(db, f"Limbo Institute {uuid.uuid4().hex[:6]}")
    planner_pass = _text_pass(db, store)

    def _opaque(name: str, body: bytes) -> int:
        document_id = _document(
            db, f"https://example.ac.in/{name}-{uuid.uuid4().hex}.pdf", entity_id=entity_id
        )
        digest = store.put(body)
        snapshots.create(
            SnapshotCreate(
                document_id=document_id,
                sha256=digest,
                bytes_path=str(store.path_for(digest)),
                content_type="text/plain",
            )
        )
        return document_id

    def _actionable(counts: dict[str, int]) -> int:
        return sum(
            counts.get(bucket, 0)
            for bucket in ("missing_family", "needs_review", "unresolved_entity")
        )

    first_id = _opaque("opaque-one", b"Lorem ipsum dolor sit amet.\n")
    planner_pass.run(
        summary=RunSummary(run_id="limbo-1", stage="crawl", started_at=utcnow()),
        retry_abstained=10,
    )
    cycle_one = documents.count_unplanned()
    assert cycle_one.get("missing_family") == 1
    assert cycle_one.get("settled", 0) == 0

    _opaque("opaque-two", b"Consectetur adipiscing elit.\n")
    planner_pass.run(
        summary=RunSummary(run_id="limbo-2", stage="crawl", started_at=utcnow()),
        retry_abstained=10,
    )
    cycle_two = documents.count_unplanned()

    assert (documents.get(first_id).plan_reason or "").startswith("family_undetected_exhausted")
    assert cycle_two.get("settled") == 1
    assert cycle_two.get("missing_family") == 1
    assert _actionable(cycle_two) == _actionable(cycle_one)


def test_linked_document_stays_extractable_after_the_limbo_split(db, tmp_path) -> None:
    """The split never hides work extraction can read: a linked snapshot queues."""
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    entity_id = _entity(db, f"Extract Institute {uuid.uuid4().hex[:6]}")
    document_id = _document(
        db, f"https://example.ac.in/placement-{uuid.uuid4().hex}.pdf", entity_id=entity_id
    )
    digest = store.put(b"placement report text")
    snapshot = snapshots.create(
        SnapshotCreate(
            document_id=document_id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
            content_type="text/plain",
        )
    )
    documents.set_plan(
        document_id,
        extraction_family="placement_report",
        entity_id=entity_id,
        plan_state="linked",
        plan_reason="plan_v1",
    )

    assert snapshot.id in {row.id for row in snapshots.list_extractable(None, 10)}
    counts = documents.count_unplanned()
    assert counts.get("missing_family", 0) == 0
    assert counts.get("settled", 0) == 0


# ------------------------------------------------- needs_review consumer (DB)


def test_needs_review_consumer_reopens_on_new_snapshot_and_bounds_unchanged(db, tmp_path) -> None:
    """Durable path: a settled needs_review verdict re-decides only on new input.

    Cycle 1 settles ``ambiguous_family`` terminal with the snapshot digest
    and entity hint recorded in ``retry_state.last_reason``. Cycle 2 (same
    inputs) must not call the planner at all. A re-acquired snapshot is a
    changed text input: exactly one re-decision links the document, and the
    retry row is cleared by the link.
    """
    documents = DocumentsRepo(db)
    snapshots = SnapshotsRepo(db)
    store = SnapshotStore(tmp_path / "snapshots")
    name = f"Review Consumer Institute {uuid.uuid4().hex[:6]}"
    entity_id = _entity(db, name)
    planner = _planner(db)
    calls = {"n": 0}
    original_plan = planner.plan

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original_plan(*args, **kwargs)

    planner.plan = spy  # type: ignore[method-assign]
    planner_pass = _text_pass(db, store)
    planner_pass.planner = planner

    document_id = _document(
        db, f"https://example.ac.in/review-consumer-{uuid.uuid4().hex}.pdf", entity_id=entity_id
    )
    digest_one = store.put(
        b"tuition fee per annum as approved\nsanctioned intake number of seats as notified\n"
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document_id,
            sha256=digest_one,
            bytes_path=str(store.path_for(digest_one)),
            content_type="text/plain",
        )
    )

    first = RunSummary(run_id="review-consumer-1", stage="crawl", started_at=utcnow())
    planner_pass.run(summary=first)
    stored = documents.get(document_id)
    assert stored.plan_state == "needs_review"
    assert (stored.plan_reason or "").startswith("ambiguous_family")
    retry = documents.get_retry(document_id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert f"ent_{entity_id}" in (retry.last_reason or "")
    assert f"txt_{digest_one[:12]}" in (retry.last_reason or "")
    attempts_after_first = retry.attempts

    # Unchanged inputs: bounded means no planner call and no attempt spent.
    calls["n"] = 0
    second = RunSummary(run_id="review-consumer-2", stage="crawl", started_at=utcnow())
    planner_pass.run(summary=second, retry_abstained=10)
    assert calls["n"] == 0
    assert second.counts.get("plan.candidates", 0) == 0
    assert second.counts["plan.skipped_terminal"] == 1
    assert documents.get_retry(document_id, stage="plan").attempts == attempts_after_first

    # New snapshot bytes: the text input changed, so the consumer re-decides.
    placement = (
        f"{name}\nBSc Medical Laboratory Technology\nPlacement Report 2024-25\n"
        "Eligible students: 120\nStudents placed: 96\nPlacement rate: 80%\n"
        "Median salary: INR 420000 per annum\n"
    )
    digest_two = store.put(placement.encode())
    snapshots.create(
        SnapshotCreate(
            document_id=document_id,
            sha256=digest_two,
            bytes_path=str(store.path_for(digest_two)),
            content_type="text/plain",
        )
    )
    third = RunSummary(run_id="review-consumer-3", stage="crawl", started_at=utcnow())
    planner_pass.run(summary=third, retry_abstained=10)

    assert calls["n"] >= 1
    stored = documents.get(document_id)
    assert stored.plan_state == "linked"
    assert stored.extraction_family == "placement_report"
    assert stored.entity_id == entity_id
    assert third.counts["plan.review_reopened.ambiguous_family"] == 1
    assert third.counts["plan.review_cleared.linked"] == 1
    assert documents.get_retry(document_id, stage="plan") is None
