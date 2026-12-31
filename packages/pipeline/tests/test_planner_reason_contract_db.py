"""CR-60: one planner-reason definition and fetcher_tier on claim evidence."""

from __future__ import annotations

import uuid
from typing import Any

from fmd.db.repositories import (
    ClaimCreate,
    ClaimEvidence,
    ClaimsRepo,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    SnapshotCreate,
    SnapshotsRepo,
    _planner_shaped_reason_sql,
)
from fmd.plan.duplicates import DUPLICATE_REASON_PREFIX
from fmd.plan.versioning import (
    PLANNER_REASON_CODES,
    STAMP_PREFIX,
    STAMP_SEPARATOR,
    UNSUPPORTED_FAMILY_PREFIX,
    is_replannable_reason,
    stamp_reason,
)


def test_sql_planner_reason_predicate_matches_single_shared_definition(
    pg_database: Any,
) -> None:
    """Every versioning code matches the SQL predicate and vice versa."""
    candidates = [None] + sorted(
        {
            "",
            "human review resolved this",
            "unknown_future_code",
            "defer_for_text",
            "acquisition_failed:timeout",
            f"{UNSUPPORTED_FAMILY_PREFIX}curriculum",
            f"{DUPLICATE_REASON_PREFIX}42",
            f"{DUPLICATE_REASON_PREFIX}42{STAMP_SEPARATOR}{STAMP_PREFIX}3",
            stamp_reason("not_mlt_relevant", "3"),
            f"{STAMP_PREFIX}3",
            *PLANNER_REASON_CODES,
            *(stamp_reason(code, "7") for code in PLANNER_REASON_CODES),
        }
    )
    params = tuple(candidates)
    with pg_database.connection() as conn:
        rows = conn.execute(
            f"SELECT plan_reason FROM (VALUES {', '.join('(%s)' for _ in candidates)}) "
            f"AS r(plan_reason) WHERE {_planner_shaped_reason_sql()}",
            params,
        ).fetchall()
    sql_matched = {row["plan_reason"] for row in rows}
    python_matched = {reason for reason in candidates if is_replannable_reason(reason)}
    assert sql_matched == python_matched
    assert sql_matched  # non-vacuous contract


def test_evidence_with_provenance_includes_fetcher_tier(pg_database: Any) -> None:
    suffix = uuid.uuid4().hex[:8]
    entity = EntitiesRepo(pg_database).create(
        EntityCreate(kind="institution", canonical_name=f"Tier Institute {suffix}", country="IN")
    )
    document = DocumentsRepo(pg_database).upsert(
        DocumentUpsert(
            url=f"https://tier-{suffix}.ac.in/fee.pdf",
            domain=f"tier-{suffix}.ac.in",
            role="evidence",
            plan_state="linked",
        )
    )
    snapshot = SnapshotsRepo(pg_database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=uuid.uuid4().hex * 2,
            bytes_path=f"objects/tier-{suffix}",
            fetcher_tier="curl",
        )
    )
    extraction = ExtractionsRepo(pg_database).create(
        ExtractionCreate(
            snapshot_id=snapshot.id,
            tool="fmd.extract",
            text="Tuition fee INR 50000",
        )
    )
    claim = ClaimsRepo(pg_database).create(
        ClaimCreate(
            extraction_id=extraction.id,
            entity_id=entity.id,
            predicate="fee.tuition",
            value=50000,
            quote="50000",
            char_start=17,
            char_end=22,
        )
    )
    evidence = ClaimsRepo(pg_database).evidence_with_provenance(claim.id)
    assert isinstance(evidence, ClaimEvidence)
    assert evidence.fetcher_tier == "curl"
    assert evidence.sha256 == snapshot.sha256
