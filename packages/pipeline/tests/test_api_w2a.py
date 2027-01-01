"""Wave-2A audit fixes: API boundary, totals, parity, profile contract.

Covers ARCH-02 (publishable partition), ARCH-03 (in_scope listing,
programme-qualifier attribution, per-row isolation), ARCH-21/CR-14 (true
totals + pagination), CR-18/20 (compare/rerun parity), CR-19 (exams 503 +
shared evaluator), CR-22/23 (profile validation, string booleans, DB error
split), CR-07 (living preference), CR-06 (food_topup + stored method/
confidence). DB-backed tests use the shared ``pg_database`` schema.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import fmd.api as api_module
from fmd.api import ProfilePayload, app
from fmd.db import Database, run_migrations
from fmd.db.repositories import (
    ClaimCreate,
    ClaimsRepo,
    ClaimVerification,
    CostItemCreate,
    CostItemsRepo,
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    ProgrammeCreate,
    ProgrammesRepo,
    ScoresRepo,
    SnapshotCreate,
    SnapshotsRepo,
)

client = TestClient(app)


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema for tests that mint claims (claims are append-only)."""
    schema = "test_apiw2a_" + uuid.uuid4().hex[:10]
    with psycopg.connect(pg_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    database = Database(pg_url, search_path=schema, min_size=1, max_size=3)
    run_migrations(database)
    try:
        yield database
    finally:
        database.close()
        with psycopg.connect(pg_url, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _suffix() -> str:
    return uuid.uuid4().hex[:10]


def _db_override(database):
    app.dependency_overrides[api_module._database_or_503] = lambda: database


def _clear_override() -> None:
    app.dependency_overrides.pop(api_module._database_or_503, None)


def _institution(database, name: str):
    return EntitiesRepo(database).create(
        EntityCreate(kind="institution", canonical_name=name, country="IN", state="MH")
    )


def _programme(database, institution_id: int, name: str, **kwargs):
    return ProgrammesRepo(database).create(
        ProgrammeCreate(
            institution_id=institution_id,
            name=name,
            credential_level="degree",
            recognition_status="recognised",
            duration_months=48,
            **kwargs,
        )
    )


def _extraction(database, text: str) -> int:
    suffix = _suffix()
    document = DocumentsRepo(database).upsert(
        DocumentUpsert(url=f"https://example.ac.in/w2a-{suffix}.pdf", domain="example.ac.in")
    )
    data = f"w2a evidence {suffix}".encode()
    snapshot = SnapshotsRepo(database).create(
        SnapshotCreate(
            document_id=document.id,
            sha256=hashlib.sha256(data).hexdigest(),
            bytes_path=f"objects/{suffix}",
            fetcher_tier="httpx",
            content_type="application/pdf",
        )
    )
    return (
        ExtractionsRepo(database)
        .create(
            ExtractionCreate(snapshot_id=snapshot.id, tool="test", text=text, prompt_version="v1")
        )
        .id
    )


def _claim(
    database,
    extraction_id,
    entity_id,
    *,
    predicate,
    value,
    status,
    method="extracted",
    unit=None,
    qualifier=None,
    text="",
):
    created = ClaimsRepo(database).create(
        ClaimCreate(
            extraction_id=extraction_id,
            entity_id=entity_id,
            predicate=predicate,
            value=value,
            unit=unit,
            qualifier=qualifier or {},
            quote=text,
            char_start=0,
            char_end=len(text),
            confidence=0.9,
            method=method,
        )
    )
    if status != "unverified":
        ClaimsRepo(database).record_verification(
            created.id, ClaimVerification(status=status, verified_by="test")
        )
    return created.id


# ---------------------------------------------------------------------------
# Pure helpers (no DB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("false", False),
        ("no", False),
        ("0", False),
        ("off", False),
        ("true", True),
        ("yes", True),
        (True, True),
        (False, False),
        ("unknown", "unknown"),
        ("prefer_not_to_say", "unknown"),
        ("", "unknown"),
        (None, None),
        ("banana", None),
    ],
)
def test_coerce_boolish(raw, expected) -> None:
    assert api_module._coerce_boolish(raw) == expected


def test_profile_payload_rejects_unknown_and_wrong_types() -> None:
    with pytest.raises(ValidationError):
        ProfilePayload.model_validate({"acceptance_marker": "x"})
    with pytest.raises(ValidationError):
        ProfilePayload.model_validate({"regions": "MH"})  # must be a list
    with pytest.raises(ValidationError):
        ProfilePayload.model_validate({"target_intake_year": [2027]})
    with pytest.raises(ValidationError):
        ProfilePayload.model_validate({"financing": {"collateral_available": "banana"}})


def test_profile_payload_parses_string_booleans() -> None:
    profile = ProfilePayload.model_validate(
        {"financing": {"collateral_available": "false", "loan_required": "no"}}
    )
    assert profile.financing is not None
    assert profile.financing.collateral_available is False
    assert profile.financing.loan_required is False


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        ({"living_preference": ["independent"]}, "independent"),
        ({"living_preference": ["unknown", "hostel"]}, "hostel"),
        ({"living_preference": ["unknown"]}, "hostel"),
        ({}, "hostel"),
    ],
)
def test_living_for_profile(profile, expected) -> None:
    assert api_module._living_for_profile(profile) == expected


def test_value_appears_in_quote() -> None:
    assert api_module._value_appears_in_quote(42000, "Fee is Rs 42,000 per year")
    assert api_module._value_appears_in_quote(40, "Total intake is 40 seats.")
    assert api_module._value_appears_in_quote("hostel", "hostel available")
    assert not api_module._value_appears_in_quote(999, "Total intake is 40 seats.")
    assert not api_module._value_appears_in_quote(None, "anything")


def test_claim_matches_programme_by_qualifier() -> None:
    programme = SimpleNamespace(id=7, name="BSc MLT")
    assert api_module._claim_matches_programme(
        SimpleNamespace(qualifier={"programme_id": 7}), programme
    )
    assert not api_module._claim_matches_programme(
        SimpleNamespace(qualifier={"programme_id": 8}), programme
    )
    assert api_module._claim_matches_programme(
        SimpleNamespace(qualifier={"programme_name": "B.Sc. MLT"}), programme
    )
    assert not api_module._claim_matches_programme(
        SimpleNamespace(qualifier={"programme": "MSc MLT"}), programme
    )
    assert api_module._claim_matches_programme(SimpleNamespace(qualifier={}), programme)
    assert api_module._claim_matches_programme(SimpleNamespace(qualifier=None), programme)


def test_exam_status_shares_filter_window_rules() -> None:
    # Month precision inside the printed month is unverified, never a
    # fabricated day — the same rule exam_registration_open applies.
    observed = datetime(2026, 12, 1, tzinfo=UTC)
    now = datetime(2027, 3, 15, tzinfo=UTC)
    status, stale, reason = api_module._exam_status(
        now=now,
        closes=None,
        observed_at=observed,
        ttl_days=365,
        precision="month",
        month_value="2027-03",
        printed_value="2027-03",
    )
    assert status == "unverified"
    assert stale is False
    assert "month precision" in reason

    status, _, _ = api_module._exam_status(
        now=datetime(2027, 3, 1, tzinfo=UTC),
        closes=None,
        observed_at=observed,
        ttl_days=365,
        precision="month",
        month_value="2027-03",
        printed_value="2027-03",
    )
    # 2027-03-01T00:00Z is still before the IST month start? IST is UTC+5:30,
    # so the month has begun in IST; either way no fabricated day is allowed.
    assert status in {"unverified", "open"}


def test_programming_db_error_is_500_not_503() -> None:
    def boom() -> None:
        raise psycopg.errors.UndefinedTable("relation programmes does not exist")

    app.dependency_overrides[api_module._database_or_503] = boom
    try:
        response = client.get("/api/programmes")
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "internal_error"
    finally:
        _clear_override()


def test_connection_db_error_is_503() -> None:
    def boom() -> None:
        raise psycopg.OperationalError("connection refused")

    app.dependency_overrides[api_module._database_or_503] = boom
    try:
        response = client.get("/api/programmes")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "database_unavailable"
    finally:
        _clear_override()


def test_profile_validation_rejects_unknown_keys_at_api() -> None:
    app.dependency_overrides[api_module._database_or_503] = lambda: object()
    try:
        unknown = client.post("/api/rankings", json={"profile": {"surprise_field": 1}})
        assert unknown.status_code == 422
        wrong_type = client.post("/api/rankings", json={"profile": {"regions": "MH"}})
        assert wrong_type.status_code == 422
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# DB-backed boundary tests
# ---------------------------------------------------------------------------


def test_detail_and_evidence_partition_modelled_rejected_unverified(
    isolated_database,
) -> None:
    """Own schema: claims are append-only (0038), so no cleanup deletes needed."""
    suffix = _suffix()
    institution = _institution(isolated_database, f"Partition Institute {suffix}")
    programme = _programme(isolated_database, institution.id, f"BSc MLT {suffix}")
    text = "tuition fee 100 hostel fee modelled text"
    extraction_id = _extraction(isolated_database, text)
    supported = _claim(
        isolated_database,
        extraction_id,
        institution.id,
        predicate="fee.tuition",
        value=100,
        status="supported",
        text=text,
    )
    modelled = _claim(
        isolated_database,
        extraction_id,
        institution.id,
        predicate="fee.tuition",
        value=999,
        status="supported",
        method="modelled",
        text=text,
    )
    rejected = _claim(
        isolated_database,
        extraction_id,
        institution.id,
        predicate="fee.hostel",
        value=5,
        status="rejected",
        text=text,
    )
    unverified = _claim(
        isolated_database,
        extraction_id,
        institution.id,
        predicate="fee.hostel",
        value=6,
        status="unverified",
        text=text,
    )
    _db_override(isolated_database)
    try:
        detail = client.get(f"/api/programmes/{programme.id}")
        assert detail.status_code == 200
        body = detail.json()
        assert [c["id"] for c in body["claims"]] == [supported]
        assert [c["id"] for c in body["modelled"]] == [modelled]
        assert rejected not in [c["id"] for c in body["claims"]]
        assert unverified not in [c["id"] for c in body["claims"]]

        evidence = client.get(f"/api/programmes/{programme.id}/evidence")
        assert evidence.status_code == 200
        ebody = evidence.json()
        assert [c["id"] for c in ebody["items"]] == [supported]
        assert ebody["total"] == 1
        assert [c["id"] for c in ebody["modelled"]] == [modelled]
        assert ebody["modelled_total"] == 1
    finally:
        _clear_override()


def test_programmes_listing_defaults_to_in_scope(pg_database) -> None:
    suffix = _suffix()
    institution = _institution(pg_database, f"Scope Institute {suffix}")
    inside = _programme(pg_database, institution.id, f"InScope MLT {suffix}")
    outside = _programme(
        pg_database,
        institution.id,
        f"OutScope MLT {suffix}",
        in_scope=False,
        scope_reason="rule_exclude:other",
        scope_tier="rule",
    )
    _db_override(pg_database)
    try:
        default = client.get("/api/programmes", params={"q": suffix})
        assert default.status_code == 200
        ids = {item["id"] for item in default.json()["items"]}
        assert inside.id in ids
        assert outside.id not in ids

        audit = client.get("/api/programmes", params={"q": suffix, "in_scope": "false"})
        audit_ids = {item["id"] for item in audit.json()["items"]}
        assert outside.id in audit_ids
        assert inside.id not in audit_ids
    finally:
        _clear_override()


def test_programme_qualifier_attribution_and_compare_parity(pg_database) -> None:
    suffix = _suffix()
    institution = _institution(pg_database, f"Qualifier Institute {suffix}")
    prog_a = _programme(pg_database, institution.id, f"BSc MLT Alpha {suffix}")
    prog_b = _programme(pg_database, institution.id, f"BSc MLT Beta {suffix}")
    text = "internship hours evidence"
    extraction_id = _extraction(pg_database, text)
    _claim(
        pg_database,
        extraction_id,
        institution.id,
        predicate="internship_hours",
        value=2000,
        unit="hours",
        status="supported",
        qualifier={"programme_name": prog_a.name},
        text=text,
    )
    _claim(
        pg_database,
        extraction_id,
        institution.id,
        predicate="internship_hours",
        value=10,
        unit="hours",
        status="supported",
        qualifier={"programme_name": prog_b.name},
        text=text,
    )
    _db_override(pg_database)
    try:
        compared = client.post("/api/compare", json={"ids": [prog_a.id, prog_b.id], "profile": {}})
        assert compared.status_code == 200, compared.text
        cbody = compared.json()
        subs_a = cbody["sub_scores"][str(prog_a.id)]
        subs_b = cbody["sub_scores"][str(prog_b.id)]
        # Differently-qualified claims must not produce an identical shared score.
        assert subs_a != subs_b

        ranked = client.post("/api/rankings", json={"profile": {}, "limit": 1000})
        assert ranked.status_code == 200, ranked.text
        by_id = {row["programme"]["id"]: row for row in ranked.json()["items"]}
        # CR-18 parity: compare sub-scores equal rankings sub-scores.
        assert by_id[prog_a.id]["score"]["sub_scores"] == subs_a
        assert by_id[prog_b.id]["score"]["sub_scores"] == subs_b
    finally:
        _clear_override()


def test_rankings_pagination_totals_and_isolation(pg_database, monkeypatch) -> None:
    suffix = _suffix()
    institution = _institution(pg_database, f"Paging Institute {suffix}")
    _programme(pg_database, institution.id, f"Paging MLT {suffix}")
    _db_override(pg_database)
    try:
        first = client.post("/api/rankings", json={"profile": {}, "limit": 1, "offset": 0})
        assert first.status_code == 200
        body = first.json()
        total = body["total"]
        assert total >= 1
        assert len(body["items"]) == 1
        assert body["remaining"] == total - 1

        beyond = client.post(
            "/api/rankings", json={"profile": {}, "limit": 5, "offset": total + 50}
        )
        assert beyond.status_code == 200
        assert beyond.json()["items"] == []
        assert beyond.json()["total"] == total
        assert beyond.json()["remaining"] == 0

        # Per-row isolation: poison one programme's scoring; the endpoint
        # still answers and records the failure instead of 500ing.
        target_id = min(row["programme"]["id"] for row in first.json()["items"])
        # Poison by id via the module-level _score_row the rankings loop calls.
        original = api_module._score_row

        def flaky(database, registry, config, programme, claims, profile):
            if programme.id == target_id:
                raise ValueError("poisoned programme")
            return original(database, registry, config, programme, claims, profile)

        monkeypatch.setattr(api_module, "_score_row", flaky)
        poisoned = client.post("/api/rankings", json={"profile": {}, "limit": 1000})
        assert poisoned.status_code == 200, poisoned.text
        pbody = poisoned.json()
        assert any(f["programme_id"] == target_id for f in pbody["failures"])
        assert target_id not in {row["programme"]["id"] for row in pbody["items"]}
    finally:
        _clear_override()


def test_compare_ids_cap(pg_database) -> None:
    _db_override(pg_database)
    try:
        too_many = client.post("/api/compare", json={"ids": list(range(1, 22)), "profile": {}})
        assert too_many.status_code == 422
    finally:
        _clear_override()


def test_compare_distinct_ids_required(pg_database) -> None:
    """POST compare must reject <2 distinct ids, exactly like GET.

    [id, id] dedups to one programme: that is a 422 invalid_ids, not a
    200 with one row. A single id is likewise 422.
    """
    suffix = _suffix()
    institution = _institution(pg_database, f"CompareDistinct Institute {suffix}")
    programme = _programme(pg_database, institution.id, f"CompareDistinct MLT {suffix}")
    _db_override(pg_database)
    try:
        dup = client.post("/api/compare", json={"ids": [programme.id, programme.id], "profile": {}})
        assert dup.status_code == 422, dup.text
        single = client.post("/api/compare", json={"ids": [programme.id], "profile": {}})
        assert single.status_code == 422, single.text
        get_dup = client.get("/api/compare", params={"ids": f"{programme.id},{programme.id}"})
        assert get_dup.status_code == 422, get_dup.text
    finally:
        _clear_override()


def test_rerun_weights_version_and_pagination(pg_database, monkeypatch) -> None:
    suffix = _suffix()
    institution = _institution(pg_database, f"Rerun Institute {suffix}")
    _programme(pg_database, institution.id, f"Rerun MLT {suffix}")
    monkeypatch.setenv("FMD_ADMIN_TOKEN", "test-token")
    headers = {"X-Admin-Token": "test-token"}
    _db_override(pg_database)
    try:
        stale = client.post(
            "/api/scoring/rerun",
            json={"weights_version": "0.0.0-stale"},
            headers=headers,
        )
        assert stale.status_code == 422
        assert stale.json()["error"]["code"] == "stale_weights_version"

        ranked = client.post("/api/rankings", json={"profile": {}})
        version = ranked.json()["weights_version"]

        ok = client.post("/api/scoring/rerun", json={"weights_version": version}, headers=headers)
        assert ok.status_code == 200, ok.text
        body = ok.json()
        assert body["total"] >= 1
        assert body["weights_version_applied"] == version
        assert body["remaining"] == 0

        limited = client.post(
            "/api/scoring/rerun", json={"weights_version": version, "limit": 1}, headers=headers
        )
        assert limited.status_code == 200
        assert limited.json()["processed"] == 1
        assert limited.json()["total"] == body["total"]
    finally:
        _clear_override()


def test_rerun_profile_change_rescores_not_skipped(pg_database, monkeypatch) -> None:
    """Rerun skip identity includes profile_hash + predicate version.

    Regression (reviewer probe): rerun with profile A, then profile B
    (hostel -> independent). B must rescore and persist — never silently
    skip and keep the A-profile score — and the persisted affordability
    sub-scores must match rankings computed under B.
    """
    from fmd.score import _profile_hash

    suffix = _suffix()
    institution = _institution(pg_database, f"RerunProfile Institute {suffix}")
    programme = _programme(pg_database, institution.id, f"RerunProfile MLT {suffix}")
    costs = CostItemsRepo(pg_database)
    for category, amount in (("tuition", 100000), ("hostel", 60000), ("mess", 40000)):
        costs.create(
            CostItemCreate(
                programme_id=programme.id,
                category=category,
                label=category,
                amount=amount,
                currency="INR",
                period="per_year",
            )
        )
    monkeypatch.setenv("FMD_ADMIN_TOKEN", "test-token")
    headers = {"X-Admin-Token": "test-token"}
    profile_a = {"living_preference": ["hostel"]}
    profile_b = {"living_preference": ["independent"]}
    scores = ScoresRepo(pg_database)
    _db_override(pg_database)
    try:
        first = client.post("/api/scoring/rerun", json={"profile": profile_a}, headers=headers)
        assert first.status_code == 200, first.text
        assert first.json()["written"] >= 1
        latest_a = scores.latest_for_entity(institution.id)
        assert latest_a is not None and latest_a.result is not None
        assert latest_a.result["profile_hash"] == _profile_hash(profile_a)
        assert latest_a.result["predicate_registry_version"]

        second = client.post("/api/scoring/rerun", json={"profile": profile_b}, headers=headers)
        assert second.status_code == 200, second.text
        # B is a different profile identity: it must be written, not skipped.
        assert second.json()["written"] >= 1, second.json()
        latest_b = scores.latest_for_entity(institution.id)
        assert latest_b is not None and latest_b.result is not None
        assert latest_b.result["profile_hash"] == _profile_hash(profile_b)
        assert latest_b.result["profile_hash"] != latest_a.result["profile_hash"]

        ranked = client.post("/api/rankings", json={"profile": profile_b, "limit": 1000})
        assert ranked.status_code == 200, ranked.text
        row_b = next(r for r in ranked.json()["items"] if r["programme"]["id"] == programme.id)
        assert row_b["cost"]["living"] == "independent"
        # Persisted B score matches rankings under B, affordability included.
        assert latest_b.result["sub_scores"] == row_b["score"]["sub_scores"]
        assert (
            latest_b.result["sub_scores"]["affordability_roi"]
            == row_b["score"]["sub_scores"]["affordability_roi"]
        )

        # Same identity again: our programme's persisted score stays B.
        # (Global written counts are not asserted here: sibling programmes
        # at one institution share an entity score and can ping-pong it.)
        third = client.post("/api/scoring/rerun", json={"profile": profile_b}, headers=headers)
        assert third.status_code == 200, third.text
        assert third.json()["skipped"] >= 1
        latest_b2 = scores.latest_for_entity(institution.id)
        assert latest_b2 is not None and latest_b2.result is not None
        assert latest_b2.result["profile_hash"] == _profile_hash(profile_b)
    finally:
        _clear_override()


def test_rankings_living_preference_selects_cost_scenario(pg_database) -> None:
    suffix = _suffix()
    institution = _institution(pg_database, f"Living Institute {suffix}")
    programme = _programme(pg_database, institution.id, f"Living MLT {suffix}")
    costs = CostItemsRepo(pg_database)
    for category, amount in (("tuition", 100000), ("hostel", 60000), ("mess", 40000)):
        costs.create(
            CostItemCreate(
                programme_id=programme.id,
                category=category,
                label=category,
                amount=amount,
                currency="INR",
                period="per_year",
            )
        )
    _db_override(pg_database)
    try:
        independent = client.post(
            "/api/rankings",
            json={"profile": {"living_preference": ["independent"]}, "limit": 1000},
        )
        assert independent.status_code == 200, independent.text
        row = next(r for r in independent.json()["items"] if r["programme"]["id"] == programme.id)
        assert row["cost"] is not None
        assert row["cost"]["living"] == "independent"

        hostel = client.post("/api/rankings", json={"profile": {}, "limit": 1000})
        hrow = next(r for r in hostel.json()["items"] if r["programme"]["id"] == programme.id)
        assert hrow["cost"]["living"] == "hostel"
    finally:
        _clear_override()


def test_materialised_cost_item_method_matches_source_claim_and_detail(
    isolated_database,
) -> None:
    """Materialisation writes the source claim's method, and detail serves it.

    A derived fee claim must produce a cost row with method "derived"
    (not NULL, not a hardcoded "extracted"), and GET programme detail must
    return exactly the stored DB value. Own schema because claims are
    append-only (0038) and cannot be deleted for cleanup.
    """
    from fmd.ingest.cost_items import materialise_cost_items_from_database

    suffix = _suffix()
    institution = _institution(isolated_database, f"CostMethod Institute {suffix}")
    programme = _programme(isolated_database, institution.id, f"CostMethod MLT {suffix}")
    text = "Tuition fee: INR 85000 per year"
    extraction_id = _extraction(isolated_database, text)
    claim_id = _claim(
        isolated_database,
        extraction_id,
        institution.id,
        predicate="fee.tuition",
        value=85000,
        status="supported",
        method="derived",
        unit="INR",
        qualifier={"period": "per_year"},
        text=text,
    )
    assert ClaimsRepo(isolated_database).get(claim_id).method == "derived"

    result = materialise_cost_items_from_database(isolated_database)
    assert result.written >= 1
    rows = CostItemsRepo(isolated_database).list_for_programme(programme.id)
    assert len(rows) == 1
    assert rows[0].method == "derived"
    assert rows[0].source_claim_id == claim_id

    _db_override(isolated_database)
    try:
        detail = client.get(f"/api/programmes/{programme.id}")
        assert detail.status_code == 200, detail.text
        served = next(c for c in detail.json()["costs"] if c["id"] == rows[0].id)
        assert served["method"] == rows[0].method == "derived"
    finally:
        _clear_override()

    rerun = materialise_cost_items_from_database(isolated_database)
    assert rerun.written == 0
    assert CostItemsRepo(isolated_database).list_for_programme(programme.id)[0].method == "derived"


def test_food_topup_round_trip_and_stored_method_confidence(pg_database, registry) -> None:
    suffix = _suffix()
    institution = _institution(pg_database, f"Food Institute {suffix}")
    programme = _programme(pg_database, institution.id, f"Food MLT {suffix}")
    text = "food topup fee evidence"
    extraction_id = _extraction(pg_database, text)
    claim_id = _claim(
        pg_database,
        extraction_id,
        institution.id,
        predicate="fee.food_topup",
        value=2500,
        status="supported",
        text=text,
    )
    costs = CostItemsRepo(pg_database)
    # Every registry category round-trips through the repo (CR-06/CR-56).
    created = {}
    for category in registry.cost_rules.cost_categories:
        created[category] = costs.create(
            CostItemCreate(
                programme_id=programme.id,
                category=category,
                label=f"{category} {suffix}",
                amount=1000,
                currency="INR",
                period="per_month",
                source_claim_id=claim_id,
                confidence=0.42,
                method="derived",
            )
        )
    read_back = {item.category for item in costs.list_for_programme(programme.id)}
    assert set(registry.cost_rules.cost_categories) <= read_back

    _db_override(pg_database)
    try:
        detail = client.get(f"/api/programmes/{programme.id}")
        assert detail.status_code == 200
        food = next(c for c in detail.json()["costs"] if c["category"] == "food_topup")
        assert food["method"] == "derived"
        assert food["confidence"] == 0.42
    finally:
        _clear_override()
