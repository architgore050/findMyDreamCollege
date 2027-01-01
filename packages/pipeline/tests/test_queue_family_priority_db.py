"""Shared acquire/extract queue priority is registry-driven (plan.yaml).

Reproduction: e2e-small-fresh/analysis2.md (fmd_e2e_verify2027, 2 cycles x
crawl200, --limit 10 per stage). With `ORDER BY s.id`, the 27 oldest linked
snapshots (21 exam_notification, 5 accreditation, 1 placement_report) consumed
all 20 acquire + 20 extract slots while 69 curriculum + 2 seat_matrix snapshots
at higher ids were never acquired, yielding 0 curriculum.programme_name claims
and 1249 no_programme_name_claim rejections (programmes=0, real_work FAILED).
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
import yaml

from fmd.config import ConfigError, get_registry, load_registry, reset_registry_cache
from fmd.db import Database, run_migrations
from fmd.db.repositories import (
    DocumentsRepo,
    DocumentUpsert,
    EntitiesRepo,
    EntityCreate,
    ExtractionCreate,
    ExtractionsRepo,
    SnapshotCreate,
    SnapshotsRepo,
)


@pytest.fixture
def isolated_database(pg_url: str):
    """Own migrated schema; never touches the shared/e2e databases."""
    schema = "test_qfp_" + uuid.uuid4().hex[:10]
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


def _linked_queue(database: Any, counts: list[tuple[str, int]]) -> dict[str, list[int]]:
    """Insert linked snapshots in the given family order (oldest id first)."""
    suffix = uuid.uuid4().hex[:8]
    entity = EntitiesRepo(database).create(
        EntityCreate(kind="institution", canonical_name=f"Queue {suffix}", country="IN")
    )
    documents = DocumentsRepo(database)
    snapshots = SnapshotsRepo(database)
    ids: dict[str, list[int]] = {}
    ordinal = 0
    for family, count in counts:
        ids[family] = []
        for _ in range(count):
            ordinal += 1
            doc = documents.upsert(
                DocumentUpsert(
                    url=f"https://qfp-{suffix}.ac.in/{family}-{ordinal}.pdf",
                    domain=f"qfp-{suffix}.ac.in",
                    role="evidence",
                    extraction_family=family,
                    entity_id=entity.id,
                    plan_state="linked",
                )
            )
            snapshot = snapshots.create(
                SnapshotCreate(
                    document_id=doc.id,
                    sha256=f"{ordinal:064x}",
                    bytes_path=f"objects/qfp-{ordinal}",
                )
            )
            ids[family].append(snapshot.id)
    return ids


def test_compiled_registry_declares_priority_order() -> None:
    """The strict loader exposes the exact priority that fixes the incident."""
    assert get_registry().plan.extraction_queue_family_priority == [
        "curriculum",
        "seat_matrix",
        "fee_structure",
        "accreditation",
        "placement_report",
        "exam_notification",
    ]


def test_extract_queue_prioritises_curriculum_over_older_exam_notification(
    isolated_database: Any,
) -> None:
    """FAILS on `ORDER BY s.id`: oldest exam_notification used to win."""
    ids = _linked_queue(
        isolated_database,
        [
            ("exam_notification", 4),
            ("accreditation", 2),
            ("curriculum", 3),
            ("seat_matrix", 2),
            ("fee_structure", 1),
            ("placement_report", 1),
            ("cost_of_living", 1),  # unlisted family sorts last
        ],
    )
    snapshots = SnapshotsRepo(isolated_database)
    ordered = [row.id for row in snapshots.list_extractable(None, limit=50)]
    first_of = {family: snap_ids[0] for family, snap_ids in ids.items()}
    assert first_of["exam_notification"] < first_of["curriculum"]

    assert ordered == (
        ids["curriculum"]
        + ids["seat_matrix"]
        + ids["fee_structure"]
        + ids["accreditation"]
        + ids["placement_report"]
        + ids["exam_notification"]
        + ids["cost_of_living"]
    )
    assert snapshots.list_extractable(None, limit=1)[0].id == ids["curriculum"][0]


def test_limit10_on_mixed_linked_queue_takes_programme_families_first(
    isolated_database: Any,
) -> None:
    """The exact incident shape: 12 old exam_notification before 6+4 new curriculum/seat."""
    ids = _linked_queue(
        isolated_database,
        [("exam_notification", 12), ("curriculum", 6), ("seat_matrix", 4)],
    )
    selected = [row.id for row in SnapshotsRepo(isolated_database).list_extractable(None, 10)]
    assert selected == ids["curriculum"] + ids["seat_matrix"]
    assert not set(selected) & set(ids["exam_notification"])


def test_list_without_extraction_shares_the_same_priority(isolated_database: Any) -> None:
    """The `--force` / planner queue is ordered by the same registry reader."""
    ids = _linked_queue(
        isolated_database,
        [("exam_notification", 3), ("curriculum", 3)],
    )
    ordered = [row.id for row in SnapshotsRepo(isolated_database).list_without_extraction(None, 50)]
    assert ordered == ids["curriculum"] + ids["exam_notification"]


def test_prefer_unprocessed_still_outweighs_family_rank(isolated_database: Any) -> None:
    """`--force` keeps never-extracted snapshots ahead of family priority."""
    ids = _linked_queue(
        isolated_database,
        [("exam_notification", 2), ("curriculum", 2)],
    )
    ExtractionsRepo(isolated_database).create(
        ExtractionCreate(
            snapshot_id=ids["curriculum"][0],
            tool="extract",
            tool_version="1.0.0",
            text="curriculum text",
        )
    )
    snapshots = SnapshotsRepo(isolated_database)
    done_filtered = [row.id for row in snapshots.list_extractable("1.0.0", 50)]
    assert done_filtered == [
        ids["curriculum"][1],
        ids["exam_notification"][0],
        ids["exam_notification"][1],
    ]
    # `--force` selects through list_without_extraction: never-extracted first,
    # then family priority, then s.id (the already-extracted curriculum row last).
    forced = [
        row.id for row in snapshots.list_without_extraction(None, 50, prefer_unprocessed=True)
    ]
    assert forced == [
        ids["curriculum"][1],
        ids["exam_notification"][0],
        ids["exam_notification"][1],
        ids["curriculum"][0],
    ]


def test_priority_is_read_from_registry_config(
    isolated_database: Any,
    config_dir: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Honoured-key test: changing config/plan.yaml order changes selection."""
    ids = _linked_queue(
        isolated_database,
        [("curriculum", 2), ("exam_notification", 2)],
    )
    snapshots = SnapshotsRepo(isolated_database)
    assert snapshots.list_extractable(None, 1)[0].id == ids["curriculum"][0]

    path = config_dir / "plan.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["extraction_queue_family_priority"] = ["exam_notification", "curriculum"]
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("FMD_CONFIG_DIR", str(config_dir))
    reset_registry_cache()
    try:
        assert [row.id for row in snapshots.list_extractable(None, 50)] == (
            ids["exam_notification"] + ids["curriculum"]
        )
        assert snapshots.list_extractable(None, 1)[0].id == ids["exam_notification"][0]
        assert [row.id for row in snapshots.list_without_extraction(None, 50)] == (
            ids["exam_notification"] + ids["curriculum"]
        )
    finally:
        reset_registry_cache()


@pytest.mark.parametrize(
    "bad_priority",
    [
        [],
        ["curriculum", "curriculum"],
        ["curriculum'; DROP TABLE snapshots; --"],
        ["Curriculum"],
    ],
)
def test_strict_config_rejects_invalid_priority(config_dir: Any, bad_priority: list[str]) -> None:
    path = config_dir / "plan.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["extraction_queue_family_priority"] = bad_priority
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_registry(config_dir, env={})


def test_strict_config_rejects_unknown_priority_key(config_dir: Any) -> None:
    path = config_dir / "plan.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["typo_queue_priority"] = ["curriculum"]
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="Extra inputs are not permitted"):
        load_registry(config_dir, env={})
