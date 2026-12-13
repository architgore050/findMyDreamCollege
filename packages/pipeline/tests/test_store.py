from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from fmd.store import (
    SnapshotCorrupt,
    SnapshotDirNotWritable,
    SnapshotNotFound,
    SnapshotStore,
    resolve_snapshot_path,
)


def test_put_get_roundtrip_and_layout(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    data = b"<html>MLT programme</html>"
    digest = store.put(data)

    assert digest == hashlib.sha256(data).hexdigest()
    assert store.get(digest) == data
    assert store.verify(digest) is True

    expected = tmp_path / "objects" / digest[:2] / digest
    assert store.path_for(digest) == expected
    assert expected.is_file()


def test_put_is_idempotent_and_content_addressed(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    first = store.put(b"same bytes")
    second = store.put(b"same bytes")
    assert first == second
    assert len([p for p in (tmp_path / "objects").rglob("*") if p.is_file()]) == 1

    other = store.put(b"different bytes")
    assert other != first
    assert store.get(other) == b"different bytes"


def test_missing_snapshot_raises(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    missing = "0" * 64
    with pytest.raises(SnapshotNotFound):
        store.get(missing)
    assert store.verify(missing) is False
    assert store.exists(missing) is False


def test_corruption_is_detected(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    digest = store.put(b"evidence")
    store.path_for(digest).write_bytes(b"tampered")
    assert store.verify(digest) is False
    with pytest.raises(SnapshotCorrupt):
        store.get(digest)
    with pytest.raises(SnapshotCorrupt):
        store.put(b"evidence")


def test_path_for_rejects_non_sha256(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd")


def test_unreadable_object_is_an_error_not_a_false_verdict(tmp_path: Path, monkeypatch) -> None:
    """An I/O error while verifying must not read as "corrupt" (or overwrite)."""
    from fmd.store import SnapshotStoreError

    store = SnapshotStore(tmp_path)
    digest = store.put(b"evidence")
    target = store.path_for(digest)
    real_open = Path.open

    def failing_open(self, *args, **kwargs):
        if self == target:
            raise OSError("input/output error")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(SnapshotStoreError) as excinfo:
        store.verify(digest)
    assert isinstance(excinfo.value.__cause__, OSError)
    assert "input/output error" in str(excinfo.value)


def test_directory_fsync_failure_is_recorded_not_swallowed(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    import fmd.store.snapshot_store as snapshot_store_module

    store = SnapshotStore(tmp_path)
    real_open = snapshot_store_module.os.open
    shard = store.objects / hashlib.sha256(b"durable evidence").hexdigest()[:2]

    def failing_open(path, flags, *args, **kwargs):
        if Path(path) == shard:
            raise OSError("fsync directory unavailable")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(snapshot_store_module.os, "open", failing_open)
    with caplog.at_level("WARNING"):
        digest = store.put(b"durable evidence")
    assert store.get(digest) == b"durable evidence"
    assert any("fsync" in record.message for record in caplog.records)


def test_legacy_absolute_bytes_path_is_rerooted(tmp_path: Path) -> None:
    """A /data/... row from another host resolves under the configured root."""
    store = SnapshotStore(tmp_path)
    digest = store.put(b"legacy evidence")
    legacy = f"/data/snapshots/objects/{digest[:2]}/{digest}"

    assert resolve_snapshot_path(legacy, root=tmp_path) == store.path_for(digest)
    assert store.resolve_path(legacy, digest) == store.path_for(digest)


def test_existing_absolute_bytes_path_is_used_as_stored(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    digest = store.put(b"evidence")
    existing = store.path_for(digest)

    assert resolve_snapshot_path(existing, root=tmp_path / "other-root") == existing


def test_relative_bytes_path_resolves_under_the_root(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    digest = store.put(b"relative evidence")

    resolved = resolve_snapshot_path(f"objects/{digest[:2]}/{digest}", root=tmp_path)

    assert resolved == store.path_for(digest)


def test_legacy_path_without_objects_tail_uses_the_row_sha256(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    digest = store.put(b"sha evidence")
    legacy = f"/data/snapshots/blobs/{digest}"

    assert resolve_snapshot_path(legacy, root=tmp_path, sha256=digest) == store.path_for(digest)


def test_unresolvable_legacy_path_returns_the_rerooted_candidate(tmp_path: Path) -> None:
    missing = "a" * 64
    legacy = f"/data/snapshots/objects/aa/{missing}"

    resolved = resolve_snapshot_path(legacy, root=tmp_path)

    assert resolved == tmp_path / "objects" / "aa" / missing
    assert not resolved.exists()


def test_unwritable_root_fails_fast_with_legible_error(tmp_path: Path) -> None:
    # A regular file where the snapshot root should be makes mkdir fail with
    # NotADirectoryError regardless of the user (works even as root in CI).
    blocker = tmp_path / "not-a-dir"
    blocker.write_bytes(b"x")
    root = blocker / "snapshots"

    with pytest.raises(SnapshotDirNotWritable) as excinfo:
        SnapshotStore(root)

    message = str(excinfo.value)
    assert "snapshot_dir_not_writable" in message
    assert str(root.resolve()) in message
    # The original OSError is chained, not swallowed.
    assert isinstance(excinfo.value.__cause__, OSError)


def test_writable_nested_root_is_created(tmp_path: Path) -> None:
    root = tmp_path / "deeply" / "nested" / "snapshots"
    store = SnapshotStore(root)
    assert store.objects.is_dir()
    assert store.put(b"evidence") == hashlib.sha256(b"evidence").hexdigest()


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
def test_permission_denied_root_is_reported(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o500)
    try:
        with pytest.raises(SnapshotDirNotWritable) as excinfo:
            SnapshotStore(locked / "snapshots")
        assert "snapshot_dir_not_writable" in str(excinfo.value)
    finally:
        os.chmod(locked, 0o700)
