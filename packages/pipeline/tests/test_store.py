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
