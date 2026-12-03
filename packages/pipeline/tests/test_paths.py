from __future__ import annotations

from pathlib import Path

from fmd.paths import resolve_snapshot_dir


def test_explicit_argument_wins(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(tmp_path / "from-env"))
    explicit = tmp_path / "explicit"
    assert resolve_snapshot_dir(explicit) == explicit.resolve()


def test_env_override_is_used(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "configured"
    monkeypatch.setenv("FMD_SNAPSHOT_DIR", str(target))
    assert resolve_snapshot_dir() == target.resolve()


def test_default_is_home_derived_not_hardcoded_data(monkeypatch) -> None:
    # No explicit arg and no env: the fallback must be HOME-derived (an
    # environment fact), never a hardcoded /data path that may be unwritable.
    monkeypatch.delenv("FMD_SNAPSHOT_DIR", raising=False)
    # Isolate the final fallback from any repo-local ``snapshots/`` directory.
    monkeypatch.setattr("fmd.paths._walk_up", lambda _start, _relative: None)
    resolved = resolve_snapshot_dir()
    assert resolved == Path.home() / "fmd-snap2"
    assert not str(resolved).startswith("/data/")
