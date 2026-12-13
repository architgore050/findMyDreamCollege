"""Repo-root resolution is layout-independent: no ``parents[N]`` assumptions.

``find_repo_root`` walks up from the source file (or any start path) to the
nearest ``.git``/``pyproject.toml`` ancestor, honours ``FMD_REPO_ROOT``, and
raises a named error instead of returning a wrong path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fmd.paths import PathResolutionError, find_repo_root


def _source(root: Path, depth: tuple[str, ...]) -> Path:
    """Create ``root/depth.../golden.py`` and return the file path."""
    directory = root.joinpath(*depth)
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "golden.py"
    source.write_text("", encoding="utf-8")
    return source


def _mark(root: Path, marker: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / marker).write_text("", encoding="utf-8")
    return root


def test_shallow_layout_finds_the_pyproject_root(tmp_path: Path) -> None:
    root = _mark(tmp_path / "repo", "pyproject.toml")
    source = _source(root, ("fmd", "eval"))

    assert find_repo_root(source, env={}) == root


def test_deep_layout_prefers_git_over_a_nearer_package_pyproject(tmp_path: Path) -> None:
    root = _mark(tmp_path / "repo", ".git")
    package = _mark(root / "packages" / "pipeline", "pyproject.toml")
    source = _source(package, ("fmd", "eval"))

    # The package pyproject is nearer, but the repository root is what callers need.
    assert find_repo_root(source, env={}) == root


def test_start_directory_is_searched_itself(tmp_path: Path) -> None:
    root = _mark(tmp_path / "repo", "pyproject.toml")
    nested = root / "a" / "b"
    nested.mkdir(parents=True)

    assert find_repo_root(nested, env={}) == root


def test_env_override_wins_without_any_marker(tmp_path: Path) -> None:
    override = tmp_path / "mounted-root"
    override.mkdir()
    source = _source(tmp_path / "app", ("fmd", "eval"))

    assert find_repo_root(source, env={"FMD_REPO_ROOT": str(override)}) == override


def test_env_override_must_be_a_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(PathResolutionError, match="FMD_REPO_ROOT"):
        find_repo_root(tmp_path, env={"FMD_REPO_ROOT": str(missing)})


def test_no_root_names_the_searched_start_and_the_override(tmp_path: Path) -> None:
    start = tmp_path / "isolated" / "fmd" / "eval"
    start.mkdir(parents=True)

    with pytest.raises(PathResolutionError) as excinfo:
        find_repo_root(start, env={})

    message = str(excinfo.value)
    assert str(start) in message
    assert "FMD_REPO_ROOT" in message


def test_this_checkout_resolves_to_the_repository_root() -> None:
    root = find_repo_root(env={})

    assert (root / "config" / "countries.yaml").is_file()
    assert (root / "packages" / "pipeline" / "fmd" / "paths.py").is_file()
