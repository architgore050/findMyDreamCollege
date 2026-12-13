"""Path and environment resolution shared by the CLI, API and tests.

The package runs in three layouts:

* repository checkout: ``packages/pipeline/fmd`` with ``config/`` and
  ``db/migrations`` two levels up;
* Docker image: ``/app/fmd`` with ``/config`` and ``/db/migrations``;
* tests: explicit paths injected by fixtures.

Resolution order is always: explicit argument -> ``FMD_*`` environment
variable -> nearby repository layout -> container default. Nothing about a
country, source or user lives here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

#: Markers that identify a repository root, in priority order. ``.git`` first:
#: in a checkout ``packages/pipeline/pyproject.toml`` is nearer than the root,
#: and callers need the repository root, not the package root.
REPO_ROOT_MARKERS: tuple[str, ...] = (".git", "pyproject.toml")

#: Explicit override for layouts where neither marker exists above the source
#: (containers, installed wheels, mounted data directories).
REPO_ROOT_ENV = "FMD_REPO_ROOT"


class PathResolutionError(RuntimeError):
    """Raised when a required directory cannot be located."""


def find_repo_root(
    start: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Locate the repository root without assuming a fixed source depth.

    ``Path(__file__).resolve().parents[N]`` breaks as soon as the package is
    copied somewhere shallower or deeper than the checkout (the Docker image
    puts it at ``/app``), so every repo-relative path goes through here.

    Resolution order:

    1. ``FMD_REPO_ROOT`` when set (must be an existing directory);
    2. the nearest ancestor of ``start`` (default: this file) holding ``.git``;
    3. the nearest ancestor holding ``pyproject.toml``.

    There is no fallback path: if nothing matches, :class:`PathResolutionError`
    names the searched start and the override variable.
    """
    environment = os.environ if env is None else env
    override = environment.get(REPO_ROOT_ENV, "").strip()
    if override:
        root = Path(override).expanduser()
        if not root.is_dir():
            raise PathResolutionError(f"{REPO_ROOT_ENV} points at {root}, which is not a directory")
        return root.resolve()

    origin = Path(start) if start is not None else Path(__file__)
    origin = origin.expanduser().resolve()
    search_start = origin if origin.is_dir() else origin.parent
    ancestors = (search_start, *search_start.parents)
    for marker in REPO_ROOT_MARKERS:
        for candidate in ancestors:
            if (candidate / marker).exists():
                return candidate
    raise PathResolutionError(
        f"could not find the repository root from {search_start}: no directory "
        f"upward contains .git or pyproject.toml. Set {REPO_ROOT_ENV} to the "
        "repository root."
    )


def _walk_up(start: Path, relative: str) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / relative).exists():
            return candidate / relative
    return None


def resolve_config_dir(explicit: str | Path | None = None) -> Path:
    """Locate ``config/`` containing ``countries.yaml``."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env = os.environ.get("FMD_CONFIG_DIR")
    if env:
        candidates.append(Path(env))
    found = _walk_up(Path(__file__).resolve(), "config/countries.yaml")
    if found is not None:
        candidates.append(found.parent)
    candidates.append(Path("/config"))

    for candidate in candidates:
        if (candidate / "countries.yaml").is_file():
            return candidate.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise PathResolutionError(
        "could not find the config registry (countries.yaml). "
        f"Searched: {searched}. Set FMD_CONFIG_DIR to the directory containing "
        "countries.yaml, sources.yaml, weights.yaml, models.yaml, exams.yaml and "
        "cost_rules.yaml."
    )


def resolve_migrations_dir(explicit: str | Path | None = None) -> Path:
    """Locate ``db/migrations`` containing numbered ``*.sql`` files."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env = os.environ.get("FMD_MIGRATIONS_DIR")
    if env:
        candidates.append(Path(env))
    found = _walk_up(Path(__file__).resolve(), "db/migrations")
    if found is not None:
        candidates.append(found)
    candidates.append(Path("/db/migrations"))

    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise PathResolutionError(
        "could not find database migrations. "
        f"Searched: {searched}. Set FMD_MIGRATIONS_DIR to the directory containing "
        "numbered *.sql migrations."
    )


def resolve_snapshot_dir(explicit: str | Path | None = None) -> Path:
    """Locate the content-addressed snapshot root.

    Unlike config/migrations this directory may not exist yet; callers create it.
    The last-resort default is derived from ``HOME`` (an environment fact, never
    a hardcoded user path); containers set ``FMD_SNAPSHOT_DIR`` explicitly.
    """
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("FMD_SNAPSHOT_DIR")
    if env:
        return Path(env).expanduser().resolve()
    found = _walk_up(Path(__file__).resolve(), "snapshots")
    if found is not None:
        return found.resolve()
    return Path.home() / "fmd-snap2"
