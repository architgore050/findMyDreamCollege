"""Host memory probes: how much this process can still allocate, honestly.

The GPU has its own probe (:mod:`fmd.obs.metrics`); this module answers the
same question for host RAM so a converter can refuse a document that cannot
fit instead of being OOM-killed half-way (which loses the whole run, not just
the document). Pure reads of ``/proc`` and the cgroup files - no subprocess,
no psutil dependency.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

#: cgroup (limit, usage) file pairs: v2 first, then v1.
_CGROUP_PAIRS = (
    ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
    ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
)

#: A cgroup "limit" at/above this is the kernel's unlimited sentinel (2**63-ish).
_UNLIMITED = 1 << 60


def meminfo_available_mib(path: str | Path = "/proc/meminfo") -> float | None:
    """``MemAvailable`` (MiB) from ``/proc/meminfo``, or ``None`` when absent.

    ``None`` is honest UNKNOWN (non-Linux host, unreadable procfs): callers
    must decide what an unmeasurable host means, never assume "plenty".
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return float(parts[1]) / 1024.0  # kB -> MiB
                except ValueError:
                    return None
    return None


def cgroup_available_mib(pairs: tuple[tuple[str, str], ...] = _CGROUP_PAIRS) -> float | None:
    """Headroom under the tightest cgroup memory limit (MiB), or ``None``.

    A container's limit is the real ceiling even when the host has more free
    memory, so a document that fits the host can still OOM the container.
    """
    available: list[float] = []
    for limit_path, usage_path in pairs:
        try:
            raw_limit = Path(limit_path).read_text(encoding="utf-8").strip()
            usage = int(Path(usage_path).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if not raw_limit or raw_limit == "max":
            continue
        try:
            limit = int(raw_limit)
        except ValueError:
            continue
        if limit >= _UNLIMITED:
            continue
        available.append(max(0.0, (limit - usage) / (1024 * 1024)))
    return min(available) if available else None


def cgroup_path_for_pid(pid: int, proc_root: str | Path = "/proc") -> str | None:
    """The unified (v2) cgroup path for ``pid``, or ``None`` when unreadable.

    Reads ``/proc/<pid>/cgroup``'s ``0::`` line. A dead pid or a host without
    procfs is UNKNOWN (``None``), never an invented path.
    """
    try:
        text = Path(proc_root, str(pid), "cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            return parts[2].strip() or "/"
    return None


def read_cgroup_peak_mib(cgroup_dir: str | Path) -> float | None:
    """``memory.peak`` (v2) or ``memory.max_usage_in_bytes`` (v1) in MiB, or None."""
    base = Path(cgroup_dir)
    for name in ("memory.peak", "memory.max_usage_in_bytes"):
        try:
            raw = (base / name).read_text(encoding="utf-8").strip()
            return int(raw) / (1024 * 1024)
        except (OSError, ValueError):
            continue
    return None


def cgroup_memory_peak_mib(
    pid: int | None = None,
    proc_root: str | Path = "/proc",
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> float | None:
    """Peak memory (MiB) of ``pid``'s cgroup, or ``None`` when unmeasurable."""
    if pid is None:
        return read_cgroup_peak_mib(cgroup_root)
    path = cgroup_path_for_pid(pid, proc_root)
    if path is None:
        return None
    return read_cgroup_peak_mib(Path(cgroup_root) / path.lstrip("/"))


def descendant_rss_mib(root_pid: int, proc_root: str | Path = "/proc") -> float | None:
    """RSS sum (MiB) of ``root_pid`` and every descendant, from procfs.

    The stage pid alone understates a stage that spawns grandchildren
    (a browser MCP server, a converter worker): the tree sum is what the
    host actually paid. ``None`` (UNKNOWN) when the root pid is absent from
    procfs — never a fabricated 0.
    """
    root = Path(proc_root)
    parents: dict[int, int] = {}
    rss_kb: dict[int, float] = {}
    try:
        entries = list(root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            tail = stat.rsplit(")", 1)[-1].split()
            parents[pid] = int(tail[1])
        except (OSError, IndexError, ValueError):
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                fields = line.split()
                if len(fields) >= 2:
                    with contextlib.suppress(ValueError):
                        rss_kb[pid] = float(fields[1])
                break
    if root_pid not in parents or root_pid not in rss_kb:
        return None
    children: dict[int, list[int]] = {}
    for pid, ppid in parents.items():
        children.setdefault(ppid, []).append(pid)
    total_kb = 0.0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total_kb += rss_kb.get(pid, 0.0)
        stack.extend(children.get(pid, ()))
    return total_kb / 1024.0


def tree_memory_peak_mib(
    pid: int,
    proc_root: str | Path = "/proc",
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> tuple[float | None, str | None, str | None]:
    """``(value_mib, source, cgroup_path)`` for a pid's whole process tree.

    The cgroup peak wins when the pid's cgroup exposes one (it is a kernel
    peak, not a sampled guess); otherwise the recursive descendant RSS sum
    is the honest fallback. Both absent is ``(None, None, path|None)`` —
    UNKNOWN, never 0. The source/path labels ride along so a reader can
    tell a unit-cgroup peak from a sampled tree sum.
    """
    path = cgroup_path_for_pid(pid, proc_root)
    if path is not None:
        peak = read_cgroup_peak_mib(Path(cgroup_root) / path.lstrip("/"))
        if peak is not None:
            return peak, "cgroup_memory.peak", path
    descendant = descendant_rss_mib(pid, proc_root)
    if descendant is not None:
        return descendant, "descendant_rss", path
    return None, None, path


def available_memory_mib() -> float | None:
    """The tightest honest estimate of allocatable host memory (MiB).

    The minimum of ``MemAvailable`` and every readable cgroup headroom; a
    single source still answers when the other is unavailable, and ``None``
    means nothing could be measured.
    """
    values = [
        value for value in (meminfo_available_mib(), cgroup_available_mib()) if value is not None
    ]
    return min(values) if values else None


__all__ = [
    "available_memory_mib",
    "cgroup_available_mib",
    "cgroup_memory_peak_mib",
    "cgroup_path_for_pid",
    "descendant_rss_mib",
    "meminfo_available_mib",
    "read_cgroup_peak_mib",
    "tree_memory_peak_mib",
]
