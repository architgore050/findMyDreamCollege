"""Host memory probes: how much this process can still allocate, honestly.

The GPU has its own probe (:mod:`fmd.obs.metrics`); this module answers the
same question for host RAM so a converter can refuse a document that cannot
fit instead of being OOM-killed half-way (which loses the whole run, not just
the document). Pure reads of ``/proc`` and the cgroup files - no subprocess,
no psutil dependency.
"""

from __future__ import annotations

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
    "meminfo_available_mib",
]
