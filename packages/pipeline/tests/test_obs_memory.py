"""Host memory probes (/proc + cgroup) - pure file reads, no GPU, no network."""

from __future__ import annotations

import pytest

from fmd.obs import memory


def test_meminfo_available_is_parsed_in_mib(tmp_path) -> None:
    path = tmp_path / "meminfo"
    path.write_text("MemTotal: 16384000 kB\nMemAvailable: 4096000 kB\n")
    assert memory.meminfo_available_mib(path) == pytest.approx(4000.0)


def test_meminfo_missing_or_malformed_is_unknown(tmp_path) -> None:
    assert memory.meminfo_available_mib(tmp_path / "absent") is None
    path = tmp_path / "meminfo"
    path.write_text("MemTotal: 16384000 kB\n")
    assert memory.meminfo_available_mib(path) is None  # no MemAvailable: UNKNOWN


def test_cgroup_headroom_is_limit_minus_usage(tmp_path) -> None:
    limit = tmp_path / "memory.max"
    usage = tmp_path / "memory.current"
    limit.write_text(str(10 * 1024 * 1024) + "\n")
    usage.write_text(str(4 * 1024 * 1024) + "\n")
    assert memory.cgroup_available_mib(((str(limit), str(usage)),)) == pytest.approx(6.0)


def test_cgroup_unlimited_sentinel_is_not_a_limit(tmp_path) -> None:
    limit = tmp_path / "memory.max"
    usage = tmp_path / "memory.current"
    limit.write_text("max\n")
    usage.write_text("1024\n")
    assert memory.cgroup_available_mib(((str(limit), str(usage)),)) is None
    limit.write_text(str(1 << 62) + "\n")
    assert memory.cgroup_available_mib(((str(limit), str(usage)),)) is None


def test_available_memory_takes_the_tightest_source(monkeypatch) -> None:
    """A container limit binds even when the host has more free memory."""
    monkeypatch.setattr(memory, "meminfo_available_mib", lambda: 8000.0)
    monkeypatch.setattr(memory, "cgroup_available_mib", lambda: 1500.0)
    assert memory.available_memory_mib() == 1500.0
    monkeypatch.setattr(memory, "cgroup_available_mib", lambda: None)
    assert memory.available_memory_mib() == 8000.0
    monkeypatch.setattr(memory, "meminfo_available_mib", lambda: None)
    assert memory.available_memory_mib() is None  # nothing measurable
