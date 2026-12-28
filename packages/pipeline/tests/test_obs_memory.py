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


def _fake_proc_tree(tmp_path):
    """A stage pid (100) with a child (200) and grandchild (300), plus noise."""

    def proc(pid: int, ppid: int, rss_kb: int) -> None:
        directory = tmp_path / str(pid)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "stat").write_text(f"{pid} (stage) S {ppid} {ppid} 0\n")
        (directory / "status").write_text(f"Name:\tstage\nVmRSS:\t{rss_kb} kB\n")

    proc(100, 1, 102400)  # 100 MiB stage pid
    proc(200, 100, 204800)  # 200 MiB child
    proc(300, 200, 51200)  # 50 MiB grandchild
    proc(999, 1, 1024000)  # unrelated process: never counted
    (tmp_path / "100" / "cgroup").write_text("0::/unit.slice/fmd-stage.scope\n")
    return tmp_path


def test_descendant_rss_sums_only_the_stage_tree(tmp_path) -> None:
    proc_root = _fake_proc_tree(tmp_path)
    assert memory.descendant_rss_mib(100, proc_root) == pytest.approx(350.0)
    assert memory.cgroup_path_for_pid(100, proc_root) == "/unit.slice/fmd-stage.scope"


def test_tree_peak_prefers_cgroup_peak_and_labels_it(tmp_path) -> None:
    proc_root = _fake_proc_tree(tmp_path)
    cgroup_root = tmp_path / "cgroup"
    unit = cgroup_root / "unit.slice" / "fmd-stage.scope"
    unit.mkdir(parents=True)
    (unit / "memory.peak").write_text(str(500 * 1024 * 1024) + "\n")

    value, source, path = memory.tree_memory_peak_mib(100, proc_root, cgroup_root)

    assert value == pytest.approx(500.0)
    assert value >= 100.0  # tree peak >= the stage pid's own RSS (100 MiB)
    assert source == "cgroup_memory.peak"
    assert path == "/unit.slice/fmd-stage.scope"
    assert memory.cgroup_memory_peak_mib(100, proc_root, cgroup_root) == pytest.approx(500.0)


def test_tree_peak_falls_back_to_descendants_without_cgroup_file(tmp_path) -> None:
    proc_root = _fake_proc_tree(tmp_path)
    empty_cgroup = tmp_path / "no-cgroup-files"
    empty_cgroup.mkdir()

    value, source, _path = memory.tree_memory_peak_mib(100, proc_root, empty_cgroup)

    assert value == pytest.approx(350.0)
    assert source == "descendant_rss"


def test_tree_peak_absent_is_none_never_zero(tmp_path) -> None:
    assert memory.descendant_rss_mib(424242, tmp_path) is None
    value, source, path = memory.tree_memory_peak_mib(424242, tmp_path, tmp_path / "cg")
    assert value is None and source is None and path is None
    assert memory.cgroup_memory_peak_mib(424242, tmp_path, tmp_path / "cg") is None


def test_available_memory_takes_the_tightest_source(monkeypatch) -> None:
    """A container limit binds even when the host has more free memory."""
    monkeypatch.setattr(memory, "meminfo_available_mib", lambda: 8000.0)
    monkeypatch.setattr(memory, "cgroup_available_mib", lambda: 1500.0)
    assert memory.available_memory_mib() == 1500.0
    monkeypatch.setattr(memory, "cgroup_available_mib", lambda: None)
    assert memory.available_memory_mib() == 8000.0
    monkeypatch.setattr(memory, "meminfo_available_mib", lambda: None)
    assert memory.available_memory_mib() is None  # nothing measurable
