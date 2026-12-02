"""cuDNN loader-path preparation for the acquisition child.

These run offline: a tmp directory stands in for the pip ``nvidia/cudnn/lib``
directory, so the tests pin the symlink and ``LD_LIBRARY_PATH`` behaviour
without touching the real venv or a GPU.
"""

from __future__ import annotations

from pathlib import Path

from fmd.orchestrate import cuda_env
from fmd.orchestrate.cuda_env import ensure_cudnn_symlink, with_cuda_library_path


def test_ensure_cudnn_symlink_points_at_versioned_library(tmp_path: Path) -> None:
    (tmp_path / "libcudnn.so.9").write_bytes(b"")

    link = ensure_cudnn_symlink(tmp_path)

    assert link is not None
    assert link.is_symlink()
    assert link.readlink().name == "libcudnn.so.9"


def test_ensure_cudnn_symlink_is_idempotent(tmp_path: Path) -> None:
    (tmp_path / "libcudnn.so.9").write_bytes(b"")
    first = ensure_cudnn_symlink(tmp_path)
    second = ensure_cudnn_symlink(tmp_path)

    assert first == second


def test_ensure_cudnn_symlink_without_versioned_library(tmp_path: Path) -> None:
    assert ensure_cudnn_symlink(tmp_path) is None


def test_with_cuda_library_path_prepends_once(monkeypatch) -> None:
    monkeypatch.setattr(cuda_env, "cuda_library_path_prefix", lambda: "/venv/cudnn/lib")

    out = with_cuda_library_path({"LD_LIBRARY_PATH": "/a:/b", "KEEP": "1"})

    assert out["LD_LIBRARY_PATH"] == "/venv/cudnn/lib:/a:/b"
    assert out["KEEP"] == "1"

    again = with_cuda_library_path(out)
    assert again["LD_LIBRARY_PATH"] == "/venv/cudnn/lib:/a:/b"


def test_with_cuda_library_path_without_prefix_is_a_copy(monkeypatch) -> None:
    monkeypatch.setattr(cuda_env, "cuda_library_path_prefix", lambda: None)
    original = {"LD_LIBRARY_PATH": "/a"}

    out = with_cuda_library_path(original)

    assert out == original
    assert out is not original
