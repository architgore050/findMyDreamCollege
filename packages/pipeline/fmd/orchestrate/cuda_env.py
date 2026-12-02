"""Make the venv's cuDNN visible to ONNX Runtime's CUDA provider.

PyTorch's CUDA wheels install cuDNN as ``nvidia/cudnn/lib/libcudnn.so.9`` and
rely on their own loader wiring. ONNX Runtime's CUDA provider instead
``dlopen("libcudnn.so")`` lazily, at the first ``Conv`` node, and only searches
the dynamic loader path. On a host where cuDNN comes from the pip wheel (no
system cuDNN, no ``ld.so.conf`` entry) that lookup fails:

    cuDNN is unavailable or disabled for CUDA Execution Provider:
    dlopen failed for libcudnn.so: cannot open shared object file

The provider is listed and a session can be *created* (so a provider check is
not enough); the failure only appears when inference runs. Invariant 11 forbids
papering over this with a CPU fallback, so the acquisition child is launched
with an ``LD_LIBRARY_PATH`` that contains a directory with the unversioned
symlink.

This is deliberately narrow: only the cuDNN directory is added. The CUDA
runtime/cuBLAS/cuRAND libraries are already resolvable through the system
loader path (``/usr/local/cuda`` or the container base image).
"""

from __future__ import annotations

import sysconfig
from collections.abc import Mapping
from pathlib import Path

__all__ = ["cuda_library_path_prefix", "ensure_cudnn_symlink", "with_cuda_library_path"]


def _cudnn_library_dir() -> Path | None:
    """Return the pip cuDNN ``lib`` directory for the running interpreter."""
    candidate = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cudnn" / "lib"
    return candidate if candidate.is_dir() else None


def ensure_cudnn_symlink(directory: Path) -> Path | None:
    """Create ``libcudnn.so -> libcudnn.so.N`` inside *directory* if needed.

    Returns the symlink path, or ``None`` when there is no versioned library to
    point at (e.g. a container base image already provides system cuDNN).
    """
    link = directory / "libcudnn.so"
    if link.exists():
        return link

    versioned = [p for p in directory.glob("libcudnn.so.*") if p.name != "libcudnn.so"]
    if not versioned:
        return None

    def _version(path: Path) -> tuple[int, ...]:
        parts = path.name.split(".")[2:]
        return tuple(int(part) for part in parts if part.isdigit())

    target = max(versioned, key=_version)
    try:
        link.symlink_to(target.name)
    except OSError:
        return None
    return link


def cuda_library_path_prefix() -> str | None:
    """Ensure the unversioned cuDNN symlink exists and return its directory.

    ``None`` means the pip cuDNN directory does not exist for this interpreter;
    the caller leaves ``LD_LIBRARY_PATH`` untouched.
    """
    directory = _cudnn_library_dir()
    if directory is None:
        return None
    if ensure_cudnn_symlink(directory) is None:
        return None
    return str(directory)


def with_cuda_library_path(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of *env* with the cuDNN directory prepended to the loader path."""
    out = dict(env)
    prefix = cuda_library_path_prefix()
    if prefix is None:
        return out
    current = [part for part in out.get("LD_LIBRARY_PATH", "").split(":") if part]
    if prefix not in current:
        current.insert(0, prefix)
    out["LD_LIBRARY_PATH"] = ":".join(current)
    return out
