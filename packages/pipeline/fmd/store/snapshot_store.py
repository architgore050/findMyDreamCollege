"""Content-addressed snapshot store (brief §7).

Bytes are the evidence: a snapshot is addressed by the sha256 of the bytes that
were fetched. The database stores the hash and logical path; this module stores
and verifies the bytes. Writes are atomic (temp file + fsync + rename) and
idempotent. Sharding keeps directories small: ``objects/<first two hex>/<sha256>``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from pathlib import Path

LOGGER = logging.getLogger(__name__)

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
#: The content-addressed tail of a stored path: ``.../objects/<xx>/<sha256>``.
_OBJECTS_TAIL = re.compile(r"(?:^|/)objects/([0-9a-f]{2})/([0-9a-f]{64})$")
_CHUNK = 1024 * 1024


def resolve_snapshot_path(
    bytes_path: str | Path,
    *,
    root: str | Path,
    sha256: str | None = None,
) -> Path:
    """Resolve a stored ``snapshots.bytes_path`` against the snapshot root.

    Rows written by another deployment hold absolute paths
    (``/data/snapshots/objects/ab/<sha>``) that do not exist on this host. The
    store is content-addressed, so a missing path is re-rooted: the
    ``objects/<xx>/<digest>`` tail (or the row's ``sha256``) under ``root``.
    An existing stored path is used as-is. The row is never modified -- this
    is a read-time resolver only.
    """
    root_path = Path(root).expanduser()
    stored = Path(bytes_path).expanduser()
    candidates = [stored if stored.is_absolute() else root_path / stored]
    digest = sha256.lower() if sha256 and _HASH_RE.fullmatch(sha256.lower()) else None
    if digest is None:
        match = _OBJECTS_TAIL.search(stored.as_posix())
        if match:
            digest = match.group(2)
    if digest:
        candidates.append(root_path / "objects" / digest[:2] / digest)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


class SnapshotStoreError(RuntimeError):
    """Base class for store failures."""


class SnapshotNotFound(SnapshotStoreError):
    pass


class SnapshotCorrupt(SnapshotStoreError):
    pass


class SnapshotDirNotWritable(SnapshotStoreError):
    """The snapshot root is absent or cannot be written.

    A visible, legible config failure (invariant 11): the operator sees the
    exact path and the ``snapshot_dir_not_writable`` reason instead of a raw
    ``PermissionError`` from a deep ``mkdir``. Never a silent fallback to a
    different directory.
    """

    def __init__(self, root: Path, cause: OSError) -> None:
        self.root = root
        self.cause = cause
        super().__init__(f"snapshot_dir_not_writable: {root} ({cause})")


class SnapshotStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.objects = self.root / "objects"
        try:
            self.objects.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # Fail fast with a legible config error rather than leaking a raw
            # PermissionError/FileNotFoundError from mkdir (invariant 11).
            raise SnapshotDirNotWritable(self.root, exc) from exc

    @staticmethod
    def sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _validate(digest: str) -> str:
        normalised = digest.lower()
        if not _HASH_RE.fullmatch(normalised):
            raise ValueError(f"not a sha256 hex digest: {digest!r}")
        return normalised

    def path_for(self, sha256: str) -> Path:
        digest = self._validate(sha256)
        return self.objects / digest[:2] / digest

    def resolve_path(self, bytes_path: str | Path, sha256: str | None = None) -> Path:
        """Resolve a DB ``snapshots.bytes_path`` row against this store's root."""
        return resolve_snapshot_path(bytes_path, root=self.root, sha256=sha256)

    def put(self, data: bytes) -> str:
        digest = self.sha256(data)
        target = self.path_for(digest)
        if target.is_file():
            if self.verify(digest):
                return digest
            raise SnapshotCorrupt(
                f"existing object {digest} is corrupt; refusing to overwrite evidence"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{digest}.", suffix=".tmp")
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, target)
            self._fsync_dir(target.parent)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
        return digest

    def get(self, sha256: str) -> bytes:
        digest = self._validate(sha256)
        path = self.path_for(digest)
        try:
            data = path.read_bytes()
        except FileNotFoundError as exc:
            raise SnapshotNotFound(f"snapshot {digest} is not in the store at {path}") from exc
        actual = hashlib.sha256(data).hexdigest()
        if actual != digest:
            raise SnapshotCorrupt(f"snapshot {digest} failed integrity check (actual {actual})")
        return data

    def verify(self, sha256: str) -> bool:
        digest = self._validate(sha256)
        path = self.path_for(digest)
        if not path.is_file():
            return False
        hasher = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                while chunk := handle.read(_CHUNK):
                    hasher.update(chunk)
        except OSError as exc:
            # An unreadable object is not a "not intact" verdict: the caller
            # must not treat an I/O error as corruption (or overwrite evidence).
            raise SnapshotStoreError(f"cannot read snapshot {digest} at {path}: {exc}") from exc
        return hasher.hexdigest() == digest

    def exists(self, sha256: str) -> bool:
        return self.path_for(sha256).is_file()

    @staticmethod
    def _fsync_dir(directory: Path) -> None:
        # Directory fsync is a durability best-effort: the bytes are already
        # renamed into place, so a failure is recorded, never turned into a
        # "write failed" (the object exists and verifies) nor silently dropped.
        try:
            fd = os.open(directory, os.O_RDONLY)
        except OSError as exc:
            LOGGER.warning("snapshot store: cannot open %s for fsync: %s", directory, exc)
            return
        try:
            os.fsync(fd)
        except OSError as exc:
            LOGGER.warning("snapshot store: fsync of %s failed: %s", directory, exc)
        finally:
            os.close(fd)
