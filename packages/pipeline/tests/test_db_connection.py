"""Database health probe: a failed ping is ``False`` AND recorded.

``ping`` keeps its bool contract (the API health payload needs a status), but
the exception is logged so "down" is diagnosable instead of anonymous.
"""

from __future__ import annotations

import contextlib
import logging

from fmd.db.connection import Database, DatabaseError


def test_ping_records_the_failure(monkeypatch, caplog) -> None:
    database = Database("postgresql://unused", open_now=False)

    @contextlib.contextmanager
    def broken():
        raise DatabaseError("server is down")
        yield  # pragma: no cover - never reached

    monkeypatch.setattr(database, "connection", broken)
    try:
        with caplog.at_level(logging.WARNING):
            assert database.ping() is False
    finally:
        database.close()
    assert "database ping failed: server is down" in caplog.text
