"""The text-model server window every LLM stage enters around its model calls.

One GPU, one text model: an LLM stage must never assume another stage left the
server running (drained13p: gapfill stopped the server it owned, and the next
stage's first classifier call hit a dead endpoint). ``ResourcePhaseManager.
serve_phase`` (``fmd.orchestrate.gpu_phases``) is the one lifecycle
implementation; this module holds the pieces a stage needs to use it without
depending on the orchestration package:

* :data:`ServerPhase` - the factory type a stage accepts (``None`` means the
  provider is hosted or no model work exists: no local server is involved);
* :func:`error_chain` - the failure text recorded in a summary, cause chain
  included, so a start failure is actionable instead of a bare message;
* :func:`serving` - enter/exit around a body for stages that record failures
  into their own summary instead of raising.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import Any

#: Factory for an LLM stage's server window. Production supplies
#: ``ResourcePhaseManager.serve_phase``; tests inject a fake context manager.
ServerPhase = Callable[[], AbstractContextManager[Any]]

#: What :func:`serving` reports when entering or leaving the phase fails:
#: ``"server"`` for a start/readiness failure, ``"server_stop"`` for teardown.
ErrorSink = Callable[[str, Exception], None]


def error_chain(exc: BaseException) -> str:
    """``Type: message`` for an exception and its causes, innermost last.

    A failure reason is the only durable text a run keeps: the bare message
    often hides what actually failed (a server start whose cause is a missing
    GGUF), so the explicit ``__cause__``/``__context__`` chain is included.
    """
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).strip()
        parts.append(f"{type(current).__name__}: {text}" if text else type(current).__name__)
        current = current.__cause__ or current.__context__
    return " <- ".join(parts)


@contextlib.contextmanager
def serving(server_phase: ServerPhase | None, *, on_error: ErrorSink) -> Iterator[bool]:
    """Own the text-model server around a body, when one is wired.

    Yields ``True`` when the body may run: no phase was supplied (a hosted
    provider needs no local server) or the server is serving. A server that
    cannot start is reported through ``on_error`` and yields ``False`` - the
    body never runs against a model that is not serving (invariant 11: no
    degraded path). The server is stopped on every exit path; a stop failure is
    reported but never allowed to mask a body error.
    """
    if server_phase is None:
        yield True
        return
    phase = None
    try:
        phase = server_phase()
        phase.__enter__()
    except Exception as exc:
        on_error("server", exc)
        yield False
        return
    try:
        yield True
    finally:
        try:
            phase.__exit__(None, None, None)
        except Exception as exc:
            on_error("server_stop", exc)


__all__ = ["ErrorSink", "ServerPhase", "error_chain", "serving"]
