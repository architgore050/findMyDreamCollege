"""The shared text-model server window (fmd.llm.serving), offline."""

from __future__ import annotations

import pytest

from fmd.llm.serving import error_chain, serving


class FakePhase:
    """One server window: records enter/exit, can fail either side."""

    def __init__(
        self,
        events: list[str],
        *,
        start_error: Exception | None = None,
        stop_error: Exception | None = None,
    ) -> None:
        self.events = events
        self.start_error = start_error
        self.stop_error = stop_error

    def __enter__(self):
        self.events.append("start")
        if self.start_error is not None:
            raise self.start_error
        return self

    def __exit__(self, *_exc_info) -> bool:
        self.events.append("stop")
        if self.stop_error is not None:
            raise self.stop_error
        return False


def test_no_phase_runs_the_body_directly() -> None:
    """A hosted provider (or no model work) needs no local server."""
    ran = []
    with serving(None, on_error=lambda kind, exc: ran.append(kind)) as ok:
        assert ok is True
        ran.append("body")
    assert ran == ["body"]


def test_phase_starts_before_the_body_and_stops_after() -> None:
    events: list[str] = []
    errors: list[str] = []
    with serving(lambda: FakePhase(events), on_error=lambda kind, exc: errors.append(kind)) as ok:
        assert ok is True
        assert events == ["start"]
        events.append("body")
    assert events == ["start", "body", "stop"]
    assert errors == []


def test_body_error_still_stops_the_server_and_propagates() -> None:
    events: list[str] = []
    with (
        pytest.raises(RuntimeError, match="classifier exploded"),
        serving(lambda: FakePhase(events), on_error=lambda kind, exc: None),
    ):
        raise RuntimeError("classifier exploded")
    assert events == ["start", "stop"]


def test_start_failure_is_reported_and_the_body_is_told_not_to_run() -> None:
    events: list[str] = []
    ran: list[str] = []
    errors: list[tuple[str, Exception]] = []
    with serving(
        lambda: FakePhase(events, start_error=RuntimeError("no GGUF weights")),
        on_error=lambda kind, exc: errors.append((kind, exc)),
    ) as ok:
        assert ok is False
        if ok:  # the caller's guard: no work against a model that is not serving
            ran.append("body")
    assert events == ["start"]
    assert ran == []
    assert errors and errors[0][0] == "server"
    assert "no GGUF weights" in str(errors[0][1])


def test_factory_failure_is_reported_and_the_body_never_runs() -> None:
    errors: list[str] = []

    def broken():
        raise RuntimeError("missing server script")

    with serving(broken, on_error=lambda kind, exc: errors.append(kind)) as ok:
        assert ok is False
    assert errors == ["server"]


def test_stop_failure_is_reported_but_never_masks_a_body_error() -> None:
    events: list[str] = []
    errors: list[str] = []
    with (
        pytest.raises(ValueError, match="body wins"),
        serving(
            lambda: FakePhase(events, stop_error=RuntimeError("stop failed")),
            on_error=lambda kind, exc: errors.append(kind),
        ),
    ):
        raise ValueError("body wins")
    assert events == ["start", "stop"]
    assert errors == ["server_stop"]


def test_stop_failure_without_a_body_error_is_reported_not_raised() -> None:
    """Cleanup is best-effort by contract: it is recorded, never a new failure."""
    errors: list[str] = []
    with serving(
        lambda: FakePhase([], stop_error=RuntimeError("stop failed")),
        on_error=lambda kind, exc: errors.append(kind),
    ):
        pass
    assert errors == ["server_stop"]


def test_error_chain_names_every_cause() -> None:
    """The recorded reason keeps the innermost cause, not only the outer text."""
    try:
        try:
            raise ValueError("no GGUF weights")
        except ValueError as inner:
            raise RuntimeError("server start failed") from inner
    except RuntimeError as exc:
        chain = error_chain(exc)
    assert chain == "RuntimeError: server start failed <- ValueError: no GGUF weights"
