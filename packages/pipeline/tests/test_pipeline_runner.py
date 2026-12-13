"""Subprocess pump: progress-parser failures are recorded, never silent.

The parser is telemetry: a bug in it must not kill the child, but it must leave
a trace in the logger and in the raw log the run keeps as an artifact.
"""

from __future__ import annotations

import io
import logging

from fmd.orchestrate.pipeline_runner import SubprocessRunner


def test_progress_parser_failure_is_recorded_and_pumping_continues(tmp_path, caplog) -> None:
    log = tmp_path / "stdout.log"
    seen: list[str] = []

    def on_line(stream: str, line: str) -> None:
        seen.append(line)
        if line == "boom":
            raise ValueError("bad progress line")

    pipe = io.StringIO("one\nboom\nthree\n")
    with caplog.at_level(logging.WARNING):
        SubprocessRunner._pump(pipe, log, "stdout", on_line)

    # The child's stream was not cut short: lines after the failure are still pumped.
    assert seen == ["one", "boom", "three"]
    body = log.read_text(encoding="utf-8")
    assert "one\n" in body
    assert "three\n" in body
    assert "progress parser error: ValueError: bad progress line" in body
    assert "progress parser failed on stdout" in caplog.text
