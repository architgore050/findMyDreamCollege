#!/usr/bin/env python3
"""Thin analyst wrapper for ``fmd pipeline insights`` (docs 21).

Runs the same offline analysis as the CLI entrypoint; it starts no pipeline,
spawns no subprocess for a stage and calls no model. Use the CLI form when
``fmd`` is installed:

    python scripts/pipeline_insights.py <run_dir|run_id> [--json] [--md] \
        [--idle-threshold 60] [--fail-on failure]

The wrapper only adjusts sys.path so it works from a source checkout without
installing the package. All computation lives in fmd.orchestrate.pipeline_insights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "pipeline"))

from fmd.orchestrate.pipeline_insights import (
    PipelineInsightsError,
    analyse_run,
    render_insights,
    resolve_run_dir,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="analyse a recorded fmd pipeline run (offline)")
    parser.add_argument("run", help="run id, run directory, or events.ndjson path")
    parser.add_argument("--json", action="store_true", help="machine-readable JSON report")
    parser.add_argument("--md", action="store_true", help="Markdown report")
    parser.add_argument("--idle-threshold", type=float, default=60.0, help="idle gap threshold (s)")
    parser.add_argument(
        "--fail-on",
        action="append",
        default=[],
        choices=["failure", "idle", "timeout", "bottleneck", "zero-work"],
        help="exit non-zero only when this finding is present (repeatable)",
    )
    args = parser.parse_args(argv)
    try:
        report = analyse_run(resolve_run_dir(args.run), idle_threshold_s=args.idle_threshold)
    except PipelineInsightsError as exc:
        print(f"pipeline insights: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        print(render_insights(report, markdown=args.md))
    triggered = [
        name for name in args.fail_on if report["findings"].get(name.replace("-", "_"))
    ]
    if triggered:
        print("fail-on triggered: " + ", ".join(triggered), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
