"""Evaluation harness — golden set, extraction metrics, provenance gate, drift.

Public entrypoints: :func:`fmd.eval.run.run_evaluation` and the ``fmd eval``
command. The harness is offline and deterministic; it never calls a model or the
network, and it never asserts a value without a committed fixture or a cited,
dated source (see :mod:`fmd.eval.golden`).
"""

from __future__ import annotations

from fmd.eval.ablation import (
    ABLATION_ROLES,
    AblationConfig,
    AblationDiff,
    AblationError,
    AblationSelection,
    diff_reports,
    load_ablation_config,
    resolve_ablation,
)
from fmd.eval.drift import compare_reports, ks_two_sample, population_stability_index
from fmd.eval.golden import (
    Disambiguation,
    GoldenEntry,
    GoldenError,
    GoldenSet,
    GoldenValue,
    RowContext,
    load_golden,
)
from fmd.eval.metrics import (
    ExtractionMetrics,
    IntervalReport,
    ProvenanceReport,
    RejectionMetrics,
    provenance_coverage,
)
from fmd.eval.run import (
    DEFAULT_FAIL_UNDER,
    EvalError,
    EvalOutcome,
    apply_gate,
    fetch_published_claim_rows,
    published_scan_failures,
    render_published_scan,
    render_summary,
    run_evaluation,
    scan_published_provenance,
    write_report,
)

__all__ = [
    "ABLATION_ROLES",
    "AblationConfig",
    "AblationDiff",
    "AblationError",
    "AblationSelection",
    "DEFAULT_FAIL_UNDER",
    "EvalError",
    "EvalOutcome",
    "ExtractionMetrics",
    "GoldenEntry",
    "GoldenError",
    "GoldenSet",
    "GoldenValue",
    "IntervalReport",
    "ProvenanceReport",
    "RejectionMetrics",
    "RowContext",
    "Disambiguation",
    "apply_gate",
    "fetch_published_claim_rows",
    "published_scan_failures",
    "render_published_scan",
    "scan_published_provenance",
    "compare_reports",
    "diff_reports",
    "ks_two_sample",
    "load_ablation_config",
    "load_golden",
    "population_stability_index",
    "provenance_coverage",
    "render_summary",
    "resolve_ablation",
    "run_evaluation",
    "write_report",
]
