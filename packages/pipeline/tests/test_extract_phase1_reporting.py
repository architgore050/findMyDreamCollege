"""Extract phase-1 reporting honesty: per-window rejection records and
explicit zero counters.

Measured defects: chunked ``model_output`` attributed first-by-field (every
window's rejection carried window 1's quote), and the contract §3 extract
counters were absent rather than zero on clean runs. Offline only.
"""

from __future__ import annotations

from test_orchestrate_batched import BatchedHarness, _registry

from fmd.extract.validate import FieldOutcome, Rejection
from fmd.orchestrate.extract import _rejection_records


def test_rejection_records_pair_each_rejection_with_its_own_window() -> None:
    rejections = [
        Rejection(
            field="tuition_amount",
            predicate="fee.tuition",
            reason="ambiguous_span",
            detail="window 1 detail",
            quote="Tuition fee 8500",
        ),
        Rejection(
            field="tuition_amount",
            predicate="fee.tuition",
            reason="ambiguous_span",
            detail="window 2 detail",
            quote="Tuition fee 9500",
        ),
    ]
    outcomes = [
        FieldOutcome(
            field="tuition_amount",
            predicate="fee.tuition",
            outcome="ambiguous",
            quote="Tuition fee 8500",
            window=1,
        ),
        FieldOutcome(
            field="tuition_amount",
            predicate="fee.tuition",
            outcome="ambiguous",
            quote="Tuition fee 9500",
            window=2,
        ),
    ]

    records = _rejection_records(rejections, outcomes)

    assert [record["window"] for record in records] == [1, 2]
    assert [record["model_output"]["quote"] for record in records] == [
        "Tuition fee 8500",
        "Tuition fee 9500",
    ]
    assert [record["model_output"]["window"] for record in records] == [1, 2]


def test_extract_run_summary_carries_explicit_zero_counters(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    summary = harness.runner.run(limit=5)

    for key in (
        "t3",
        "skipped",
        "reused",
        "deferred",
        "abstained",
        "acquisition_failed",
        "chunk_failed_windows",
        "chunk_budget_exhausted",
        "abstain_unflagged",
        "refused",
    ):
        assert key in summary.counts, f"{key} must be counted explicitly, not absent"
    # This clean single-document run bumps none of these (the mock payload's
    # own abstentions land in ``abstained``/``abstain_unflagged``, asserted
    # present above). ``refused=0`` is explicit too: per-doc outcomes prove
    # zero refusals, and an absent key was the reader trap.
    for key in (
        "t3",
        "skipped",
        "reused",
        "deferred",
        "acquisition_failed",
        "chunk_failed_windows",
        "chunk_budget_exhausted",
        "refused",
    ):
        assert summary.counts[key] == 0, key
