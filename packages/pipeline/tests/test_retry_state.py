"""Bounded retry policy and stage settlement (offline, no Postgres).

The SQL ledger itself is proven in ``test_retry_state_db.py``; here we pin the
policy contract, the chunk-incomplete classification and the extract stage's
record/clear/park behaviour against the in-memory repositories.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from test_orchestrate import Harness

from fmd.db.repositories import DocumentUpsert, SnapshotCreate
from fmd.orchestrate.extract import Extractor, _chunk_retry_reason
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.retry import (
    RETRY_BACKOFF,
    RETRY_DUE,
    RETRY_EXHAUSTED,
    RETRY_TERMINAL,
    RetryConfigError,
    RetryPolicy,
    is_exhausted,
    is_terminal_http_status,
    is_terminal_plan_reason,
    park_document,
    retry_gate,
    settle_terminal,
)


def _config_dir(tmp_path, pipeline_yaml: str):
    (tmp_path / "countries.yaml").write_text("countries: {}\n", encoding="utf-8")
    (tmp_path / "pipeline.yaml").write_text(pipeline_yaml, encoding="utf-8")
    return tmp_path


# ------------------------------------------------------------------ policy


def test_retry_policy_reads_the_registry() -> None:
    policy = RetryPolicy.load()
    assert policy.max_attempts >= 1
    assert policy.max_backoff_s >= policy.backoff_s >= 0


@pytest.mark.parametrize(
    "pipeline_yaml",
    [
        "stages: {}\n",  # missing section
        "retry: {max_attempts: 0, backoff_s: 1, max_backoff_s: 2}\n",  # zero attempts
        "retry: {max_attempts: 2, backoff_s: 10, max_backoff_s: 5}\n",  # cap < base
    ],
)
def test_retry_policy_rejects_missing_or_invalid_values(tmp_path, pipeline_yaml: str) -> None:
    with pytest.raises(RetryConfigError):
        RetryPolicy.load(_config_dir(tmp_path, pipeline_yaml))


def test_retry_policy_accepts_a_valid_section(tmp_path) -> None:
    policy = RetryPolicy.load(
        _config_dir(
            tmp_path,
            "retry: {max_attempts: 3, backoff_s: 60, max_backoff_s: 600}\n",
        )
    )
    assert (policy.max_attempts, policy.backoff_s, policy.max_backoff_s) == (3, 60, 600)


def test_is_exhausted_is_a_bound_not_a_clamp() -> None:
    assert is_exhausted(None) is False
    row = SimpleNamespace(attempts=3, max_attempts=2)
    assert is_exhausted(row) is True
    assert is_exhausted(SimpleNamespace(attempts=1, max_attempts=2)) is False


def test_retry_gate_is_a_four_way_verdict() -> None:
    """No row = due; settled = terminal; a future row = backoff; spent = exhausted."""
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert retry_gate(None, now=now) == RETRY_DUE
    assert (
        retry_gate(
            SimpleNamespace(
                attempts=2,
                max_attempts=2,
                next_retry_at=now + timedelta(hours=1),
                terminal=True,
            ),
            now=now,
        )
        == RETRY_TERMINAL
    )
    assert (
        retry_gate(
            SimpleNamespace(attempts=1, max_attempts=2, next_retry_at=now - timedelta(seconds=1)),
            now=now,
        )
        == RETRY_DUE
    )
    assert (
        retry_gate(
            SimpleNamespace(attempts=1, max_attempts=2, next_retry_at=now + timedelta(hours=1)),
            now=now,
        )
        == RETRY_BACKOFF
    )
    assert (
        retry_gate(
            SimpleNamespace(attempts=2, max_attempts=2, next_retry_at=now + timedelta(hours=1)),
            now=now,
        )
        == RETRY_EXHAUSTED
    )


# ------------------------------------------------------------- chunk reason


def test_chunk_retry_reason_only_flags_incomplete_chunked_passes() -> None:
    def result(chunking: Any) -> Any:
        return SimpleNamespace(chunking=chunking)

    assert _chunk_retry_reason(result(None)) is None
    assert _chunk_retry_reason(result({"mode": "single"})) is None
    assert (
        _chunk_retry_reason(
            result({"mode": "chunked", "failed_windows": [1, 2], "truncated": False})
        )
        == "chunk_failed:2"
    )
    assert (
        _chunk_retry_reason(result({"mode": "chunked", "failed_windows": [], "truncated": True}))
        == "chunk_budget_exhausted"
    )
    assert (
        _chunk_retry_reason(result({"mode": "chunked", "failed_windows": [], "truncated": False}))
        is None
    )


# --------------------------------------------------------------- human override


def test_park_document_never_overwrites_a_human_decision(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document = harness.documents.upsert(
        DocumentUpsert(url="https://college.ac.in/decided.pdf", domain="college.ac.in")
    )
    harness.documents.human_reviews.add(document.id)

    stored = harness.documents.get(document.id)
    assert park_document(harness.documents, stored, reason="boom") is False
    assert harness.documents.get(document.id).plan_state is None

    harness.documents.human_reviews.discard(document.id)
    assert park_document(harness.documents, stored, reason="boom") is True
    assert harness.documents.get(document.id).plan_state == "needs_review"


# ------------------------------------------------------- terminal vs transient


def test_terminal_plan_reasons_are_the_content_verdicts() -> None:
    """A resolved content answer is terminal, stamped or not."""
    for reason in (
        "not_mlt_relevant",
        "no_mlt_programme",
        "no_plausible_family",
        "ambiguous_family",
    ):
        assert is_terminal_plan_reason(reason) is True
        assert is_terminal_plan_reason(f"{reason}|plan_v5") is True
    # A T3 park is already in the human queue; any needs_review row is parked.
    assert is_terminal_plan_reason("t3_needs_review:ocr_anomaly") is True
    assert is_terminal_plan_reason("entity_ambiguous", state="needs_review") is True


def test_transient_attempts_keep_their_retry() -> None:
    """Host conditions (and reasons the planner may revisit) are attempts."""
    for reason in (
        None,
        "",
        "defer_for_text",
        "family_undetected_no_text",
        "family_undetected_text",
        "plan_acquire_failed",
        "phase_b_acquire_failed",
        "acquisition_failed:cuda_unavailable_vram",
        "chunk_failed:1",
    ):
        assert is_terminal_plan_reason(reason) is False


def test_terminal_http_statuses_are_404_and_410() -> None:
    assert is_terminal_http_status(404) is True
    assert is_terminal_http_status(410) is True
    for status in (None, 0, 200, 301, 403, 429, 500, 503):
        assert is_terminal_http_status(status) is False


def test_settle_terminal_keeps_the_rows_as_terminal(tmp_path, registry) -> None:
    """A settled verdict stays in the ledger, so the queue cannot re-arm it."""
    harness = Harness(tmp_path, registry)
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/terminal.pdf",
            domain="college.ac.in",
            plan_state="abstained",
            plan_reason="not_mlt_relevant",
        )
    )
    for stage in ("plan", "acquire"):
        harness.documents.record_retry(
            document.id,
            stage=stage,
            reason="defer_for_text",
            max_attempts=5,
            backoff_s=3600,
            max_backoff_s=3600,
        )

    reason = "not_mlt_relevant"
    assert (
        settle_terminal(harness.documents, document, reason=reason, stages=("plan", "acquire"))
        is False
    )
    for stage in ("plan", "acquire"):
        row = harness.documents.get_retry(document.id, stage=stage)
        assert row is not None and row.terminal is True
        assert row.last_reason == reason
        # Settling is not an attempt: the pre-settle budget is untouched.
        assert row.attempts == 1
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "abstained"
    assert stored.plan_reason == "not_mlt_relevant"


def test_settle_terminal_is_idempotent(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document = harness.documents.upsert(
        DocumentUpsert(url="https://college.ac.in/idempotent.pdf", domain="college.ac.in")
    )

    first = harness.documents.settle_retry(document.id, stage="plan", reason="no_mlt_programme")
    second = harness.documents.settle_retry(document.id, stage="plan", reason=None)

    assert first.terminal is True and second.terminal is True
    assert (second.attempts, second.max_attempts) == (0, 1)
    # A second settle keeps the recorded reason instead of nulling it.
    assert second.last_reason == "no_mlt_programme"


# --------------------------------------------------------------- extract stage


class _StubPipeline:
    """One scripted result per run (no model, no conversion)."""

    def __init__(self, result: Any) -> None:
        self.result = result

    def run_batch(self, targets: list[Any]) -> list[Any]:
        return [self.result for _ in targets]


def _chunk_result(*, failed: int = 0, truncated: bool = False) -> Any:
    return SimpleNamespace(
        extraction_id=1,
        claims=[],
        rejections=[],
        outcomes=[],
        acquire=None,
        skipped=False,
        chunking={
            "mode": "chunked",
            "window_count": 2,
            "failed_windows": list(range(1, failed + 1)),
            "truncated": truncated,
            "pages_covered": 1,
            "pages_total": 2,
            "deduped_claims": 0,
            "resumed": False,
        },
    )


def _seed_document(harness: Harness) -> tuple[Any, Any]:
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/long.pdf",
            domain="college.ac.in",
            extraction_family="placement_report",
            entity_id=42,
            plan_state="linked",
            role="evidence",
        )
    )
    snapshot = harness.snapshots.create(
        SnapshotCreate(document_id=document.id, sha256="c" * 64, bytes_path="objects/c")
    )
    return document, snapshot


def _extractor(harness: Harness, result: Any, policy: RetryPolicy) -> Extractor:
    return Extractor(
        snapshots=harness.snapshots,
        documents=harness.documents,
        extractions=harness.extractions,
        claims=harness.claims,
        entities=harness.entities,
        store=harness.store,
        router=None,
        verify=False,
        pipeline_factory=lambda _cls: _StubPipeline(result),
        retry_policy=policy,
    )


def _run(harness: Harness, result: Any, policy: RetryPolicy) -> RunSummary:
    summary = RunSummary(run_id="retry", stage="extract", started_at=utcnow())
    _extractor(harness, result, policy).run(summary=summary, limit=5)
    return summary


def test_failed_window_records_a_retry_then_parks_at_the_bound(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document, snapshot = _seed_document(harness)
    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)

    _run(harness, _chunk_result(failed=1), policy)
    retry = harness.snapshots.get_retry(snapshot.id, stage="extract")
    assert retry is not None and retry.attempts == 1
    assert harness.documents.get(document.id).plan_state == "linked"

    _run(harness, _chunk_result(failed=1), policy)
    retry = harness.snapshots.get_retry(snapshot.id, stage="extract")
    assert retry is not None and retry.attempts == 2
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "extract_retry_exhausted:chunk_failed:1"


def _missing_parse_result() -> Any:
    """The pipeline's answer when no cached parse exists for the snapshot."""
    return SimpleNamespace(
        extraction_id=None,
        claims=[],
        rejections=[],
        outcomes=[],
        acquire={"reason": "missing_parse_cache"},
        skipped=True,
        chunking=None,
    )


def test_missing_parse_is_deferred_with_a_retry_then_parks_at_the_bound(tmp_path, registry) -> None:
    """A parse-less queue document is acquire's work, never a stage failure.

    One bounded extract retry row is recorded per attempt (the ledger the
    acquire retry gate reads), the document is counted ``deferred`` not
    ``abstained``, and at the bound it is parked needs_review with the reason.
    """
    harness = Harness(tmp_path, registry)
    document, snapshot = _seed_document(harness)
    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)

    summary = _run(harness, _missing_parse_result(), policy)

    retry = harness.snapshots.get_retry(snapshot.id, stage="extract")
    assert retry is not None and retry.attempts == 1
    assert retry.last_reason == "missing_parse_cache"
    assert summary.counts["missing_parse_cache"] == 1
    assert summary.counts["deferred"] == 1
    assert summary.counts.get("abstained", 0) == 0
    assert harness.documents.get(document.id).plan_state == "linked"
    outcome = summary.outcomes[0]
    assert outcome["outcome"] == "deferred" and outcome["reason"] == "missing_parse_cache"

    _run(harness, _missing_parse_result(), policy)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "extract_retry_exhausted:missing_parse_cache"


def test_complete_pass_clears_the_retry(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document, snapshot = _seed_document(harness)
    policy = RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=0,
        max_backoff_s=0,
    )

    _run(harness, _chunk_result(failed=0), policy)

    assert harness.snapshots.get_retry(snapshot.id, stage="extract") is None
    assert harness.documents.get(document.id).plan_state == "linked"


def test_exhausted_window_does_not_park_a_human_decided_document(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document, snapshot = _seed_document(harness)
    harness.documents.human_reviews.add(document.id)
    policy = RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0)

    _run(harness, _chunk_result(truncated=True), policy)

    retry = harness.snapshots.get_retry(snapshot.id, stage="extract")
    assert retry is not None and retry.attempts == 1
    # Bounded (the row gates the queue) but the human's plan is untouched.
    assert harness.documents.get(document.id).plan_state == "linked"
