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
    attempt_fingerprint,
    fingerprint_of,
    is_admission_refusal,
    is_exhausted,
    is_terminal_http_status,
    is_terminal_plan_reason,
    park_document,
    reason_code,
    reason_with_fingerprint,
    reason_with_settlement,
    record_and_maybe_park,
    retry_gate,
    settle_at_bound,
    settle_exhausted,
    settle_terminal,
    settlement_fingerprint,
    settlement_is_stale,
)
from fmd.plan.versioning import planner_version


def _config_dir(tmp_path, pipeline_yaml: str):
    (tmp_path / "countries.yaml").write_text("countries: {}\n", encoding="utf-8")
    (tmp_path / "pipeline.yaml").write_text(pipeline_yaml, encoding="utf-8")
    return tmp_path


# ------------------------------------------------------------------ policy


def test_retry_policy_reads_the_registry() -> None:
    policy = RetryPolicy.load()
    assert policy.max_attempts >= 1
    assert policy.max_backoff_s >= policy.backoff_s >= 0
    assert policy.family_undetected_max_attempts >= 1


def test_attempt_fingerprint_identifies_one_planning_input() -> None:
    """The retry fingerprint is the text digest plus the planner version."""
    reason = reason_with_fingerprint(
        "family_undetected_text", text_digest="a" * 64, planner_version="6"
    )

    assert reason.startswith("family_undetected_text|fp:")
    assert reason_code(reason) == "family_undetected_text"
    assert fingerprint_of(reason) == attempt_fingerprint("a" * 64, "6")
    # Same text at a new planner version, or new text at the same version, is
    # a different input: neither inherits the other's bounded budget.
    assert fingerprint_of(reason) != attempt_fingerprint("a" * 64, "7")
    assert fingerprint_of(reason) != attempt_fingerprint("b" * 64, "6")
    # A bare legacy reason carries no fingerprint (treated as a fresh series).
    assert fingerprint_of("family_undetected_text") is None
    assert reason_code("family_undetected_text") == "family_undetected_text"
    assert reason_code(None) is None


def test_settlement_fingerprint_bounds_terminal_reopen() -> None:
    """A settled verdict is stale only when a settlement input changed."""
    reason = reason_with_settlement("not_mlt_relevant", planner_version="6", entity_hint=7)

    assert reason_code(reason) == "not_mlt_relevant"
    assert fingerprint_of(reason) == settlement_fingerprint("6", entity_hint=7)
    # Same inputs: the verdict stands, however many times it is asked.
    assert not settlement_is_stale(reason, planner_version="6", entity_hint=7)
    # Either input moving justifies exactly one re-decision.
    assert settlement_is_stale(reason, planner_version="7", entity_hint=7)
    assert settlement_is_stale(reason, planner_version="6", entity_hint=8)
    assert settlement_is_stale(reason, planner_version="6", entity_hint=None)
    # A pre-fingerprint verdict: only a newly available hint re-opens it (the
    # version it was decided at was never recorded).
    assert not settlement_is_stale("not_mlt_relevant", planner_version="6", entity_hint=None)
    assert settlement_is_stale("not_mlt_relevant", planner_version="6", entity_hint=7)

    # The text digest is a third settlement input, recorded only by callers
    # that supply it: same digest stands, a new snapshot re-opens exactly
    # once, and a row with no recorded digest has no baseline to compare.
    with_text = reason_with_settlement(
        "ambiguous_family", planner_version="6", entity_hint=7, text_digest="a" * 64
    )
    assert fingerprint_of(with_text) == settlement_fingerprint(
        "6", entity_hint=7, text_digest="a" * 64
    )
    assert not settlement_is_stale(
        with_text, planner_version="6", entity_hint=7, text_digest="a" * 64
    )
    assert settlement_is_stale(with_text, planner_version="6", entity_hint=7, text_digest="b" * 64)
    # Callers that do not know the current digest compare version+hint only.
    assert not settlement_is_stale(with_text, planner_version="6", entity_hint=7)
    # Legacy format (no text component): supplying a digest re-opens once so
    # the re-decision can record its baseline.
    assert settlement_is_stale(reason, planner_version="6", entity_hint=7, text_digest="a" * 64)


def test_terminal_refusal_is_not_reopened_by_an_entity_hint() -> None:
    """A not-MLT refusal answers the text: a later hint is not new input.

    The settlement records the rules version, so an entity hint appearing (or
    changing) after the refusal never buys a re-read; a planner version move
    still justifies exactly one re-decision.
    """
    settled = reason_with_settlement("not_mlt_relevant", planner_version="6", entity_hint=None)

    assert not settlement_is_stale(
        settled, planner_version="6", entity_hint=7, terminal_refusal=True
    )
    assert not settlement_is_stale(
        settled, planner_version="6", entity_hint=None, terminal_refusal=True
    )
    # Legacy rows (no fingerprint) are a content answer too, not "never decided".
    assert not settlement_is_stale(
        "not_mlt_relevant", planner_version="6", entity_hint=7, terminal_refusal=True
    )
    # The rules moving is the one input that still re-opens it.
    assert settlement_is_stale(settled, planner_version="7", entity_hint=7, terminal_refusal=True)
    # A text digest on a refusal's settlement changes nothing: the version
    # alone decides (ambiguous codes are not refusals — see below).
    settled_text = reason_with_settlement(
        "not_mlt_relevant", planner_version="6", entity_hint=None, text_digest="a" * 64
    )
    assert not settlement_is_stale(
        settled_text,
        planner_version="6",
        entity_hint=7,
        text_digest="b" * 64,
        terminal_refusal=True,
    )
    # A row fingerprinted to an attempt on other bytes is never trusted as a
    # settlement of these: a changed text digest still re-opens.
    other_bytes = reason_with_fingerprint(
        "not_mlt_relevant", text_digest="b" * 64, planner_version="6"
    )
    assert settlement_is_stale(
        other_bytes, planner_version="6", entity_hint=7, terminal_refusal=True
    )


def test_admission_refusals_are_the_extract_gate_codes() -> None:
    assert is_admission_refusal("not_mlt_relevant")
    assert is_admission_refusal("no_mlt_programme|plan_v1")
    assert is_admission_refusal("not_mlt_relevant|fp:plan_v1:ent_none")
    assert not is_admission_refusal("family_undetected_exhausted")
    assert not is_admission_refusal("mlt_relevance_ambiguous")
    assert not is_admission_refusal(None)


@pytest.mark.parametrize(
    "pipeline_yaml",
    [
        "stages: {}\n",  # missing section
        "retry: {max_attempts: 0, backoff_s: 1, max_backoff_s: 2}\n",  # zero attempts
        "retry: {max_attempts: 2, backoff_s: 10, max_backoff_s: 5}\n",  # cap < base
        "retry: {max_attempts: 2, backoff_s: 1, max_backoff_s: 2, "
        "family_undetected_max_attempts: 0}\n",  # zero family bound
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


# ------------------------------------------------------ settle at the bound


def test_exhausted_acquire_row_is_settled_terminal(tmp_path, registry) -> None:
    """A spent acquire budget is an answer: the row settles and the doc parks.

    Non-terminal spent rows kept the extract queue shut and the drain probe
    reading remaining work for a budget that was already gone.
    """
    harness = Harness(tmp_path, registry)
    document = harness.documents.upsert(
        DocumentUpsert(url="https://college.ac.in/spent-acquire.pdf", domain="college.ac.in")
    )

    row = record_and_maybe_park(
        harness.documents,
        document,
        stage="acquire",
        reason="missing_parse_cache",
        park_reason="acquisition_failed:missing_parse_cache",
        policy=RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0),
    )

    assert row is not None and row.attempts == 1
    stored = harness.documents.get_retry(document.id, stage="acquire")
    assert stored is not None and stored.terminal is True
    # The settlement keeps the attempt's own reason (not the park prose).
    assert stored.last_reason == "missing_parse_cache"
    assert harness.documents.get(document.id).plan_state == "needs_review"


def test_exhausted_plan_row_is_settled_with_its_inputs(tmp_path, registry) -> None:
    """A spent plan row settles with the fingerprint its verdict depended on."""
    harness = Harness(tmp_path, registry)
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/spent-plan.pdf",
            domain="college.ac.in",
            entity_id=7,
        )
    )
    row = harness.documents.record_retry(
        document.id,
        stage="plan",
        reason="defer_for_text",
        max_attempts=1,
        backoff_s=0,
        max_backoff_s=0,
    )

    outcome = settle_at_bound(harness.documents, document, row, planner_version="6")

    assert outcome.settled is True
    stored = harness.documents.get_retry(document.id, stage="plan")
    assert stored is not None and stored.terminal is True
    assert reason_code(stored.last_reason) == "defer_for_text"
    assert fingerprint_of(stored.last_reason) == settlement_fingerprint("6", entity_hint=7)


def test_row_below_the_bound_stays_open(tmp_path, registry) -> None:
    """Settling is a bound, not a clamp: one attempt left means one retry left."""
    harness = Harness(tmp_path, registry)
    document = harness.documents.upsert(
        DocumentUpsert(url="https://college.ac.in/one-left.pdf", domain="college.ac.in")
    )
    row = harness.documents.record_retry(
        document.id,
        stage="plan",
        reason="defer_for_text",
        max_attempts=2,
        backoff_s=0,
        max_backoff_s=0,
    )
    assert row.attempts == 1

    outcome = settle_at_bound(harness.documents, document, row, planner_version="6")

    assert outcome.settled is False
    stored = harness.documents.get_retry(document.id, stage="plan")
    assert stored is not None and stored.terminal is False
    assert stored.attempts == 1


def test_legacy_exhausted_rows_settle_once(tmp_path, registry) -> None:
    """A spent-but-open legacy row settles on the first pass, never again."""
    harness = Harness(tmp_path, registry)
    document = harness.documents.upsert(
        DocumentUpsert(url="https://college.ac.in/legacy-spent.pdf", domain="college.ac.in")
    )
    harness.documents.record_retry(
        document.id,
        stage="plan",
        reason="no_plausible_family",
        max_attempts=1,
        backoff_s=0,
        max_backoff_s=0,
    )

    first = settle_exhausted(harness.documents, stages=("plan",), limit=10, planner_version="6")
    second = settle_exhausted(harness.documents, stages=("plan",), limit=10, planner_version="6")

    assert (first, second) == (1, 0)
    stored = harness.documents.get_retry(document.id, stage="plan")
    assert stored is not None and stored.terminal is True
    # Settling is not an attempt: the spent count is history, not inflated.
    assert stored.attempts == 1
    assert reason_code(stored.last_reason) == "no_plausible_family"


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


def _single_mode_result() -> Any:
    """A successful extraction that was never chunked (the doc898 shape)."""
    return SimpleNamespace(
        extraction_id=1,
        claims=[],
        rejections=[],
        outcomes=[],
        acquire=None,
        skipped=False,
        chunking={"mode": "single"},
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


def _refused_result(reason: str = "not_mlt_relevant") -> Any:
    """The pipeline's answer when the admission gates refuse the acquired text."""
    return SimpleNamespace(
        extraction_id=None,
        claims=[],
        rejections=[],
        outcomes=[],
        acquire=None,
        skipped=True,
        refused=reason,
        refusal={"relevance": {"hits": []}},
        chunking=None,
    )


def test_refused_document_is_settled_and_not_offered_again(tmp_path, registry) -> None:
    """A terminal admission refusal answers the queue: no next-cycle re-read.

    The refusal settles the plan AND acquire rows with the refusal code and its
    settlement fingerprint, so the planning pass can tell the verdict is
    settled (rather than a legacy row re-opened by the entity hint) and the
    extract/acquire queue stops offering the same bytes.
    """
    harness = Harness(tmp_path, registry)
    document, _snapshot = _seed_document(harness)
    policy = RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)

    summary = _run(harness, _refused_result(), policy)

    assert summary.counts["refused"] == 1
    assert summary.counts["extract.refused.not_mlt_relevant"] == 1
    assert summary.counts["extract.refusal_settled"] == 1
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "abstained"
    assert stored.plan_reason == "not_mlt_relevant"
    for stage in ("plan", "acquire"):
        row = harness.documents.get_retry(document.id, stage=stage)
        assert row is not None and row.terminal is True
        assert reason_code(row.last_reason) == "not_mlt_relevant"
        assert fingerprint_of(row.last_reason) == settlement_fingerprint(
            planner_version(None), entity_hint=None
        )

    # Next cycle: the queue does not offer the snapshot and no refusal repeats.
    assert harness.snapshots.list_extractable("1.0.0") == []
    again = _run(harness, _refused_result(), policy)
    assert again.counts.get("refused", 0) == 0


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

    One bounded retry row is recorded per attempt on the DOCUMENT's acquire
    ledger - the stage that can convert it, and the row both queues gate on -
    never on the snapshot's extract ledger. The document is counted ``deferred``
    not ``abstained``, the outcome carries the retry's due time, and at the
    bound it is parked needs_review with the acquire reason.
    """
    harness = Harness(tmp_path, registry)
    document, snapshot = _seed_document(harness)
    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)

    summary = _run(harness, _missing_parse_result(), policy)

    assert harness.snapshots.get_retry(snapshot.id, stage="extract") is None
    retry = harness.documents.get_retry(document.id, stage="acquire")
    assert retry is not None and retry.attempts == 1
    assert retry.last_reason == "missing_parse_cache"
    assert summary.counts["missing_parse_cache"] == 1
    assert summary.counts["deferred"] == 1
    assert summary.counts.get("abstained", 0) == 0
    assert harness.documents.get(document.id).plan_state == "linked"
    outcome = summary.outcomes[0]
    assert outcome["outcome"] == "deferred" and outcome["reason"] == "missing_parse_cache"
    assert outcome["retry_stage"] == "acquire"
    assert outcome["due_at"] == retry.next_retry_at.isoformat()

    _run(harness, _missing_parse_result(), policy)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "acquisition_failed:missing_parse_cache"


def test_missing_parse_clears_a_legacy_extract_row_and_keeps_a_chunk_row(
    tmp_path, registry
) -> None:
    """Only the missing-parse extract row moves to acquire; chunk retries stay.

    Both queues share ``list_extractable``'s gates, so an extract row for a
    condition only acquire can fix blocked the conversion that would have made
    extraction possible. A chunk-window row is a different condition and still
    bounds repeat extraction.
    """
    harness = Harness(tmp_path, registry)
    document, snapshot = _seed_document(harness)
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="missing_parse_cache",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )

    _run(
        harness, _missing_parse_result(), RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    )

    assert harness.snapshots.get_retry(snapshot.id, stage="extract") is None
    assert harness.documents.get_retry(document.id, stage="acquire") is not None

    # A chunk-window row is extract's own condition: it must survive.
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    _run(
        harness, _missing_parse_result(), RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    )
    chunk_row = harness.snapshots.get_retry(snapshot.id, stage="extract")
    assert chunk_row is not None and chunk_row.last_reason == "chunk_failed:1"


# ------------------------------------------------------- gap-fill deferrals


class _PendingRequests:
    """In-memory stand-in for ``GapfillRequestsRepo``."""

    def __init__(self, requests: list[Any]) -> None:
        self.pending = list(requests)
        self.consumed: list[tuple[int, int]] = []

    def list_pending(self, limit: int | None = None) -> list[Any]:
        return self.pending[:limit] if limit is not None else list(self.pending)

    def consume(
        self, request_id: int, extraction_id: int, *, produced_value: bool, max_attempts: int
    ) -> Any:
        self.consumed.append((request_id, extraction_id))
        return SimpleNamespace(id=request_id, status="consumed")

    def fail(self, request_id: int, reason: str) -> Any:
        raise AssertionError(f"unexpected gap-fill failure {request_id}: {reason}")


class _GapfillPipeline:
    """Focused re-ask stub: the pipeline seams the drain touches."""

    def __init__(self, result: Any, *, existing: Any | None = None) -> None:
        self.result = result
        self.existing = existing
        self.calls: list[tuple[int, str, bool]] = []

    def latest_extraction(self, target: Any) -> Any | None:
        return self.existing

    def run(self, target: Any, *, focus: Any, reuse_extraction: bool = False) -> Any:
        self.calls.append((int(target.snapshot_id), focus.field, reuse_extraction))
        return self.result


def _gapfill_request(snapshot_id: int) -> Any:
    return SimpleNamespace(
        id=11,
        gap_id="gap-11",
        snapshot_id=snapshot_id,
        field="placement_rate",
        predicate="placement.rate",
        question="What placement rate is printed?",
        hint="page 1",
    )


def _gapfill_extractor(
    harness: Harness, pipeline: Any, queue: Any, policy: RetryPolicy
) -> Extractor:
    return Extractor(
        snapshots=harness.snapshots,
        documents=harness.documents,
        extractions=harness.extractions,
        claims=harness.claims,
        entities=harness.entities,
        store=harness.store,
        router=None,
        verify=False,
        pipeline_factory=lambda _cls: pipeline,
        gapfill_requests=queue,
        retry_policy=policy,
    )


def test_gapfill_runs_a_request_when_its_retry_is_due(tmp_path, registry) -> None:
    """A due extract retry is reserved once and the focused re-ask runs."""
    harness = Harness(tmp_path, registry)
    _document, snapshot = _seed_document(harness)
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=0,
        max_backoff_s=0,
    )
    queue = _PendingRequests([_gapfill_request(snapshot.id)])
    pipeline = _GapfillPipeline(
        _chunk_result(failed=0), existing=SimpleNamespace(id=7, structure={})
    )
    extractor = _gapfill_extractor(
        harness, pipeline, queue, RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    )
    summary = RunSummary(run_id="gapfill", stage="extract", started_at=utcnow())

    handled = extractor._consume_gapfill_requests(pipeline, summary, None, count_acquire=False)

    assert handled == {snapshot.id}
    assert queue.consumed == [(11, 1)]
    assert pipeline.calls == [(snapshot.id, "placement_rate", True)]


def test_focused_reextraction_counts_a_single_window_success(tmp_path, registry) -> None:
    """A focused success counts even when the document was never chunked.

    The gate run's doc898/ext520 shape: 3 requests consumed by a focused
    re-read whose result carried no chunking.focused flag, so the counter
    was absent although the re-extraction happened. The bump is keyed on
    the drain path, not on chunking; `extracted` stays the total.
    """
    harness = Harness(tmp_path, registry)
    _document, snapshot = _seed_document(harness)
    queue = _PendingRequests([_gapfill_request(snapshot.id)])
    pipeline = _GapfillPipeline(_single_mode_result(), existing=None)
    extractor = _gapfill_extractor(
        harness, pipeline, queue, RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    )
    summary = RunSummary(run_id="gapfill", stage="extract", started_at=utcnow())

    handled = extractor._consume_gapfill_requests(pipeline, summary, None, count_acquire=False)

    assert handled == {snapshot.id}
    assert summary.counts["extracted"] == 1
    assert summary.counts["focused_reextractions"] == 1


def test_focused_chunked_reextraction_counts_exactly_once(tmp_path, registry) -> None:
    """Chunked+focused must not double-count: one bump per focused doc."""
    harness = Harness(tmp_path, registry)
    _document, snapshot = _seed_document(harness)
    result = _chunk_result(failed=0)
    result.chunking["focused"] = True
    result.chunking["reused_extraction_id"] = 7
    queue = _PendingRequests([_gapfill_request(snapshot.id)])
    pipeline = _GapfillPipeline(result, existing=None)
    extractor = _gapfill_extractor(
        harness, pipeline, queue, RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    )
    summary = RunSummary(run_id="gapfill", stage="extract", started_at=utcnow())

    extractor._consume_gapfill_requests(pipeline, summary, None, count_acquire=False)

    assert summary.counts["extracted"] == 1
    assert summary.counts["focused_reextractions"] == 1


def test_queue_extraction_is_not_a_focused_reextraction(tmp_path, registry) -> None:
    """Queue documents bump `extracted` only, never `focused_reextractions`."""
    harness = Harness(tmp_path, registry)
    _seed_document(harness)

    summary = _run(
        harness, _single_mode_result(), RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    )

    assert summary.counts["extracted"] == 1
    assert summary.counts.get("focused_reextractions", 0) == 0


def test_gapfill_deferral_records_the_retry_due_time(tmp_path, registry) -> None:
    """A backed-off target defers the request WITH the due time, never a bare count."""
    harness = Harness(tmp_path, registry)
    _document, snapshot = _seed_document(harness)
    row = harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    queue = _PendingRequests([_gapfill_request(snapshot.id)])
    pipeline = _GapfillPipeline(
        _chunk_result(failed=0), existing=SimpleNamespace(id=7, structure={})
    )
    extractor = _gapfill_extractor(
        harness, pipeline, queue, RetryPolicy(max_attempts=5, backoff_s=3600, max_backoff_s=3600)
    )
    summary = RunSummary(run_id="gapfill", stage="extract", started_at=utcnow())

    extractor._consume_gapfill_requests(pipeline, summary, None, count_acquire=False)

    assert queue.consumed == []
    assert pipeline.calls == []
    deferral = next(row for row in summary.outcomes if row.get("reason") == "extract_retry_backoff")
    assert deferral["due_at"] == row.next_retry_at.isoformat()
    assert deferral["gapfill_request_ids"] == [11]
    assert summary.counts["gapfill_requests_deferred"] == 1


def test_gapfill_missing_parse_defers_on_the_acquire_clock(tmp_path, registry) -> None:
    """A missing parse is acquire's condition: the deferral names its due time."""
    harness = Harness(tmp_path, registry)
    document, snapshot = _seed_document(harness)
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="missing_parse_cache",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    queue = _PendingRequests([_gapfill_request(snapshot.id)])
    pipeline = _GapfillPipeline(_missing_parse_result(), existing=None)
    extractor = _gapfill_extractor(
        harness, pipeline, queue, RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    )
    summary = RunSummary(run_id="gapfill", stage="extract", started_at=utcnow())

    extractor._consume_gapfill_requests(pipeline, summary, None, count_acquire=False)

    assert harness.snapshots.get_retry(snapshot.id, stage="extract") is None
    acquire_row = harness.documents.get_retry(document.id, stage="acquire")
    assert acquire_row is not None and acquire_row.last_reason == "missing_parse_cache"
    deferral = next(row for row in summary.outcomes if row.get("reason") == "missing_parse_cache")
    assert deferral["due_at"] == acquire_row.next_retry_at.isoformat()
    assert deferral["retry_stage"] == "acquire"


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
