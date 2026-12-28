"""The standalone planning pass (`fmd plan`) over existing documents — offline.

Regression scope: after snapshot recovery / backfills, harvest runs reported
``{"unplanned": 84, "claims": 0}`` because those documents were never planned
and extraction skips unplanned documents. These tests prove the pass plans them
with the same two-phase planner crawl uses, never plans from nothing, and that
`fmd extract` consumes the result without any change to extract.py.

No network, no model calls: the LLM router replays recorded fixtures.
"""

from __future__ import annotations

from typing import Any

from test_orchestrate import PLAN_FIXTURES, PLAN_LLM_FIXTURES, Harness
from test_orchestrate_support import MemoryDocuments

from fmd.db.repositories import DocumentUpsert, SnapshotCreate
from fmd.er import EntityCandidate, ERConfig
from fmd.extract.pipeline import build_router
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.plan import PlanningPass
from fmd.orchestrate.retry import (
    RetryPolicy,
    is_admission_refusal,
    reason_code,
    reason_with_fingerprint,
    reason_with_settlement,
)
from fmd.plan import DocumentPlanner

ENTITY_NAME = "Fixture Institute of Medical Sciences"
VERSION = "1"

PLANNER_CODES = {
    "family_undetected",
    "ambiguous_family",
    "entity_undetected",
    "entity_unresolved",
    "entity_ambiguous",
}


def _planner_shaped(reason: str | None) -> bool:
    """Mirror of the SQL shape filter: planner codes/stamps, never human prose."""
    return (
        reason is None
        or reason in PLANNER_CODES
        or reason.startswith("unsupported_family:")
        or reason.startswith("plan_v")
        or "|plan_v" in reason
    )


class PassDocuments(MemoryDocuments):
    """MemoryDocuments with the planning-pass candidate queue.

    Mirrors ``DocumentsRepo.list_plan_candidates`` (the real SQL is proven in
    ``test_plan_db.py``): the default queue is never-planned plus Phase A
    deferrals; ``force`` widens to decided rows whose reason is planner-shaped.
    With ``strict_filter`` off, the force queue returns *every* decided row so
    the pass's own version/prose guards are exercised too.
    """

    def __init__(self) -> None:
        super().__init__()
        self.set_plan_calls = 0
        self.strict_filter = True

    def set_plan(self, document_id: int, **fields: Any) -> Any:
        self.set_plan_calls += 1
        return super().set_plan(document_id, **fields)

    def _shaped(self, reason: str | None) -> bool:
        return (
            reason is None
            or reason in PLANNER_CODES
            or reason.startswith("unsupported_family:")
            or reason.startswith("plan_v")
            or "|plan_v" in reason
        )

    def _retry_gated(self, document_id: int) -> bool:
        """Mirror the SQL retry gate: settled, not due yet, or budget spent."""
        from datetime import UTC, datetime

        record = self.retries.get(("document", document_id, "plan"))
        if record is None:
            return False
        return (
            record.terminal
            or record.next_retry_at > datetime.now(UTC)
            or record.attempts >= record.max_attempts
        )

    def count_plan_retry_terminal(self) -> int:
        """Mirror of the SQL terminal-held count over the retry population."""
        held = 0
        for row in self.rows.values():
            if row.plan_state not in ("abstained", "needs_review"):
                continue
            if not self._shaped(row.plan_reason) or row.id in self.human_reviews:
                continue
            record = self.retries.get(("document", row.id, "plan"))
            if record is not None and record.terminal:
                held += 1
        return held

    def list_plan_candidates(
        self,
        *,
        limit: int = 500,
        force: bool = False,
        planner_version: str | None = None,
        retry_abstained: bool = False,
    ) -> list[Any]:
        rows = sorted(self.rows.values(), key=lambda row: row.id)
        if retry_abstained and not force:
            queue = [row for row in rows if row.plan_state in ("abstained", "needs_review")]
            if self.strict_filter:
                queue = [
                    row
                    for row in queue
                    if self._shaped(row.plan_reason)
                    and row.id not in self.human_reviews
                    and not self._retry_gated(row.id)
                ]
            return queue[:limit]
        if not force:
            queue = [row for row in rows if row.plan_state is None or row.plan_state == "planned"]
            return queue[:limit]
        queue: list[Any] = []
        for row in rows:
            if row.plan_state not in ("linked", "needs_review", "abstained", "not_applicable"):
                continue
            reason = row.plan_reason
            if self.strict_filter:
                if not _planner_shaped(reason):
                    continue  # human-review prose: never replanned
                if planner_version and (
                    reason == f"plan_v{planner_version}"
                    or (reason or "").endswith(f"|plan_v{planner_version}")
                ):
                    continue  # already decided at this planner version
            queue.append(row)
        return queue[:limit]


class _DomainHints:
    """Minimal institution_domains stand-in: the batch host -> entity map.

    Only the one method the backfill reads; the host-matching rule itself
    (``fmd.domains.best_entity_match``) is the production implementation.
    """

    def __init__(self, by_host: dict[str, int]) -> None:
        self.by_host = by_host

    def entity_hints(self) -> dict[str, int]:
        return dict(self.by_host)


def _planner(registry, *, institution_domains: Any | None = None) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=42, canonical_name=ENTITY_NAME, state="Delhi")
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=registry.plan,
        institution_domains=institution_domains,
    )


def _summary() -> RunSummary:
    return RunSummary(run_id="plan-pass-test", stage="crawl", started_at=utcnow())


def _pass(
    harness: Harness,
    registry,
    *,
    documents: Any | None = None,
    planner: Any | None = None,
    version: str = VERSION,
    **kwargs: Any,
):
    if documents is None:
        # Default to the candidate-capable fake sharing the harness rows, so
        # every test exercises the same queue contract the real repo implements.
        documents = PassDocuments()
        documents.rows = harness.documents.rows
        documents.snapshots = harness.snapshots
    return PlanningPass(
        planner=planner or _planner(registry),
        documents=documents,
        snapshots=harness.snapshots,
        store=harness.store,
        text_sample_chars=registry.plan.phase_b.text_sample_chars,
        version=version,
        **kwargs,
    )


def _document(
    harness: Harness,
    url: str,
    *,
    role: str | None = None,
    **fields: Any,
) -> Any:
    return harness.documents.upsert(
        DocumentUpsert(url=url, domain="college.ac.in", role=role, **fields)
    )


def _seed_snapshot(harness: Harness, document: Any, body: bytes, content_type: str) -> None:
    digest = harness.store.put(body)
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(harness.store.path_for(digest)),
            content_type=content_type,
        )
    )


_PLACEMENT_TEXT = (PLAN_FIXTURES / "e2e_placement_report.txt").read_text(encoding="utf-8")


# --------------------------------------------------------------- unplanned -> planned


def test_unplanned_document_is_planned_and_becomes_extractable(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/placement-2025.pdf")
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.extraction_family == "placement_report"
    assert stored.entity_id == 42
    assert stored.plan_state == "linked"
    assert stored.plan_reason == "plan_v1"
    assert summary.counts["plan.candidates"] == 1
    assert summary.counts["planned"] == 1
    assert summary.counts["linked"] == 1
    assert summary.counts.get("still_abstained", 0) == 0
    assert summary.metadata["planner_version"] == VERSION


# --------------------------------------------------- byte-identical URLs plan once


def test_three_urls_with_same_bytes_are_one_plan_and_one_extraction(tmp_path, registry) -> None:
    """The same page under three URLs is planned once, not once per URL.

    Crawl dedupe only compares bytes within one document URL; the planning pass
    must link identical latest snapshots across documents, keep one family for
    the group, and never extract the aliases twice.
    """
    harness = Harness(tmp_path, registry)
    urls = [
        "https://bbau.ac.in/office/notice-2024.pdf",
        "https://bbau.ac.in/office/notice-2024.pdf?download=1",
        "http://bbau.ac.in/office/notice-2024.pdf",
    ]
    documents = [_document(harness, url) for url in urls]
    for document in documents:
        _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    canonical, *aliases = documents
    stored_canonical = harness.documents.get(canonical.id)
    assert stored_canonical.plan_state == "linked"
    assert stored_canonical.extraction_family == "placement_report"
    assert stored_canonical.entity_id == 42
    for alias in aliases:
        stored = harness.documents.get(alias.id)
        assert stored.plan_state == "not_applicable"
        assert (stored.plan_reason or "").startswith(f"duplicate_of:{canonical.id}")
        # Family assignment never disagrees across aliases of the same bytes.
        assert stored.extraction_family == stored_canonical.extraction_family
        assert stored.entity_id == stored_canonical.entity_id

    # One plan, one extraction: only the canonical snapshot is extractable.
    extractable = harness.snapshots.list_extractable("1.0.0", limit=10)
    assert [row.document_id for row in extractable] == [canonical.id]

    # Rows are kept: the alias URL still resolves to the same snapshot bytes.
    alias = harness.documents.get_by_url(urls[1])
    assert alias is not None and alias.id == aliases[0].id
    alias_snapshot = harness.snapshots.latest_for_document(alias.id)
    canonical_snapshot = harness.snapshots.latest_for_document(canonical.id)
    assert alias_snapshot is not None and canonical_snapshot is not None
    assert alias_snapshot.sha256 == canonical_snapshot.sha256

    assert summary.counts["linked"] == 1
    assert summary.counts["skipped_not_applicable"] == 2


def test_phase_b_reads_the_stored_snapshot_not_the_url(tmp_path, registry) -> None:
    """A recovered PDF with an opaque URL is classified from its own text."""
    harness = Harness(tmp_path, registry)
    url = "https://college.ac.in/files/FMD-2025-final.pdf"  # no family signal
    document = _document(harness, url)
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.extraction_family == "placement_report"
    assert stored.entity_id == 42
    assert stored.plan_state == "linked"


def test_defer_for_text_is_resolved_by_phase_b(tmp_path, registry) -> None:
    """A crawl-era Phase A deferral with a stored snapshot reaches Phase B."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/report-2026.pdf",
        plan_state="planned",
        plan_reason="defer_for_text",
    )
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "linked"
    assert stored.extraction_family == "placement_report"
    assert stored.entity_id == 42
    assert stored.plan_reason == "plan_v1"
    assert summary.counts["planned"] == 1
    assert summary.counts["linked"] == 1


def test_reference_hints_survive_an_awaiting_text_document(tmp_path, registry) -> None:
    """A no-text document with stored reference hints is re-affirmed at Phase A."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/report.pdf",
        extraction_family="placement_report",
        entity_id=42,
    )

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "linked"
    assert stored.extraction_family == "placement_report"
    assert stored.entity_id == 42
    assert summary.counts["linked"] == 1


# ------------------------------------------------------------------ never from nothing


def test_evidence_without_snapshot_awaits_text(tmp_path, registry) -> None:
    """A confident URL is never enough: no snapshot means awaiting_text."""
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/placement-2025.pdf")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "planned"
    assert stored.plan_reason == "defer_for_text"
    assert stored.extraction_family is None
    assert stored.entity_id is None
    assert summary.counts["awaiting_text"] == 1
    assert summary.counts.get("linked", 0) == 0
    # And extraction still cannot select it: there is nothing to read.
    assert harness.snapshots.list_extractable("1.0.0", limit=10) == []


def test_snapshot_without_a_text_layer_awaits_text(tmp_path, registry) -> None:
    """Scanned bytes have no T0 text: awaiting text, never an OCR call here."""
    from types import SimpleNamespace

    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/scan.pdf")
    _seed_snapshot(harness, document, b"%PDF-1.4 scanned image only", "application/pdf")

    summary = _summary()
    _pass(harness, registry, acquire=lambda *a, **k: SimpleNamespace(text="")).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "planned"
    assert stored.plan_reason == "defer_for_text"
    assert summary.counts["awaiting_text"] == 1


def test_textless_document_with_an_entity_hint_is_routed_to_ocr(tmp_path, registry) -> None:
    """A stored scan is never permanently refused by the T0-only pass.

    With only an entity hint the old Phase A replay could abstain
    (``family_undetected``) and the document left the queue forever. The pass
    must keep it awaiting acquisition so the OCR path owns it.
    """
    from types import SimpleNamespace

    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/office-order-17119.pdf",
        entity_id=42,
    )
    _seed_snapshot(harness, document, b"%PDF-1.4 scanned image only", "application/pdf")

    summary = _summary()
    _pass(harness, registry, acquire=lambda *a, **k: SimpleNamespace(text="")).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "planned"
    assert stored.plan_reason == "defer_for_text"
    assert stored.entity_id == 42  # the reference hint is preserved
    assert summary.counts["awaiting_text"] == 1
    assert summary.counts.get("still_abstained", 0) == 0


def test_acquisition_failure_leaves_the_row_untouched(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/placement.pdf")
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("pdftext exploded")

    summary = _summary()
    _pass(harness, registry, acquire=_boom).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state is None  # retried on the next run
    assert summary.counts["acquisition_failed"] == 1
    assert summary.counts.get("planned", 0) == 0


def test_roles_that_were_never_candidates_stay_not_applicable(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    inventory = _document(harness, "https://gov.in/ugc-list.json", role="inventory")
    navigation = _document(harness, "https://college.ac.in/", role="navigation")
    _seed_snapshot(harness, inventory, b'{"colleges": []}', "application/json")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    assert harness.documents.get(inventory.id).plan_state == "not_applicable"
    assert harness.documents.get(navigation.id).plan_state == "not_applicable"
    assert summary.counts["skipped_not_applicable"] == 2


def test_abstained_documents_carry_a_stable_reason(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/office-order-17119.pdf")
    _seed_snapshot(harness, document, b"Office order\nBy order\n", "text/plain")
    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "abstained"
    assert stored.plan_reason == "family_undetected_text|plan_v1"
    assert summary.counts["still_abstained"] == 1
    # An abstention is its own outcome, never planned (extractable) work.
    assert summary.counts.get("planned", 0) == 0
    assert summary.counts.get("linked", 0) == 0
    assert summary.metadata["reasons"] == {"family_undetected_text": 1}
    assert summary.counts["plan.reason.family_undetected_text"] == 1


def test_unsupported_registry_family_is_reported_not_guessed(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/report.pdf",
        extraction_family="bogus_family",
        entity_id=42,
    )
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "abstained"
    assert stored.plan_reason == "unsupported_family:bogus_family|plan_v1"
    assert summary.metadata["reasons"] == {"unsupported_family:bogus_family": 1}


# --------------------------------------------------------------- idempotency & flags


def test_second_run_makes_no_changes(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    planned = _document(harness, "https://college.ac.in/files/placement-2025.pdf")
    _seed_snapshot(harness, planned, _PLACEMENT_TEXT.encode(), "text/plain")
    waiting = _document(harness, "https://college.ac.in/files/scan.pdf")

    stage = _pass(harness, registry, documents=documents)
    first = _summary()
    stage.run(summary=first)
    writes_after_first = documents.set_plan_calls

    second = _summary()
    stage.run(summary=second)

    # Only the linked document is planned (extractable); the waiting one is a
    # deferral with its own counter, never planned work.
    assert first.counts["planned"] == 1
    assert first.counts["linked"] == 1
    assert first.counts["awaiting_text"] == 1
    # The waiting document's first attempt is scheduled with backoff, so the
    # second run honours the ledger instead of re-reading the same bytes.
    assert second.counts["plan.candidates"] == 1
    assert second.counts["plan.skipped_backoff"] == 1
    assert second.counts.get("awaiting_text", 0) == 0
    assert documents.set_plan_calls == writes_after_first
    assert harness.documents.get(waiting.id).plan_reason == "defer_for_text"


def test_already_planned_documents_are_not_candidates(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    linked = _document(
        harness,
        "https://college.ac.in/files/placement-2025.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="linked",
        plan_reason="plan_v1",
    )
    abstained = _document(
        harness,
        "https://college.ac.in/files/office-order.pdf",
        plan_state="abstained",
        plan_reason="family_undetected|plan_v1",
    )

    summary = _summary()
    _pass(harness, registry).run(summary=summary)

    assert summary.counts["plan.candidates"] == 0
    assert summary.counts.get("planned", 0) == 0
    assert harness.documents.get(linked.id).plan_state == "linked"
    assert harness.documents.get(abstained.id).plan_state == "abstained"


def test_dry_run_computes_counters_but_writes_nothing(tmp_path, registry) -> None:
    documents = PassDocuments()
    harness = Harness(tmp_path, registry)
    documents.rows = harness.documents.rows
    document = _document(harness, "https://college.ac.in/files/placement-2025.pdf")
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    summary = _summary()
    summary.dry_run = True
    _pass(harness, registry, documents=documents).run(summary=summary, dry_run=True)

    assert summary.counts["linked"] == 1  # the decision was computed
    assert documents.set_plan_calls == 0
    stored = harness.documents.get(document.id)
    assert stored.plan_state is None  # nothing was written
    assert stored.extraction_family is None


def test_force_replans_stale_versions_only(tmp_path, registry) -> None:
    documents = PassDocuments()
    documents.strict_filter = False  # the pass's own guards must do the filtering
    harness = Harness(tmp_path, registry)
    documents.rows = harness.documents.rows
    stale_stamp = _document(
        harness,
        "https://college.ac.in/files/a.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="linked",
        plan_reason="family_undetected|plan_v0",
    )
    crawl_era = _document(
        harness,
        "https://college.ac.in/files/b.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="linked",
        plan_reason=None,
    )
    current = _document(
        harness,
        "https://college.ac.in/files/c.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="linked",
        plan_reason="plan_v1",
    )
    human = _document(
        harness,
        "https://college.ac.in/files/d.pdf",
        extraction_family="placement_report",
        entity_id=7,
        plan_state="linked",
        plan_reason="resolved by human review (link_entity)",
    )

    summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=summary, force=True)

    assert summary.counts["plan.candidates"] == 4  # every decided row surfaced
    assert summary.counts["plan.skipped_current"] == 2  # current stamp + human prose
    assert summary.counts["linked"] == 2  # stale stamp + crawl era, replanned
    assert harness.documents.get(stale_stamp.id).plan_reason == "plan_v1"
    assert harness.documents.get(crawl_era.id).plan_reason == "plan_v1"
    # The current-version stamp and the human decision are untouched.
    assert harness.documents.get(current.id).plan_reason == "plan_v1"
    assert harness.documents.get(human.id).plan_reason == "resolved by human review (link_entity)"
    assert harness.documents.get(human.id).entity_id == 7


def test_force_respects_the_strict_candidate_queue(tmp_path, registry) -> None:
    """The repository queue itself excludes current stamps and human prose."""
    documents = PassDocuments()  # strict_filter is the default
    harness = Harness(tmp_path, registry)
    documents.rows = harness.documents.rows
    current = _document(
        harness,
        "https://college.ac.in/files/c.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="linked",
        plan_reason="plan_v1",
    )
    human = _document(
        harness,
        "https://college.ac.in/files/d.pdf",
        extraction_family="placement_report",
        entity_id=7,
        plan_state="linked",
        plan_reason="resolved by human review (link_entity)",
    )

    summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=summary, force=True)

    assert summary.counts["plan.candidates"] == 0
    assert summary.counts.get("planned", 0) == 0
    assert harness.documents.get(current.id).plan_reason == "plan_v1"
    assert harness.documents.get(human.id).plan_reason == "resolved by human review (link_entity)"


def test_retry_abstained_replans_planner_shaped_rows(tmp_path, registry) -> None:
    documents = PassDocuments()
    harness = Harness(tmp_path, registry)
    documents.rows = harness.documents.rows
    retryable = _document(
        harness,
        "https://college.ac.in/files/retry-placement.pdf",
        plan_state="abstained",
        # Current-version stamp: --force deliberately skips it, a retry must not
        # (the inputs may have changed under an unchanged planner).
        plan_reason="family_undetected|plan_v1",
    )
    _seed_snapshot(harness, retryable, _PLACEMENT_TEXT.encode(), "text/plain")
    waiting = _document(
        harness,
        "https://college.ac.in/files/retry-entity.pdf",
        plan_state="needs_review",
        plan_reason="entity_ambiguous|plan_v1",
    )

    default = _summary()
    _pass(harness, registry, documents=documents).run(summary=default)
    assert default.counts["plan.candidates"] == 0

    forced = _summary()
    _pass(harness, registry, documents=documents).run(summary=forced, force=True)
    assert forced.counts["plan.candidates"] == 0  # current stamps: nothing stale

    summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=summary, retry_abstained=1)

    assert summary.metadata["retry_abstained"] == 1
    assert summary.counts["plan.candidates"] == 1  # the bound holds
    stored = harness.documents.get(retryable.id)
    assert stored.plan_state == "linked"
    assert stored.plan_reason == "plan_v1"
    assert harness.documents.get(waiting.id).plan_state == "needs_review"

    # A retried abstention with no text is not terminal: it becomes a deferral
    # the phase-B bridge resolves once text exists.
    resumed = _summary()
    _pass(harness, registry, documents=documents).run(summary=resumed, retry_abstained=1)
    deferred = harness.documents.get(waiting.id)
    assert deferred.plan_state == "planned"
    assert deferred.plan_reason == "defer_for_text"


def test_retry_abstained_never_touches_human_decisions(tmp_path, registry) -> None:
    documents = PassDocuments()
    documents.strict_filter = False  # exercise the pass's own guard, not the SQL
    harness = Harness(tmp_path, registry)
    documents.rows = harness.documents.rows
    human = _document(
        harness,
        "https://college.ac.in/files/human.pdf",
        extraction_family="placement_report",
        entity_id=7,
        plan_state="needs_review",
        plan_reason="resolved by human review (keep entity 7)",
    )

    summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=summary, retry_abstained=10)

    assert summary.counts["plan.skipped_current"] == 1
    stored = harness.documents.get(human.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "resolved by human review (keep entity 7)"
    assert stored.entity_id == 7


def test_limit_bounds_the_run_and_resumes(tmp_path, registry) -> None:
    harness = Harness(tmp_path, registry)
    first = _document(harness, "https://college.ac.in/files/placement-2025.pdf")
    _seed_snapshot(harness, first, _PLACEMENT_TEXT.encode(), "text/plain")
    second = _document(harness, "https://college.ac.in/files/placement-2026.pdf")
    _seed_snapshot(
        harness,
        second,
        (_PLACEMENT_TEXT + "\nAcademic year 2025-26\n").encode(),
        "text/plain",
    )

    summary = _summary()
    _pass(harness, registry).run(summary=summary, limit=1)

    assert summary.counts["plan.candidates"] == 1
    assert summary.counts["linked"] == 1
    states = {row.id: harness.documents.get(row.id).plan_state for row in (first, second)}
    assert states[first.id] == "linked"
    assert states[second.id] is None  # still queued for the next run

    resumed = _summary()
    _pass(harness, registry).run(summary=resumed)
    assert resumed.counts["linked"] == 1
    assert harness.documents.get(second.id).plan_state == "linked"


# ------------------------------------------------------------- extract consumes it


def test_extract_processes_documents_the_pass_planned(tmp_path, registry) -> None:
    """Acceptance: `fmd plan` then `fmd extract` produces claims — no extract.py change."""
    text = _PLACEMENT_TEXT
    router = build_router(registry.models, mock=True, fixtures_dir=PLAN_LLM_FIXTURES)
    harness = Harness(tmp_path, registry, router=router)
    harness.orchestrator.planner = _planner(registry)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    document = _document(harness, "https://college.ac.in/files/placement-2025.pdf")
    _seed_snapshot(harness, document, text.encode(), "text/plain")

    # Before the pass, extraction has nothing to read: the document is unplanned.
    before = harness.orchestrator.extract(limit=5)
    assert before.counts.get("extracted", 0) == 0
    assert harness.claims.rows == []

    plan_summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=plan_summary)
    assert harness.documents.get(document.id).plan_state == "linked"
    after = harness.orchestrator.extract(limit=5)
    assert after.counts["extracted"] == 1
    assert after.counts["claims"] > 0
    assert {row.entity_id for row in harness.claims.rows} == {42}


def test_pass_run_summary_is_ledger_shaped(tmp_path, registry) -> None:
    """The summary prints as the single JSON object the run ledger persists."""
    import json

    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/placement-2025.pdf")
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")

    summary = _summary()
    _pass(harness, registry).run(summary=summary)
    summary.finish()
    payload = json.loads(summary.as_json())

    assert payload["stage"] == "crawl"  # pipeline_runs.stage is a closed set
    assert payload["metadata"]["stage_detail"] == "planning_pass"
    for counter in ("planned", "linked", "plan.candidates"):
        assert counter in payload["counts"]
    assert payload["metadata"]["reasons"] == {}


# ------------------------------------------------------- scheduled abstain retry


def test_retry_abstained_is_scheduled_and_bounded(tmp_path, registry) -> None:
    """A no-family abstention gets one backoff row, then a terminal verdict.

    The same text digest at the same planner version cannot decide differently,
    so the second attempt settles ``family_undetected_exhausted`` instead of
    buying another slot for the same bytes.
    """
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/notes.pdf")
    _seed_snapshot(
        harness,
        document,
        b"Lorem ipsum dolor sit amet, consectetur adipiscing elit.\n",
        "text/plain",
    )
    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    planner_pass = _pass(harness, registry, documents=documents, retry_policy=policy)

    first = _summary()
    planner_pass.run(summary=first)
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "abstained"
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1
    assert retry.terminal is False

    # backoff 0 ⇒ due immediately; the retry run re-decides, finds the same
    # text digest at the same version, and settles the reason as terminal.
    second = _summary()
    planner_pass.run(summary=second, retry_abstained=True)
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1 and retry.terminal is True
    assert reason_code(retry.last_reason) == "family_undetected_exhausted"
    stored = harness.documents.get(document.id)
    assert (stored.plan_reason or "").startswith("family_undetected_exhausted")

    # Bounded: a terminal row is no longer a candidate, it does not loop.
    third = _summary()
    planner_pass.run(summary=third, retry_abstained=True)
    assert third.counts.get("plan.candidates", 0) == 0
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1 and retry.terminal is True


def test_changed_text_digest_starts_a_fresh_family_undetected_series(tmp_path, registry) -> None:
    """New text is new information: the exhausted bound does not carry over."""
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/opaque.pdf")
    _seed_snapshot(harness, document, b"Lorem ipsum dolor sit amet.\n", "text/plain")
    policy = RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    planner_pass = _pass(harness, registry, documents=documents, retry_policy=policy)

    planner_pass.run(summary=_summary())
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1 and not retry.terminal

    # The document is re-acquired: a new snapshot with different text.
    _seed_snapshot(
        harness, document, b"Consectetur adipiscing elit, sed do eiusmod.\n", "text/plain"
    )
    planner_pass.run(summary=_summary(), retry_abstained=True)
    retry = documents.get_retry(document.id, stage="plan")
    # The stored attempt described other bytes: the series restarted at one
    # instead of settling on the old digest.
    assert retry is not None and retry.attempts == 1 and retry.terminal is False
    assert "|fp:" in (retry.last_reason or "")

    planner_pass.run(summary=_summary(), retry_abstained=True)
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert reason_code(retry.last_reason) == "family_undetected_exhausted"


def test_a_new_planner_version_reopens_a_settled_family_undetected_row(tmp_path, registry) -> None:
    """A settled no-family row is re-decided by --force at a new planner version."""
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/opaque-versioned.pdf")
    _seed_snapshot(harness, document, b"Lorem ipsum dolor sit amet.\n", "text/plain")
    policy = RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots

    old = _pass(harness, registry, documents=documents, retry_policy=policy, version="1")
    old.run(summary=_summary())
    old.run(summary=_summary(), retry_abstained=True)
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert (harness.documents.get(document.id).plan_reason or "").endswith("plan_v1")

    # The planner changed: force re-decides the same bytes at the new version
    # with a fresh bounded series (a terminal row never silently blocks it).
    new = _pass(harness, registry, documents=documents, retry_policy=policy, version="2")
    summary = _summary()
    new.run(summary=summary, force=True)
    stored = harness.documents.get(document.id)
    assert (stored.plan_reason or "").startswith("family_undetected_text")
    assert (stored.plan_reason or "").endswith("plan_v2")
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1 and retry.terminal is False


def test_administrative_shape_settles_the_ledger_on_the_first_read(tmp_path, registry) -> None:
    """A document whose cover names an administrative shape is never retried."""
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/Rules_Hostels_2026.pdf")
    _seed_snapshot(
        harness,
        document,
        b"HOSTEL RULES\n1. Residents must carry their identity card.\n",
        "text/plain",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    planner_pass = _pass(harness, registry, documents=documents)

    planner_pass.run(summary=_summary())
    stored = harness.documents.get(document.id)
    assert (stored.plan_reason or "").startswith("not_programme_evidence")
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True

    again = _summary()
    planner_pass.run(summary=again, retry_abstained=True)
    assert again.counts.get("plan.candidates", 0) == 0
    assert again.counts["plan.skipped_terminal"] == 1


def test_entity_ambiguity_is_bounded_and_not_reprocessed_after_the_bound(
    tmp_path, registry
) -> None:
    """A needs_review entity ambiguity consumes attempts and then stops queueing.

    The plan row is already ``needs_review``; treating it as terminal cleared the
    retry row, so every ``--retry-abstained`` cycle read the same bytes again
    with no new information. It now goes through the bounded ledger like any
    other unresolved hint, and the exhausted row keeps it out of the queue.
    """
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/ambiguous-fee-order.pdf",
        plan_state="needs_review",
        plan_reason="entity_ambiguous|plan_v1",
    )
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")
    twin = ENTITY_NAME
    ambiguous = DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=1, canonical_name=twin, state="Delhi"),
            EntityCandidate(entity_id=2, canonical_name=twin, state="Delhi"),
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=registry.plan,
    )
    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    planner_pass = _pass(
        harness, registry, documents=documents, planner=ambiguous, retry_policy=policy
    )

    for attempt in (1, 2):
        summary = _summary()
        planner_pass.run(summary=summary, retry_abstained=10)
        assert summary.counts["needs_review"] == 1
        stored = harness.documents.get(document.id)
        assert stored.plan_state == "needs_review"
        retry = documents.get_retry(document.id, stage="plan")
        assert retry is not None and retry.attempts == attempt
        assert retry.last_reason.startswith("entity_ambiguous")

    # The bound is spent: the row is parked with the specific reason and the
    # queue no longer offers it, so no bytes are read again.
    third = _summary()
    planner_pass.run(summary=third, retry_abstained=10)
    assert third.counts.get("plan.candidates", 0) == 0
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "entity_ambiguous"


# ------------------------------------------------- retry ledger honoured by plan


def test_plan_skips_a_document_in_backoff_even_with_retry_abstained(tmp_path, registry) -> None:
    """A scheduled attempt is not due: the pass must not read the bytes again."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/deferred.pdf",
        plan_state="planned",
        plan_reason="defer_for_text",
    )
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.record_retry(
        document.id,
        stage="plan",
        reason="defer_for_text",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )

    summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=summary, retry_abstained=10)

    assert summary.counts["plan.skipped_backoff"] == 1
    assert summary.counts.get("planned", 0) == 0
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "planned"
    assert stored.plan_reason == "defer_for_text"


def test_plan_parks_a_document_at_the_retry_bound(tmp_path, registry) -> None:
    """An exhausted retry row is the human queue's, never re-read forever."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/stuck.pdf",
        plan_state="planned",
        plan_reason="defer_for_text",
    )
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    for reason in ("entity_unresolved", "entity_ambiguous"):
        documents.record_retry(
            document.id,
            stage="plan",
            reason=reason,
            max_attempts=2,
            backoff_s=0,
            max_backoff_s=0,
        )

    summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=summary)

    assert summary.counts["plan.parked_exhausted"] == 1
    assert summary.counts.get("planned", 0) == 0
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "entity_ambiguous"  # the last reason


def test_awaiting_text_records_a_retry_row(tmp_path, registry) -> None:
    """A phase-B deferral is an attempt: backoff now, park at the bound."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/no-snapshot.pdf",
        plan_state="planned",
        plan_reason="defer_for_text",
    )
    policy = RetryPolicy(max_attempts=2, backoff_s=3600, max_backoff_s=3600)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    planner_pass = _pass(harness, registry, documents=documents, retry_policy=policy)

    first = _summary()
    planner_pass.run(summary=first)
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1
    assert retry.last_reason == "defer_for_text"
    assert retry.terminal is False  # a host condition keeps its backoff
    assert harness.documents.get(document.id).plan_state == "planned"

    # Second run: the backoff is honoured instead of re-reading the document.
    second = _summary()
    planner_pass.run(summary=second)
    assert second.counts["plan.skipped_backoff"] == 1
    assert documents.get_retry(document.id, stage="plan").attempts == 1


# ------------------------------------------- terminal verdicts settle the ledger


def test_terminal_refusal_settles_the_ledger_and_is_not_re_decided(tmp_path, registry) -> None:
    """A content refusal is an answer: terminal row, never re-planned."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/orthopaedic-notice.pdf",
        extraction_family="placement_report",
        entity_id=42,
    )
    _seed_snapshot(
        harness,
        document,
        b"Total knee arthroplasty is an orthopaedic procedure.\nRehabilitation follows surgery.\n",
        "text/plain",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    planner_pass = _pass(
        harness,
        registry,
        documents=documents,
        retry_policy=RetryPolicy(max_attempts=2, backoff_s=3600, max_backoff_s=3600),
    )

    summary = _summary()
    planner_pass.run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "abstained"
    assert (stored.plan_reason or "").startswith("not_mlt_relevant")
    # The verdict is recorded on the document AND kept in the ledger as
    # terminal: deleting the row would re-arm it as "never retried".
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert summary.counts["plan.settled_terminal"] == 1

    again = _summary()
    planner_pass.run(summary=again, retry_abstained=10)
    assert again.counts.get("plan.candidates", 0) == 0
    # Held by the terminal row, not re-read: the retry bound is not consumed.
    assert again.counts["plan.skipped_terminal"] == 1
    assert again.counts.get("planned", 0) == 0


def test_terminal_ambiguity_is_parked_with_a_terminal_row(tmp_path, registry) -> None:
    """ambiguous_family is a decision (needs_review), not a retryable attempt."""
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/notice-2025")
    _seed_snapshot(
        harness,
        document,
        b"tuition fee per annum as approved\nsanctioned intake number of seats as notified\n",
        "text/plain",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    planner_pass = _pass(harness, registry, documents=documents)

    summary = _summary()
    planner_pass.run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert (stored.plan_reason or "").startswith("ambiguous_family")
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert summary.counts["plan.settled_terminal"] == 1

    again = _summary()
    planner_pass.run(summary=again, retry_abstained=10)
    assert again.counts.get("plan.candidates", 0) == 0
    assert again.counts["plan.skipped_terminal"] == 1


def test_force_re_decides_a_terminal_row(tmp_path, registry) -> None:
    """--force is the only way back from a settled verdict."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/settled-force.pdf",
        plan_state="abstained",
        plan_reason="family_undetected|plan_v0",  # stale: --force selects it
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.settle_retry(document.id, stage="plan", reason="family_undetected")
    planner_pass = _pass(harness, registry, documents=documents)

    # Without --force the settled row is held, even in retry mode.
    held = _summary()
    planner_pass.run(summary=held, retry_abstained=10)
    assert held.counts.get("plan.candidates", 0) == 0
    assert held.counts["plan.skipped_terminal"] == 1

    forced = _summary()
    planner_pass.run(summary=forced, force=True)

    assert forced.counts["plan.candidates"] == 1
    # Re-decided, but not extractable: awaiting text has its own counter and
    # is never reported as planned work.
    assert forced.counts.get("planned", 0) == 0
    assert forced.counts["awaiting_text"] == 1
    # The re-decision was a host-condition outcome, so the row re-armed.
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is False and retry.attempts == 1


def test_404_document_is_rejected_and_never_planned(tmp_path, registry) -> None:
    """A dead URL is terminal: recorded as rejected, row dropped, never queued."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/gone.pdf",
        http_status=404,
        plan_state="planned",
        plan_reason="defer_for_text",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.record_retry(
        document.id,
        stage="plan",
        reason="defer_for_text",
        max_attempts=5,
        backoff_s=3600,
        max_backoff_s=3600,
    )
    planner_pass = _pass(harness, registry, documents=documents)

    summary = _summary()
    planner_pass.run(summary=summary)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "not_applicable"
    assert stored.plan_reason == "http_404"
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert summary.counts["plan.rejected_http"] == 1

    writes = documents.set_plan_calls
    for kwargs in ({}, {"force": True}, {"retry_abstained": 10}):
        again = _summary()
        planner_pass.run(summary=again, **kwargs)
        assert again.counts.get("plan.candidates", 0) == 0
    # Idempotent: the settled row is never rewritten.
    assert documents.set_plan_calls == writes


# --------------------------------------- entity hint backfill and terminal reopen


def test_missing_entity_is_backfilled_from_an_unambiguous_host(tmp_path, registry) -> None:
    """The institution graph's host answer becomes durable document input."""
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/hint.pdf")
    planner = _planner(registry, institution_domains=_DomainHints({"www.college.ac.in": 42}))

    summary = _summary()
    _pass(harness, registry, planner=planner).run(summary=summary)

    assert harness.documents.get(document.id).entity_id == 42
    assert summary.counts["plan.entity_backfilled"] == 1

    # Idempotent: the hint is an input, not a per-run counter.
    again = _summary()
    _pass(harness, registry, planner=planner).run(summary=again)
    assert again.counts.get("plan.entity_backfilled", 0) == 0


def test_ambiguous_host_is_never_backfilled(tmp_path, registry) -> None:
    """Two entities on the same normalised host: no guess, entity stays NULL."""
    harness = Harness(tmp_path, registry)
    document = _document(harness, "https://college.ac.in/files/tied.pdf")
    planner = _planner(
        registry,
        institution_domains=_DomainHints({"college.ac.in": 1, "www.college.ac.in": 2}),
    )

    summary = _summary()
    _pass(harness, registry, planner=planner).run(summary=summary)

    assert harness.documents.get(document.id).entity_id is None
    assert summary.counts.get("plan.entity_backfilled", 0) == 0


def test_terminal_verdict_reopens_once_when_an_entity_hint_arrives(tmp_path, registry) -> None:
    """A settled verdict re-decides when the entity it never had appears.

    The old row carries no settlement fingerprint (it predates one), so the
    newly available hint is the improvement that justifies one re-decision.
    The re-settled verdict records the input: the same hint does not re-open it.
    """
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/orthopaedic-notice.pdf",
        extraction_family="placement_report",
    )
    _seed_snapshot(
        harness,
        document,
        b"Total knee arthroplasty is an orthopaedic procedure.\nRehabilitation follows surgery.\n",
        "text/plain",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    documents.settle_retry(document.id, stage="plan", reason="not_mlt_relevant")
    planner = _planner(registry, institution_domains=_DomainHints({"college.ac.in": 42}))
    planner_pass = _pass(harness, registry, documents=documents, planner=planner)

    first = _summary()
    planner_pass.run(summary=first, retry_abstained=10)

    stored = harness.documents.get(document.id)
    assert stored.entity_id == 42
    assert (stored.plan_reason or "").startswith("not_mlt_relevant")
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert "ent_42" in (retry.last_reason or "")
    assert first.counts["plan.entity_backfilled"] == 1
    assert first.counts["plan.terminal_reopened"] == 1

    # The verdict was re-settled on the new input: no second re-open.
    second = _summary()
    planner_pass.run(summary=second, retry_abstained=10)
    assert second.counts.get("plan.terminal_reopened", 0) == 0
    assert second.counts["plan.skipped_terminal"] == 1


def test_a_new_planner_version_reopens_a_settled_verdict_once(tmp_path, registry) -> None:
    """The settlement fingerprint carries the planner version, not only the hint."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/orthopaedic-versioned.pdf",
        extraction_family="placement_report",
    )
    _seed_snapshot(
        harness,
        document,
        b"Total knee arthroplasty is an orthopaedic procedure.\nRehabilitation follows surgery.\n",
        "text/plain",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots

    old = _pass(harness, registry, documents=documents, version="1")
    old.run(summary=_summary())
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True

    new = _pass(harness, registry, documents=documents, version="2")
    bumped = _summary()
    new.run(summary=bumped, retry_abstained=10)
    assert bumped.counts["plan.terminal_reopened"] == 1

    again = _summary()
    new.run(summary=again, retry_abstained=10)
    assert again.counts.get("plan.terminal_reopened", 0) == 0


def test_legacy_terminal_refusal_is_not_reopened_by_an_entity_hint(tmp_path, registry) -> None:
    """A refusal is a content answer: a later hint does not buy a re-read.

    The terminal row predates fingerprints (empty ``last_reason``). It must not
    be treated as "never decided": the document's plan reason already says the
    text was refused, and the entity hint is not an input of that verdict.
    """
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/refused-notice.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="abstained",
        plan_reason="not_mlt_relevant|plan_v1",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    documents.settle_retry(document.id, stage="plan", reason=None)

    summary = _summary()
    _pass(harness, registry, documents=documents).run(summary=summary, retry_abstained=10)

    assert summary.counts.get("plan.terminal_reopened", 0) == 0
    assert summary.counts["plan.terminal_reopened.refusal"] == 0
    assert summary.counts["plan.terminal_settled.refusal"] == 1
    assert summary.counts["plan.skipped_terminal"] == 1
    row = documents.get_retry(document.id, stage="plan")
    assert row is not None and row.terminal is True and row.last_reason is None


def test_a_new_planner_version_reopens_a_settled_refusal(tmp_path, registry) -> None:
    """The rules are the one input a refusal still answers to."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/refused-versioned.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="abstained",
        plan_reason="not_mlt_relevant|plan_v1",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    documents.settle_retry(
        document.id,
        stage="plan",
        reason=reason_with_settlement("not_mlt_relevant", planner_version="1", entity_hint=None),
    )

    summary = _summary()
    _pass(harness, registry, documents=documents, version="2").run(
        summary=summary, retry_abstained=10
    )

    assert summary.counts["plan.terminal_reopened"] == 1
    assert summary.counts["plan.terminal_reopened.refusal"] == 1
    assert summary.counts["plan.terminal_settled.refusal"] == 0


def test_terminal_refusal_fingerprinted_to_other_bytes_is_reopened(tmp_path, registry) -> None:
    """A fingerprint that names an attempt on other bytes is not a settlement.

    The text digest is part of the attempt fingerprint: a row carrying one for
    a different read must not be trusted as "these inputs already answered".
    """
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/refused-other-bytes.pdf",
        extraction_family="placement_report",
        entity_id=42,
        plan_state="abstained",
        plan_reason="not_mlt_relevant|plan_v1",
    )
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    documents.settle_retry(
        document.id,
        stage="plan",
        reason=reason_with_fingerprint(
            "not_mlt_relevant", text_digest="a" * 64, planner_version="2"
        ),
    )

    summary = _summary()
    _pass(harness, registry, documents=documents, version="2").run(
        summary=summary, retry_abstained=10
    )

    assert summary.counts["plan.terminal_reopened"] == 1
    assert summary.counts["plan.terminal_reopened.refusal"] == 1


# ------------------------------------------------------- limbo -> terminal/review


def test_missing_family_document_with_text_and_entity_settles_terminal(tmp_path, registry) -> None:
    """A readable no-family document with an entity is bounded, never limbo.

    First read: family detection runs on the stored text and records the
    attempt. The same digest at the same planner version cannot answer
    differently, so the second read settles ``family_undetected_exhausted``
    (terminal) instead of holding a backoff slot forever. The corpus count
    then reports it as settled, not as growing unplanned backlog.
    """
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/opaque-notice.pdf",
        entity_id=42,
        plan_state="abstained",
        plan_reason="family_undetected",
    )
    _seed_snapshot(
        harness,
        document,
        b"Lorem ipsum dolor sit amet, consectetur adipiscing elit.\n",
        "text/plain",
    )
    policy = RetryPolicy(max_attempts=5, backoff_s=0, max_backoff_s=0)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    planner_pass = _pass(harness, registry, documents=documents, retry_policy=policy)

    first = _summary()
    planner_pass.run(summary=first, retry_abstained=10)
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1 and retry.terminal is False
    assert documents.count_unplanned().get("missing_family") == 1

    second = _summary()
    planner_pass.run(summary=second, retry_abstained=10)
    stored = harness.documents.get(document.id)
    assert (stored.plan_reason or "").startswith("family_undetected_exhausted")
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert second.counts["plan.settled_terminal"] == 1
    counts = documents.count_unplanned()
    assert counts.get("settled") == 1
    assert counts.get("missing_family", 0) == 0


def test_needs_review_document_is_adjudicated_or_parked(tmp_path, registry) -> None:
    """The review queue has a consumer: every re-read clears or parks its row.

    Document A has an entity hint and matching text, so the existing planner
    adjudicates it into a link (``plan.review_cleared``). Document B mentions
    two indistinguishable institutions, so its bounded attempts are spent and
    it is parked with a terminal reason (``plan.review_parked``) instead of
    staying a holding state with no consumer.
    """
    harness = Harness(tmp_path, registry)
    cleared = _document(
        harness,
        "https://college.ac.in/files/review-family-fee.pdf",
        entity_id=42,
        plan_state="needs_review",
        plan_reason="ambiguous_family|plan_v1",
    )
    parked = _document(
        harness,
        "https://college.ac.in/files/review-entity-fee.pdf",
        plan_state="needs_review",
        plan_reason="entity_ambiguous|plan_v1",
    )
    _seed_snapshot(harness, cleared, _PLACEMENT_TEXT.encode(), "text/plain")
    _seed_snapshot(harness, parked, (_PLACEMENT_TEXT + "\nAppendix.").encode(), "text/plain")
    twin = DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=1, canonical_name=ENTITY_NAME, state="Delhi"),
            EntityCandidate(entity_id=2, canonical_name=ENTITY_NAME, state="Delhi"),
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=registry.plan,
    )
    policy = RetryPolicy(max_attempts=2, backoff_s=0, max_backoff_s=0)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    planner_pass = _pass(harness, registry, documents=documents, planner=twin, retry_policy=policy)

    first = _summary()
    planner_pass.run(summary=first, retry_abstained=10)
    assert first.counts["plan.review_cleared"] == 1
    assert first.counts["plan.review_parked"] == 1
    assert first.metadata["plan_outcomes"] == {
        "newly_linked": 1,
        "newly_settled": 0,
        "review_cleared": 1,
        "review_parked": 1,
        "review_settled": 0,
        "review_reopened": 0,
    }
    assert harness.documents.get(cleared.id).plan_state == "linked"

    # Second bounded attempt for B: budget spent, parked and settled terminal.
    second = _summary()
    planner_pass.run(summary=second, retry_abstained=10)
    stored = harness.documents.get(parked.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "entity_ambiguous"
    retry = documents.get_retry(parked.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert documents.count_unplanned().get("parked") == 1


# ------------------------------------------- needs_review consumer (fingerprint reopen)

_BOTANY_SYLLABUS = """\
Ph.D. BOTANY
Syllabus 2024
Paper I: Research Methodology
Paper II: Microbiology and Plant Pathology
Unit 1: Microbiology - 6 credits
Unit 2: Biochemistry - 9 credits
Unit 3: Plant Pathology - 5 credits
Unit 4: Plant Anatomy and Taxonomy
"""


def _spy_on_plan(planner: DocumentPlanner) -> dict[str, int]:
    """Count planner.plan calls on a real planner (no behaviour change)."""
    calls = {"n": 0}
    original = planner.plan

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original(*args, **kwargs)

    planner.plan = spy  # type: ignore[method-assign]
    return calls


def _twin_planner(registry: Any) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=1, canonical_name=ENTITY_NAME, state="Delhi"),
            EntityCandidate(entity_id=2, canonical_name=ENTITY_NAME, state="Delhi"),
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=registry.plan,
    )


def test_settled_needs_review_reopens_when_the_entity_hint_arrives(tmp_path, registry) -> None:
    """A parked verdict re-decides once its entity hint appears, then links.

    The first re-decision spends the single bounded attempt and settles the
    row with its deciding inputs recorded (no hint, the snapshot digest it
    was read from). Unchanged inputs are never re-read. When the institution
    graph backfills the hint, the settlement is stale: exactly one
    re-decision, and the existing planner rules link the document.
    """
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/review-hint-arrives.pdf",
        plan_state="needs_review",
        plan_reason="entity_ambiguous|plan_v1",
    )
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")
    snapshot_sha = harness.snapshots.latest_for_document(document.id).sha256
    policy = RetryPolicy(max_attempts=1, backoff_s=0, max_backoff_s=0)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots

    twin = _twin_planner(registry)
    first = _summary()
    _pass(harness, registry, documents=documents, planner=twin, retry_policy=policy).run(
        summary=first, retry_abstained=10
    )
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert first.counts["plan.review_parked.entity_ambiguous"] == 1
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True and retry.attempts == 1
    assert "ent_none" in (retry.last_reason or "")
    assert f"txt_{snapshot_sha[:12]}" in (retry.last_reason or "")

    # Unchanged inputs (same hint-less document, same bytes, same version):
    # the bound is spent and settled, so nothing is read again.
    unchanged = _summary()
    _pass(harness, registry, documents=documents, planner=twin, retry_policy=policy).run(
        summary=unchanged, retry_abstained=10
    )
    assert unchanged.counts.get("plan.candidates", 0) == 0
    assert unchanged.counts["plan.skipped_terminal"] == 1
    assert documents.get_retry(document.id, stage="plan").attempts == 1

    # The hint arrives (host now maps to one institution): one re-decision.
    hinted = _planner(registry, institution_domains=_DomainHints({"college.ac.in": 42}))
    linked = _summary()
    _pass(harness, registry, documents=documents, planner=hinted, retry_policy=policy).run(
        summary=linked, retry_abstained=10
    )
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "linked"
    assert stored.entity_id == 42
    assert linked.counts["plan.review_reopened"] == 1
    assert linked.counts["plan.review_reopened.entity_ambiguous"] == 1
    assert linked.counts["plan.review_cleared.linked"] == 1
    assert linked.metadata["plan_outcomes"]["review_cleared"] == 1
    assert documents.get_retry(document.id, stage="plan") is None


def test_unchanged_needs_review_is_not_reread_until_the_text_changes(tmp_path, registry) -> None:
    """Snapshot digest is a settlement input: new bytes re-open, same bytes do not."""
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/review-text-changes.pdf",
        entity_id=42,
    )
    _seed_snapshot(
        harness,
        document,
        b"tuition fee per annum as approved\nsanctioned intake number of seats as notified\n",
        "text/plain",
    )
    planner = _planner(registry)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    planner_pass = _pass(harness, registry, documents=documents, planner=planner)

    first = _summary()
    planner_pass.run(summary=first)
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert (stored.plan_reason or "").startswith("ambiguous_family")
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True

    calls = _spy_on_plan(planner)
    unchanged = _summary()
    planner_pass.run(summary=unchanged, retry_abstained=10)
    assert calls["n"] == 0  # spy: unchanged inputs are never re-read
    assert unchanged.counts.get("plan.candidates", 0) == 0
    assert unchanged.counts["plan.skipped_terminal"] == 1
    assert unchanged.counts.get("plan.review_cleared", 0) == 0
    assert unchanged.counts.get("plan.review_parked", 0) == 0

    # A re-acquired snapshot is a changed input: exactly one re-decision,
    # which links the document under the same planner version and hint.
    _seed_snapshot(harness, document, _PLACEMENT_TEXT.encode(), "text/plain")
    changed = _summary()
    planner_pass.run(summary=changed, retry_abstained=10)
    assert calls["n"] >= 1
    stored = harness.documents.get(document.id)
    assert stored.plan_state == "linked"
    assert stored.entity_id == 42
    assert changed.counts["plan.review_reopened.ambiguous_family"] == 1
    assert changed.counts["plan.review_cleared.linked"] == 1


def test_mlt_relevance_ambiguous_stays_parked_never_a_terminal_refusal(tmp_path, registry) -> None:
    """Ambiguous relevance is a question for review, not a settled refusal.

    The re-decision keeps ``needs_review`` with the specific reason counted
    as still-parked (never ``review_settled`` / a refusal state), records
    its deciding inputs, and is then bounded: unchanged inputs are not
    re-read on the next cycle.
    """
    harness = Harness(tmp_path, registry)
    document = _document(
        harness,
        "https://college.ac.in/files/review-relevance.pdf",
        extraction_family="curriculum",
        entity_id=42,
        plan_state="needs_review",
        plan_reason="entity_ambiguous|plan_v1",
    )
    _seed_snapshot(harness, document, _BOTANY_SYLLABUS.encode(), "text/plain")
    snapshot_sha = harness.snapshots.latest_for_document(document.id).sha256
    planner = _planner(registry)
    documents = PassDocuments()
    documents.rows = harness.documents.rows
    documents.snapshots = harness.snapshots
    planner_pass = _pass(harness, registry, documents=documents, planner=planner)

    summary = _summary()
    planner_pass.run(summary=summary, retry_abstained=10)

    stored = harness.documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert (stored.plan_reason or "").startswith("mlt_relevance_ambiguous")
    assert not is_admission_refusal(stored.plan_reason)
    assert summary.counts["plan.review_parked.mlt_relevance_ambiguous"] == 1
    assert summary.counts.get("plan.review_settled", 0) == 0
    assert summary.counts.get("plan.review_cleared", 0) == 0
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert "ent_42" in (retry.last_reason or "")
    assert f"txt_{snapshot_sha[:12]}" in (retry.last_reason or "")

    # Bounded: the same settled inputs buy no second read.
    calls = _spy_on_plan(planner)
    again = _summary()
    planner_pass.run(summary=again, retry_abstained=10)
    assert calls["n"] == 0
    assert again.counts.get("plan.candidates", 0) == 0
