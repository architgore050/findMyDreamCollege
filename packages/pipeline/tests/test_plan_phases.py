"""Two-phase planner: Phase A defers, Phase B reads text (no network, no DB).

``FEE_TEXT`` is a genuine student fee structure naming its institution; the
URLs are deliberately ordinary so Phase A cannot rely on a filename that
already contains the answer. ``ADMIN_FEE_COVER`` is the cover/index of the
real administrative order observed on RUHS ("Guidelines … Fee for recognition
of Institution as Research Centre for Ph.D. Course") — it is the mandatory
negative case: its "fee" words are institution-paid charges, so it defers on
the URL token and then abstains once the text is read (W1 2026-11-18).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from test_orchestrate_support import MemoryDocuments

from fmd.db.repositories import DocumentRecord, DocumentUpsert
from fmd.er import EntityCandidate, ERConfig
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.plan import PlanStage
from fmd.plan import DocumentPlan, DocumentPlanner
from fmd.plan.planner import DEFER_CODE

FIXTURES = Path(__file__).parent / "fixtures" / "plan"
FEE_TEXT = (FIXTURES / "fee_structure_notice.txt").read_text(encoding="utf-8")
ADMIN_FEE_COVER = (FIXTURES / "fee_structure_cover.txt").read_text(encoding="utf-8")
NOISE_TEXT = (FIXTURES / "noise_office_order.txt").read_text(encoding="utf-8")
ENTITY_NAME = "Demo University of Health Sciences"
PLACEMENT_TEXT = (FIXTURES / "placement_report.txt").read_text(encoding="utf-8")


def _config() -> ERConfig:
    return ERConfig.from_mapping(
        {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
    )


def _planner(candidates: list[EntityCandidate] | None = None) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: list(candidates or []),
        er_config=_config(),
    )


def _document(url: str) -> SimpleNamespace:
    return SimpleNamespace(id=1, url=url, source_id=None, extraction_family=None, entity_id=None)


@dataclass
class _Snapshot:
    id: int
    document_id: int
    sha256: str
    content_type: str = "application/pdf"


@dataclass
class _Store:
    data: dict[str, bytes]
    calls: int = 0

    def get(self, sha: str) -> bytes:
        self.calls += 1
        return self.data[sha]


@dataclass
class _Snapshots:
    rows: list[_Snapshot] = field(default_factory=list)

    def list_without_extraction(self, tool_version=None, limit=100):
        return list(self.rows)[:limit]


def _stage(
    planner: DocumentPlanner,
    documents: MemoryDocuments,
    snapshots: _Snapshots,
    store: _Store,
    pages: int = 3,
):
    acquired: list[str] = []

    def acquire(data, *, content_type=None, policy=None, snapshot_sha256=None):
        acquired.append(content_type or "")
        return SimpleNamespace(text=data.decode("utf-8"), page_map=[object()] * pages)

    stage = PlanStage(
        planner=planner,
        documents=documents,
        snapshots=snapshots,
        store=store,
        acquire=acquire,
        text_sample_chars=4000,
    )
    return stage, acquired


def _stage_with_text_sample(planner: DocumentPlanner, text: str) -> list[int]:
    """Run one deferred document through a stage and record planner samples."""
    seen: list[int] = []

    class _Recording(DocumentPlanner):
        def plan(self, document, **kwargs):
            seen.append(len(kwargs.get("text_sample") or ""))
            return super().plan(document, **kwargs)

    recording = _Recording(
        candidates_provider=planner.candidates_provider,
        er_config=_config(),
        plan_config=None,
    )
    recording.thresholds = planner.thresholds
    documents = MemoryDocuments()
    row = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/uploads/placement.pdf",
            domain="example.ac.in",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    sha = "b" * 64
    stage, _ = _stage(
        recording,
        documents,
        _Snapshots([_Snapshot(1, row.id, sha)]),
        _Store({sha: text.encode()}),
    )
    stage.run(summary=RunSummary(run_id="window", stage="extract", started_at=utcnow()))
    return seen


def test_plan_stage_reads_the_full_text_when_relevance_is_on() -> None:
    from dataclasses import replace as dataclass_replace

    from fmd.plan.gates import RelevanceRules

    text = ("policy filler without programme words\n" * 400)[:6000]
    planner = _planner()
    planner.thresholds = dataclass_replace(
        planner.thresholds, relevance=RelevanceRules(enabled=True)
    )

    seen = _stage_with_text_sample(planner, text)

    assert seen == [len(text)]
    assert seen[0] > 4000


def test_plan_stage_keeps_the_bounded_sample_when_relevance_is_off() -> None:
    text = ("policy filler without programme words\n" * 400)[:6000]
    planner = _planner()

    seen = _stage_with_text_sample(planner, text)

    assert seen == [4000]


def test_plan_stage_bounds_ambiguous_relevance_instead_of_settling_it() -> None:
    """UNKNOWN relevance is a question at extract time too: bounded, not terminal.

    The planner parks the document ``needs_review``; the ledger records a
    fingerprinted attempt carrying the deciding signal instead of settling it as
    a content verdict on first sight, so a changed text or signal can re-open it.
    """
    from dataclasses import replace as dataclass_replace

    from fmd.plan.gates import RelevanceRules

    text = (
        "M.Sc. MICROBIOLOGY\nSemester I\nPaper 1: General Microbiology\n"
        "Paper 2: Biochemistry\nPaper 3: Pathology and Immunology\n"
    )
    documents = MemoryDocuments()
    document = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/files/msc-microbiology.pdf",
            domain="example.ac.in",
            extraction_family="curriculum",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    sha = "c" * 64
    planner = _planner()
    planner.thresholds = dataclass_replace(
        planner.thresholds, relevance=RelevanceRules(enabled=True)
    )
    stage, _ = _stage(
        planner,
        documents,
        _Snapshots([_Snapshot(1, document.id, sha)]),
        _Store({sha: text.encode()}),
    )

    stage.run(summary=RunSummary(run_id="ambiguous-stage", stage="extract", started_at=utcnow()))

    stored = documents.get(document.id)
    assert stored.plan_state == "needs_review"
    assert (stored.plan_reason or "").startswith("mlt_relevance_ambiguous")
    retry = documents.get_retry(document.id, stage="plan")
    assert retry is not None and retry.attempts == 1 and retry.terminal is False
    assert (retry.last_reason or "").startswith("mlt_relevance_ambiguous|fp:")
    assert ":fam_curriculum" in retry.last_reason


def test_ambiguous_url_defers_then_text_plans_family_and_entity() -> None:
    url = "https://example.ac.in/uploads/fee-2025.pdf"
    document = _document(url)
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME, state="Delhi")])

    phase_a = planner.plan(document, phase="a")
    assert phase_a.state == "defer_for_text"
    assert phase_a.family is None
    assert phase_a.confidence > 0

    phase_b = planner.plan(document, text_sample=FEE_TEXT, phase="b")
    assert phase_b.state == "linked"
    assert phase_b.family == "fee_structure"
    assert phase_b.entity_id == 7
    assert phase_b.defer_reason is None


def test_admin_fee_cover_abstains_without_buying_text() -> None:
    """The mandatory negative case, pinned on the real RUHS cover text.

    The veto cancels the URL token "fee" (an institution-paid recognition
    charge), so Phase A abstains below the acquire floor — no page acquisition
    is spent — and Phase B on the cover text abstains too. It never classifies
    as fee_structure.
    """
    url = (
        "https://ruhsraj.org/main/Guidelines-Fee-for-recognition-of-"
        "Institution-as-Research-Centre-for-Ph.D-Course.pdf"
    )
    document = _document(url)
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])

    phase_a = planner.plan(document, phase="a")
    assert phase_a.family is None
    assert phase_a.state == "abstained"
    assert phase_a.abstain_reason == "family_undetected"

    phase_b = planner.plan(document, text_sample=ADMIN_FEE_COVER, phase="b")
    assert phase_b.family is None
    assert phase_b.state == "abstained"
    # The reason names the evidence that was read: text was present and silent.
    assert phase_b.abstain_reason == "family_undetected_text"


def test_noise_text_abstains_without_buying_any_pages() -> None:
    url = "https://example.ac.in/uploads/office-order-17119.pdf"
    planner = _planner([EntityCandidate(entity_id=1, canonical_name=ENTITY_NAME)])
    document = _document(url)

    phase_a = planner.plan(document, phase="a")
    assert phase_a.state == "abstained"
    assert phase_a.abstain_reason == "family_undetected"

    documents = MemoryDocuments()
    row = documents.upsert(
        DocumentUpsert(
            url=url,
            domain="example.ac.in",
            plan_state=phase_a.persisted_state,
            plan_reason=phase_a.persisted_reason,
        )
    )
    snapshots = _Snapshots([_Snapshot(id=1, document_id=row.id, sha256="a" * 64)])
    store = _Store({"a" * 64: NOISE_TEXT.encode()})
    stage, acquired = _stage(planner, documents, snapshots, store)

    summary = RunSummary(run_id="noise", stage="extract", started_at=utcnow())
    assert stage.run(summary=summary) == 0
    assert acquired == []
    assert summary.counts.get("plan.phase_b.pages_acquired", 0) == 0


def test_phase_b_text_beats_phase_a_url_at_equal_scope() -> None:
    # The URL says "placement", the document is a student fee structure. Text wins.
    plan = _planner().plan(
        _document("https://example.ac.in/uploads/placement-circular.pdf"),
        text_sample=FEE_TEXT,
        phase="b",
    )

    assert plan.family == "fee_structure"
    assert plan.family_source == "heuristic"


def test_phase_b_falls_back_to_phase_a_url_when_text_is_silent() -> None:
    plan = _planner().plan(
        _document("https://example.ac.in/uploads/placement-placements.pdf"),
        text_sample="Office order\nBy order\n",
        phase="b",
    )

    assert plan.family == "placement_report"
    assert plan.signals.get("fallback") == "phase_a_url"


def test_registry_family_is_never_downgraded_by_text() -> None:
    plan = _planner().plan(
        _document("https://example.ac.in/files/2024-25.pdf"),
        source={"params": {"extraction_family": "fee_structure"}},
        text_sample=PLACEMENT_TEXT,
        phase="b",
    )

    assert plan.family == "fee_structure"
    assert plan.family_source == "registry"
    assert plan.signals["declared"] == "fee_structure"


def test_phase_b_ambiguous_entity_is_review_not_a_guess() -> None:
    plan = _planner(
        [
            EntityCandidate(entity_id=1, canonical_name=ENTITY_NAME, state="Delhi"),
            EntityCandidate(entity_id=2, canonical_name=ENTITY_NAME, state="Delhi"),
        ]
    ).plan(
        _document("https://example.ac.in/uploads/fee-order.pdf"),
        text_sample=FEE_TEXT,
        phase="b",
    )

    assert plan.family == "fee_structure"
    assert plan.entity_id is None
    assert plan.state == "needs_review"
    assert plan.abstain_reason == "entity_ambiguous"


def test_plan_stage_is_idempotent_and_acquires_each_sha_once() -> None:
    url = "https://example.ac.in/uploads/fee-2025.pdf"
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])
    phase_a = planner.plan(_document(url), phase="a")
    assert phase_a.state == "defer_for_text"

    documents = MemoryDocuments()
    row = documents.upsert(
        DocumentUpsert(
            url=url,
            domain="example.ac.in",
            plan_state=phase_a.persisted_state,
            plan_reason=phase_a.persisted_reason,
        )
    )
    # Two snapshots of the same content must not buy the text twice.
    snapshots = _Snapshots(
        [
            _Snapshot(id=1, document_id=row.id, sha256="b" * 64),
            _Snapshot(id=2, document_id=row.id, sha256="b" * 64),
        ]
    )
    store = _Store({"b" * 64: FEE_TEXT.encode()})
    stage, acquired = _stage(planner, documents, snapshots, store, pages=11)

    first = RunSummary(run_id="one", stage="extract", started_at=utcnow())
    assert stage.run(summary=first) == 1
    stored = documents.get(row.id)
    assert stored is not None
    assert stored.extraction_family == "fee_structure"
    assert stored.entity_id == 7
    assert stored.plan_state == "linked"

    second = RunSummary(run_id="two", stage="extract", started_at=utcnow())
    assert stage.run(summary=second) == 0
    assert acquired == ["application/pdf"]


def test_run_summary_reports_resolution_and_wasted_acquisition_cost() -> None:
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])
    documents = MemoryDocuments()
    resolved = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/uploads/fee-order-2025.pdf",
            domain="example.ac.in",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    wasted = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/uploads/fee-notice-99.pdf",
            domain="example.ac.in",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    snapshots = _Snapshots(
        [
            _Snapshot(id=1, document_id=resolved.id, sha256="c" * 64),
            _Snapshot(id=2, document_id=wasted.id, sha256="d" * 64),
        ]
    )
    store = _Store({"c" * 64: FEE_TEXT.encode(), "d" * 64: NOISE_TEXT.encode()})
    stage, _ = _stage(planner, documents, snapshots, store, pages=4)

    summary = RunSummary(run_id="counts", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    assert summary.counts["plan.deferred"] == 2
    assert summary.counts["plan.phase_b.resolved_family"] == 1
    assert summary.counts["plan.phase_b.pages_acquired"] == 8
    assert summary.counts["plan.phase_b.pages_wasted"] == 4
    assert summary.counts["plan.phase_b.pages_extractable"] == 4
    assert summary.counts["plan.phase_b.pages_partial"] == 0
    assert summary.counts["plan.phase_b.wasted.family_undetected_text"] == 4
    assert summary.metadata["phase_b"]["abstain_reasons"] == {"family_undetected_text": 1}


def _defer_document(documents: MemoryDocuments, url: str) -> DocumentRecord:
    return documents.upsert(
        DocumentUpsert(
            url=url,
            domain="example.ac.in",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )


def test_phase_b_records_no_text_evidence_instead_of_silent_waste() -> None:
    """Pages fetched but unreadable are a named outcome, never a silent loss."""
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/fee-blank-scan.pdf")
    snapshots = _Snapshots([_Snapshot(id=1, document_id=row.id, sha256="e" * 64)])
    store = _Store({"e" * 64: b""})

    def acquire(data, *, content_type=None, policy=None, snapshot_sha256=None):
        return SimpleNamespace(text="", page_map=[object()] * 2)

    stage = PlanStage(
        planner=planner,
        documents=documents,
        snapshots=snapshots,
        store=store,
        acquire=acquire,
        text_sample_chars=4000,
    )
    summary = RunSummary(run_id="no-text", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    stored = documents.get(row.id)
    assert stored is not None
    assert stored.plan_state == "abstained"
    assert stored.plan_reason == "family_undetected_no_text"
    assert summary.counts["plan.phase_b.pages_acquired"] == 2
    assert summary.counts["plan.phase_b.no_text"] == 1
    assert summary.counts["plan.phase_b.pages_wasted"] == 2
    assert summary.counts["plan.phase_b.wasted.family_undetected_no_text"] == 2
    evidence = summary.metadata["phase_b"]["failures"]
    assert evidence == [
        {
            "document_id": row.id,
            "url": row.url,
            "pages": 2,
            "text_chars": 0,
            "reason": "family_undetected_no_text",
            # Every acquired page carries the reason it produced no extraction.
            "page_reasons": {"family_undetected_no_text": 2},
        }
    ]


def test_phase_b_records_why_read_text_still_abstained() -> None:
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/fee-notice-99.pdf")
    snapshots = _Snapshots([_Snapshot(id=1, document_id=row.id, sha256="f" * 64)])
    store = _Store({"f" * 64: NOISE_TEXT.encode()})
    stage, _ = _stage(planner, documents, snapshots, store, pages=3)

    summary = RunSummary(run_id="text", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    stored = documents.get(row.id)
    assert stored is not None
    assert stored.plan_reason == "family_undetected_text"
    assert summary.counts["plan.phase_b.text_unmatched"] == 1
    assert summary.counts["plan.phase_b.pages_wasted"] == 3
    entry = summary.metadata["phase_b"]["failures"][0]
    assert entry["text_chars"] > 0
    assert entry["reason"] == "family_undetected_text"
    assert entry["head"]


def test_phase_b_counts_pages_that_resolved_a_family_as_partial_not_wasted() -> None:
    """A family without an entity is partial pages and a named blocking reason."""
    planner = _planner([])  # no entity universe: the family resolves alone
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/fee-order-2030.pdf")
    snapshots = _Snapshots([_Snapshot(id=1, document_id=row.id, sha256="a" * 64)])
    store = _Store({"a" * 64: FEE_TEXT.encode()})
    stage, _ = _stage(planner, documents, snapshots, store, pages=5)

    summary = RunSummary(run_id="partial", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    stored = documents.get(row.id)
    assert stored is not None
    assert stored.extraction_family == "fee_structure"
    assert stored.entity_id is None
    # No candidate universe at all: the entity question is unresolved, not
    # undetected, and the reason says which one.
    assert stored.plan_reason == "entity_unresolved"
    assert summary.counts["plan.phase_b.pages_partial"] == 5
    assert summary.counts["plan.phase_b.pages_wasted"] == 0
    assert summary.counts["plan.phase_b.resolved_family"] == 1
    assert summary.counts.get("plan.phase_b.resolved_entity", 0) == 0
    # The family was resolved but the entity was not: the stage says so by name
    # instead of reporting the family as a win.
    assert summary.counts["plan.phase_b.family_without_entity"] == 1
    assert summary.counts["plan.phase_b.blocked.entity_unresolved"] == 1
    assert summary.metadata["phase_b"]["blocking_reasons"] == {"entity_unresolved": 1}


class _DomainHints:
    """The ``entity_for_host`` surface institution_domains exposes to the planner."""

    def __init__(self, by_host: dict[str, int], *, forbidden: bool = False) -> None:
        self.by_host = by_host
        self.forbidden = forbidden
        self.calls: list[str] = []

    def entity_for_host(self, host: str) -> int | None:
        if self.forbidden:
            raise AssertionError("the domain hint must not be consulted")
        self.calls.append(host)
        return self.by_host.get(host)


def _hinted_planner(candidates: list[EntityCandidate], domains: _DomainHints) -> DocumentPlanner:
    return DocumentPlanner(
        candidates_provider=lambda: list(candidates),
        institution_domains=domains,
        er_config=_config(),
    )


def test_plan_stage_links_the_unique_institution_domain_hint() -> None:
    """The Phase B bridge treats a unique host mapping as reference identity."""
    candidate = EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)
    domains = _DomainHints({"example.ac.in": 7})
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/office-order.pdf")
    text = "Health Sciences University Demo\nPlacement Report 2024-25\n"
    stage, _ = _stage(
        _hinted_planner([candidate], domains),
        documents,
        _Snapshots(
            [_Snapshot(id=1, document_id=row.id, sha256="1" * 64, content_type="text/plain")]
        ),
        _Store({"1" * 64: text.encode()}),
    )

    summary = RunSummary(run_id="hinted", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    stored = documents.get(row.id)
    assert stored is not None
    assert stored.entity_id == 7
    assert stored.plan_state == "linked"
    assert summary.counts["plan.phase_b.resolved_entity"] == 1
    assert summary.counts["plan.entity_hint.institution_domains"] == 1
    assert summary.counts["plan.entity_hint.institution_domains.accepted"] == 1
    # Read once by the pre-conversion entity gate and once by the plan itself.
    assert set(domains.calls) == {"example.ac.in"}


def test_plan_stage_explicit_entity_wins_over_the_domain_hint() -> None:
    domains = _DomainHints({"example.ac.in": 7}, forbidden=True)
    documents = MemoryDocuments()
    row = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/uploads/fee-2025.pdf",
            domain="example.ac.in",
            entity_id=99,
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    stage, _ = _stage(
        _hinted_planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)], domains),
        documents,
        _Snapshots([_Snapshot(id=1, document_id=row.id, sha256="2" * 64)]),
        _Store({"2" * 64: FEE_TEXT.encode()}),
    )

    summary = RunSummary(run_id="explicit", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    stored = documents.get(row.id)
    assert stored is not None
    assert stored.entity_id == 99
    assert stored.plan_state == "linked"
    assert "plan.entity_hint.institution_domains" not in summary.counts
    assert domains.calls == []


def test_plan_stage_skips_conversion_when_the_entity_is_ambiguous() -> None:
    """Two identical institutions: no conversion is bought to learn nothing.

    The born-digital text already names an institution that ER cannot pin to
    one candidate; more converted pages cannot decide it. The document keeps
    its deferred plan and the attempt goes to the bounded retry ledger.
    """
    twin = "Demo University of Health Sciences"
    planner = _planner(
        [
            EntityCandidate(entity_id=1, canonical_name=twin, state="Delhi"),
            EntityCandidate(entity_id=2, canonical_name=twin, state="Delhi"),
        ]
    )
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/fee-order.pdf")
    stage, acquired = _stage(
        planner,
        documents,
        _Snapshots(
            [_Snapshot(id=1, document_id=row.id, sha256="3" * 64, content_type="text/plain")]
        ),
        _Store({"3" * 64: FEE_TEXT.encode()}),
    )

    summary = RunSummary(run_id="ambiguous", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    assert acquired == []
    stored = documents.get(row.id)
    assert stored is not None
    assert stored.entity_id is None
    assert stored.plan_state == "planned"
    assert stored.plan_reason == DEFER_CODE
    assert documents.get_retry(row.id, stage="plan") is not None
    assert summary.counts["plan.phase_b.skipped_unresolved_entity.entity_ambiguous"] == 1
    entry = summary.metadata["phase_b"]["skipped"][0]
    assert entry["document_id"] == row.id
    assert entry["reason"] == "entity_ambiguous"
    assert entry["signals"]["entity_before_text"] == "unresolved"


def test_phase_b_buys_the_sample_through_the_full_tier_dispatch(tmp_path) -> None:
    """A scan is read through T0 -> T1, never refused by a T0-only reader."""
    from test_orchestrate_support import MemorySnapshots
    from test_w10_support import (
        FETCHED_AT,
        PDF_BYTES,
        CountingT0,
        CountingT1,
        FakeParsesRepo,
    )

    from fmd.acquire.parse_cache import ParseCache
    from fmd.acquire.tiers import AcquirePolicy
    from fmd.config import load_registry
    from fmd.db.repositories import SnapshotCreate
    from fmd.store import SnapshotStore

    registry = load_registry(Path(__file__).resolve().parents[3] / "config", env={})
    store = SnapshotStore(tmp_path / "snapshots")
    documents = MemoryDocuments()
    snapshots = MemorySnapshots()
    digest = store.put(PDF_BYTES)
    document = documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/files/scan-seat-matrix.pdf",
            domain="college.ac.in",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
            content_type="application/pdf",
            fetched_at=FETCHED_AT,
        )
    )
    parse_repo = FakeParsesRepo()
    cache = ParseCache(parse_repo, store)
    t0, t1 = CountingT0(), CountingT1()
    planner = _planner(
        [EntityCandidate(entity_id=7, canonical_name="Institute of Medical Laboratory Sciences")]
    )
    stage = PlanStage(
        planner=planner,
        documents=documents,
        snapshots=snapshots,
        store=store,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        parse_cache=cache,
        t0=t0,
        t1=t1,
        text_sample_chars=4000,
    )
    summary = RunSummary(run_id="full-acquire", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    # T0 probed (its text layer looks like a table), so the dispatcher escalated
    # to T1: the real acquire path ran, not a born-digital-only read.
    assert t0.calls == 1
    assert t1.calls == 1
    # The complete T1 parse was stored in the parse cache under the snapshot's
    # sha256, exactly like an acquire-stage conversion: a re-run replays it.
    assert parse_repo.count() == 1
    assert parse_repo.rows[next(iter(parse_repo.rows))].snapshot_sha256 == digest


def test_phase_b_family_resolved_on_text_becomes_extractable(tmp_path) -> None:
    """Family + entity resolved on the acquired text => pages are extractable."""
    from test_orchestrate_support import MemorySnapshots
    from test_w10_support import FETCHED_AT, PDF_BYTES, CountingT0, CountingT1

    from fmd.acquire.tiers import AcquirePolicy
    from fmd.config import load_registry
    from fmd.db.repositories import SnapshotCreate
    from fmd.store import SnapshotStore

    registry = load_registry(Path(__file__).resolve().parents[3] / "config", env={})
    store = SnapshotStore(tmp_path / "snapshots")
    documents = MemoryDocuments()
    snapshots = MemorySnapshots()
    digest = store.put(PDF_BYTES)
    document = documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/files/fee-report-2026.pdf",
            domain="college.ac.in",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=str(store.path_for(digest)),
            content_type="application/pdf",
            fetched_at=FETCHED_AT,
        )
    )
    planner = _planner(
        [EntityCandidate(entity_id=7, canonical_name="Institute of Medical Laboratory Sciences")]
    )
    stage = PlanStage(
        planner=planner,
        documents=documents,
        snapshots=snapshots,
        store=store,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=CountingT0(),
        t1=CountingT1(),
        text_sample_chars=4000,
    )
    summary = RunSummary(run_id="resolved", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    stored = documents.get(document.id)
    assert stored is not None
    assert stored.extraction_family is not None
    assert stored.entity_id == 7
    assert stored.plan_state == "linked"
    # Every acquired page was usable: none is partial or wasted.
    assert summary.counts["plan.phase_b.pages_extractable"] == 3
    assert summary.counts.get("plan.phase_b.pages_partial", 0) == 0
    assert summary.counts.get("plan.phase_b.pages_wasted", 0) == 0


def test_phase_b_unreadable_scan_is_no_text_not_partial(tmp_path) -> None:
    """A URL-suggested family never turns unread pages into "partial text"."""
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/seat-matrix-2025.pdf")
    snapshots = _Snapshots([_Snapshot(id=1, document_id=row.id, sha256="9" * 64)])
    store = _Store({"9" * 64: b"%PDF-1.4 image only"})

    def acquire(data, *, content_type=None, policy=None, snapshot_sha256=None):
        return SimpleNamespace(
            text="",
            page_map=[object()] * 3,
            tier="T2",
            needs_review=True,
            review_reason="ocr_unavailable_sparse_scan",
        )

    stage = PlanStage(
        planner=planner,
        documents=documents,
        snapshots=snapshots,
        store=store,
        acquire=acquire,
        text_sample_chars=4000,
    )
    summary = RunSummary(run_id="scan", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    # The family can come from the URL alone, but no page was readable: the
    # pages are waste with the acquisition's reason, never "partial progress".
    assert summary.counts["plan.phase_b.no_text"] == 1
    assert summary.counts.get("plan.phase_b.pages_partial", 0) == 0
    assert summary.counts["plan.phase_b.pages_wasted"] == 3
    assert summary.counts["plan.phase_b.wasted.ocr_unavailable_sparse_scan"] == 3
    entry = summary.metadata["phase_b"]["failures"][0]
    assert entry["tier"] == "T2"
    assert entry["needs_review"] is True
    assert entry["review_reason"] == "ocr_unavailable_sparse_scan"
    assert entry["page_reasons"] == {"ocr_unavailable_sparse_scan": 3}


def test_phase_b_cache_only_miss_stays_deferred(tmp_path) -> None:
    """--from-cache: no parse means nothing is read and nothing is decided."""
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/fee-order-2031.pdf")
    snapshots = _Snapshots([_Snapshot(id=1, document_id=row.id, sha256="8" * 64)])
    store = _Store({"8" * 64: FEE_TEXT.encode()})

    def acquire(data, *, content_type=None, policy=None, snapshot_sha256=None):
        return None  # cache-only miss

    stage = PlanStage(
        planner=planner,
        documents=documents,
        snapshots=snapshots,
        store=store,
        acquire=acquire,
        text_sample_chars=4000,
    )
    summary = RunSummary(run_id="cache-only", stage="extract", started_at=utcnow())
    stage.run(summary=summary)

    stored = documents.get(row.id)
    assert stored is not None
    assert stored.plan_state == "planned"
    assert stored.plan_reason == DEFER_CODE
    assert summary.counts["plan.phase_b.no_parse_cache"] == 1


def test_plan_payload_exposes_the_deferred_state() -> None:
    plan = DocumentPlan(state="defer_for_text", defer_reason="entity_undetected")
    assert plan.deferred is True
    assert plan.persisted_state == "planned"
    assert plan.persisted_reason == DEFER_CODE


# --- Phase B plausibility gate: convert only what a cheap signal targets -----


def _retry_policy(max_attempts: int = 2):
    from fmd.orchestrate.retry import RetryPolicy

    return RetryPolicy(max_attempts=max_attempts, backoff_s=0, max_backoff_s=0)


def _gated_stage(
    planner: DocumentPlanner,
    documents: MemoryDocuments,
    snapshots: _Snapshots,
    store: _Store,
    *,
    sources=(),
    retry_policy=None,
    pages: int = 2,
):
    acquired: list[str] = []

    def acquire(data, *, content_type=None, policy=None, snapshot_sha256=None):
        acquired.append(snapshot_sha256 or "")
        return SimpleNamespace(
            text=data.decode("utf-8", errors="ignore"), page_map=[object()] * pages
        )

    stage = PlanStage(
        planner=planner,
        documents=documents,
        snapshots=snapshots,
        store=store,
        sources=list(sources),
        acquire=acquire,
        text_sample_chars=4000,
        retry_policy=retry_policy or _retry_policy(),
    )
    return stage, acquired


def test_implausible_deferral_is_not_converted_and_parks_once() -> None:
    """No source/URL/T0 family signal: no conversion, one terminal park, no backoff."""
    planner = _planner()
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/hostel-rules.pdf")
    sha = "7" * 64
    # The T0 probe succeeds and finds an empty text layer: nothing is plausible.
    snapshots = _Snapshots(
        [_Snapshot(id=1, document_id=row.id, sha256=sha, content_type="text/plain")]
    )
    stage, acquired = _gated_stage(planner, documents, snapshots, _Store({sha: b""}))

    first = RunSummary(run_id="gate-1", stage="extract", started_at=utcnow())
    stage.run(summary=first)

    assert acquired == []
    assert first.counts["plan.phase_b.skipped_not_plausible.no_plausible_family"] == 1
    evidence = first.metadata["phase_b"]["skipped"][0]
    assert evidence["document_id"] == row.id
    assert evidence["reason"] == "no_plausible_family"
    assert evidence["signals"]["url_best_score"] == 0.0
    assert evidence["signals"]["text_probe"] == "no_text"
    # A resolved verdict is terminal: parked now, the ledger row kept settled
    # (so the queue cannot re-arm it), no backoff to burn.
    stored = documents.get(row.id)
    assert stored.plan_state == "needs_review"
    assert stored.plan_reason == "no_plausible_family"
    retry = documents.get_retry(row.id, stage="plan")
    assert retry is not None and retry.terminal is True
    assert first.counts["plan.phase_b.parked"] == 1
    assert first.counts["plan.phase_b.parked.no_plausible_family"] == 1

    second = RunSummary(run_id="gate-2", stage="extract", started_at=utcnow())
    stage.run(summary=second)

    # Parked is out of the queue: the same bytes are never read again.
    assert acquired == []
    assert second.counts.get("plan.deferred", 0) == 0
    assert second.counts.get("plan.phase_b.parked", 0) == 0


def test_source_declared_family_makes_a_conversion_plausible() -> None:
    planner = _planner()
    documents = MemoryDocuments()
    row = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/uploads/misc.pdf",
            domain="example.ac.in",
            source_id="s1",
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    sha = "6" * 64
    snapshots = _Snapshots(
        [_Snapshot(id=1, document_id=row.id, sha256=sha, content_type="text/plain")]
    )
    source = SimpleNamespace(id="s1", extraction_family="fee_structure")
    stage, acquired = _gated_stage(
        planner, documents, snapshots, _Store({sha: b""}), sources=[source]
    )
    summary = RunSummary(run_id="source-family", stage="extract", started_at=utcnow())

    stage.run(summary=summary)

    assert acquired == [sha]
    assert summary.counts["plan.phase_b.plausible"] == 1
    assert summary.counts["plan.phase_b.pages_converted_only_when_plausible"] == 2


def test_url_family_pattern_makes_a_conversion_plausible() -> None:
    planner = _planner()
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/fee-order-2040.pdf")
    sha = "5" * 64
    snapshots = _Snapshots(
        [_Snapshot(id=1, document_id=row.id, sha256=sha, content_type="text/plain")]
    )
    stage, acquired = _gated_stage(planner, documents, snapshots, _Store({sha: b""}))
    summary = RunSummary(run_id="url-family", stage="extract", started_at=utcnow())

    stage.run(summary=summary)

    assert acquired == [sha]
    assert summary.counts["plan.phase_b.pages_acquired"] == 2


def test_t0_mlt_text_makes_a_conversion_plausible() -> None:
    planner = _planner()
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/notice.pdf")
    sha = "4" * 64
    text = b"Medical Laboratory Technology admission notice"
    snapshots = _Snapshots(
        [_Snapshot(id=1, document_id=row.id, sha256=sha, content_type="text/plain")]
    )
    stage, acquired = _gated_stage(planner, documents, snapshots, _Store({sha: text}))
    summary = RunSummary(run_id="t0-mlt", stage="extract", started_at=utcnow())

    stage.run(summary=summary)

    assert acquired == [sha]
    assert summary.counts["plan.phase_b.plausible"] == 1


def test_unresolved_entity_on_free_text_is_not_converted() -> None:
    """Mentions exist but no candidate can match: more pages cannot help."""
    planner = _planner([])  # no candidate universe: nothing can link
    documents = MemoryDocuments()
    row = _defer_document(documents, "https://example.ac.in/uploads/fee-order-2031.pdf")
    sha = "3" * 64
    snapshots = _Snapshots(
        [_Snapshot(id=1, document_id=row.id, sha256=sha, content_type="text/plain")]
    )
    stage, acquired = _gated_stage(planner, documents, snapshots, _Store({sha: FEE_TEXT.encode()}))
    summary = RunSummary(run_id="unresolved-entity", stage="extract", started_at=utcnow())

    stage.run(summary=summary)

    assert acquired == []
    assert summary.counts["plan.phase_b.skipped_unresolved_entity.entity_unresolved"] == 1
    entry = summary.metadata["phase_b"]["skipped"][0]
    assert entry["reason"] == "entity_unresolved"


def test_linked_document_is_still_converted() -> None:
    """An explicit entity is authoritative: the entity gate never blocks it."""
    planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])
    documents = MemoryDocuments()
    row = documents.upsert(
        DocumentUpsert(
            url="https://example.ac.in/uploads/fee-order-2032.pdf",
            domain="example.ac.in",
            entity_id=7,
            plan_state="planned",
            plan_reason=DEFER_CODE,
        )
    )
    sha = "2" * 64
    snapshots = _Snapshots(
        [_Snapshot(id=1, document_id=row.id, sha256=sha, content_type="text/plain")]
    )
    stage, acquired = _gated_stage(planner, documents, snapshots, _Store({sha: FEE_TEXT.encode()}))
    summary = RunSummary(run_id="linked", stage="extract", started_at=utcnow())

    stage.run(summary=summary)

    assert acquired == [sha]
    stored = documents.get(row.id)
    assert stored.entity_id == 7
    assert stored.plan_state == "linked"
    assert summary.counts["plan.phase_b.pages_extractable"] == 2


# --- W5 family coverage: the abstained corpus through both phases -------------
# The measured 83-abstained set was dominated by annual reports, prospectuses
# and NIRF submissions. Their filename defers at Phase A; the cover text
# decides at Phase B. The negative corpus must still abstain without buying


def test_annual_report_defers_then_links_accreditation() -> None:
    url = "https://example.ac.in/sites/Annual-Report-2023-24.pdf"
    document = _document(url)
    planner = _planner(
        [EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")]
    )

    phase_a = planner.plan(document, phase="a")
    assert phase_a.family is None
    assert phase_a.state == "defer_for_text"
    assert phase_a.signals["structure_hint"] == "accreditation"

    phase_b = planner.plan(
        document,
        text_sample=(FIXTURES / "annual_report.txt").read_text(encoding="utf-8"),
        phase="b",
    )
    assert phase_b.family == "accreditation"
    assert phase_b.state == "linked"
    assert phase_b.entity_id == 7
    assert phase_b.signals["secondary_hint"] == 1


def test_prospectus_defers_then_resolves_by_its_fee_tables() -> None:
    url = "https://example.ac.in/admissions/Prospectus-2025-26.pdf"
    document = _document(url)
    planner = _planner(
        [EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")]
    )

    phase_a = planner.plan(document, phase="a")
    assert phase_a.state == "defer_for_text"

    phase_b = planner.plan(
        document,
        text_sample=(FIXTURES / "prospectus_fees.txt").read_text(encoding="utf-8"),
        phase="b",
    )
    assert phase_b.family == "fee_structure"
    assert phase_b.state == "linked"
    assert phase_b.signals["prospectus_fee_table_rows"] >= 3


def test_nirf_submission_defers_then_links_accreditation() -> None:
    url = "https://example.ac.in/sites/NIRF-2024.pdf"
    document = _document(url)
    planner = _planner(
        [EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")]
    )

    phase_a = planner.plan(document, phase="a")
    assert phase_a.state == "defer_for_text"

    phase_b = planner.plan(
        document,
        text_sample=(FIXTURES / "nirf_submission.txt").read_text(encoding="utf-8"),
        phase="b",
    )
    assert phase_b.family == "accreditation"
    assert phase_b.state == "linked"


def test_negative_corpus_abstains_at_both_phases() -> None:
    for fixture, url in (
        ("staff_circular.txt", "https://example.ac.in/uploads/office-order-17119.pdf"),
        ("tender_notice.txt", "https://example.ac.in/tenders/Tender-Notice-2025.pdf"),
        ("convocation_notice.txt", "https://example.ac.in/uploads/Convocation-Notice-2025.pdf"),
        ("exam_schedule.txt", "https://example.ac.in/exam/Exam-Schedule-2025.pdf"),
        ("event_news_page.txt", "https://example.ac.in/events/annual-day-2025.pdf"),
    ):
        document = _document(url)
        planner = _planner([EntityCandidate(entity_id=7, canonical_name=ENTITY_NAME)])

        phase_a = planner.plan(document, phase="a")
        phase_b = planner.plan(
            document,
            text_sample=(FIXTURES / fixture).read_text(encoding="utf-8"),
            phase="b",
        )
        # Phase A may defer an exam-shaped URL for text (cheap, by design), but
        # it must never declare a family; Phase B must abstain outright.
        assert phase_a.family is None, fixture
        assert phase_a.state in ("abstained", "defer_for_text"), fixture
        assert phase_b.family is None and phase_b.state == "abstained", fixture
        assert phase_b.abstain_reason == "family_undetected_text", fixture


def test_structure_hint_resolves_when_the_text_layer_is_silent() -> None:
    """The weakest tier: text read but silent, URL tokens below the floor."""
    url = "https://example.ac.in/sites/Annual-Report-2023-24.pdf"
    document = _document(url)
    planner = _planner(
        [EntityCandidate(entity_id=7, canonical_name="Demo Institute of Health Sciences")]
    )

    sample = (
        "Demo Institute of Health Sciences\nThe accounts of the Institute are enclosed herewith."
    )
    plan = planner.plan(document, text_sample=sample, phase="b")

    assert plan.family == "accreditation"
    assert plan.signals["fallback"] == "structure_hint"
    assert plan.state == "linked"
