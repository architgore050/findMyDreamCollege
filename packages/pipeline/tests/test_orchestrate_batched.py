"""W10 batched orchestrator: page-based batch sizing, injected server control,
failure isolation, resume and hard server-control failures — all offline.

The "model server" is a fake controller recording its call sequence; the "LLM"
is a stub router; conversions run through injected fake T0/T1 callables whose
page counts are set per document. No GPU, no network, no Docling import.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_orchestrate_support import (
    MemoryClaims,
    MemoryDocuments,
    MemoryEntities,
    MemoryExtractions,
    MemoryProgrammes,
    MemoryScores,
    MemorySnapshots,
    make_frontier,
)
from test_w10_support import (
    CountingT0,
    FakeParsesRepo,
    SnapshotHarness,
    StubRouter,
    stub_payload,
    t0_clean_doc,
    t0_table_doc,
)

from fmd.acquire.canonical import PageGeometry, build_canonical
from fmd.acquire.parse_cache import CacheMiss, ParseCache
from fmd.acquire.tiers import AcquirePolicy
from fmd.config import load_registry
from fmd.orchestrate import Orchestrator
from fmd.orchestrate.batched import (
    BatchedRunner,
    PrefetchBuffer,
    ScriptServerController,
    ServerControlError,
    resolve_script,
    take_batch,
)
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.store import SnapshotStore

REPO_CONFIG = Path(__file__).resolve().parents[3] / "config"


def _registry():
    return load_registry(REPO_CONFIG, env={})


def _pdf(marker: str) -> bytes:
    return b"%PDF-1.4\n% " + marker.encode("ascii") + b"\n"


def _doc_with_pages(pages: int):
    """The report document with ``pages`` pages of page geometry.

    Every extra page carries a text block: these fixtures simulate
    born-digital multi-page documents for batch sizing, and a page with
    geometry but no text layer is (since W1-D 0f11112) a mixed
    image-only document that probe()/plan_tiers() routes to T2 — which
    parks the parse and breaks the cycle accounting under test.
    Mixed/blank-page routing itself is covered in test_acquire_tiers.
    """
    from test_w10_support import report_blocks, report_doc

    if pages <= 3:
        return report_doc()
    from fmd.acquire.types import TextBlock

    blocks = list(report_blocks()) + [
        TextBlock(
            page_no=p,
            text=f"Continuation page {p} of the report.",
            bbox=(40.0, 40.0, 400.0, 60.0),
            granularity="span",
        )
        for p in range(4, pages + 1)
    ]
    extra = tuple(
        PageGeometry(
            page_no=p,
            width=595.0,
            height=842.0,
            bbox=(0.0, 0.0, 595.0, 842.0),
            char_start=0,
            char_end=0,
        )
        for p in range(4, pages + 1)
    )
    canonical = build_canonical(blocks, tuple(report_doc().pages) + extra)
    doc = report_doc()
    return _replace_doc(doc, canonical, pages, blocks=tuple(blocks))


def _replace_doc(doc, canonical, pages: int, blocks=None):
    from fmd.acquire.types import ExtractedDoc, PageSpan

    return ExtractedDoc(
        text=canonical.text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        tables=doc.tables,
        tier=doc.tier,
        tool=doc.tool,
        tool_version=doc.tool_version,
        canonical=canonical,
        pages=canonical.pages,
        blocks=doc.blocks if blocks is None else blocks,
        bbox_granularity=doc.bbox_granularity,
        two_column=doc.two_column,
        table_confidence=doc.table_confidence,
    )


class PageCountT1:
    """Fake T1 whose page count comes from the document's marker bytes."""

    def __init__(self, pages_by_marker: dict[str, int], *, events: list[str] | None = None) -> None:
        self.pages_by_marker = pages_by_marker
        self.events = events if events is not None else []
        self.calls: list[str] = []

    def __call__(self, data: bytes) -> Any:
        for marker in self.pages_by_marker:
            if marker.encode("ascii") in data:
                self.calls.append(marker)
                self.events.append(f"convert:{marker}")
                return _doc_with_pages(self.pages_by_marker[marker])
        raise AssertionError(f"no page count configured for {data[:40]!r}")


class RecordingRouter(StubRouter):
    """StubRouter that records call order into the shared event list."""

    def __init__(self, models, payload, *, events: list[str] | None = None) -> None:
        super().__init__(models, payload)
        self.events = events if events is not None else []

    def call(self, purpose, schema, system, user, input_ref):
        self.events.append("llm_call")
        return super().call(purpose, schema, system, user, input_ref)


class FakeController:
    """Records the control sequence; extraction readiness is a flag."""

    def __init__(self, *, events: list[str], fail_start: bool = False) -> None:
        self.events = events
        self.fail_start = fail_start
        self.stopped = True
        self.starts = 0
        #: The slot count of every start, in order: ``None`` is the phase
        #: manager's own restart (ambient geometry), an int is a slot change.
        self.start_slots: list[int | None] = []

    def stop(self) -> None:
        self.events.append("stop")
        self.stopped = True

    def start(self, slots: int | None = None) -> None:
        self.events.append("start")
        self.slots = slots
        self.starts += 1
        self.start_slots.append(slots)
        if self.fail_start:
            raise ServerControlError("simulated server start failure")
        self.stopped = False

    def wait_ready(self, timeout_s: float) -> None:
        self.events.append("wait_ready")
        if self.fail_start:
            raise ServerControlError("server not ready (fake)")
        self.stopped = False


def _ample_gpu_probe():
    """Fake VRAM probe: ample free memory so the phase manager stays SCRIPTED."""
    return {"vram_used_mib": 0.0, "vram_free_mib": 16303.0, "vram_total_mib": 16303.0}


class HarnessChildRunner:
    """In-process stand-in for the ``fmd acquire --no-phased`` child.

    Runs the real AcquisitionStage with the harness's fake T0/T1 and caches, so
    parses, outcomes and ``convert:`` events are exactly what a real child would
    produce — but with no subprocess, GPU or Docling import. The child process
    boundary itself is asserted separately in ``test_acquire_subprocess.py``.
    """

    def __init__(self, harness: BatchedHarness) -> None:
        self.harness = harness
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        self.calls.append(list(argv))
        self.harness.events.append("child")
        summary_path = Path(argv[argv.index("--summary-json") + 1])
        if "--phase-b" in argv:
            # The Phase-B child re-enters the same resolver the parent would
            # have run in-process: the process boundary is what changed, not
            # the planning logic.
            limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
            child = RunSummary(run_id="child-phase-b", stage="extract_batched", started_at=utcnow())
            self.harness.orchestrator.resolve_phase_b(summary=child, limit=limit)
            child.finish()
            summary_path.write_text(child.as_json(), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        snapshot_ids = [
            int(part) for part in argv[argv.index("--snapshot-ids") + 1].split(",") if part.strip()
        ]
        budget = int(argv[argv.index("--pages") + 1]) if "--pages" in argv else None

        from fmd.orchestrate.acquire import AcquisitionStage

        child = RunSummary(run_id="child", stage="acquire", started_at=utcnow())
        stage = AcquisitionStage(
            snapshots=self.harness.snapshots,
            documents=self.harness.documents,
            store=self.harness.store,
            parse_cache=self.harness.parse_cache,
            policy=AcquirePolicy.load(acquire=self.harness.registry.acquire),
            t0=self.harness.runner.t0,
            t1=self.harness.runner.t1,
            device="cuda",
        )
        total_pages = 0
        stop = getattr(self.harness.runner, "_stop", None)
        for snapshot_id in snapshot_ids:
            if stop is not None and stop.is_set():
                break
            if budget is not None and total_pages >= budget:
                break
            snapshot = self.harness.snapshots.get(snapshot_id)
            if snapshot is None:
                continue
            stage.run(summary=child, selected=[snapshot], dry_run=False)
            last = child.outcomes[-1] if child.outcomes else {}
            if last.get("outcome") in {"converted", "cache_hit", "needs_review"}:
                total_pages += int(last.get("pages") or 0)
        child.finish()
        summary_path.write_text(child.as_json(), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")


class WindowSpyChildRunner(HarnessChildRunner):
    """Spy: records the server state the child was started in, per child kind.

    A CUDA conversion child may only run inside the stop → child → restart
    ordering the parent owns: when it starts the text model must be stopped,
    and no start/wait_ready (a restart, a slot change) may happen before it
    exits.
    """

    def __init__(self, harness: BatchedHarness) -> None:
        super().__init__(harness)
        #: (kind, server stopped at child start, server events during the child)
        self.records: list[tuple[str, bool, list[str]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        kind = "phase_b" if "--phase-b" in argv else "cycle"
        stopped_at_start = self.harness.controller.stopped
        before = len(self.harness.events)
        try:
            return super().__call__(argv, **kwargs)
        finally:
            during = [
                event
                for event in self.harness.events[before:]
                if event in ("start", "wait_ready", "stop")
            ]
            self.records.append((kind, stopped_at_start, during))

    def record_for(self, kind: str) -> tuple[str, bool, list[str]]:
        matches = [record for record in self.records if record[0] == kind]
        assert matches, f"no {kind} child ran"
        return matches[0]


class BatchedHarness:
    """Full orchestrator + runner with recorded events and per-doc pages."""

    def __init__(self, tmp_path: Path, registry, *, batch_pages: int = 100) -> None:
        self.registry = registry
        self.store = SnapshotStore(tmp_path / "snapshots")
        self.documents = MemoryDocuments()
        self.extractions = MemoryExtractions()
        self.claims = MemoryClaims(self.extractions)
        self.entities = MemoryEntities()
        self.snapshots = MemorySnapshots(self.extractions, self.documents)
        self.parse_repo = FakeParsesRepo()
        self.parse_cache = ParseCache(self.parse_repo, self.store)
        self.events: list[str] = []
        self.router = RecordingRouter(registry.models, stub_payload(), events=self.events)
        self.t1_pages: dict[str, int] = {}
        self.t1 = PageCountT1(self.t1_pages, events=self.events)
        self.orchestrator = Orchestrator(
            registry=registry,
            database=None,
            store=self.store,
            frontier=make_frontier(),
            documents=self.documents,
            snapshots=self.snapshots,
            extractions=self.extractions,
            claims=self.claims,
            programmes=MemoryProgrammes(),
            scores=MemoryScores(),
            entities=self.entities,
            router=self.router,
            parse_cache=self.parse_cache,
            t0=CountingT0(),
            t1=self.t1,
        )
        self.controller = FakeController(events=self.events)
        self.lines: list[str] = []
        # Tests must not depend on host GPU state: inject a fake probe so
        # control stays SCRIPTED even on a machine with a starved real card.
        self.gpu_memory_probe = _ample_gpu_probe
        self.child_runner = HarnessChildRunner(self)
        self.runner = BatchedRunner(
            orchestrator=self.orchestrator,
            controller=self.controller,
            batch_pages=batch_pages,
            device="cuda",
            t0=CountingT0(),
            t1=self.t1,
            line_sink=self.lines.append,
            gpu_memory_probe=self.gpu_memory_probe,
            restart_sleep=lambda _: None,  # bounded retry delays stay offline-fast
            # The CUDA conversion is delegated to a child (simulated in-process
            # by HarnessChildRunner with the same fake tiers and caches).
            child_base_argv=[sys.executable, "-m", "fmd.cli", "acquire", "--no-phased"],
            child_runner=self.child_runner,
            # Hermetic residency check: the harness's FakeController is the
            # only server, so the real pid file on the host must never leak in.
            server_pid_probe=lambda: None,
        )

    def add_document(self, url: str, marker: str, pages: int, *, store_bytes: bytes | None = None):
        self.t1_pages[marker] = pages
        content = store_bytes if store_bytes is not None else _pdf(marker)
        harness = SnapshotHarness.__new__(SnapshotHarness)
        harness.registry = self.registry
        harness.tmp_path = Path("/tmp/unused")
        harness.store = self.store
        harness.documents = self.documents
        harness.extractions = self.extractions
        harness.claims = self.claims
        harness.entities = self.entities
        harness.snapshots = self.snapshots
        harness.parse_repo = self.parse_repo
        harness.parse_cache = self.parse_cache
        harness.router = self.router
        from test_w10_support import FETCHED_AT

        from fmd.db.repositories import DocumentUpsert, SnapshotCreate

        digest = self.store.put(content)
        document = self.documents.upsert(
            DocumentUpsert(
                url=url,
                domain="college.ac.in",
                kind="report",
                source_id="fixture",
                extraction_family="placement_report",
                entity_id=42,
                plan_state="linked",
                role="evidence",
            )
        )
        snapshot = self.snapshots.create(
            SnapshotCreate(
                document_id=document.id,
                sha256=digest,
                bytes_path=f"objects/{digest[:2]}/{digest}",
                content_type="application/pdf",
                fetched_at=FETCHED_AT,
            )
        )
        return document, snapshot


def test_controller_call_order_stop_acquire_start_wait_extract_then_stop(tmp_path) -> None:
    """The injected controller drives exactly: stop → acquire → start →
    wait_ready → extract, and the server is stopped at the end (try/finally)."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert harness.events == [
        "stop",
        "child",  # CUDA conversion now runs in a child inside the window
        "convert:r",
        "start",
        "wait_ready",
        "llm_call",  # bulk_extract
        "llm_call",  # the verification pass
        "stop",  # the try/finally stop that ends every cycle
        "stop",  # and the run-final stop
    ]
    assert harness.controller.stopped is True
    assert summary.counts["cycles"] == 1
    assert summary.counts["extracted"] == 1
    # An extract that produced documents and claims is real work, never a
    # zero-effective-work no-op (the phase-3 regression).
    assert summary.effective == 1
    assert summary.zero_effective_work is False
    assert summary.counts["converted"] == 1
    # line_pages counts known pages too, even when no conversion ran
    assert "pages=3" in harness.lines[0]
    assert summary.counts["llm_calls"] >= 1
    assert harness.lines and harness.lines[0].startswith("[batch] cycle=1")
    assert "device=cuda" in harness.lines[0]
    assert "pages=3" in harness.lines[0]
    assert summary.counts["pages"] == 3


def test_batched_route_resolves_deferrals_before_the_queue(tmp_path) -> None:
    """A ``planned``/``defer_for_text`` document is re-planned before the queue.

    Regression: ``PlanStage`` only ran in the non-batched
    ``orchestrator.extract``, so the batched route (``extract --batched``, the
    worker tick) left every Phase A deferral stranded forever.
    """
    from test_w10_support import FETCHED_AT

    from fmd.db.repositories import DocumentUpsert, SnapshotCreate

    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    # MLT-relevant text: the relevance gate abstains on an unrelated document,
    # and this test is about the deferral being resolved, not about relevance.
    body = b"Placement report 2026\nMedical Laboratory Technology\nPlacement rate: 80%\n"
    digest = harness.store.put(body)
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/files/deferred.txt",
            domain="college.ac.in",
            kind="report",
            source_id="fixture",
            extraction_family="placement_report",
            entity_id=42,
            plan_state="planned",
            plan_reason="defer_for_text",
            role="evidence",
        )
    )
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="text/plain",
            fetched_at=FETCHED_AT,
        )
    )

    summary = harness.runner.run(limit=5)

    assert summary.counts["plan.deferred"] == 1
    assert harness.documents.get(document.id).plan_state == "linked"


def test_empty_extract_queue_after_phase_b_does_not_restart_the_server(tmp_path) -> None:
    """A resolved-but-not-extractable deferral must not load the text model.

    Measured in the e2e run: 13-15 GiB held ~10 s after Phase B for zero LLM
    calls while the extract queue stayed empty. The acquire window still runs
    (the deferral's bytes are read), but its exit checks the extract queue:
    nothing extractable -> the server stays stopped instead of restarting for
    nobody. The cycle path starts it itself when extraction has work.
    """
    from test_w10_support import FETCHED_AT

    from fmd.db.repositories import DocumentUpsert, SnapshotCreate

    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    # MLT-irrelevant text: the relevance gate abstains, so the deferral is
    # resolved without ever becoming extractable.
    body = b"Weather report\nRainfall 12 mm this week.\n"
    digest = harness.store.put(body)
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/files/weather.txt",
            domain="college.ac.in",
            kind="report",
            source_id="fixture",
            plan_state="planned",
            plan_reason="defer_for_text",
            role="evidence",
        )
    )
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="text/plain",
            fetched_at=FETCHED_AT,
        )
    )

    summary = harness.runner.run(limit=5)

    assert summary.counts["plan.deferred"] == 1
    assert harness.documents.get(document.id).plan_state != "linked"
    assert summary.counts.get("cycles", 0) == 0
    # The window ran (the server was stopped for it) but was not restarted.
    assert "stop" in harness.events
    assert "start" not in harness.events
    assert "wait_ready" not in harness.events
    assert summary.metadata["phase_b_gpu_window"]["restart"] is False
    assert harness.controller.stopped is True


def test_phase_b_ocrs_a_textless_deferral_inside_a_window(tmp_path) -> None:
    """A stored scan is OCR'd (window + full tier dispatch) before the queue.

    Regression: Phase B used a T0-only reader, so a scan with no text layer
    re-abstained even though it had bytes -- the chain was starved forever.
    """
    from test_w10_support import FETCHED_AT

    from fmd.db.repositories import DocumentUpsert, SnapshotCreate
    from fmd.er import EntityCandidate, ERConfig
    from fmd.plan import DocumentPlanner

    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.orchestrator.planner = DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=7, canonical_name="Institute of Medical Laboratory Sciences")
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=registry.plan,
    )
    marker = "scan"
    harness.t1_pages[marker] = 3
    digest = harness.store.put(_pdf(marker))
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/files/seat-matrix-scan.pdf",
            domain="college.ac.in",
            role="evidence",
            plan_state="planned",
            plan_reason="defer_for_text",
        )
    )
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="application/pdf",
            fetched_at=FETCHED_AT,
        )
    )

    summary = harness.runner.run(limit=5)

    stored = harness.documents.get(document.id)
    assert stored is not None
    assert stored.extraction_family is not None
    assert stored.entity_id == 7
    assert stored.plan_state == "linked"
    # The OCR ran inside a phase window: server stopped, converter called,
    # server restarted before anything else needed it.
    assert harness.events[0] == "stop"
    assert f"convert:{marker}" in harness.events
    assert summary.metadata["phase_b_gpu_window"]["device"] == "cuda"
    assert summary.counts["plan.phase_b.pages_extractable"] == 3
    # Phase-B converted pages also land in the run's acquire counter (the
    # window that converted them), not only under plan.phase_b.* keys.
    assert (
        summary.counts["pages_converted"]
        == summary.counts["plan.phase_b.pages_converted_only_when_plausible"]
    )
    assert summary.counts["pages_converted"] > 0


def test_phase_b_child_never_overlaps_a_server_or_slot_event(tmp_path) -> None:
    """Spy proof of the residency contract for the Phase-B conversion child.

    The child must start with the text model already stopped, no restart/slot
    change may happen before it exits, and the window timeline must show the
    child between the verified-free stop and the restart.
    """
    from test_w10_support import FETCHED_AT

    from fmd.db.repositories import DocumentUpsert, SnapshotCreate
    from fmd.er import EntityCandidate, ERConfig
    from fmd.plan import DocumentPlanner

    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.orchestrator.planner = DocumentPlanner(
        candidates_provider=lambda: [
            EntityCandidate(entity_id=7, canonical_name="Institute of Medical Laboratory Sciences")
        ],
        er_config=ERConfig.from_mapping(
            {"blocking": {"backend": "deterministic"}, "similarity": {"use_embeddings": False}}
        ),
        plan_config=registry.plan,
    )
    marker = "scan"
    harness.t1_pages[marker] = 3
    digest = harness.store.put(_pdf(marker))
    document = harness.documents.upsert(
        DocumentUpsert(
            url="https://college.ac.in/files/seat-matrix-scan.pdf",
            domain="college.ac.in",
            role="evidence",
            plan_state="planned",
            plan_reason="defer_for_text",
        )
    )
    harness.snapshots.create(
        SnapshotCreate(
            document_id=document.id,
            sha256=digest,
            bytes_path=f"objects/{digest[:2]}/{digest}",
            content_type="application/pdf",
            fetched_at=FETCHED_AT,
        )
    )
    spy = WindowSpyChildRunner(harness)
    harness.runner.child_runner = spy

    summary = harness.runner.run(limit=5)

    _kind, stopped_at_start, during = spy.record_for("phase_b")
    assert stopped_at_start is True  # never started beside the resident 26B
    assert during == []  # no restart / slot change while the child ran
    window = summary.metadata["phase_b_gpu_window"]
    names = [entry["event"] for entry in window["timeline"]]
    assert names.index("server_stopped") < names.index("vram_verified")
    assert names.index("vram_verified") < names.index("child_start")
    assert names.index("child_start") < names.index("child_end")
    assert names.index("child_end") < names.index("server_restart")
    assert names.index("server_restart") < names.index("server_ready")
    assert window["vram_at_child_start_gib"] is not None
    assert window["vram_at_child_start_gib"] >= 1.5  # the card was actually free
    assert window["child_seconds"] is not None


def test_140_page_document_converts_in_full_and_extracts_in_same_cycle(tmp_path) -> None:
    """batch_pages=100: a 140-page document is taken (its size is unknowable
    before conversion), converted in full, extracted in the same cycle, and
    the cycle ends — the 40-page document behind it is never started there."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/big.pdf", "big", 140)
    harness.add_document("https://college.ac.in/next.pdf", "next", 40)

    summary = harness.runner.run(limit=5)

    assert summary.counts["cycles"] == 2
    # Cycle 1: the 140-page document alone, converted in full, then extracted.
    assert "convert:big" in harness.events
    first_extract = harness.events.index("wait_ready")
    assert harness.events.index("convert:big") < first_extract
    assert harness.events.index("llm_call") > first_extract
    assert "convert:next" not in harness.events[: harness.events.index("stop", 1)]
    # Cycle 2 exists for the 40-page document.
    assert harness.events.count("convert:next") == 1
    assert summary.counts["extracted"] == 2
    assert summary.counts["pages"] == 180
    # The 140-page document was never truncated: its parse has 140 pages.
    rows = harness.parse_repo.rows.values()
    assert sorted(row.pages for row in rows) == [40, 140]


def test_known_page_count_that_would_cross_is_never_started(tmp_path) -> None:
    """A cached 40-page document after 80 known converted pages is deferred
    whole to the next cycle — sizing never revisits a completed document."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 80)
    harness.add_document("https://college.ac.in/b.pdf", "b", 40)
    harness.add_document("https://college.ac.in/c.pdf", "c", 10)

    # Pre-acquire all three documents so every page count is known.
    from fmd.orchestrate.acquire import AcquisitionStage

    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=CountingT0(),
        t1=harness.t1,
    )
    stage.run(summary=RunSummary(run_id="s", stage="acquire", started_at=utcnow()), limit=10)
    assert harness.parse_repo.count() == 3

    harness.events.clear()
    summary = harness.runner.run(limit=5)

    # a(80) fits; b(40) would cross (120 > 100) → deferred; c(10) fits.
    # Cycle composition is asserted, not just page totals: the deferred document
    # is never started (documents=1 in the first cycle), and it does not get
    # skipped in favour of later work — b and c share the second cycle.
    cycles = []
    for line in harness.lines:
        documents = int(line.split("documents=")[1].split()[0])
        pages = int(line.split("pages=")[1].split()[0])
        cycles.append((documents, pages))
    assert cycles == [(1, 80), (2, 50)]
    assert summary.counts["cycles"] == 2
    assert summary.counts["cache_hits"] == 3  # one parse consumed per document


def test_434_page_document_runs_alone(tmp_path) -> None:
    """A document larger than batch_pages runs alone: taken first, converted
    in full, extracted, and no other document joins the cycle."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/annual.pdf", "annual", 434)
    harness.add_document("https://college.ac.in/small.pdf", "small", 3)

    summary = harness.runner.run(limit=5)

    assert summary.counts["cycles"] == 2
    first_cycle_end = harness.events.index("stop", 1)  # stop after cycle 1
    assert "convert:annual" in harness.events[:first_cycle_end]
    assert "convert:small" not in harness.events[:first_cycle_end]
    assert "llm_call" in harness.events[:first_cycle_end]
    assert [row.pages for row in harness.parse_repo.rows.values()].count(434) == 1
    assert summary.counts["extracted"] == 2


def test_conversion_failure_records_and_batch_continues_next_run_retries(tmp_path) -> None:
    """One document failing to convert is recorded; the batch continues; the
    next run retries it from scratch — no partial parse is ever read."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/broken.pdf", "broken", 5)
    harness.add_document("https://college.ac.in/fine.pdf", "fine", 3)

    class FailFirst(PageCountT1):
        def __init__(self, inner: PageCountT1) -> None:
            self.inner = inner
            self.failed = False
            self.events = inner.events
            self.calls: list[str] = []

        def __call__(self, data: bytes) -> Any:
            if not self.failed:
                self.failed = True
                self.calls.append("boom")
                raise RuntimeError("docling exploded mid-document")
            return self.inner(data)

    harness.runner.t1 = FailFirst(harness.t1)
    summary = harness.runner.run(limit=5)

    assert summary.counts["cycles"] == 1
    # CR-13: the generic conversion failure is ledgered + counted failed.
    assert summary.counts["failed"] == 1
    assert summary.counts.get("abstained", 0) == 0
    assert summary.counts["converted"] == 1
    assert summary.counts["extracted"] == 1  # the fine document still extracted
    assert harness.parse_repo.count() == 1  # nothing cached for the failure
    assert harness.controller.stopped is True
    outcomes = [row for row in summary.outcomes if row.get("outcome") in {"failed", "extracted"}]
    assert {row["outcome"] for row in outcomes} == {"failed", "extracted"}

    # Second run: the failed document is retried from scratch and succeeds.
    harness.runner.t1 = harness.t1
    harness.events.clear()
    summary2 = harness.runner.run(limit=5)
    assert summary2.counts["converted"] == 1
    assert summary2.counts["extracted"] == 1
    assert harness.parse_repo.count() == 2


def test_server_start_failure_aborts_cycle_and_leaves_server_stopped(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)
    harness.controller.fail_start = True

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    assert any("server" in str(f.get("reason", "")).lower() for f in summary.failures)
    assert harness.controller.stopped is True  # left stopped, never left running
    assert summary.counts.get("extracted", 0) == 0


def test_llm_failure_is_isolated_and_server_still_stopped(tmp_path) -> None:
    """A document whose extraction (LLM) fails is recorded; the parse stays
    cached; the server is stopped at the end; the next run retries it."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/r.pdf", "r", 3)
    harness.router.fail_for = {"*"}

    summary = harness.runner.run(limit=5)

    assert summary.counts.get("extracted", 0) == 0
    assert summary.failed is True  # nothing extractable this run
    assert harness.parse_repo.count() == 1  # the parse survived
    assert harness.controller.stopped is True

    harness.router.fail_for = set()
    harness.events.clear()
    summary2 = harness.runner.run(limit=5)
    assert summary2.counts["cache_hits"] == 1  # zero conversion on the retry
    assert summary2.counts["extracted"] == 1


def test_sigint_stops_the_run_and_leaves_the_server_stopped(tmp_path) -> None:
    """The SIGINT handler sets the stop flag; the run ends between documents
    and the try/finally still stops the server."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 60)
    harness.add_document("https://college.ac.in/b.pdf", "b", 60)

    stop = threading.Event()

    # Trip the flag when the first document's conversion completes (Ctrl-C
    # arriving mid-cycle): the in-flight document finishes, the second one
    # never starts, the server is never started, and the finally stops it.
    class TripOnA(PageCountT1):
        def __init__(self, inner: PageCountT1) -> None:
            self.inner = inner
            self.events = inner.events
            self.calls: list[str] = []

        def __call__(self, data: bytes) -> Any:
            doc = self.inner(data)
            if self.inner.calls and self.inner.calls[-1] == "a":
                stop.set()
            return doc

    harness.runner.t1 = TripOnA(harness.t1)
    summary = harness.runner.run(limit=5, stop_event=stop)

    assert summary.counts["cycles"] == 1  # the second cycle never started
    assert summary.counts["converted"] == 1  # the in-flight document finished
    assert summary.counts.get("extracted", 0) == 0  # extraction never ran
    assert "convert:b" not in harness.events  # the second document never started
    assert "start" not in harness.events  # no server was started for nothing
    assert harness.controller.stopped is True  # the finally still stopped it
    # Persisted work survives the interrupt: the parse of "a" is in the cache.
    assert harness.parse_repo.count() == 1


def test_sigint_handler_is_installed_and_restored() -> None:
    """The runner's SIGINT path: the handler sets the event, then restore()
    puts the previous handler back."""
    from fmd.orchestrate.batched import _install_sigint

    stop = threading.Event()
    restore = _install_sigint(stop)
    try:
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.is_set()
    finally:
        restore()
    assert signal.getsignal(signal.SIGINT) is not stop  # previous handler back


def test_batch_dry_run_plan_writes_nothing_with_unreachable_model_url(
    tmp_path, monkeypatch
) -> None:
    """``--batched --dry-run`` prints the cycle plan, contacts no model URL
    (the router would raise), converts nothing and writes nothing."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.orchestrator.router = _UnreachableRouter()
    monkeypatch.setenv("FMD_LOCAL_LLM_URL", "http://127.0.0.1:9/v1")
    harness.add_document("https://college.ac.in/a.pdf", "a", 140)
    harness.add_document("https://college.ac.in/b.pdf", "b", 40)

    summary = harness.runner.run(limit=5, dry_run=True)

    assert summary.failed is False
    assert harness.controller.events == []  # no server control in a dry run
    assert harness.t1.calls == []  # no conversion
    assert harness.parse_repo.count() == 0  # nothing written
    assert harness.router.calls == []  # no model contact
    cycles = summary.metadata["cycles"]
    assert len(cycles) >= 1
    assert cycles[0]["expected_conversions"] == 2
    assert summary.counts["planned"] == 2


class _UnreachableRouter:
    """A router wired at an unreachable URL: any call is a test failure."""

    def __init__(self) -> None:
        self.models = None
        self.calls: list[Any] = []

    def call(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(args)
        raise AssertionError("dry run must not contact the model URL")


def test_resume_skips_completed_documents(tmp_path) -> None:
    """Re-running skips documents that already have a cached parse AND a
    completed extraction; interrupting a cycle loses only in-flight work."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.add_document("https://college.ac.in/b.pdf", "b", 3)

    first = harness.runner.run(limit=5)
    assert first.counts["extracted"] == 2
    total_converts = len(harness.t1.calls)
    assert total_converts == 2

    harness.events.clear()
    harness.lines.clear()
    second = harness.runner.run(limit=5)

    assert second.counts.get("extracted", 0) == 0  # both already extracted
    assert second.counts.get("converted", 0) == 0
    assert len(harness.t1.calls) == total_converts  # zero new conversions
    assert second.counts["cycles"] == 0  # nothing left in the queue


def test_server_control_off_is_a_hard_error(tmp_path, monkeypatch) -> None:
    """``FMD_SERVER_CONTROL=off`` was removed: the run fails, it never degrades."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    monkeypatch.setenv("FMD_SERVER_CONTROL", "off")

    with pytest.raises(ServerControlError, match="no longer supported"):
        harness.runner.run(limit=5)

    # Nothing converted or extracted on the way to the failure.
    assert harness.t1.calls == []
    assert not {"stop", "start", "wait_ready"} & set(harness.controller.events)


def test_server_control_off_is_a_hard_error_for_dry_run(tmp_path, monkeypatch) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    monkeypatch.setenv("FMD_SERVER_CONTROL", "off")

    with pytest.raises(ServerControlError, match="no longer supported"):
        harness.runner.run(limit=5, dry_run=True)

    assert harness.controller.events == []


def test_missing_controller_is_a_hard_error(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.runner.controller = None

    with pytest.raises(ServerControlError, match="server controller"):
        harness.runner.run(limit=5)

    assert harness.t1.calls == []


def test_dry_run_without_controller_still_plans(tmp_path) -> None:
    """A dry run never touches the server, so it needs no controller."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.runner.controller = None

    summary = harness.runner.run(limit=5, dry_run=True)

    assert summary.metadata["server_control"] == "none"
    assert summary.counts["planned"] == 1
    assert harness.controller.events == []


def test_keep_server_leaves_it_running(tmp_path) -> None:
    """``--keep-server`` is the only exit path that leaves the server up."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.runner.keep_server = True

    summary = harness.runner.run(limit=5)

    assert summary.counts["extracted"] == 1
    assert harness.controller.stopped is False  # left running by request
    assert summary.metadata["keep_server"] is True


def test_take_batch_sizing_rule() -> None:
    """Unit check of the sizing rule: cutoff at document boundaries only; the
    crossing document always finishes; known-size documents that would cross
    are never started; a larger-than-limit document runs alone."""

    def item(snapshot_id: int, known: int | None) -> Any:
        snapshot = type("S", (), {"id": snapshot_id, "sha256": f"{snapshot_id:064d}"})()
        return type(
            "W",
            (),
            {
                "snapshot": snapshot,
                "known_pages": known,
                "url": None,
                "cache_hit": known is not None,
            },
        )()

    # Known 140-page doc crosses and finishes alone; the 40-page doc defers.
    batch = take_batch([item(1, 140), item(2, 40)], batch_pages=100, pages_for=lambda sha: None)
    assert [i.snapshot.id for i in batch] == [1]

    # An UNCACHED document's size is unknowable before conversion: the dry plan
    # takes it (contributing nothing known) and keeps packing; the live cycle
    # re-evaluates after each conversion and stops the batch there.
    batch = take_batch([item(1, None), item(2, 40)], batch_pages=100, pages_for=lambda sha: None)
    assert [i.snapshot.id for i in batch] == [1, 2]

    # Known sizes pack until the limit; a document that would cross defers and
    # ENDS the batch — later documents never jump the queue (priority order).
    batch = take_batch(
        [item(1, 80), item(2, 40), item(3, 10)], batch_pages=100, pages_for=lambda sha: None
    )
    assert [i.snapshot.id for i in batch] == [1]

    # A 434-page document runs alone.
    batch = take_batch([item(1, 434), item(2, 3)], batch_pages=100, pages_for=lambda sha: None)
    assert [i.snapshot.id for i in batch] == [1]


def test_script_server_controller_health_poll_and_errors(tmp_path) -> None:
    """The default adapter shells out to the script and polls /health with a
    timeout; a missing script and a never-ready server are named errors."""
    script = tmp_path / "serve_fake.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        'case "$1" in\n  stop) echo stopped ;;\n  start) echo started ;;\n'
        "  *) exit 3 ;;\nesac\n",
        encoding="utf-8",
    )
    script.chmod(0o755)

    controller = ScriptServerController(script, base_url="http://127.0.0.1:9/v1")
    assert controller.health_url == "http://127.0.0.1:9/health"
    controller.stop()
    controller.start()
    with pytest.raises(Exception) as excinfo:
        controller.wait_ready(0.1)
    assert "not ready" in str(excinfo.value)
    assert "127.0.0.1:9/health" in str(excinfo.value)

    missing = ScriptServerController(tmp_path / "absent.sh")
    with pytest.raises(Exception) as excinfo2:
        missing.stop()
    assert "does not exist" in str(excinfo2.value)


def test_resolve_script_finds_repo_relative_path() -> None:
    resolved = resolve_script("scripts/serve_local.sh")
    assert resolved.is_file()
    assert resolved.name == "serve_local.sh"


class _StubT2Cache:
    """Runner-facing T2 tier cache stub: sizing + lookup, no store."""

    def __init__(self, rows: dict[str, tuple[int, Any]]) -> None:
        self.rows = rows

    def has_parse(self, sha, policy) -> bool:
        return sha in self.rows

    def pages_for(self, sha, policy):
        row = self.rows.get(sha)
        return row[0] if row else None

    def lookup(self, sha, policy):
        from fmd.acquire.parse_cache import CacheHit, CacheMiss

        row = self.rows.get(sha)
        if row is None:
            return None, CacheMiss(None, "no_cache_entry", "stub")
        return row[1], CacheHit(
            key_digest="stub" * 8,
            object_sha256="o" * 64,
            pages=row[0],
            parser="rapidocr",
            parser_version="3.10.0",
        )


def test_sizing_reads_t2_cache_rows(tmp_path) -> None:
    """Wave-3 sizing note: a T2-cached scan is known-pages to the batch sizer —
    it goes straight to the extract phase of its first cycle and no converter
    is ever invoked for it."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    _document, scan = harness.add_document("https://college.ac.in/scan.pdf", "scan-doc", 3)
    del harness.t1_pages["scan-doc"]  # a live conversion would raise: must not run
    from dataclasses import replace as _replace

    from test_w10_support import report_doc

    t2doc = _replace(report_doc(), tier="T2", tool="rapidocr", tool_version="3.10.0")
    harness.orchestrator._t2_parse_cache_instance = _StubT2Cache({scan.sha256: (3, t2doc)})

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 1
    assert summary.counts.get("converted", 0) == 0
    assert "convert:scan-doc" not in harness.events, (
        "a T2-cached scan must not be converted in the acquire phase"
    )
    # line_pages counts known pages too, even when no conversion ran
    assert "pages=3" in harness.lines[0]


class RecordingStore(SnapshotStore):
    """Real store that records byte reads with the current window phase and
    can open a gate when a target sha is read (prefetch determinism)."""

    def __init__(self, root: Path, phases: dict[str, str]) -> None:
        super().__init__(root)
        self.phases = phases
        self.reads: list[tuple[str, str]] = []
        self.gate = threading.Event()
        self.gate_sha: str | None = None
        self.fail_once_in_open_window = False

    def get(self, sha256: str) -> bytes:
        # Fail exactly one read issued while a window is OPEN (the prefetch
        # worker) — the live acquire-loop read runs window-closed.
        if self.fail_once_in_open_window and self.phases["current"] == "window-open":
            self.fail_once_in_open_window = False
            raise RuntimeError("simulated store hiccup")
        data = super().get(sha256)
        self.reads.append((self.phases["current"], sha256))
        if sha256 == self.gate_sha:
            self.gate.set()
        return data


class PhaseController(FakeController):
    """FakeController that flips the shared window phase on stop/start and
    holds wait_ready until the prefetch has landed (bounded, for determinism)."""

    def __init__(self, *, events: list[str], phases: dict[str, str]) -> None:
        super().__init__(events=events)
        self.phases = phases

    def stop(self) -> None:
        self.phases["current"] = "window-closed"
        super().stop()

    def start(self, slots: int | None = None) -> None:
        self.phases["current"] = "window-open"
        super().start(slots)

    def wait_ready(self, timeout_s: float) -> None:
        self.gate.wait(2.0)  # set by RecordingStore when the prefetched bytes land
        self.gate.clear()
        super().wait_ready(timeout_s)


def test_prefetch_reads_next_batch_bytes_during_the_gpu_window(tmp_path) -> None:
    """Double buffering: while cycle 1's extraction phase keeps the server up,
    cycle 2's first document's bytes are already read off-thread — the next
    server-stopped window starts converting immediately, without disk I/O."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    _doc_big, big = harness.add_document("https://college.ac.in/big.pdf", "big", 140)
    _doc_next, nxt = harness.add_document("https://college.ac.in/next.pdf", "next", 40)

    phases = {"current": "window-closed"}
    recording = RecordingStore(tmp_path / "snapshots", phases)
    harness.orchestrator.store = recording
    harness.controller = PhaseController(events=harness.events, phases=phases)
    harness.controller.gate = recording.gate
    recording.gate_sha = nxt.sha256  # hold wait_ready until the prefetch lands
    harness.runner.controller = harness.controller

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["cycles"] == 2
    assert recording.reads.count(("window-open", nxt.sha256)) >= 1, (
        "the next batch's bytes must be read while a window is open"
    )
    # Cycle 2's stop happens when the prefetch already delivered the bytes:
    second_stop = harness.events.index("stop", 1)
    first_prefetched = next(
        i for i, (phase, sha) in enumerate(recording.reads) if sha == nxt.sha256
    )
    assert (
        first_prefetched < len([1 for e in harness.events[: second_stop + 1] if e == "stop"])
        or recording.reads[first_prefetched][0] == "window-open"
    )
    # And the acquire loop consumed the prefetched bytes: exactly ONE live read
    # of `next` happened inside a closed window — none.
    assert ("window-closed", nxt.sha256) not in recording.reads


def test_prefetch_failure_falls_back_to_live_read(tmp_path) -> None:
    """A worker-side read failure must never lose the document: the acquire
    loop falls back to a live read and the cycle completes normally."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    _doc_big, _big = harness.add_document("https://college.ac.in/big.pdf", "big", 140)
    _doc_next, nxt = harness.add_document("https://college.ac.in/next.pdf", "next", 40)

    phases = {"current": "window-closed"}
    recording = RecordingStore(tmp_path / "snapshots", phases)
    recording.fail_once_in_open_window = True  # the worker's read of `next` fails
    harness.orchestrator.store = recording
    harness.controller = PhaseController(events=harness.events, phases=phases)
    harness.controller.gate = threading.Event()  # never blocks
    harness.runner.controller = harness.controller

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["cycles"] == 2
    assert summary.counts["extracted"] == 2


def test_prefetch_buffer_take_and_close(tmp_path) -> None:
    """Unit: non-blocking take, unknown sha ⇒ None, close joins the worker."""
    store = SnapshotStore(tmp_path / "s")
    sha = store.put(b"%PDF-1.4\nprefetch-unit\n")
    buffer = PrefetchBuffer(store=store, depth=2)
    buffer.submit([sha, "f" * 64])
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and buffer.take(sha) is None:
        time.sleep(0.01)  # the worker may not have landed yet
    buffer.close()
    assert buffer.take("e" * 64) is None


def test_prefetch_buffer_is_bounded_by_bytes_and_by_the_next_window(tmp_path) -> None:
    """In-flight documents are capped by bytes, and stale buffered bytes go.

    The depth alone does not bound memory: four large PDFs can be GiBs. A
    document over the byte cap is not buffered (the acquire loop reads it live)
    and the drop is counted. Bytes for a document the next window no longer
    needs are released immediately instead of accumulating for the whole run.
    """
    store = SnapshotStore(tmp_path / "s")
    sha_big = store.put(b"%PDF-1.4\n" + b"x" * 8192)
    sha_keep = store.put(b"%PDF-1.4\nkeep\n")
    sha_next = store.put(b"%PDF-1.4\nnext\n")
    buffer = PrefetchBuffer(store=store, depth=4, max_bytes=4096)

    buffer.submit([sha_big])
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and buffer.evicted == 0:
        time.sleep(0.01)
    buffer.close()
    assert buffer.evicted == 1
    assert buffer.take(sha_big) is None  # never buffered: live read wins
    assert buffer.reads == []

    # A document that fits is buffered...
    buffer = PrefetchBuffer(store=store, depth=4, max_bytes=4096)
    buffer.submit([sha_keep])
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and sha_keep not in buffer.reads:
        time.sleep(0.01)
    assert sha_keep in buffer.reads
    # ...and released when the next window no longer asks for it.
    buffer.submit([sha_next])
    buffer.close()
    assert buffer.take(sha_keep) is None


# --------------------------------------------------------------------- cache flags
# P0b G-BATCH: --batched must honour --from-cache / --no-acquire (no Docling),
# not silently fall back to inline conversion.


def test_allow_convert_property_follows_flags(tmp_path) -> None:
    """``_allow_convert`` mirrors the non-batched rule: not (from_cache or
    no_acquire). Default (no flags) stays True so behaviour is unchanged."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)

    assert harness.runner._allow_convert is True  # default: unchanged
    harness.runner.from_cache = True
    assert harness.runner._allow_convert is False
    harness.runner.from_cache = False
    harness.runner.no_acquire = True
    assert harness.runner._allow_convert is False


def test_default_run_is_live_and_converts(tmp_path) -> None:
    """No flags ⇒ the live cycle route: convert in the window, extract after."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    summary = harness.runner.run(limit=5)

    assert summary.metadata["mode"] == "live"
    assert summary.counts["extracted"] == 1
    assert summary.counts["converted"] == 1
    assert harness.controller.stopped is True


def test_extraction_never_reconverts_inline_after_the_window(tmp_path) -> None:
    """A parse the cache did not store is reported, never re-converted inline.

    The window has closed and the text model is resident again; an inline
    CUDA conversion there aborts on VRAM (the card keeps <1 GiB for Docling
    with the 26B server up), and shrinking cannot help a single document. So
    after the window's one conversion, extraction is cache-only: the document
    is recorded ``not_extractable`` with the cache's exact refusal reason and
    its pages, instead of a misleading ``missing_parse_cache`` abstain.
    """
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/uncached.pdf", "uncached", 5)
    # The conversion succeeds but the parse is refused by the cache (the same
    # shape as a T3/needs_review parse or a stale policy digest).
    harness.parse_cache.store_parse = lambda *args, **kwargs: CacheMiss(  # type: ignore[method-assign]
        None, "store_refusal", "refused"
    )

    summary = harness.runner.run(limit=5)

    # Exactly one conversion: the CUDA window's. The extraction phase invoked
    # no converter while the text model was resident.
    assert harness.t1.calls == ["uncached"]
    assert summary.counts.get("missing_parse_cache", 0) == 0
    assert summary.counts.get("abstained", 0) == 0
    assert summary.counts["not_extractable:store_refusal"] == 1
    assert summary.counts["pages_not_extractable"] == 5
    assert summary.counts.get("extracted", 0) == 0
    rows = [row for row in summary.outcomes if row.get("outcome") == "not_extractable"]
    assert rows and rows[0]["reason"] == "store_refusal" and rows[0]["pages"] == 5


def test_from_cache_uncached_defers_with_retry_no_docling(tmp_path) -> None:
    """``--batched --from-cache`` on an uncached document: deferred to acquire
    (missing_parse_cache + a bounded retry row), zero conversion (no
    Docling/OCR), no server control, and no stage failure."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.runner.from_cache = True

    summary = harness.runner.run(limit=5)

    assert summary.counts["missing_parse_cache"] == 1
    assert summary.counts["deferred"] == 1
    assert summary.counts.get("abstained", 0) == 0
    assert summary.counts.get("extracted", 0) == 0
    assert harness.t1.calls == [], "extract --from-cache must invoke no Docling"
    assert not {"stop", "start", "wait_ready"} & set(harness.controller.events), (
        "cache-only run manages no server"
    )
    assert summary.metadata["mode"] == "from_cache"
    assert summary.metadata["server_control"] == "cache_only"
    assert summary.failed is False  # deferred, not a failed stage
    deferred = [row for row in summary.outcomes if row.get("outcome") == "deferred"]
    assert deferred and deferred[0]["reason"] == "missing_parse_cache"
    retry = harness.documents.get_retry(document.id, stage="acquire")
    assert retry is not None and retry.last_reason == "missing_parse_cache"
    assert harness.snapshots.get_retry(snapshot.id, stage="extract") is None


def test_no_acquire_uncached_records_missing_parse_no_docling(tmp_path) -> None:
    """``--batched --no-acquire`` behaves like --from-cache for the no-Docling
    guarantee, and labels mode=no_acquire."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.runner.no_acquire = True

    summary = harness.runner.run(limit=5)

    assert summary.counts["missing_parse_cache"] == 1
    assert summary.counts["deferred"] == 1
    assert summary.failed is False
    assert harness.t1.calls == []
    assert not {"stop", "start", "wait_ready"} & set(harness.controller.events)
    assert summary.metadata["mode"] == "no_acquire"
    assert summary.metadata["server_control"] == "cache_only"


def test_from_cache_extracts_cached_doc_without_conversion(tmp_path) -> None:
    """``--batched --from-cache`` with a cached parse: extracted with zero
    conversion in the extract phase (the converter is never re-invoked)."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    # Pre-acquire only (populate the cache) without extracting.
    from fmd.orchestrate.acquire import AcquisitionStage

    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=CountingT0(),
        t1=harness.t1,
    )
    stage.run(
        summary=RunSummary(run_id="s", stage="acquire", started_at=utcnow()),
        limit=10,
    )
    assert harness.parse_repo.count() == 1
    converts_before = len(harness.t1.calls)

    harness.events.clear()
    harness.lines.clear()
    harness.runner.from_cache = True
    summary = harness.runner.run(limit=5)

    assert summary.counts["extracted"] == 1
    assert len(harness.t1.calls) == converts_before  # no conversion in extract
    assert not {"stop", "start", "wait_ready"} & set(harness.controller.events)  # no server
    assert summary.metadata["mode"] == "from_cache"
    assert summary.metadata["server_control"] == "cache_only"


def test_dry_run_mode_label_overrides_flags(tmp_path) -> None:
    """A dry run reports mode=dry_run (consistent with non-batched), whatever
    the cache flags say."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.runner.from_cache = True

    summary = harness.runner.run(limit=5, dry_run=True)

    assert summary.metadata["mode"] == "dry_run"


# --------------------------------------------------------------------- force
# --force must re-select snapshots already extracted at this tool version
# (the non-batched orchestrator.extract already widens the queue this way).


def test_force_reselects_already_extracted_documents(tmp_path) -> None:
    """After a completed run, --force yields cycles>0 and re-extracts the
    document; a run without --force stays empty (default unchanged)."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    first = harness.runner.run(limit=5)
    assert first.counts["cycles"] == 1
    assert first.counts["extracted"] == 1
    converts_after_first = len(harness.t1.calls)

    # Default (no --force) is unchanged: nothing left in the queue.
    resume = harness.runner.run(limit=5)
    assert resume.counts["cycles"] == 0
    assert resume.counts.get("extracted", 0) == 0

    harness.events.clear()
    harness.lines.clear()
    harness.runner.force = True
    forced = harness.runner.run(limit=5)

    assert forced.counts["cycles"] == 1
    assert forced.counts["extracted"] == 1
    assert forced.failed is False
    # The parse was cached: force re-extracts, it never re-converts.
    assert forced.counts.get("converted", 0) == 0
    assert len(harness.t1.calls) == converts_after_first


def test_force_appends_new_evidence_and_supersedes_old_claims(tmp_path) -> None:
    """--force is append-only: a new extraction row and new claims, while the
    first run's rows keep their content (never updated in place). The old
    claims are retired through ``superseded_by`` (invariant 8), not left as
    duplicate active copies."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    first = harness.runner.run(limit=5)
    assert first.counts["extracted"] == 1
    old_extractions = list(harness.extractions.rows)
    old_claims = list(harness.claims.rows)
    assert old_extractions and old_claims

    harness.runner.force = True
    forced = harness.runner.run(limit=5)
    assert forced.counts["extracted"] == 1

    # Old rows untouched; exactly one new extraction appended for the snapshot.
    assert harness.extractions.rows[: len(old_extractions)] == old_extractions
    assert len(harness.extractions.rows) == len(old_extractions) + 1
    appended = harness.extractions.rows[-1]
    assert appended.id not in {row.id for row in old_extractions}
    assert appended.snapshot_id == snapshot.id
    assert appended.tool_version == old_extractions[0].tool_version

    # New claims belong to the new extraction; the old ones keep their content
    # but are now superseded by the first new claim for the same predicate.
    new_claims = harness.claims.rows[len(old_claims) :]
    assert new_claims
    assert all(row.extraction_id == appended.id for row in new_claims)
    first_new = {}
    for row in new_claims:
        first_new.setdefault((row.entity_id, row.predicate), row.id)
    for old, current in zip(old_claims, harness.claims.rows, strict=False):
        assert current.value == old.value
        assert current.quote == old.quote
        target = first_new.get((old.entity_id, old.predicate))
        if target is not None:
            assert current.superseded_by == target
    assert forced.counts.get("superseded", 0) > 0


def test_force_from_cache_reextracts_without_conversion(tmp_path) -> None:
    """--force composes with --from-cache: the cached document is selected and
    re-extracted from the cached parse, with zero conversion."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    first = harness.runner.run(limit=5)
    assert first.counts["extracted"] == 1
    converts_after_first = len(harness.t1.calls)
    rows_after_first = len(harness.extractions.rows)

    harness.runner.from_cache = True
    harness.runner.force = True
    forced = harness.runner.run(limit=5)

    assert forced.counts["cycles"] == 1
    assert forced.counts["extracted"] == 1
    assert len(harness.t1.calls) == converts_after_first
    assert len(harness.extractions.rows) == rows_after_first + 1


def test_force_prefers_never_extracted_snapshots(tmp_path) -> None:
    """--force must mine fresh documents before re-running the oldest ones:
    the old id-ordered queue re-mined the same 5 snapshots 7-9 times."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    _doc_a, first = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    _doc_b, second = harness.add_document("https://college.ac.in/b.pdf", "b", 3)

    assert harness.runner.run(limit=1).counts["extracted"] == 1
    assert [row.snapshot_id for row in harness.extractions.rows] == [first.id]

    harness.runner.force = True
    forced = harness.runner.run(limit=1)

    assert forced.counts["extracted"] == 1
    # The never-extracted snapshot was mined before the already-done one.
    assert [row.snapshot_id for row in harness.extractions.rows] == [first.id, second.id]


# --------------------------------------------------- CUDA window gating
# A window stops (and later restarts) the 26B text model. Only a conversion
# that may need CUDA justifies that; a T0-only (or cache-only) batch does not.


def test_t0_only_batch_skips_the_cuda_window_and_keeps_the_server(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.runner.t0 = lambda data: t0_clean_doc()
    harness.add_document("https://college.ac.in/text.pdf", "text", 3)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 1
    # The server is started once for extraction and never stopped mid-run.
    assert harness.events.count("stop") == 1  # the run-final stop only
    assert harness.events.index("start") < harness.events.index("llm_call")
    assert "stop" not in harness.events[: harness.events.index("llm_call")]
    # Honest summary: window skipped with its reason, real device recorded.
    assert summary.counts["gpu_window_skipped"] == 1
    assert summary.metadata["gpu_window_skipped_reasons"] == {"t0_only_batch": 1}
    assert summary.metadata["converter_devices"] == {"cpu": 1}
    assert harness.t1.calls == []


def test_t0_probe_parse_is_reused_by_the_cycle_conversion(tmp_path) -> None:
    """The T0 probe must not read the same document twice in one cycle.

    With a T0 cache wired, the probe's final T0 parse is stored, so the
    kept-server conversion right after it is a cache hit: the parser runs once
    per document, not once for the window decision and once for acquisition.
    """
    from fmd.acquire.parse_cache import ParseCache

    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.orchestrator._t0_parse_cache_instance = ParseCache(
        harness.parse_repo, harness.store, tier="T0"
    )
    calls = {"n": 0}

    def counting_t0(data):
        calls["n"] += 1
        return t0_clean_doc()

    harness.runner.t0 = counting_t0
    harness.add_document("https://college.ac.in/text.pdf", "text", 3)

    summary = harness.runner.run(limit=5)

    assert summary.counts["extracted"] == 1
    assert calls["n"] == 1, "the probe parse is reused, not repeated"
    assert harness.parse_repo.count() == 1


def test_all_cache_hit_batch_skips_the_cuda_window(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    from fmd.orchestrate.acquire import AcquisitionStage

    AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=CountingT0(),
        t1=harness.t1,
    ).run(summary=RunSummary(run_id="pre", stage="acquire", started_at=utcnow()), limit=10)

    harness.events.clear()
    summary = harness.runner.run(limit=5)

    assert summary.counts["extracted"] == 1
    assert harness.events.count("stop") == 1
    assert "stop" not in harness.events[: harness.events.index("llm_call")]
    assert summary.metadata["gpu_window_skipped_reasons"] == {"all_cache_hits": 1}


def test_kept_server_cycle_fails_when_conversion_escalates_to_a_cuda_tier(tmp_path) -> None:
    """Invariant 11: if the T0 probe promised no CUDA tier but conversion
    escalates, the deviation is recorded and the cycle stops, never silently
    running a CUDA tier on CPU while the text model holds the card."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    calls = {"n": 0}

    def flaky_t0(data):
        calls["n"] += 1
        return t0_clean_doc() if calls["n"] == 1 else t0_table_doc()

    harness.runner.t0 = flaky_t0
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    assert any(row.get("reason") == "cuda_tier_outside_window" for row in summary.failures)


# ------------------------------------------------- run-local reporting counts
# The summary of one batched run must describe that run: selected = documents
# taken, parsed = documents with a usable parse (cache + converted), pages =
# pages processed vs pages_converted = pages converted live. The old summary
# double-counted parsed (acquire + extractor re-read) and reported the child's
# selected (to-convert only) as the run's selection.


def test_cycle_counts_are_disjoint_and_run_local(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    _doc_a, _snap_a = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    doc_b, _snap_b = harness.add_document("https://college.ac.in/b.pdf", "b", 4)

    # Pre-acquire b only: its parse is cached, so the cycle serves it from cache
    # (no converter call) while a still needs a live conversion.
    from fmd.orchestrate.acquire import AcquisitionStage

    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=registry.acquire),
        t0=CountingT0(),
        t1=harness.t1,
    )
    selected_b = [
        snapshot
        for snapshot in harness.snapshots.list_extractable(None, 5)
        if snapshot.document_id == doc_b.id
    ]
    stage.run(
        summary=RunSummary(run_id="pre", stage="acquire", started_at=utcnow()),
        selected=selected_b,
    )
    harness.lines.clear()

    summary = harness.runner.run(limit=5)
    counts = summary.counts

    # Both documents were taken into the cycle, not just the one converted.
    assert counts["selected"] == 2
    assert counts["parsed"] == 2
    # Disjoint by construction: every parsed document is exactly one of these.
    assert counts["cache_hits"] + counts["converted"] == counts["parsed"]
    assert counts["cache_hits"] == 1
    assert counts["converted"] == 1
    # Pages processed (cached + converted) vs pages actually converted.
    assert counts["pages"] == 3 + 4
    assert counts["pages_converted"] == 3
    # The actual converter device, per document then aggregated.
    assert summary.metadata["converter_devices"] == {"cuda": 1}
    assert summary.metadata["device_requested"] == "cuda"
    line = harness.lines[0]
    assert "documents=2" in line
    assert "pages=7" in line
    assert "pages_converted=3" in line


def test_batch_line_throughput_is_converted_pages_over_conversion_time(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry)
    lines: list[str] = []
    harness.runner.line_sink = lines.append

    harness.runner._emit_line(
        1,
        documents=3,
        pages=30,
        pages_converted=10,
        cache_hits=2,
        seconds=60.0,
        conversion_seconds=30.0,
        device="cpu",
    )

    line = lines[0]
    assert line.startswith("[batch] cycle=1")
    assert "pages=30" in line
    assert "pages_converted=10" in line
    assert "pages_per_min=20.0" in line  # 10 converted pages / 0.5 conversion min
    assert "device=cpu" in line


def test_conversion_child_crash_is_still_a_failure(tmp_path) -> None:
    """A genuine child crash fails the run; deferral logic never masks it."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)

    def crashing_child(argv: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=1, stdout="", stderr="child exploded")

    harness.runner.child_runner = crashing_child

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    reasons = [str(row.get("reason")) for row in summary.failures]
    assert any("child" in reason for reason in reasons), reasons


def test_acquired_document_without_a_parse_is_deferred_not_extracted(tmp_path) -> None:
    """After a window, extractable means the cache holds the parse.

    A document with no acquisition row may still have been stored, so the
    cache is asked; when it misses, the document is deferred with a bounded
    retry row instead of being handed to a cache-only extractor that can only
    abstain ``missing_parse_cache``.
    """
    from fmd.orchestrate.batched import WorkItem
    from fmd.orchestrate.ledger import RunSummary, utcnow

    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    document, snapshot = harness.add_document("https://college.ac.in/unparsed.pdf", "u", 3)
    item = WorkItem(
        snapshot=snapshot, document=document, url=document.url, cache_hit=False, known_pages=None
    )
    cycle = RunSummary(run_id="cycle", stage="extract_batched", started_at=utcnow())

    extractable = harness.runner._extractable_after_acquire([item], {}, cycle)

    assert extractable == []
    assert cycle.counts["missing_parse_cache"] == 1
    assert cycle.counts["deferred"] == 1
    retry = harness.documents.get_retry(document.id, stage="acquire")
    assert retry is not None and retry.last_reason == "missing_parse_cache"
    assert harness.snapshots.get_retry(snapshot.id, stage="extract") is None


def test_child_raw_logs_are_captured_per_cycle(tmp_path) -> None:
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/big.pdf", "big", 140)
    harness.add_document("https://college.ac.in/next.pdf", "next", 40)
    run_dir = tmp_path / "run"

    class WritingChild(HarnessChildRunner):
        def __init__(self, harness: BatchedHarness) -> None:
            super().__init__(harness)
            self.kwargs: list[dict[str, Any]] = []

        def __call__(self, argv: list[str], **kwargs: Any) -> Any:
            self.kwargs.append(kwargs)
            out, err = kwargs.get("stdout"), kwargs.get("stderr")
            if hasattr(out, "write"):
                out.write("child-stdout\n")
            if hasattr(err, "write"):
                err.write("[acquire] doc=1 tier=T1 status=converted\n")
            return super().__call__(argv, **kwargs)

    child = WritingChild(harness)
    harness.runner.child_runner = child
    harness.runner.run_dir = run_dir

    summary = harness.runner.run(limit=5)

    assert summary.counts["cycles"] == 2
    # One file pair per cycle: cycle 2 never overwrites cycle 1's logs.
    assert (run_dir / "raw" / "cycle-1-child.stdout.log").read_text() == "child-stdout\n"
    assert "status=converted" in (run_dir / "raw" / "cycle-1-child.stderr.log").read_text()
    assert (run_dir / "raw" / "cycle-2-child.stdout.log").is_file()
    assert child.kwargs and all(k["env"]["FMD_ACQUIRE_CHILD"] == "1" for k in child.kwargs)


# ------------------------------------------------ VRAM-aware batch shrinking
# Measured VRAM pressure shrinks the batch (halved, floor one document) and
# retries the same work; the device is never lowered (invariant 11).


def _probe_after_pressure(*, starved_mib: float, freed_mib: float, after_sleeps: int):
    """A probe that is starved until ``after_sleeps`` bounded waits happened."""
    sleeps: list[float] = []

    def probe():
        free = freed_mib if len(sleeps) >= after_sleeps else starved_mib
        return {"vram_used_mib": 0.0, "vram_free_mib": free, "vram_total_mib": 16303.0}

    return probe, sleeps


def test_vram_pressure_shrinks_the_batch_and_retries(tmp_path) -> None:
    """A starved window halves batch.pages (100 → 50) and retries; the retried
    window converts on CUDA, never on CPU."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 60)
    harness.add_document("https://college.ac.in/b.pdf", "b", 60)

    probe, sleeps = _probe_after_pressure(
        starved_mib=500.0,
        freed_mib=16000.0,
        after_sleeps=13,  # one full grace (12 polls) still starved, then freed
    )
    harness.runner._gpu_memory_probe = probe
    harness.runner._restart_sleep = sleeps.append

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    shrinks = summary.metadata["batch_shrinks"]
    assert [(row["from_pages"], row["to_pages"]) for row in shrinks] == [(100, 50)]
    assert shrinks[0]["free_gib"] == pytest.approx(500.0 / 1024.0, abs=1e-3)
    assert shrinks[0]["required_gib"] == 2.0
    assert summary.counts["extracted"] == 2
    assert "cpu" not in summary.metadata["converter_devices"]
    assert summary.metadata["converter_devices"].get("cuda") == 2
    assert any("vram_pressure" in line for line in harness.lines)


def test_single_document_still_too_big_fails_honestly(tmp_path) -> None:
    """At the floor (one document/window) pressure is an honest failure with
    measured numbers; nothing converts, and no CPU path exists."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.runner._gpu_memory_probe = lambda: {
        "vram_used_mib": 0.0,
        "vram_free_mib": 500.0,
        "vram_total_mib": 16303.0,
    }
    harness.runner._restart_sleep = lambda _: None

    summary = harness.runner.run(limit=5)

    assert summary.failed is True
    failure = next(row for row in summary.failures if "insufficient_vram" in str(row.get("reason")))
    assert failure["free_gib"] == pytest.approx(500.0 / 1024.0, abs=1e-3)
    assert failure["required_gib"] == 2.0
    assert harness.t1.calls == []  # nothing converted
    assert "convert:a" not in harness.events
    assert harness.controller.stopped is True
    assert "batch_shrinks" not in summary.metadata  # nothing left to shrink


def test_mid_window_vram_short_shrinks_and_retries_in_a_fresh_child(tmp_path) -> None:
    """A VRAM-short failure *inside* a conversion window (the reproduced
    incident: 0.48 GiB after a prior CUDA context) is retried with a smaller
    batch in a fresh child, not turned into a document verdict."""
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 60)
    harness.add_document("https://college.ac.in/b.pdf", "b", 60)

    class StarvedOnce(PageCountT1):
        def __init__(self, inner: PageCountT1) -> None:
            self.inner = inner
            self.events = inner.events
            self.calls: list[str] = []
            self.failed = False

        def __call__(self, data: bytes) -> Any:
            if b"b" in data and not self.failed:
                self.failed = True
                from fmd.acquire.errors import AcquisitionFailed

                raise AcquisitionFailed(
                    "acquisition_failed:cuda_unavailable_vram",
                    "device 'cuda' requested but 0.48 GiB free < "
                    "min_free_vram_gib 2; free the GPU or batch smaller",
                )
            return self.inner(data)

    harness.runner.t1 = StarvedOnce(harness.t1)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    shrinks = summary.metadata["batch_shrinks"]
    assert [(row["from_pages"], row["to_pages"]) for row in shrinks] == [(100, 50)]
    assert "cuda_unavailable_vram" in str(shrinks[0]["reason"])
    assert summary.counts["extracted"] == 2
    assert "cpu" not in summary.metadata["converter_devices"]


def test_host_memory_short_shrinks_and_retries_never_oom(tmp_path) -> None:
    """A host-RAM shortfall is retried smaller, exactly like a short card.

    Invariant 11 for RAM: when a document cannot fit, record the measured
    reason and run a smaller batch - never let the kernel OOM-kill the run.
    """
    registry = _registry()
    harness = BatchedHarness(tmp_path, registry, batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 60)
    harness.add_document("https://college.ac.in/b.pdf", "b", 60)

    class HostStarvedOnce(PageCountT1):
        def __init__(self, inner: PageCountT1) -> None:
            self.inner = inner
            self.events = inner.events
            self.failed = False

        def __call__(self, data: bytes) -> Any:
            if b"b" in data and not self.failed:
                self.failed = True
                from fmd.acquire.errors import AcquisitionFailed

                raise AcquisitionFailed(
                    "acquisition_failed:host_memory_exhausted",
                    "page 1 needs ~300 MiB to rasterise but only 120 MiB is available",
                )
            return self.inner(data)

    harness.runner.t1 = HostStarvedOnce(harness.t1)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    shrinks = summary.metadata["batch_shrinks"]
    assert [(row["from_pages"], row["to_pages"]) for row in shrinks] == [(100, 50)]
    assert "host_memory_exhausted" in str(shrinks[0]["reason"])
    assert summary.counts["extracted"] == 2
    assert "cpu" not in summary.metadata["converter_devices"]


# ------------------------------------------------------- gap-fill requests (DB)


class _GapfillQueue:
    """In-memory stand-in for ``GapfillRequestsRepo``."""

    def __init__(self, pending: list[Any]) -> None:
        self.pending = pending
        self.consumed: list[tuple[int, int]] = []
        self.failed: list[tuple[int, str]] = []

    def list_pending(self, limit: int | None = None):
        return self.pending if limit is None else self.pending[:limit]

    def consume(
        self, request_id: int, extraction_id: int, *, produced_value: bool, max_attempts: int
    ):
        self.consumed.append((request_id, extraction_id))
        return SimpleNamespace(id=request_id, status="consumed")

    def fail(self, request_id: int, reason: str):
        self.failed.append((request_id, reason))
        return SimpleNamespace(id=request_id, status="failed")


def _gapfill_request(snapshot_id: int) -> Any:
    return SimpleNamespace(
        id=9,
        gap_id="gap-9",
        snapshot_id=snapshot_id,
        field="placement_rate",
        predicate="placement.rate",
        question="What placement rate is printed?",
        hint="page 1",
    )


def _preacquire(harness: BatchedHarness) -> None:
    """Populate the parse cache without extracting (the origin doc's state)."""
    from fmd.orchestrate.acquire import AcquisitionStage

    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=AcquirePolicy.load(acquire=harness.registry.acquire),
        t0=CountingT0(),
        t1=harness.t1,
    )
    stage.run(
        summary=RunSummary(run_id="s", stage="acquire", started_at=utcnow()),
        limit=10,
    )


def test_batched_extractor_wires_gapfill_requests(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry())
    queue = _GapfillQueue([])
    harness.orchestrator._optional = lambda repo: queue  # type: ignore[method-assign]

    extractor = harness.runner._extractor(allow_convert=False)

    assert extractor.gapfill_requests is queue


def test_batched_cycle_consumes_pending_gapfill_request(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry())
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    _preacquire(harness)
    queue = _GapfillQueue([_gapfill_request(snapshot.id)])
    harness.orchestrator._optional = lambda repo: queue  # type: ignore[method-assign]
    harness.runner.from_cache = True

    summary = harness.runner.run(limit=5)

    assert queue.failed == []
    assert queue.consumed and queue.consumed[0][0] == 9
    assert summary.counts["gapfill_requests_consumed"] == 1


def test_batched_run_drains_gapfill_requests_with_an_empty_document_queue(
    tmp_path, monkeypatch
) -> None:
    """A re-extraction targets an already-extracted snapshot: the extract queue
    can be empty and the request must still run."""
    harness = BatchedHarness(tmp_path, _registry())
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    _preacquire(harness)
    queue = _GapfillQueue([_gapfill_request(snapshot.id)])
    harness.orchestrator._optional = lambda repo: queue  # type: ignore[method-assign]
    monkeypatch.setattr(harness.snapshots, "list_extractable", lambda *a, **k: [])
    harness.runner.from_cache = True

    summary = harness.runner.run(limit=5)

    assert queue.consumed and queue.consumed[0][0] == 9
    assert summary.counts["gapfill_requests_consumed"] == 1


def test_batched_live_run_drains_gapfill_requests_without_keep_server(
    tmp_path, monkeypatch
) -> None:
    """The live cycle route drains pending requests even without --keep-server.

    The drain is model work: it starts the text server when the last cycle
    stopped it, and the run-final stop tears it down. One command closes the
    gap-fill loop instead of leaving the request pending until the next run.
    """
    harness = BatchedHarness(tmp_path, _registry())
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    _preacquire(harness)
    queue = _GapfillQueue([_gapfill_request(snapshot.id)])
    harness.orchestrator._optional = lambda repo: queue  # type: ignore[method-assign]
    monkeypatch.setattr(harness.snapshots, "list_extractable", lambda *a, **k: [])
    assert harness.runner.keep_server is False

    summary = harness.runner.run(limit=5)

    assert queue.consumed and queue.consumed[0][0] == 9
    assert summary.counts["gapfill_requests_consumed"] == 1
    assert "start" in harness.controller.events
    assert "wait_ready" in harness.controller.events
    assert harness.controller.stopped is True


def test_batched_empty_queue_never_starts_the_server(tmp_path) -> None:
    """An empty document queue with no pending requests loads no model.

    The run-final stop still runs (the machine must be left clean), but
    nothing is ever started: no work means no text model.
    """
    harness = BatchedHarness(tmp_path, _registry())

    summary = harness.runner.run(limit=5)

    assert summary.counts["cycles"] == 0
    assert "start" not in harness.events
    assert "wait_ready" not in harness.events
    assert harness.controller.starts == 0
    assert harness.controller.stopped is True  # the finally left it stopped


def test_batched_drain_with_only_backed_off_requests_does_not_start_the_server(
    tmp_path,
) -> None:
    """A pending request still in retry backoff must not load the text model.

    Measured in drained13t: extract held 14.8 GiB in every cycle while four
    pending requests deferred on their retry clock - the server was started
    before the extractor knew it had nothing to run. The deferral is still
    recorded and the request stays pending for a later cycle.
    """
    harness = BatchedHarness(tmp_path, _registry())
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    first = harness.runner.run(limit=5)
    assert first.counts["extracted"] == 1
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=100_000,
        max_backoff_s=100_000,
    )
    # A field the held extraction does not answer: the request is not settleable
    # for free, so the retry gate is the only thing that can refuse it.
    request = _gapfill_request(snapshot.id)
    request.field = "registration_closes"
    request.predicate = "exam.registration_closes"
    queue = _GapfillQueue([request])
    harness.orchestrator._optional = lambda repo: queue  # type: ignore[method-assign]
    harness.events.clear()

    summary = harness.runner.run(limit=5)

    assert "start" not in harness.events
    assert "wait_ready" not in harness.events
    assert harness.events.count("start") == 0
    assert queue.consumed == []
    assert summary.counts["gapfill_requests_deferred"] == 1
    assert summary.counts.get("gapfill_requests_consumed", 0) == 0
    assert summary.metadata["gapfill_requests_claimable"] == 0


def test_gapfill_drain_waits_for_a_short_retry_backoff(tmp_path) -> None:
    """A retry due inside the horizon is waited for (the server stays cold).

    The deferral is a clock, not a verdict: minutes of waiting are cheaper
    than a whole new chain, so the drain sleeps until the retry is due. The
    horizon (``gapfill.budgets.retry_wait_s``) keeps a multi-hour backoff from
    holding the run.
    """
    harness = BatchedHarness(tmp_path, _registry())
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=60,
        max_backoff_s=60,
    )
    waits: list[float] = []
    harness.runner._restart_sleep = waits.append
    request = _gapfill_request(snapshot.id)
    now = datetime.now(UTC)

    due = harness.runner._request_retry_due(request, now=now)
    assert due is not None and due > now
    waited = harness.runner._wait_for_gapfill_retries([request])

    assert waits == [waited]
    assert 0 < waited <= 60


def test_gapfill_drain_does_not_wait_past_the_horizon(tmp_path) -> None:
    """A retry beyond the horizon is left pending, with its due time recorded."""
    harness = BatchedHarness(tmp_path, _registry())
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=100_000,
        max_backoff_s=100_000,
    )
    waits: list[float] = []
    harness.runner._restart_sleep = waits.append

    waited = harness.runner._wait_for_gapfill_retries([_gapfill_request(snapshot.id)])

    assert waited == 0.0
    assert waits == []


def test_gapfill_drain_does_not_wait_for_a_due_retry(tmp_path) -> None:
    """An already-due retry needs no wait: the drain runs immediately."""
    harness = BatchedHarness(tmp_path, _registry())
    _document, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.snapshots.record_retry(
        snapshot.id,
        stage="extract",
        reason="chunk_failed:1",
        max_attempts=5,
        backoff_s=0,
        max_backoff_s=0,
    )
    waits: list[float] = []
    harness.runner._restart_sleep = waits.append

    assert harness.runner._wait_for_gapfill_retries([_gapfill_request(snapshot.id)]) == 0.0
    assert waits == []


class ReviewT1(PageCountT1):
    """Fake T1 that produces the human queue (T3/needs_review)."""

    def __call__(self, data: bytes) -> Any:
        from dataclasses import replace

        return replace(
            super().__call__(data),
            tier="T3",
            needs_review=True,
            review_reason="ocr_self_check",
        )


def test_needs_review_conversion_is_reported_not_abstained(tmp_path) -> None:
    """A T3 parse cannot be cached or extracted: say so, count its pages.

    The conversion is not preventable (T3 is only known after the parse), but
    the cache-only extraction after the window must not pretend it was a
    missing cache entry: the exact refusal reason and the pages it cost are
    reported, the document is parked with that reason, and it is never
    selected again.
    """
    harness = BatchedHarness(tmp_path, _registry())
    harness.add_document("https://college.ac.in/scan.pdf", "scan", 81)
    harness.runner.t1 = ReviewT1(harness.t1_pages, events=harness.events)

    summary = harness.runner.run(limit=5)

    assert summary.counts.get("missing_parse_cache", 0) == 0
    assert summary.counts.get("abstained", 0) == 0
    assert summary.counts["not_extractable:needs_review"] == 1
    assert summary.counts["pages_not_extractable"] == 81
    rows = [row for row in summary.outcomes if row.get("outcome") == "not_extractable"]
    assert rows and rows[0]["tier"] == "T3" and rows[0]["pages"] == 81
    # The specific review reason is persisted on the document, not just a tier.
    document = harness.documents.get_by_url("https://college.ac.in/scan.pdf")
    assert document.plan_state == "needs_review"
    assert document.plan_reason == "t3_needs_review:ocr_self_check"

    # Parked once: a second run re-selects nothing and re-converts nothing.
    calls = list(harness.t1.calls)
    harness.runner.run(limit=5)
    assert harness.t1.calls == calls


def test_cache_peek_failures_are_recorded(tmp_path, caplog) -> None:
    """A sizing peek never fails the cycle, but a failing cache is never silent."""
    harness = BatchedHarness(tmp_path, _registry())

    class BrokenCache:
        def has_parse(self, *args: Any) -> bool:
            raise RuntimeError("cache down")

        def pages_for(self, *args: Any) -> int:
            raise RuntimeError("cache down")

        def lookup(self, *args: Any) -> tuple[Any, bool]:
            raise RuntimeError("cache down")

    harness.runner._tier_caches = lambda: [BrokenCache()]
    sha = "ab" * 32
    with caplog.at_level(logging.WARNING):
        assert harness.runner._has_parse(sha) is False
        assert harness.runner._pages_for(sha) is None
        assert harness.runner._cached_text(sha) is None
    assert "parse-cache peek failed" in caplog.text
    assert "parse-cache page count failed" in caplog.text
    assert "parse-cache text lookup failed" in caplog.text
    assert "cache down" in caplog.text


def test_plan_batch_probes_are_bounded_independent_of_queue_size() -> None:
    """CR-65: with a 10x queue of unknown-page documents, pages_for peeks
    (the per-cycle probe/read budget) stop at the probe cap — reads per
    cycle no longer scale with the queue."""
    from fmd.orchestrate.batched import plan_batch

    def item(snapshot_id: int) -> Any:
        snapshot = type("S", (), {"id": snapshot_id, "sha256": f"{snapshot_id:064d}"})()
        return type(
            "W",
            (),
            {
                "snapshot": snapshot,
                "known_pages": None,
                "url": None,
                "cache_hit": False,
            },
        )()

    calls: list[str] = []

    def pages_for(sha: str) -> None:
        calls.append(sha)
        return None

    queue = [item(i) for i in range(1000)]  # 10x a 100-page batch budget
    planned, unknown = plan_batch(queue, batch_pages=100, pages_for=pages_for, probe_cap=10)

    assert unknown == 10
    assert len(planned) == 10
    assert len(calls) <= 11  # one peek per planned unknown (+ at most the stopper)
    # Dry and live share the rule: take_batch composes identically.
    assert len(take_batch(queue, batch_pages=100, pages_for=lambda sha: None, probe_cap=10)) == 10
