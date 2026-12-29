"""Size-aware slot scheduling: planner, server reconfiguration and wiring.

All offline: the "server" is a fake controller recording its call sequence,
documents are cached parses in the in-memory harness, and no GPU, network or
Docling import is involved.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import pytest
from test_orchestrate_batched import BatchedHarness, _registry
from test_w10_support import CountingT0

from fmd.acquire.canonical import PageGeometry, TextBlock, build_canonical
from fmd.acquire.types import ExtractedDoc, PageSpan
from fmd.orchestrate.acquire import AcquisitionStage
from fmd.orchestrate.batched import WorkItem
from fmd.orchestrate.ledger import RunSummary, utcnow
from fmd.orchestrate.slots import (
    SLOTS_ENV,
    SlotPhase,
    SlotPolicy,
    SlotServer,
    plan_slot_phases,
    served_slot_phases,
)

POLICY = SlotPolicy(total_context=65536, max_slots=2, min_slots=1)


# --------------------------------------------------------------------- planner


def test_small_documents_run_parallel_in_one_phase() -> None:
    phases = plan_slot_phases(["a", "b"], [100, 200], POLICY, reserve_tokens=6144)
    assert phases == [
        SlotPhase(slots=2, items=("a", "b"), prompt_tokens=(100, 200)),
    ]


def test_large_document_waits_then_runs_alone_at_reduced_slots() -> None:
    """Small docs first at high parallelism; the large one drains to 1 slot."""
    phases = plan_slot_phases(["small", "large"], [100, 40000], POLICY, reserve_tokens=6144)
    assert [(phase.slots, phase.items, phase.chunked) for phase in phases] == [
        (2, ("small",), False),
        (1, ("large",), False),
    ]


def test_mid_sized_document_uses_the_highest_fitting_slot_count() -> None:
    policy = SlotPolicy(total_context=65536, max_slots=4, min_slots=1)
    # 25k fits 32768 at 2 slots, but not 21845 at 3 -> 2 is the most parallelism
    # that holds it (1 would fit too, but needlessly serialises).
    phases = plan_slot_phases(["mid"], [25000], policy)
    assert phases[0].slots == 2


def test_oversized_document_is_scheduled_for_chunking_never_skipped() -> None:
    phases = plan_slot_phases(["huge"], [100000], POLICY, reserve_tokens=6144)
    assert phases == [
        SlotPhase(slots=1, items=("huge",), chunked=True, prompt_tokens=(100000,)),
    ]


def test_unmeasurable_size_is_admitted_to_the_parallel_phase() -> None:
    """No text yet: admit it - the pipeline's token guard is the hard bound."""
    phases = plan_slot_phases(["unknown"], [None], POLICY)
    assert [(phase.slots, phase.items, phase.chunked) for phase in phases] == [
        (2, ("unknown",), False)
    ]


def test_policy_validates_and_never_returns_zero_slots() -> None:
    with pytest.raises(ValueError, match="total_context"):
        SlotPolicy(total_context=0)
    with pytest.raises(ValueError, match="max_slots"):
        SlotPolicy(max_slots=0)
    with pytest.raises(ValueError, match="min_slots"):
        SlotPolicy(max_slots=2, min_slots=3)
    with pytest.raises(ValueError, match="slots must be >= 1"):
        POLICY.per_slot_context(0)
    # Even an absurd prompt only ever schedules the configured floor.
    assert POLICY.slots_for(10**9) is None
    assert POLICY.per_slot_context(1) == 65536
    assert POLICY.per_slot_context(2) == 32768


def test_planner_requires_aligned_sizes() -> None:
    with pytest.raises(ValueError, match="must align"):
        plan_slot_phases(["a"], [], POLICY)


# ----------------------------------------------------------------- server slots


class RecordingController:
    """Fake ServerController: records stop/start(slots)/wait_ready."""

    def __init__(self, *, fail_start: bool = False) -> None:
        self.events: list[Any] = []
        self.fail_start = fail_start
        self.slots: int | None = None

    def stop(self) -> None:
        self.events.append("stop")

    def start(self, slots: int | None = None) -> None:
        self.events.append(("start", slots))
        self.slots = slots
        if self.fail_start:
            raise RuntimeError("simulated start failure")

    def wait_ready(self, timeout_s: float) -> None:
        self.events.append("wait_ready")


def test_slot_server_reconfigures_records_and_restores() -> None:
    controller = RecordingController()
    env = {SLOTS_ENV: "2"}
    server = SlotServer(controller, POLICY, env=env)

    change = server.ensure(1)
    assert change is not None
    assert (change["from_slots"], change["to_slots"]) == (2, 1)
    assert controller.events == ["stop", ("start", 1), "wait_ready"]
    assert env[SLOTS_ENV] == "1"  # the chunker reads the same value as the server
    assert server.changes == [change]

    assert server.ensure(1) is None  # already there: no restart
    assert len(controller.events) == 3

    restored = server.restore()
    assert restored is not None and restored["to_slots"] == 2
    assert controller.events[-3:] == ["stop", ("start", 2), "wait_ready"]

    server.close()
    assert env[SLOTS_ENV] == "2"  # exact previous value, not the policy default


def test_slot_server_failed_start_is_visible_and_leaves_no_half_server() -> None:
    controller = RecordingController(fail_start=True)
    env = {SLOTS_ENV: "2"}
    server = SlotServer(controller, POLICY, env=env)

    with pytest.raises(RuntimeError, match="simulated start failure"):
        server.ensure(1)

    assert env[SLOTS_ENV] == "2"  # environment restored
    assert server.current_slots == 2  # never claims the failed count
    assert controller.events[-1] == "stop"  # the half-started server was stopped
    assert server.changes == []


def test_slot_server_rejects_counts_outside_the_policy() -> None:
    server = SlotServer(RecordingController(), POLICY, env={})
    with pytest.raises(ValueError, match="outside"):
        server.ensure(3)
    with pytest.raises(ValueError, match="outside"):
        server.ensure(0)


def test_slot_change_is_refused_inside_a_cuda_window() -> None:
    """No slot reconfiguration may run inside a CUDA window.

    A slot change is stop -> start(slots) -> wait_ready: a full text-model
    restart. Inside an open window the server must stay stopped for the CUDA
    conversion child (drained13w overlapped the two), so the change is refused
    by name and the controller is untouched; after the window it runs.
    """
    from fmd.orchestrate.gpu_phases import (
        ServerControlError,
        cuda_window,
    )

    controller = RecordingController()
    env = {SLOTS_ENV: "2"}
    server = SlotServer(controller, POLICY, env=env)
    # A drain to one slot outside any window is legal and happens first.
    assert server.ensure(1) is not None
    assert controller.events == ["stop", ("start", 1), "wait_ready"]
    controller.events.clear()
    with cuda_window("conversion"):
        with pytest.raises(ServerControlError, match="inside an active CUDA window"):
            server.ensure(2)
        with pytest.raises(ServerControlError, match="inside an active CUDA window"):
            server.restore()
    assert controller.events == []  # no stop/start inside the window
    assert env[SLOTS_ENV] == "1"
    assert server.current_slots == 1
    change = server.ensure(2)  # the same change is legal once the window closes
    assert change is not None and change["to_slots"] == 2
    assert controller.events == ["stop", ("start", 2), "wait_ready"]


# ------------------------------------------------------------------ end to end
# Cached parses make the prompt size measurable before extraction, exactly as in
# a production cycle after the acquisition window. Sizes are real: the served
# tokenizer when configured, else the conservative chars/token estimate.


def _long_parse(chars: int) -> ExtractedDoc:
    body = "B.Sc. Medical Laboratory Technology. " + (
        "Placement evidence line for the annual report. " * (chars // 48 + 2)
    )
    body = body[:chars]
    block = TextBlock(page_no=1, text=body, bbox=(0.0, 0.0, 595.0, 842.0), granularity="span")
    canonical = build_canonical(
        [block],
        [
            PageGeometry(
                page_no=1,
                width=595.0,
                height=842.0,
                bbox=(0.0, 0.0, 595.0, 842.0),
                char_start=0,
                char_end=0,
            )
        ],
    )
    return ExtractedDoc(
        text=canonical.text,
        page_map=[
            PageSpan(page=page.page_no, char_start=page.char_start, char_end=page.char_end)
            for page in canonical.pages
        ],
        tables=[],
        tier="T1",
        tool="docling",
        tool_version="2.31.0",
        canonical=canonical,
        pages=canonical.pages,
        blocks=(block,),
        bbox_granularity="span",
        two_column=False,
        table_confidence=None,
    )


def _cache_long(harness: BatchedHarness, snapshot: Any, chars: int) -> None:
    harness.parse_cache.store_parse(
        snapshot.sha256, _long_parse(chars), harness.runner._sizing_policy()
    )


def _preacquire(harness: BatchedHarness) -> None:
    stage = AcquisitionStage(
        snapshots=harness.snapshots,
        documents=harness.documents,
        store=harness.store,
        parse_cache=harness.parse_cache,
        policy=harness.runner._sizing_policy(),
        t0=CountingT0(),
        t1=harness.t1,
    )
    stage.run(summary=RunSummary(run_id="s", stage="acquire", started_at=utcnow()), limit=10)
    harness.events.clear()


def test_two_small_documents_extract_in_one_parallel_phase(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    harness.add_document("https://college.ac.in/b.pdf", "b", 3)
    _preacquire(harness)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 2
    assert [(p["slots"], p["documents"]) for p in summary.metadata["slot_phases"]] == [(2, 2)]
    assert "slot_restarts" not in summary.metadata  # no restart for small work
    assert summary.metadata["slot_sizing"]["max_slots"] == 2


def test_large_document_drains_to_one_slot_without_wasted_restore(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    _doc, small = harness.add_document("https://college.ac.in/small.pdf", "small", 3)
    _doc, large = harness.add_document("https://college.ac.in/large.pdf", "large", 3)
    _cache_long(harness, small, 2_000)  # ~1k tokens: fits a 32k slot
    _cache_long(harness, large, 80_000)  # ~40k tokens: needs the whole 64k

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 2
    assert summary.metadata["device"] == "none"  # no converter ran: no device, not "cache"
    assert summary.metadata["device_requested"] == "cuda"  # the request is kept separate
    assert summary.metadata["execution_path"] == "cache_only"
    phases = summary.metadata["slot_phases"]
    assert [(p["slots"], p["documents"], p["chunked"]) for p in phases] == [
        (2, 1, False),
        (1, 1, False),
    ]
    # The drain is explicit: 2 -> 1 for the large document. No end-of-run
    # 1 -> 2 restore: keep_server is False, the gapfill drain already ran
    # inside the run, and teardown stops the server immediately after — a
    # restore would be a wasted full reload (extract phase-3 #3 fix 4).
    restarts = summary.metadata["slot_restarts"]
    assert [(r["from_slots"], r["to_slots"]) for r in restarts] == [(2, 1)]
    assert harness.controller.stopped is True
    # The large document was served with the full context: 80k chars fit one
    # call at 64k tokens, so it was never chunked — emitted as explicit zeros.
    emitted = summary.as_dict()["counts"]
    assert emitted["chunked_documents"] == 0
    assert emitted["chunk_windows"] == 0


def test_oversized_document_goes_through_chunking_not_skipped(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    _doc, snapshot = harness.add_document("https://college.ac.in/annual.pdf", "annual", 3)
    # ~70k tokens: larger than the 64k full context, so one call can never hold it.
    _cache_long(harness, snapshot, 140_000)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 1  # processed, never skipped
    assert summary.metadata["device"] == "none"  # no converter ran: no device, not "cache"
    assert summary.metadata["execution_path"] == "cache_only"
    assert summary.counts["chunked_documents"] == 1
    phase = summary.metadata["slot_phases"][0]
    assert phase["slots"] == 1 and phase["chunked"] is True
    assert summary.metadata["slot_restarts"][0]["to_slots"] == 1


def test_prompt_size_reads_the_cached_parse_text(tmp_path) -> None:
    """The estimator consumes the stored parse (served tokenizer when set)."""
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    _doc, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 3)
    _preacquire(harness)
    from fmd.orchestrate.batched import WorkItem

    item = WorkItem(
        snapshot=snapshot,
        document=harness.documents.get(snapshot.document_id),
        url=None,
        cache_hit=True,
        known_pages=3,
    )
    tokens = harness.runner._prompt_tokens_for(item)
    text = harness.runner._cached_text(snapshot.sha256)
    assert text is not None and tokens is not None
    assert tokens == harness.runner._token_counter().count(text)
    assert harness.runner._token_counter().source in {"measured", "estimated"}
    # Reserve = output + prompt headroom, the same rule the pipeline applies
    # (config/models.yaml: bulk_extract max_tokens + chunking.prompt_headroom).
    assert harness.runner._reserve_tokens() == 4096 + 4096


# ------------------------------------------------- geometry kept across cycles
# A slot change is a FULL 26B server reload (stop -> start(-np) -> wait_ready,
# ~8-10 s measured in drained13ab). The geometry is therefore kept across batch
# cycles and changed only when a phase truly needs a different count; the
# restore is the run's, never a cycle's.


def _restarts(summary: RunSummary) -> list[tuple[int, int]]:
    return [
        (int(entry["from_slots"]), int(entry["to_slots"]))
        for entry in summary.metadata.get("slot_restarts", [])
    ]


def test_served_slot_phases_never_makes_a_change_it_would_undo() -> None:
    mixed = [SlotPhase(slots=2, items=("small",)), SlotPhase(slots=1, items=("large",))]
    # At 1, the small document runs on the existing geometry: raising for it
    # only to drop again for the large one is two reloads for one batch.
    assert [(p.slots, p.items) for p in served_slot_phases(mixed, 1)] == [
        (1, ("small",)),
        (1, ("large",)),
    ]
    # A queue that can use 2 to the end does raise (once, and never undone).
    assert [p.slots for p in served_slot_phases([SlotPhase(slots=2, items=("small",))], 1)] == [2]
    # From 2 the large document forces one drop; the order never changes.
    assert [(p.slots, p.items) for p in served_slot_phases(mixed, 2)] == [
        (2, ("small",)),
        (1, ("large",)),
    ]
    # Already at the served geometry: every phase is a no-op.
    assert [p.slots for p in served_slot_phases([SlotPhase(slots=2), SlotPhase(slots=2)], 2)] == [
        2,
        2,
    ]


def test_served_slot_phases_run_floor_caps_raises_across_cycles() -> None:
    """The run floor: never raise while a large document remains queued.

    Within one call the phases already look ahead at each other; the floor
    carries that lookahead across batch cycles, where this cycle's phases
    cannot see next cycle's large document.
    """
    small = SlotPhase(slots=2, items=("small",))
    # At 1 with a large document still queued (floor 1): no raise for the
    # small document — the raise would be undone next cycle.
    assert [p.slots for p in served_slot_phases([small], 1, floor_slots=1)] == [1]
    # At 1 with nothing large left (floor 2 = max): the raise happens once.
    assert [p.slots for p in served_slot_phases([small], 1, floor_slots=2)] == [2]
    # At 2 the floor never forces a drop below what the small document fits:
    # it runs at the current geometry and the one later drop still happens.
    mixed = [small, SlotPhase(slots=1, items=("large",))]
    assert [p.slots for p in served_slot_phases(mixed, 2, floor_slots=1)] == [2, 1]
    # No floor supplied: the within-call lookahead alone decides (unchanged).
    assert [p.slots for p in served_slot_phases([small], 1)] == [2]


def test_mixed_phases_at_one_slot_do_not_reload_up(tmp_path) -> None:
    """The core churn fix: a batch needing 1 must not raise the geometry a
    later document of the same batch drops again - it runs on the existing 1."""
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    _doc, small = harness.add_document("https://college.ac.in/small.pdf", "small", 1)
    _doc, large = harness.add_document("https://college.ac.in/large.pdf", "large", 1)
    controller = RecordingController()
    harness.runner._slot_server = SlotServer(controller, POLICY, env={SLOTS_ENV: "2"})
    assert harness.runner._slot_server.ensure(1) is not None
    controller.events.clear()
    sizes = {int(small.id): 2_000, int(large.id): 40_000}
    harness.runner._prompt_size_of = lambda item: sizes[int(item.snapshot.id)]
    items = [
        WorkItem(
            snapshot=small,
            document=harness.documents.get(small.document_id),
            url=None,
            cache_hit=True,
            known_pages=1,
        ),
        WorkItem(
            snapshot=large,
            document=harness.documents.get(large.document_id),
            url=None,
            cache_hit=True,
            known_pages=1,
        ),
    ]
    cycle = RunSummary(run_id="cycle", stage="extract_batched", started_at=utcnow())

    phases = list(harness.runner._slot_phases(items, cycle))

    assert [phase.slots for phase in phases] == [1, 1]
    assert controller.events == []  # neither document needed a reload
    assert "slot_restarts" not in cycle.metadata


def test_consecutive_one_slot_cycles_reload_once(tmp_path) -> None:
    """Two cycles both needing 1 slot: cycle 2 is a no-op. No run-end restore
    either (keep_server is False): teardown stops the server right after."""
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=1)
    _doc, first = harness.add_document("https://college.ac.in/a.pdf", "a", 1)
    _doc, second = harness.add_document("https://college.ac.in/b.pdf", "b", 1)
    _cache_long(harness, first, 80_000)
    _cache_long(harness, second, 80_000)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 2
    assert summary.counts["cycles"] == 2
    # cycle 1 drains 2 -> 1; cycle 2 needs the same geometry (no reload); no
    # run-end 1 -> 2 restore follows (the run stops the server on teardown).
    assert _restarts(summary) == [(2, 1)]
    cost = summary.metadata["slot_restart_cost"]
    assert cost["count"] == 1
    assert cost["total_s"] == round(cost["stop_s"] + cost["start_s"] + cost["wait_ready_s"], 3)


def test_a_two_slot_cycle_after_a_drain_reloads_once(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=1)
    _doc, large = harness.add_document("https://college.ac.in/large.pdf", "large", 1)
    _doc, small = harness.add_document("https://college.ac.in/small.pdf", "small", 1)
    _cache_long(harness, large, 80_000)
    _cache_long(harness, small, 2_000)

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    # cycle 1: 2 -> 1 for the large document; cycle 2: one 1 -> 2 for the
    # small phase (nothing later would undo it), no run-end reload.
    assert _restarts(summary) == [(2, 1), (1, 2)]
    assert [phase["slots"] for phase in summary.metadata["slot_phases"]] == [1, 2]


def test_alternating_sizes_do_not_ping_pong_the_slot_count(tmp_path) -> None:
    """Extract-1 shape (small, large, chunked, small; one document per cycle):
    measured live, the count ping-ponged 2->1->2->1->2 — four 26B reloads.
    With the run floor carried across cycles there is exactly one drop and
    the final raise (downward-only + final).
    """
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=1)
    _doc, small1 = harness.add_document("https://college.ac.in/small1.pdf", "small1", 1)
    _doc, large = harness.add_document("https://college.ac.in/large.pdf", "large", 1)
    _doc, chunked = harness.add_document("https://college.ac.in/chunked.pdf", "chunked", 1)
    _doc, small2 = harness.add_document("https://college.ac.in/small2.pdf", "small2", 1)
    _cache_long(harness, small1, 2_000)  # fits 2 slots
    _cache_long(harness, large, 80_000)  # needs 1 slot
    _cache_long(harness, chunked, 140_000)  # oversized: chunking at 1 slot
    _cache_long(harness, small2, 2_000)  # fits 2 slots

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    assert summary.counts["extracted"] == 4
    assert summary.counts["cycles"] == 4
    # One drop for the large document, one raise once nothing large remains
    # queued: downward-only + final. No 1->2 raise mid-run.
    assert _restarts(summary) == [(2, 1), (1, 2)]
    assert [phase["slots"] for phase in summary.metadata["slot_phases"]] == [2, 1, 1, 2]
    # The last cycle's floor is max_slots: nothing large remains queued,
    # which is exactly the condition that allows the single raise.
    assert summary.metadata["slot_sizing"]["run_floor_slots"] == 2


def test_restore_without_restart_never_touches_the_controller() -> None:
    """A non-kept server is stopped by teardown right after: restore with
    restart=False is a pure no-op (fake-controller spy sees nothing)."""
    controller = RecordingController()
    server = SlotServer(controller, POLICY, env={SLOTS_ENV: "2"})
    assert server.ensure(1) is not None  # at the reduced geometry
    controller.events.clear()

    assert server.restore(restart=False) is None
    assert controller.events == []
    assert server.current_slots == 1


def test_run_end_restores_a_kept_server(tmp_path) -> None:
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    _doc, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 1)
    _cache_long(harness, snapshot, 80_000)
    harness.runner.keep_server = True

    summary = harness.runner.run(limit=5)

    assert _restarts(summary) == [(2, 1), (1, 2)]
    assert harness.controller.start_slots[-1] == 2  # the restore is the last start
    assert harness.controller.stopped is False  # the kept server is left ready


class LongParseT1:
    """T1 whose stored parse is long: a *converted* document is then sized
    exactly like a cached one, so its slot phase is a reduced one."""

    def __init__(self, inner: Any, chars: int) -> None:
        self.inner = inner
        self.chars = chars

    def __call__(self, data: bytes) -> Any:
        self.inner(data)
        return _long_parse(self.chars)


def test_no_slot_restore_before_the_next_conversion_window(tmp_path) -> None:
    """A restore between cycles would reload the 26B right before the next
    window stops it: the geometry is kept, the window owns its own restart."""
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=1)
    harness.add_document("https://college.ac.in/a.pdf", "a", 1)
    harness.add_document("https://college.ac.in/b.pdf", "b", 1)
    harness.runner.t1 = LongParseT1(harness.t1, 80_000)
    harness.t1 = harness.runner.t1

    summary = harness.runner.run(limit=5)

    assert summary.failed is False
    # cycle 1: the window's own restart (None) then the drain to 1; cycle 2:
    # the window's restart (None) and no slot change; run end: no restore
    # (keep_server False — teardown stops the server immediately after).
    assert harness.controller.start_slots == [None, 1, None]


def test_interrupted_run_skips_the_run_end_restore(tmp_path, monkeypatch) -> None:
    """Interrupted semantics are unchanged: a run that stops the server does not
    reload it; the env is still restored by close()."""
    monkeypatch.setenv(SLOTS_ENV, "2")
    harness = BatchedHarness(tmp_path, _registry(), batch_pages=100)
    _doc, snapshot = harness.add_document("https://college.ac.in/a.pdf", "a", 1)
    _cache_long(harness, snapshot, 80_000)
    stop = threading.Event()
    original = harness.router.call

    def trip(*args: Any, **kwargs: Any) -> Any:
        stop.set()
        return original(*args, **kwargs)

    harness.router.call = trip  # type: ignore[method-assign]

    summary = harness.runner.run(limit=5, stop_event=stop)

    assert _restarts(summary) == [(2, 1)]  # no 1 -> 2 restore
    assert os.environ[SLOTS_ENV] == "2"  # close() restored the exact value
    assert harness.controller.stopped is True
