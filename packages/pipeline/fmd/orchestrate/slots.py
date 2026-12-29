"""Size-aware LLM slot scheduling: one document queue, one card, many slots.

The text model owns the whole card during extraction. Conversion is a separate
phased window with the server stopped, so extraction never shares the card with
a converter; what it does share is its own context between slots. llama.cpp
serves ``-np`` slots from ONE total context (``-c``): each slot can only hold
``-c / -np`` tokens. The useful parallelism therefore depends on the prompt
size of each document:

* a document whose prompt (plus the reserved output) fits one slot at
  ``max_slots`` runs in the parallel phase, several generations at once;
* a document that does not fit is neither truncated nor skipped. It waits
  until the small ones finish, the server is restarted with fewer slots (down
  to ``min_slots``) so it gets a larger per-slot context, and it runs there;
* a document larger than the full context at ``min_slots`` is handed to the
  existing chunking path, which processes the whole document part by part.

Measured facts this design is built on (runbook §2.8.3, 2026-12-12): ``-c`` is
the TOTAL context across slots (per-slot = ``-c / -np``); at 64k total / 4 slots
only 487 MiB are free and the 4th concurrent generation OOMs (1-3 succeed);
256k q8 KV does not allocate on this 16 GB card even at one slot. Every
threshold here therefore comes from configuration (:class:`SlotPolicy` is
loaded from ``config/models.yaml:extract.slots``), never from a hardcoded
assumption about how much context fits.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

#: The server's slot count, read by ``scripts/serve_local.sh`` (``-np``) and by
#: the chunker (one request is served by one slot). Reconfiguring the server
#: pins this variable for the phase so both sides see the same number.
SLOTS_ENV = "FMD_PARALLEL_SLOTS"


@dataclass(frozen=True)
class SlotPolicy:
    """Sizing knobs for one extraction phase (``models.yaml:extract.slots``).

    ``total_context`` is the server's ``-c`` (a TOTAL shared by the slots),
    ``max_slots`` the normal parallelism and ``min_slots`` the floor the
    scheduler may reduce to for a large document. All three are config values:
    the scheduler is context-agnostic and makes no fit assumption of its own.
    """

    total_context: int = 65536
    max_slots: int = 2
    min_slots: int = 1

    def __post_init__(self) -> None:
        if int(self.total_context) <= 0:
            raise ValueError(f"slots.total_context must be > 0, got {self.total_context!r}")
        if int(self.max_slots) < 1:
            raise ValueError(f"slots.max_slots must be >= 1, got {self.max_slots!r}")
        if int(self.min_slots) < 1:
            raise ValueError(f"slots.min_slots must be >= 1, got {self.min_slots!r}")
        if int(self.min_slots) > int(self.max_slots):
            raise ValueError(
                f"slots.min_slots ({self.min_slots}) must be <= max_slots ({self.max_slots})"
            )

    def per_slot_context(self, slots: int) -> int:
        """Tokens one slot can hold when the server runs ``slots`` slots."""
        count = int(slots)
        if count < 1:
            raise ValueError(f"slots must be >= 1, got {slots!r}")
        return max(1, int(self.total_context) // count)

    def slots_for(self, prompt_tokens: int, *, reserve_tokens: int = 0) -> int | None:
        """Highest slot count whose per-slot context fits, or ``None``.

        Highest, not lowest: among the configurations that fit, keep as many
        generations in flight as possible. ``None`` means even ``min_slots``
        is too small - the document is oversized for one call and must go
        through the chunking path.
        """
        need = max(0, int(prompt_tokens)) + max(0, int(reserve_tokens))
        for slots in range(int(self.max_slots), int(self.min_slots) - 1, -1):
            if need <= self.per_slot_context(slots):
                return slots
        return None


@dataclass(frozen=True)
class SlotPhase:
    """One group of documents extracted at one served slot count.

    ``items`` run concurrently, bounded by ``slots`` (one request per slot).
    ``chunked`` marks an item that does not fit even the full context: the
    existing chunking path processes it part by part - it is never skipped.
    ``prompt_tokens`` keeps the estimate that placed each item (``None`` when
    the document text was not measurable yet).
    """

    slots: int
    items: tuple[Any, ...] = ()
    chunked: bool = False
    prompt_tokens: tuple[int | None, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "slots": self.slots,
            "documents": len(self.items),
            "chunked": self.chunked,
            "prompt_tokens": list(self.prompt_tokens),
        }


def plan_slot_phases(
    items: Sequence[Any],
    prompt_tokens: Sequence[int | None],
    policy: SlotPolicy,
    *,
    reserve_tokens: int = 0,
) -> list[SlotPhase]:
    """Group a document queue into slot phases (small first, large alone).

    Small documents - those that fit at ``policy.max_slots`` - run together in
    one parallel phase, in queue order. Every larger document then gets its
    own phase at the highest slot count that fits it, so it runs alone with a
    larger per-slot context. A document that fits nowhere is still scheduled
    (at ``min_slots``) and marked ``chunked``: the chunking path is the answer,
    not a skip.

    An unmeasurable size (``None``) is admitted to the parallel phase: the
    pipeline's own token guard chunks anything that overflows the served
    context, so the scheduler can never truncate or drop it.
    """
    if len(items) != len(prompt_tokens):
        raise ValueError(
            f"items and prompt_tokens must align: {len(items)} != {len(prompt_tokens)}"
        )
    max_slots = int(policy.max_slots)
    small: list[int] = []
    large: list[tuple[int, int]] = []
    for index, tokens in enumerate(prompt_tokens):
        if tokens is None or policy.slots_for(tokens, reserve_tokens=reserve_tokens) == max_slots:
            small.append(index)
        else:
            large.append((index, int(tokens)))
    phases: list[SlotPhase] = []
    if small:
        phases.append(
            SlotPhase(
                slots=max_slots,
                items=tuple(items[i] for i in small),
                prompt_tokens=tuple(prompt_tokens[i] for i in small),
            )
        )
    for index, tokens in large:
        slots = policy.slots_for(tokens, reserve_tokens=reserve_tokens)
        if slots is None:
            phases.append(
                SlotPhase(
                    slots=int(policy.min_slots),
                    items=(items[index],),
                    chunked=True,
                    prompt_tokens=(tokens,),
                )
            )
        else:
            phases.append(SlotPhase(slots=slots, items=(items[index],), prompt_tokens=(tokens,)))
    return phases


def served_slot_phases(
    phases: Sequence[SlotPhase],
    current_slots: int,
    *,
    floor_slots: int | None = None,
) -> list[SlotPhase]:
    """The phases in run order, each carrying the slot count actually served.

    ``plan_slot_phases`` groups documents by the *most* parallelism each can
    use; this decides what to serve given the geometry the server already has,
    so one run never restarts the 26B just to undo that restart:

    * a document that does not fit the current count forces one reduction to
      the highest count that does;
    * a count is raised only when the rest of the queue can use it without a
      later drop - an increase a later phase would undo is churn, not
      parallelism;
    * otherwise the current geometry is kept: a document that fits ``max``
      also fits any lower count (per-slot context only grows).

    ``floor_slots`` carries that same lookahead across batch cycles within a
    run: it is the highest slot count EVERY still-queued document in the run
    can use, so the count is never raised mid-run while a later large
    document remains queued. (Within one call the phases already look ahead
    at each other; across cycles only the run queue knows.) The run-end
    restore to ``max_slots`` is unchanged.

    Order is preserved exactly - the queue's priority is not the scheduler's
    to change - and each returned phase reports the served count because the
    extractor derives its worker cap from it.
    """
    served = int(current_slots)
    ordered: list[SlotPhase] = []
    for index, phase in enumerate(phases):
        if phase.slots < served:
            served = int(phase.slots)
        else:
            # The highest count every remaining phase can use: raising past
            # it would be undone by the next document that needs less. The
            # run floor caps it the same way across cycles.
            useful = min(later.slots for later in phases[index:])
            if floor_slots is not None:
                useful = min(useful, int(floor_slots))
            if useful > served:
                served = int(useful)
        ordered.append(replace(phase, slots=served))
    return ordered


@dataclass
class SlotServer:
    """The served ``-np`` across one batched run, driven and recorded.

    Reconfiguring is stop -> start(slots) -> wait_ready through the injected
    :class:`~fmd.orchestrate.gpu_phases.ServerController` (in production
    ``scripts/serve_local.sh``, which reads ``FMD_PARALLEL_SLOTS`` for ``-np``).
    There is no in-place resize: llama.cpp fixes ``-np`` at start, so the
    process is restarted - which is why the geometry is kept between batch
    cycles and only changed when a document truly needs a different count.
    ``FMD_PARALLEL_SLOTS`` is pinned for the run because the chunker reads the
    same variable to budget one request against one slot; :meth:`close`
    restores the exact previous value.
    """

    controller: Any
    policy: SlotPolicy
    poll_timeout_s: float = 180.0
    env: MutableMapping[str, str] = field(default_factory=lambda: os.environ)
    #: The slots the server is believed to be serving now. The phase manager
    #: restarts the server at the ambient configuration before extraction, so
    #: ``max_slots`` is the honest initial value.
    current_slots: int | None = None
    on_change: Any | None = None
    _clock: Any = time.perf_counter
    #: Every recorded stop -> start transition, in order (audit trail).
    changes: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.current_slots is None:
            self.current_slots = int(self.policy.max_slots)
        self._saved_env = self.env.get(SLOTS_ENV)

    def ensure(self, slots: int) -> dict[str, Any] | None:
        """Serve ``slots`` slots; returns the recorded change or ``None``.

        A no-op when the count already matches. On a failed start the
        half-started server is stopped, the environment is left as it was
        before the call, and the error propagates (invariant 11: a failed
        reconfiguration aborts the run; it never silently keeps the old
        parallelism).
        """
        count = int(slots)
        if not int(self.policy.min_slots) <= count <= int(self.policy.max_slots):
            raise ValueError(
                f"slots {count} outside [{self.policy.min_slots}, {self.policy.max_slots}]"
            )
        if count == self.current_slots:
            return None
        # A slot change is stop -> start(slots) -> wait_ready: a full server
        # restart. Inside an open CUDA window the text model must stay stopped
        # (the window owns the card for a conversion child), so reconfiguring
        # here would put the 26B back beside a live CUDA context - the exact
        # overlap drained13w hit. Refuse by name; the change can run after.
        from fmd.orchestrate.gpu_phases import ServerControlError, cuda_window_active

        if cuda_window_active():
            raise ServerControlError(
                f"slot reconfiguration {self.current_slots}->{count} refused inside "
                "an active CUDA window: the text model server must stay stopped "
                "for the whole window (restart slots only after the CUDA work)"
            )
        previous_env = self.env.get(SLOTS_ENV)
        record: dict[str, Any] = {"from_slots": self.current_slots, "to_slots": count}
        started = self._clock()
        try:
            self.controller.stop()
            record["stop_s"] = round(self._clock() - started, 3)
            self.env[SLOTS_ENV] = str(count)
            started = self._clock()
            self.controller.start(count)
            record["start_s"] = round(self._clock() - started, 3)
            started = self._clock()
            self.controller.wait_ready(self.poll_timeout_s)
            record["wait_ready_s"] = round(self._clock() - started, 3)
        except BaseException:
            if previous_env is None:
                self.env.pop(SLOTS_ENV, None)
            else:
                self.env[SLOTS_ENV] = previous_env
            with contextlib.suppress(Exception):
                self.controller.stop()
            raise
        self.current_slots = count
        self.changes.append(record)
        if self.on_change is not None:
            self.on_change(record)
        return record

    def restore(self, *, restart: bool = True) -> dict[str, Any] | None:
        """Return to ``max_slots`` when ``restart`` is true; do nothing when false.

        The caller owns the decision: the batched runner restarts only a
        KEPT server (``keep_server``) — a server that teardown stops
        immediately after must not pay a full reload to return to
        geometry nothing will use, interrupted or not. ``close`` still
        restores the environment variable either way.
        """
        if not restart:
            return None
        return self.ensure(int(self.policy.max_slots))

    def close(self) -> None:
        """Restore the environment variable exactly (the server is not touched)."""
        if self._saved_env is None:
            self.env.pop(SLOTS_ENV, None)
        else:
            self.env[SLOTS_ENV] = self._saved_env


__all__ = [
    "SLOTS_ENV",
    "SlotPhase",
    "SlotPolicy",
    "SlotServer",
    "plan_slot_phases",
    "served_slot_phases",
]
