"""Bounded, ordered parallel execution for one GPU with N model slots.

The local text model runs ``FMD_PARALLEL_SLOTS`` llama.cpp slots
(``scripts/serve_local.sh``, ``-np``) and batches several generations at once.
This helper is how the pipeline feeds it: at most ``max_workers`` calls are
submitted at a time, and results are yielded **in submission order**, so the
caller can parallelise the expensive calls while keeping every side effect
(validation, persistence, run-summary counters) on the calling thread, in the
original order.

Why bounded: submitting a 500-document queue at once would queue hundreds of
HTTP requests behind a handful of slots and defeat the point of a slot count.
Why ordered: outcomes and counters must not depend on which generation
finishes first.

Exceptions are captured per item and handed back to the caller as
``(item, None, exc)``; a failing item never cancels the rest.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor

#: Marker for an exhausted iterator (no item may be ``object()`` itself).
_EXHAUSTED = object()


def ordered_parallel_map[T, R](
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int,
) -> Iterator[tuple[T, R | None, BaseException | None]]:
    """Yield ``(item, result, error)`` in item order, ``max_workers`` in flight.

    ``max_workers <= 1`` runs inline on the calling thread (no executor), which
    keeps the default single-slot path exactly serial. With more workers, one
    new call is submitted for every result handed out, so at most
    ``max_workers`` calls are ever submitted-but-unconsumed.
    """
    workers = max(1, int(max_workers))
    if workers == 1:
        for item in items:
            try:
                yield item, fn(item), None
            except Exception as exc:  # noqa: BLE001 - handed to the caller, never lost
                yield item, None, exc
        return

    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fmd-parallel")
    pending: deque[tuple[T, Future[R]]] = deque()
    iterator = iter(items)
    exhausted = False

    def fill() -> None:
        nonlocal exhausted
        while not exhausted and len(pending) < workers:
            item = next(iterator, _EXHAUSTED)
            if item is _EXHAUSTED:
                exhausted = True
                return
            pending.append((item, executor.submit(fn, item)))  # type: ignore[arg-type]

    try:
        fill()
        while pending:
            item, future = pending.popleft()
            fill()  # keep the pool full while this result is awaited
            try:
                yield item, future.result(), None
            except Exception as exc:  # noqa: BLE001 - one bad item never cancels the rest
                yield item, None, exc
    finally:
        # Early consumer exit (an exception in the loop body, a cancelled run)
        # must not leak running calls: cancel what is queued, join what started.
        executor.shutdown(wait=True, cancel_futures=True)


__all__ = ["ordered_parallel_map"]
