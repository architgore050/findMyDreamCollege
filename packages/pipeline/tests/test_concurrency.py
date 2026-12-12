"""Bounded, ordered parallel map: the scheduler behind concurrent extraction.

Offline and deterministic: no model, no network, no clock. The "work" is a
function that records how many calls overlap.
"""

from __future__ import annotations

import threading
import time

from fmd.concurrency import ordered_parallel_map


class _Probe:
    """Records concurrency and call order for one ``ordered_parallel_map``."""

    def __init__(self, *, delay: float = 0.0) -> None:
        self.lock = threading.Lock()
        self.delay = delay
        self.in_flight = 0
        self.max_in_flight = 0
        self.seen: list[int] = []

    def __call__(self, item: int) -> int:
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.seen.append(item)
        try:
            if self.delay:
                time.sleep(self.delay)
            return item * 10
        finally:
            with self.lock:
                self.in_flight -= 1


def test_single_worker_runs_inline_on_the_calling_thread() -> None:
    threads: list[str] = []

    def fn(item: int) -> int:
        threads.append(threading.current_thread().name)
        return item

    results = list(ordered_parallel_map(fn, [1, 2, 3], max_workers=1))

    assert [result for _item, result, _error in results] == [1, 2, 3]
    assert threads == [threading.main_thread().name] * 3


def test_results_keep_submission_order_whatever_finishes_first() -> None:
    delays = {1: 0.05, 2: 0.001, 3: 0.02}

    def fn(item: int) -> int:
        time.sleep(delays[item])
        return item * 10

    results = list(ordered_parallel_map(fn, [1, 2, 3], max_workers=3))

    assert [item for item, _result, _error in results] == [1, 2, 3]
    assert [result for _item, result, _error in results] == [10, 20, 30]


def test_pool_is_bounded_by_max_workers() -> None:
    probe = _Probe(delay=0.02)

    results = list(ordered_parallel_map(probe, list(range(6)), max_workers=2))

    assert len(results) == 6
    assert probe.max_in_flight == 2  # reached the bound, never exceeded it


def test_pool_actually_runs_in_parallel() -> None:
    """A barrier of two only opens when two calls overlap."""
    barrier = threading.Barrier(2, timeout=5)

    def fn(item: int) -> int:
        barrier.wait()
        return item

    results = list(ordered_parallel_map(fn, [1, 2], max_workers=2))

    assert [result for _item, result, _error in results] == [1, 2]


def test_a_failing_item_is_captured_and_the_rest_still_run() -> None:
    def fn(item: int) -> int:
        if item == 2:
            raise RuntimeError("boom")
        return item

    results = list(ordered_parallel_map(fn, [1, 2, 3], max_workers=2))

    assert [item for item, _result, _error in results] == [1, 2, 3]
    errors = {item: error for item, _result, error in results if error is not None}
    assert set(errors) == {2}
    assert isinstance(errors[2], RuntimeError)
    assert [result for _item, result, _error in results if result is not None] == [1, 3]


def test_empty_input_yields_nothing() -> None:
    assert list(ordered_parallel_map(lambda item: item, [], max_workers=4)) == []


def test_early_close_stops_the_generator() -> None:
    """Abandoning the iterator mid-stream must not raise or hang (its finally
    cancels queued calls and joins the started ones)."""
    probe = _Probe(delay=0.01)
    stream = ordered_parallel_map(probe, list(range(8)), max_workers=3)
    first = next(stream)
    stream.close()  # runs the generator's finally: executor shutdown
    assert first[0] == 0
