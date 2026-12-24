"""The memory monitor must not leave tracemalloc on: it slows everything that runs after it."""

import tracemalloc

import pytest

from apgi_framework.testing.memory_efficient_runner import MemoryMonitor, memory_profiling_context


@pytest.fixture(autouse=True)
def tracing_off():
    was_tracing = tracemalloc.is_tracing()
    tracemalloc.stop()
    yield
    tracemalloc.stop()
    if was_tracing:
        tracemalloc.start()


def test_tracing_runs_only_while_monitoring():
    monitor = MemoryMonitor()
    assert not tracemalloc.is_tracing()
    monitor.start_monitoring()
    try:
        assert tracemalloc.is_tracing()
        assert monitor.get_current_stats().tracemalloc_snapshot is not None
    finally:
        monitor.stop_monitoring()
    assert not tracemalloc.is_tracing()


def test_tracing_started_by_the_caller_is_left_on():
    tracemalloc.start()
    monitor = MemoryMonitor()
    monitor.start_monitoring()
    monitor.stop_monitoring()
    with memory_profiling_context("nested"):
        pass
    assert tracemalloc.is_tracing()


def test_profiling_context_stops_its_own_tracing():
    with memory_profiling_context("alone"):
        assert tracemalloc.is_tracing()
    assert not tracemalloc.is_tracing()
