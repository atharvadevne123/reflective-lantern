"""Extended tests for profiler module."""

from __future__ import annotations

import time

from app.profiler import (
    call_count,
    get_stats,
    reset_stats,
    timed,
    total_calls,
    tracked,
    tracked_names,
)


def test_timed_decorator_returns_value() -> None:
    @timed()
    def add(x: int, y: int) -> int:
        return x + y

    assert add(2, 3) == 5


def test_timed_decorator_with_label() -> None:
    @timed(label="my_function")
    def square(n: int) -> int:
        return n * n

    assert square(4) == 16


def test_tracked_decorator_records_call() -> None:
    reset_stats()

    @tracked("test_fn")
    def compute(n: int) -> int:
        return n + 1

    compute(5)
    stats = get_stats("test_fn")
    assert stats is not None
    assert stats["calls"] == 1


def test_tracked_decorator_multiple_calls() -> None:
    reset_stats()

    @tracked("multi_fn")
    def noop() -> None:
        pass

    for _ in range(5):
        noop()
    stats = get_stats("multi_fn")
    assert stats is not None
    assert stats["calls"] == 5


def test_get_stats_missing_returns_none() -> None:
    reset_stats()
    assert get_stats("not_registered") is None


def test_reset_stats_clears_registry() -> None:
    @tracked("clear_me")
    def fn() -> None:
        pass

    fn()
    reset_stats()
    assert get_stats("clear_me") is None


def test_call_count_basic() -> None:
    reset_stats()

    @tracked("count_fn")
    def fn() -> None:
        pass

    fn()
    fn()
    assert call_count("count_fn") == 2


def test_call_count_missing() -> None:
    reset_stats()
    assert call_count("not_there") == 0


def test_total_calls_all() -> None:
    reset_stats()

    @tracked("a")
    def a() -> None:
        pass

    @tracked("b")
    def b() -> None:
        pass

    a()
    a()
    b()
    assert total_calls() == 3


def test_tracked_names_basic() -> None:
    reset_stats()

    @tracked("x_fn")
    def x() -> None:
        pass

    @tracked("y_fn")
    def y() -> None:
        pass

    x()
    y()
    names = tracked_names()
    assert "x_fn" in names
    assert "y_fn" in names


def test_get_stats_has_expected_keys() -> None:
    reset_stats()

    @tracked("stat_fn")
    def fn() -> None:
        time.sleep(0.001)

    fn()
    stats = get_stats("stat_fn")
    assert stats is not None
    assert "calls" in stats
    assert "avg_ms" in stats
    assert "min_ms" in stats
    assert "max_ms" in stats
