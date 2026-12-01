"""Tests for the time_window rolling/tumbling aggregation module."""

from __future__ import annotations

import math

import pytest

from app.time_window import (
    SlidingWindow,
    TumblingWindow,
    WindowStats,
    rolling_aggregate,
)

SERIES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]


# ---------------------------------------------------------------------------
# WindowStats
# ---------------------------------------------------------------------------


def test_window_stats_to_dict_keys() -> None:
    ws = WindowStats(
        window_index=0, count=3, total=6.0, mean=2.0, minimum=1.0, maximum=3.0, std=0.816
    )
    d = ws.to_dict()
    assert set(d.keys()) == {"window_index", "count", "total", "mean", "minimum", "maximum", "std"}


# ---------------------------------------------------------------------------
# SlidingWindow
# ---------------------------------------------------------------------------


def test_sliding_window_size_one() -> None:
    sw = SlidingWindow(size=1)
    stats = sw.push(5.0)
    assert stats.mean == 5.0
    assert stats.count == 1


def test_sliding_window_fills_before_evicting() -> None:
    sw = SlidingWindow(size=3)
    sw.push(1.0)
    sw.push(2.0)
    s3 = sw.push(3.0)
    assert s3.count == 3
    assert s3.mean == 2.0


def test_sliding_window_evicts_oldest() -> None:
    sw = SlidingWindow(size=3)
    sw.push(1.0)
    sw.push(2.0)
    sw.push(3.0)
    s4 = sw.push(4.0)
    # Window is now [2, 3, 4]
    assert s4.minimum == 2.0
    assert s4.maximum == 4.0
    assert abs(s4.mean - 3.0) < 1e-9


def test_sliding_window_total() -> None:
    sw = SlidingWindow(size=4)
    for v in [1.0, 2.0, 3.0, 4.0]:
        stats = sw.push(v)
    assert stats.total == 10.0


def test_sliding_window_std_uniform() -> None:
    sw = SlidingWindow(size=5)
    for _ in range(5):
        stats = sw.push(5.0)
    assert stats.std == 0.0


def test_sliding_window_push_all_length() -> None:
    sw = SlidingWindow(size=3)
    results = sw.push_all(SERIES)
    assert len(results) == len(SERIES)


def test_sliding_window_reset_clears_buffer() -> None:
    sw = SlidingWindow(size=3)
    sw.push_all([1.0, 2.0, 3.0])
    sw.reset()
    assert sw.current_size == 0
    stats = sw.push(10.0)
    assert stats.count == 1


def test_sliding_window_invalid_size() -> None:
    with pytest.raises(ValueError, match="window size must be >= 1"):
        SlidingWindow(size=0)


def test_sliding_window_index_increments() -> None:
    sw = SlidingWindow(size=2)
    s1 = sw.push(1.0)
    s2 = sw.push(2.0)
    assert s2.window_index == s1.window_index + 1


# ---------------------------------------------------------------------------
# TumblingWindow
# ---------------------------------------------------------------------------


def test_tumbling_window_emits_on_full() -> None:
    tw = TumblingWindow(size=3)
    assert tw.push(1.0) is None
    assert tw.push(2.0) is None
    result = tw.push(3.0)
    assert result is not None
    assert result.count == 3


def test_tumbling_window_mean_correct() -> None:
    tw = TumblingWindow(size=4)
    for v in [2.0, 4.0, 6.0, 8.0]:
        result = tw.push(v)
    assert result is not None
    assert abs(result.mean - 5.0) < 1e-9


def test_tumbling_window_no_overlap() -> None:
    tw = TumblingWindow(size=2)
    results = tw.push_all([1.0, 2.0, 3.0, 4.0])
    assert len(results) == 2
    assert results[0].minimum == 1.0
    assert results[1].minimum == 3.0


def test_tumbling_window_flush_partial() -> None:
    tw = TumblingWindow(size=3)
    tw.push(1.0)
    tw.push(2.0)
    result = tw.flush()
    assert result is not None
    assert result.count == 2


def test_tumbling_window_flush_empty_returns_none() -> None:
    tw = TumblingWindow(size=3)
    assert tw.flush() is None


def test_tumbling_window_invalid_size() -> None:
    with pytest.raises(ValueError, match="window size must be >= 1"):
        TumblingWindow(size=0)


def test_tumbling_window_push_all_exact_multiple() -> None:
    tw = TumblingWindow(size=5)
    results = tw.push_all(SERIES)
    assert len(results) == 2


def test_tumbling_window_index_increments() -> None:
    tw = TumblingWindow(size=2)
    r1 = tw.push_all([1.0, 2.0])
    r2 = tw.push_all([3.0, 4.0])
    assert r1[0].window_index == 0
    assert r2[0].window_index == 1


# ---------------------------------------------------------------------------
# rolling_aggregate
# ---------------------------------------------------------------------------


def test_rolling_aggregate_basic() -> None:
    result = rolling_aggregate([1.0, 2.0, 3.0, 4.0, 5.0], window_size=3)
    assert len(result) == 3


def test_rolling_aggregate_step_2() -> None:
    result = rolling_aggregate(SERIES, window_size=4, step=2)
    assert len(result) == 4  # (10-4)//2 + 1 = 4


def test_rolling_aggregate_values() -> None:
    result = rolling_aggregate([1.0, 2.0, 3.0], window_size=3)
    assert len(result) == 1
    assert result[0]["mean"] == 2.0
    assert result[0]["minimum"] == 1.0
    assert result[0]["maximum"] == 3.0


def test_rolling_aggregate_empty_series() -> None:
    result = rolling_aggregate([], window_size=3)
    assert result == []


def test_rolling_aggregate_window_larger_than_series() -> None:
    result = rolling_aggregate([1.0, 2.0], window_size=5)
    assert result == []


def test_rolling_aggregate_invalid_window_size() -> None:
    with pytest.raises(ValueError, match="window_size must be >= 1"):
        rolling_aggregate(SERIES, window_size=0)


def test_rolling_aggregate_invalid_step() -> None:
    with pytest.raises(ValueError, match="step must be >= 1"):
        rolling_aggregate(SERIES, window_size=3, step=0)


def test_rolling_aggregate_std_correctness() -> None:
    result = rolling_aggregate([2.0, 4.0, 6.0], window_size=3)
    expected_std = math.sqrt(((2 - 4) ** 2 + (4 - 4) ** 2 + (6 - 4) ** 2) / 3)
    assert abs(result[0]["std"] - expected_std) < 1e-6


@pytest.mark.parametrize("size", [1, 2, 5, 10])
def test_rolling_aggregate_various_sizes(size) -> None:
    result = rolling_aggregate(SERIES, window_size=size)
    assert len(result) == max(0, len(SERIES) - size + 1)
