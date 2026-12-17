"""Extended tests for interval_aggregator module."""

from __future__ import annotations

import pytest

from app.interval_aggregator import (
    AggregatedInterval,
    aggregate,
    detect_outliers_iqr,
    percentile,
    resample_mean,
    resample_sum,
    rolling_average,
)


def test_aggregate_basic() -> None:
    result = aggregate([1.0, 2.0, 3.0, 4.0, 5.0])
    assert isinstance(result, AggregatedInterval)
    assert result.count == 5
    assert result.total == 15.0
    assert result.mean == 3.0
    assert result.minimum == 1.0
    assert result.maximum == 5.0


def test_aggregate_empty() -> None:
    with pytest.raises(ValueError):
        aggregate([])


def test_aggregate_single() -> None:
    result = aggregate([7.5])
    assert result.count == 1
    assert result.total == 7.5
    assert result.mean == 7.5
    assert result.std_dev == 0.0
    assert result.median == 7.5


def test_resample_sum_basic() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    result = resample_sum(values, 2)
    assert result == [3.0, 7.0]


def test_resample_sum_partial_bucket() -> None:
    values = [1.0, 2.0, 3.0]
    result = resample_sum(values, 2)
    assert result == [3.0, 3.0]


def test_resample_sum_invalid_bucket() -> None:
    with pytest.raises(ValueError):
        resample_sum([1.0, 2.0], 0)


def test_resample_sum_empty() -> None:
    with pytest.raises(ValueError):
        resample_sum([], 2)


def test_resample_mean_basic() -> None:
    values = [1.0, 3.0, 5.0, 7.0]
    result = resample_mean(values, 2)
    assert result == [2.0, 6.0]


def test_resample_mean_single_bucket() -> None:
    result = resample_mean([2.0, 4.0, 6.0], 3)
    assert result == [4.0]


def test_rolling_average_window_1() -> None:
    result = rolling_average([1.0, 2.0, 3.0], window=1)
    assert result == [1.0, 2.0, 3.0]


def test_rolling_average_window_full() -> None:
    result = rolling_average([1.0, 2.0, 3.0, 4.0], window=4)
    assert result[-1] == pytest.approx(2.5)


def test_rolling_average_expanding() -> None:
    result = rolling_average([2.0, 4.0, 6.0], window=2)
    assert result[0] == 2.0
    assert result[1] == 3.0
    assert result[2] == 5.0


def test_rolling_average_empty() -> None:
    with pytest.raises(ValueError):
        rolling_average([], 3)


def test_percentile_min() -> None:
    assert percentile([3.0, 1.0, 2.0], 0) == 1.0


def test_percentile_max() -> None:
    assert percentile([3.0, 1.0, 2.0], 100) == 3.0


def test_percentile_median() -> None:
    result = percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50)
    assert result == 3.0


def test_percentile_invalid() -> None:
    with pytest.raises(ValueError):
        percentile([1.0], 101)
    with pytest.raises(ValueError):
        percentile([1.0], -1)
    with pytest.raises(ValueError):
        percentile([], 50)


def test_detect_outliers_iqr_basic() -> None:
    values = [1.0, 2.0, 2.0, 3.0, 2.0, 2.0, 100.0]
    outliers = detect_outliers_iqr(values)
    assert 6 in outliers


def test_detect_outliers_iqr_no_outliers() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    outliers = detect_outliers_iqr(values)
    assert len(outliers) == 0


def test_detect_outliers_iqr_too_few() -> None:
    with pytest.raises(ValueError):
        detect_outliers_iqr([1.0, 2.0, 3.0])
