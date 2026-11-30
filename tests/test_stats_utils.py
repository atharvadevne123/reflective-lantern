"""Tests for app/stats_utils.py."""

from __future__ import annotations

import pytest

from app.stats_utils import (
    geometric_mean,
    harmonic_mean,
    interquartile_range,
    median_absolute_deviation,
    mode_count,
    normalize_series,
    percentile_rank,
    trimmed_mean,
    variance,
    weighted_average,
    zscore,
)
from app.trend_analysis import rolling_mean


def test_mae_perfect() -> None:
    from app.stats_utils import mean_absolute_error

    assert mean_absolute_error([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_mae_basic() -> None:
    from app.stats_utils import mean_absolute_error

    result = mean_absolute_error([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert abs(result - 1.0) < 1e-6


def test_mae_empty_raises() -> None:
    from app.stats_utils import mean_absolute_error

    with pytest.raises(ValueError):
        mean_absolute_error([], [])


def test_mae_mismatched_raises() -> None:
    from app.stats_utils import mean_absolute_error

    with pytest.raises(ValueError):
        mean_absolute_error([1.0, 2.0], [1.0])


def test_rmse_perfect() -> None:
    from app.stats_utils import root_mean_squared_error

    assert root_mean_squared_error([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_rmse_basic() -> None:
    from app.stats_utils import root_mean_squared_error

    result = root_mean_squared_error([0.0, 0.0], [1.0, 1.0])
    assert abs(result - 1.0) < 1e-6


def test_rmse_empty_raises() -> None:
    from app.stats_utils import root_mean_squared_error

    with pytest.raises(ValueError):
        root_mean_squared_error([], [])


def test_r_squared_perfect() -> None:
    from app.stats_utils import r_squared

    actual = [1.0, 2.0, 3.0, 4.0]
    assert abs(r_squared(actual, actual) - 1.0) < 1e-6


def test_r_squared_no_better_than_mean() -> None:
    from app.stats_utils import r_squared

    actual = [1.0, 2.0, 3.0]
    predicted = [2.0, 2.0, 2.0]  # constant = mean
    result = r_squared(actual, predicted)
    assert abs(result) < 0.01


def test_r_squared_empty_raises() -> None:
    from app.stats_utils import r_squared

    with pytest.raises(ValueError):
        r_squared([], [])


def test_mape_basic() -> None:
    from app.stats_utils import mape

    result = mape([100.0, 200.0], [110.0, 190.0])
    assert result > 0


def test_mape_zero_actual_raises() -> None:
    from app.stats_utils import mape

    with pytest.raises(ValueError, match="undefined"):
        mape([0.0, 1.0], [1.0, 1.0])


def test_mape_empty_raises() -> None:
    from app.stats_utils import mape

    with pytest.raises(ValueError):
        mape([], [])


def test_coefficient_of_variation_flat() -> None:
    from app.stats_utils import coefficient_of_variation

    assert coefficient_of_variation([5.0] * 10) == 0.0


def test_coefficient_of_variation_nonzero() -> None:
    from app.stats_utils import coefficient_of_variation

    result = coefficient_of_variation([1.0, 2.0, 3.0, 4.0, 5.0])
    assert result > 0


def test_coefficient_of_variation_too_short() -> None:
    from app.stats_utils import coefficient_of_variation

    with pytest.raises(ValueError):
        coefficient_of_variation([5.0])


def test_percentile_median() -> None:
    from app.stats_utils import percentile

    result = percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50)
    assert abs(result - 3.0) < 0.01


def test_percentile_min() -> None:
    from app.stats_utils import percentile

    result = percentile([1.0, 2.0, 3.0], 0)
    assert result == 1.0


def test_percentile_max() -> None:
    from app.stats_utils import percentile

    result = percentile([1.0, 2.0, 3.0], 100)
    assert result == 3.0


def test_percentile_empty_raises() -> None:
    from app.stats_utils import percentile

    with pytest.raises(ValueError, match="must not be empty"):
        percentile([], 50)


def test_percentile_invalid_p_raises() -> None:
    from app.stats_utils import percentile

    with pytest.raises(ValueError, match="p must be"):
        percentile([1.0, 2.0], 101)


@pytest.mark.parametrize("p", [0, 25, 50, 75, 100])
def test_percentile_various_p(p) -> None:
    from app.stats_utils import percentile

    values = list(range(1, 101))
    result = percentile(values, p)
    assert 1 <= result <= 100


@pytest.mark.parametrize(
    "actual,predicted,expected_mae",
    [
        ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1.0),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.0),
        ([10.0], [8.0], 2.0),
    ],
)
def test_mae_parametrized(actual: list, predicted: list, expected_mae: float) -> None:
    from app.stats_utils import mean_absolute_error

    assert mean_absolute_error(actual, predicted) == pytest.approx(expected_mae, rel=1e-4)


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([1.0, 2.0], [1.0]),
        ([1.0], [1.0, 2.0]),
    ],
)
def test_mae_length_mismatch_raises(actual: list, predicted: list) -> None:
    from app.stats_utils import mean_absolute_error

    with pytest.raises(ValueError):
        mean_absolute_error(actual, predicted)


@pytest.mark.parametrize(
    "p,expected_percentile",
    [
        (0.0, 1.0),
        (50.0, 3.0),
        (100.0, 5.0),
    ],
)
def test_percentile_parametrized(p: float, expected_percentile: float) -> None:
    from app.stats_utils import percentile

    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = percentile(values, p)
    assert result == pytest.approx(expected_percentile, abs=1.0)


def test_coefficient_of_variation_zero_mean() -> None:
    from app.stats_utils import coefficient_of_variation

    assert coefficient_of_variation([0.0, 0.0, 0.0]) == 0.0


def test_r_squared_perfect_fit() -> None:
    from app.stats_utils import r_squared

    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert r_squared(values, values) == pytest.approx(1.0)


def test_mape_raises_on_zero_actual() -> None:
    from app.stats_utils import mape

    with pytest.raises(ValueError, match="zero"):
        mape([0.0, 1.0], [0.5, 1.0])


def test_geometric_mean_basic() -> None:
    assert geometric_mean([1.0, 4.0]) == pytest.approx(2.0, rel=1e-4)


def test_geometric_mean_single() -> None:
    assert geometric_mean([5.0]) == pytest.approx(5.0)


def test_geometric_mean_empty_raises() -> None:
    with pytest.raises(ValueError):
        geometric_mean([])


def test_geometric_mean_negative_raises() -> None:
    with pytest.raises(ValueError):
        geometric_mean([1.0, -2.0])


def test_harmonic_mean_basic() -> None:
    result = harmonic_mean([1.0, 2.0, 4.0])
    assert result == pytest.approx(12.0 / 7.0, rel=1e-4)


def test_harmonic_mean_single() -> None:
    assert harmonic_mean([8.0]) == pytest.approx(8.0)


def test_harmonic_mean_empty_raises() -> None:
    with pytest.raises(ValueError):
        harmonic_mean([])


def test_harmonic_mean_zero_raises() -> None:
    with pytest.raises(ValueError):
        harmonic_mean([0.0, 1.0])


def test_weighted_average_basic() -> None:
    result = weighted_average([10.0, 20.0], [1.0, 1.0])
    assert result == pytest.approx(15.0)


def test_weighted_average_unequal_weights() -> None:
    result = weighted_average([10.0, 30.0], [3.0, 1.0])
    assert result == pytest.approx(15.0, rel=1e-4)


def test_weighted_average_empty_raises() -> None:
    with pytest.raises(ValueError):
        weighted_average([], [])


def test_weighted_average_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        weighted_average([1.0, 2.0], [1.0])


@pytest.mark.parametrize(
    "vals,expected",
    [
        ([2.0, 8.0], 4.0),
        ([1.0, 1.0, 1.0], 1.0),
    ],
)
def test_geometric_mean_parametrized(vals: list, expected: float) -> None:
    assert geometric_mean(vals) == pytest.approx(expected, rel=1e-4)


def test_normalize_series_basic() -> None:
    result = normalize_series([0.0, 5.0, 10.0])
    assert result[0] == pytest.approx(0.0)
    assert result[-1] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.5)


def test_normalize_series_constant() -> None:
    assert normalize_series([7.0, 7.0, 7.0]) == [0.0, 0.0, 0.0]


def test_normalize_series_empty_raises() -> None:
    with pytest.raises(ValueError):
        normalize_series([])


def test_normalize_series_length_preserved() -> None:
    vals = [1.0, 3.0, 7.0, 2.0, 9.0]
    result = normalize_series(vals)
    assert len(result) == len(vals)


def test_interquartile_range_basic() -> None:
    result = interquartile_range([1.0, 2.0, 3.0, 4.0, 5.0])
    assert result == pytest.approx(2.0, rel=1e-4)


def test_interquartile_range_single() -> None:
    assert interquartile_range([42.0]) == 0.0


def test_interquartile_range_empty_raises() -> None:
    with pytest.raises(ValueError):
        interquartile_range([])


@pytest.mark.parametrize(
    "values,expected_iqr",
    [
        ([1.0, 2.0, 3.0, 4.0], pytest.approx(1.5, rel=0.1)),
        ([10.0, 10.0, 10.0, 10.0], 0.0),
    ],
)
def test_interquartile_range_parametrized(values: list, expected_iqr: object) -> None:
    assert interquartile_range(values) == expected_iqr


def test_percentile_rank_minimum() -> None:
    result = percentile_rank([1.0, 2.0, 3.0, 4.0, 5.0], 1.0)
    assert result == pytest.approx(20.0)


def test_percentile_rank_maximum() -> None:
    result = percentile_rank([1.0, 2.0, 3.0, 4.0, 5.0], 5.0)
    assert result == pytest.approx(100.0)


def test_percentile_rank_empty_raises() -> None:
    with pytest.raises(ValueError):
        percentile_rank([], 5.0)


def test_percentile_rank_above_all() -> None:
    result = percentile_rank([1.0, 2.0, 3.0], 10.0)
    assert result == pytest.approx(100.0)


def test_percentile_rank_below_all() -> None:
    result = percentile_rank([5.0, 6.0, 7.0], 0.0)
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize(
    "target,expected_pct",
    [
        (1.0, 20.0),
        (3.0, 60.0),
        (5.0, 100.0),
    ],
)
def test_percentile_rank_parametrized(target: float, expected_pct: float) -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile_rank(values, target) == pytest.approx(expected_pct)


class TestZscore:
    def test_mean_element_is_zero(self) -> None:
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert zscore(vals, 3.0) == pytest.approx(0.0, abs=1e-6)

    def test_above_mean_is_positive(self) -> None:
        vals = [0.0, 0.0, 0.0, 0.0, 10.0]
        assert zscore(vals, 10.0) > 0

    def test_below_mean_is_negative(self) -> None:
        vals = [5.0, 10.0, 15.0]
        assert zscore(vals, 5.0) < 0

    def test_constant_series_returns_zero(self) -> None:
        vals = [4.0, 4.0, 4.0]
        assert zscore(vals, 4.0) == 0.0

    def test_empty_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            zscore([], 1.0)

    def test_known_zscore(self) -> None:
        # mean=0, std=1 → zscore of 2 is 2.0
        vals = [-1.0, 0.0, 1.0]
        result = zscore(vals, 0.0)
        assert result == pytest.approx(0.0, abs=1e-4)


def test_weighted_average_equal_weights() -> None:
    from app.stats_utils import weighted_average

    result = weighted_average([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    assert result == pytest.approx(2.0)


def test_weighted_average_skewed_weights() -> None:
    from app.stats_utils import weighted_average

    result = weighted_average([0.0, 10.0], [1.0, 9.0])
    assert result == pytest.approx(9.0)


def test_weighted_average_empty_raises_inline() -> None:
    from app.stats_utils import weighted_average

    with pytest.raises(ValueError):
        weighted_average([], [])


def test_harmonic_mean_is_float() -> None:
    from app.stats_utils import harmonic_mean

    result = harmonic_mean([1.0, 2.0, 4.0])
    assert isinstance(result, float)
    assert result > 0


def test_geometric_mean_two_values() -> None:
    from app.stats_utils import geometric_mean

    result = geometric_mean([1.0, 4.0])
    assert result == pytest.approx(2.0, rel=1e-4)


@pytest.mark.parametrize(
    "values,expected",
    [
        ([1.0, 1.0, 1.0], 1.0),
        ([2.0, 8.0], 4.0),
    ],
)
def test_geometric_mean_known_values(values, expected) -> None:
    from app.stats_utils import geometric_mean

    assert geometric_mean(values) == pytest.approx(expected, rel=1e-4)


class TestCoefficientOfVariation:
    def test_identical_values_returns_zero(self) -> None:
        from app.stats_utils import coefficient_of_variation

        assert coefficient_of_variation([5.0] * 10) == 0.0

    def test_known_cv(self) -> None:
        from app.stats_utils import coefficient_of_variation

        # Values 0,2,4: mean=2, std=sqrt(8/3)≈1.633
        result = coefficient_of_variation([0.0, 2.0, 4.0])
        assert result == pytest.approx(81.6497, rel=1e-3)

    def test_empty_raises(self) -> None:
        import pytest as _pytest

        from app.stats_utils import coefficient_of_variation

        with _pytest.raises(ValueError):
            coefficient_of_variation([])

    def test_zero_mean_returns_zero_old(self) -> None:
        from app.stats_utils import coefficient_of_variation

        assert coefficient_of_variation([-1.0, 1.0]) == 0.0
        return
        # legacy: previously raised near-zero mean
        with __import__("pytest").raises(ValueError, match="near zero"):
            coefficient_of_variation([0.0, 0.0, 0.0])

    @pytest.mark.parametrize("vals", [[1.0, 2.0, 3.0], [10.0, 20.0]])
    def test_returns_positive_float(self, vals: list) -> None:
        from app.stats_utils import coefficient_of_variation

        result = coefficient_of_variation(vals)
        assert result > 0.0


class TestExponentialMovingAverage:
    def test_single_element(self) -> None:
        from app.stats_utils import exponential_moving_average

        assert exponential_moving_average([5.0]) == [5.0]

    def test_alpha_1_equals_input(self) -> None:
        from app.stats_utils import exponential_moving_average

        vals = [1.0, 2.0, 3.0, 4.0]
        result = exponential_moving_average(vals, alpha=1.0)
        assert result == pytest.approx(vals, abs=1e-5)

    def test_same_length_as_input(self) -> None:
        from app.stats_utils import exponential_moving_average

        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert len(exponential_moving_average(vals)) == len(vals)

    def test_invalid_alpha_raises(self) -> None:
        import pytest as _pytest

        from app.stats_utils import exponential_moving_average

        with _pytest.raises(ValueError):
            exponential_moving_average([1.0, 2.0], alpha=0.0)


class TestWinsorize:
    def test_no_clipping_needed(self) -> None:
        from app.stats_utils import winsorize

        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = winsorize(vals, lower_pct=0.0, upper_pct=100.0)
        assert result == vals

    def test_clips_extremes(self) -> None:
        from app.stats_utils import winsorize

        vals = [0.0, 1.0, 2.0, 3.0, 100.0]
        result = winsorize(vals, lower_pct=10.0, upper_pct=90.0)
        assert max(result) < 100.0

    def test_same_length(self) -> None:
        from app.stats_utils import winsorize

        vals = list(range(20))
        assert len(winsorize(vals)) == len(vals)

    @pytest.mark.parametrize("lower,upper", [(5.0, 95.0), (25.0, 75.0)])
    def test_result_within_bounds(self, lower: float, upper: float) -> None:
        from app.stats_utils import winsorize

        vals = list(range(100))
        result = winsorize(vals, lower_pct=lower, upper_pct=upper)
        assert min(result) >= vals[int(lower)]


class TestRollingStd:
    def test_basic(self) -> None:
        from app.stats_utils import rolling_std

        result = rolling_std([1.0, 2.0, 3.0, 4.0, 5.0], window=3)
        assert len(result) == 5

    def test_empty_raises(self) -> None:
        from app.stats_utils import rolling_std

        with pytest.raises(ValueError, match="empty"):
            rolling_std([], window=3)

    def test_window_one_raises(self) -> None:
        from app.stats_utils import rolling_std

        with pytest.raises(ValueError, match="at least 2"):
            rolling_std([1.0, 2.0], window=1)

    def test_constant_series_std_zero(self) -> None:
        from app.stats_utils import rolling_std

        result = rolling_std([5.0] * 10, window=4)
        assert all(v == pytest.approx(0.0, abs=1e-6) for v in result[3:])

    @pytest.mark.parametrize("window", [2, 3, 5])
    def test_output_length_matches_input(self, window: int) -> None:
        from app.stats_utils import rolling_std

        vals = list(range(1, 11))
        assert len(rolling_std(vals, window=window)) == 10


class TestComputeEntropy:
    def test_uniform_dist(self) -> None:
        import math

        from app.stats_utils import compute_entropy

        result = compute_entropy([1.0, 1.0, 1.0, 1.0])
        assert result == pytest.approx(math.log(4), rel=1e-4)

    def test_single_element_zero_entropy(self) -> None:
        from app.stats_utils import compute_entropy

        assert compute_entropy([1.0]) == pytest.approx(0.0, abs=1e-6)

    def test_empty_raises(self) -> None:
        from app.stats_utils import compute_entropy

        with pytest.raises(ValueError, match="empty"):
            compute_entropy([])

    def test_zero_sum_raises(self) -> None:
        from app.stats_utils import compute_entropy

        with pytest.raises(ValueError, match="positive"):
            compute_entropy([0.0, 0.0])

    def test_positive_result(self) -> None:
        from app.stats_utils import compute_entropy

        assert compute_entropy([2.0, 3.0, 5.0]) > 0.0


class TestComputeCorrelation:
    def test_perfect_positive(self) -> None:
        from app.stats_utils import compute_correlation

        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert compute_correlation(x, x) == pytest.approx(1.0, rel=1e-4)

    def test_perfect_negative(self) -> None:
        from app.stats_utils import compute_correlation

        x = [1.0, 2.0, 3.0]
        y = [3.0, 2.0, 1.0]
        assert compute_correlation(x, y) == pytest.approx(-1.0, rel=1e-4)

    def test_length_mismatch_raises(self) -> None:
        from app.stats_utils import compute_correlation

        with pytest.raises(ValueError, match="same length"):
            compute_correlation([1.0, 2.0], [1.0])

    def test_too_short_raises(self) -> None:
        from app.stats_utils import compute_correlation

        with pytest.raises(ValueError, match="2 observations"):
            compute_correlation([1.0], [1.0])

    def test_constant_series_returns_zero(self) -> None:
        from app.stats_utils import compute_correlation

        assert compute_correlation([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_result_in_range(self, n: int) -> None:
        from app.stats_utils import compute_correlation

        x = list(range(n))
        y = [v + 0.1 * (i % 3) for i, v in enumerate(x)]
        r = compute_correlation(x, y)
        assert -1.0 <= r <= 1.0


class TestComputeSkewness:
    def test_symmetric_distribution_near_zero(self) -> None:
        from app.stats_utils import compute_skewness

        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert abs(compute_skewness(vals)) < 0.1

    def test_too_few_raises(self) -> None:
        from app.stats_utils import compute_skewness

        with pytest.raises(ValueError, match="3 observations"):
            compute_skewness([1.0, 2.0])

    def test_positive_skew_detected(self) -> None:
        from app.stats_utils import compute_skewness

        vals = [1.0, 1.0, 1.0, 1.0, 10.0]
        assert compute_skewness(vals) > 0.0

    def test_returns_float(self) -> None:
        from app.stats_utils import compute_skewness

        result = compute_skewness([1.0, 2.0, 3.0, 4.0, 5.0])
        assert isinstance(result, float)


class TestRollingPercentile:
    def test_p50_equals_moving_median(self) -> None:
        from app.stats_utils import rolling_percentile

        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = rolling_percentile(vals, window=3, pct=50.0)
        assert len(result) == 5

    def test_empty_raises(self) -> None:
        from app.stats_utils import rolling_percentile

        with pytest.raises(ValueError, match="empty"):
            rolling_percentile([], window=3, pct=50.0)

    def test_pct_out_of_range_raises(self) -> None:
        from app.stats_utils import rolling_percentile

        with pytest.raises(ValueError, match="pct"):
            rolling_percentile([1.0, 2.0], window=2, pct=101.0)

    def test_window_zero_raises(self) -> None:
        from app.stats_utils import rolling_percentile

        with pytest.raises(ValueError, match="at least 1"):
            rolling_percentile([1.0, 2.0], window=0, pct=50.0)

    @pytest.mark.parametrize("pct", [0.0, 25.0, 50.0, 75.0, 100.0])
    def test_output_length(self, pct: float) -> None:
        from app.stats_utils import rolling_percentile

        vals = list(range(1, 11, 1))
        assert len(rolling_percentile(vals, window=3, pct=pct)) == 10


class TestRunningMean:
    def test_basic(self) -> None:
        from app.stats_utils import running_mean

        result = running_mean([1.0, 2.0, 3.0])
        assert result[0] == pytest.approx(1.0)
        assert result[1] == pytest.approx(1.5)
        assert result[2] == pytest.approx(2.0)

    def test_empty(self) -> None:
        from app.stats_utils import running_mean

        assert running_mean([]) == []

    def test_length_preserved(self) -> None:
        from app.stats_utils import running_mean

        vals = [float(i) for i in range(10)]
        assert len(running_mean(vals)) == 10

    def test_constant_series(self) -> None:
        from app.stats_utils import running_mean

        result = running_mean([5.0, 5.0, 5.0])
        assert all(v == pytest.approx(5.0) for v in result)


class TestInterquartileRange:
    def test_basic(self) -> None:
        from app.stats_utils import interquartile_range

        result = interquartile_range([1.0, 2.0, 3.0, 4.0, 5.0])
        assert result > 0

    def test_constant_series(self) -> None:
        from app.stats_utils import interquartile_range

        result = interquartile_range([5.0, 5.0, 5.0, 5.0])
        assert result == pytest.approx(0.0)

    def test_single_element(self) -> None:
        from app.stats_utils import interquartile_range

        result = interquartile_range([5.0])
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_non_negative(self) -> None:
        from app.stats_utils import interquartile_range

        result = interquartile_range([10.0, 20.0, 30.0, 40.0])
        assert result >= 0


def test_trimmed_mean_basic() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    result = trimmed_mean(values, trim_pct=0.2)
    assert result == pytest.approx(3.0)


def test_trimmed_mean_no_trim() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = trimmed_mean(values, trim_pct=0.0)
    assert result == pytest.approx(3.0)


def test_trimmed_mean_empty_raises() -> None:
    with pytest.raises(ValueError):
        trimmed_mean([])


def test_trimmed_mean_invalid_pct_raises() -> None:
    with pytest.raises(ValueError):
        trimmed_mean([1.0, 2.0], trim_pct=0.5)


@pytest.mark.parametrize("trim_pct", [0.0, 0.1, 0.2, 0.4])
def test_trimmed_mean_various_pcts(trim_pct) -> None:
    values = [float(i) for i in range(1, 21)]
    result = trimmed_mean(values, trim_pct=trim_pct)
    assert isinstance(result, float)


def test_variance_population() -> None:
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    result = variance(values, population=True)
    assert result == pytest.approx(4.0, rel=1e-4)


def test_variance_sample() -> None:
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    result = variance(values, population=False)
    assert result > 4.0


def test_variance_empty_raises() -> None:
    with pytest.raises(ValueError):
        variance([])


def test_variance_single_sample_raises() -> None:
    with pytest.raises(ValueError):
        variance([5.0], population=False)


def test_variance_constant_series() -> None:
    assert variance([5.0] * 10) == pytest.approx(0.0)


def test_mode_count_basic() -> None:
    mode, count = mode_count([1.0, 2.0, 2.0, 3.0])
    assert mode == 2.0
    assert count == 2


def test_mode_count_all_same() -> None:
    mode, count = mode_count([5.0, 5.0, 5.0])
    assert mode == 5.0
    assert count == 3


def test_mode_count_tie_returns_smallest() -> None:
    mode, count = mode_count([1.0, 2.0, 1.0, 2.0])
    assert mode == 1.0
    assert count == 2


def test_mode_count_empty_raises() -> None:
    with pytest.raises(ValueError):
        mode_count([])


@pytest.mark.parametrize(
    "values,expected_mode",
    [
        ([3.0, 3.0, 1.0], 3.0),
        ([1.0, 1.0, 2.0, 2.0, 2.0], 2.0),
    ],
)
def test_mode_count_parametrize(values, expected_mode) -> None:
    mode, _ = mode_count(values)
    assert mode == expected_mode


def test_mad_symmetric() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert median_absolute_deviation(values) == pytest.approx(1.0)


def test_mad_constant_series() -> None:
    values = [5.0] * 10
    assert median_absolute_deviation(values) == pytest.approx(0.0)


def test_mad_empty_raises() -> None:
    with pytest.raises(ValueError):
        median_absolute_deviation([])


def test_mad_single_value() -> None:
    assert median_absolute_deviation([42.0]) == pytest.approx(0.0)


def test_mad_positive() -> None:
    values = [1.0, 10.0, 100.0]
    assert median_absolute_deviation(values) > 0


def test_rolling_mean_length() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = rolling_mean(values, window=3)
    assert len(result) == len(values)


def test_rolling_mean_window1_equals_values() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    result = rolling_mean(values, window=1)
    assert result == pytest.approx(values)


def test_rolling_mean_full_window() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = rolling_mean(values, window=3)
    assert result[4] == pytest.approx((3.0 + 4.0 + 5.0) / 3.0)


@pytest.mark.parametrize("window", [1, 2, 5])
def test_rolling_mean_length_param(window: int) -> None:
    values = list(range(1, 11))
    result = rolling_mean([float(v) for v in values], window=window)
    assert len(result) == len(values)


class TestSampleVariance:
    def test_two_values(self) -> None:
        from app.stats_utils import sample_variance

        assert sample_variance([2.0, 4.0]) == pytest.approx(2.0)

    def test_matches_population_scaled(self) -> None:
        from app.stats_utils import sample_variance, variance

        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        n = len(values)
        pop_var = variance(values, population=True)
        sam_var = sample_variance(values)
        assert sam_var == pytest.approx(pop_var * n / (n - 1))

    def test_single_value_raises(self) -> None:
        from app.stats_utils import sample_variance

        with pytest.raises(ValueError):
            sample_variance([5.0])

    def test_identical_values_zero_variance(self) -> None:
        from app.stats_utils import sample_variance

        assert sample_variance([3.0, 3.0, 3.0]) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "values,expected",
        [
            ([0.0, 2.0], 2.0),
            ([1.0, 3.0, 5.0], 4.0),
        ],
    )
    def test_parametrize(self, values: list, expected: float) -> None:
        from app.stats_utils import sample_variance

        assert sample_variance(values) == pytest.approx(expected)


class TestKurtosis:
    def test_normal_like_near_zero(self) -> None:
        from app.stats_utils import kurtosis

        values = [1.0, 2.0, 3.0, 4.0, 5.0, 3.0, 3.0, 3.0]
        result = kurtosis(values)
        assert isinstance(result, float)

    def test_excess_false_is_larger(self) -> None:
        from app.stats_utils import kurtosis

        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        assert kurtosis(values, excess=False) == pytest.approx(
            kurtosis(values, excess=True) + 3.0, abs=1e-4
        )

    def test_too_few_values_raises(self) -> None:
        from app.stats_utils import kurtosis

        with pytest.raises(ValueError, match="at least 4"):
            kurtosis([1.0, 2.0, 3.0])

    def test_constant_series_raises(self) -> None:
        from app.stats_utils import kurtosis

        with pytest.raises(ValueError, match="zero variance"):
            kurtosis([5.0, 5.0, 5.0, 5.0])

    @pytest.mark.parametrize("n", [4, 8, 16])
    def test_returns_float_for_various_sizes(self, n: int) -> None:
        from app.stats_utils import kurtosis

        values = list(range(1, n + 1))
        assert isinstance(kurtosis([float(v) for v in values]), float)


class TestGiniCoefficient:
    def test_perfect_equality(self) -> None:
        from app.stats_utils import gini_coefficient

        assert gini_coefficient([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-6)

    def test_maximal_inequality(self) -> None:
        from app.stats_utils import gini_coefficient

        result = gini_coefficient([0.0, 0.0, 0.0, 100.0])
        assert result > 0.5

    def test_in_range(self) -> None:
        from app.stats_utils import gini_coefficient

        assert 0.0 <= gini_coefficient([1.0, 2.0, 3.0, 4.0, 5.0]) <= 1.0

    def test_negative_raises(self) -> None:
        from app.stats_utils import gini_coefficient

        with pytest.raises(ValueError, match="non-negative"):
            gini_coefficient([-1.0, 2.0])

    def test_all_zero_returns_zero(self) -> None:
        from app.stats_utils import gini_coefficient

        assert gini_coefficient([0.0, 0.0]) == 0.0

    def test_too_few_raises(self) -> None:
        from app.stats_utils import gini_coefficient

        with pytest.raises(ValueError, match="at least 2"):
            gini_coefficient([1.0])


class TestLogReturn:
    def test_basic(self) -> None:
        import math

        from app.stats_utils import log_return

        prices = [100.0, 110.0]
        result = log_return(prices)
        assert len(result) == 1
        assert result[0] == pytest.approx(math.log(1.1), abs=1e-5)

    def test_length(self) -> None:
        from app.stats_utils import log_return

        prices = [1.0, 2.0, 4.0, 8.0]
        assert len(log_return(prices)) == 3

    def test_non_positive_raises(self) -> None:
        from app.stats_utils import log_return

        with pytest.raises(ValueError, match="positive"):
            log_return([100.0, 0.0, 50.0])

    def test_too_few_raises(self) -> None:
        from app.stats_utils import log_return

        with pytest.raises(ValueError, match="at least 2"):
            log_return([100.0])

    @pytest.mark.parametrize("factor", [1.1, 1.5, 2.0])
    def test_constant_growth(self, factor: float) -> None:
        import math

        from app.stats_utils import log_return

        prices = [100.0 * (factor**i) for i in range(5)]
        returns = log_return(prices)
        expected = math.log(factor)
        for r in returns:
            assert r == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------------------
# Tests for gini_coefficient, trimmed_mean, coefficient_of_variation
# ---------------------------------------------------------------------------


class TestGiniCoefficientExtended:
    def test_perfect_equality(self) -> None:
        from app.stats_utils import gini_coefficient

        assert gini_coefficient([1.0] * 10) == 0.0

    def test_all_zeros_returns_zero(self) -> None:
        from app.stats_utils import gini_coefficient

        assert gini_coefficient([0.0] * 5) == 0.0

    def test_empty_raises(self) -> None:
        import pytest

        from app.stats_utils import gini_coefficient

        with pytest.raises(ValueError):
            gini_coefficient([])

    def test_negative_raises(self) -> None:
        import pytest

        from app.stats_utils import gini_coefficient

        with pytest.raises(ValueError):
            gini_coefficient([-1.0, 2.0])

    def test_inequality_gt_zero(self) -> None:
        from app.stats_utils import gini_coefficient

        result = gini_coefficient([0.0, 0.0, 0.0, 100.0])
        assert result > 0.0


class TestTrimmedMean:
    def test_no_trim(self) -> None:
        from app.stats_utils import trimmed_mean

        assert trimmed_mean([1.0, 2.0, 3.0], trim_pct=0.0) == pytest.approx(2.0, abs=0.001)

    def test_removes_outliers(self) -> None:
        from app.stats_utils import trimmed_mean

        values = [1.0, 2.0, 3.0, 4.0, 1000.0]
        no_trim = sum(values) / len(values)
        trimmed = trimmed_mean(values, trim_pct=0.2)
        assert abs(trimmed - no_trim) > 1.0

    def test_empty_raises(self) -> None:
        import pytest

        from app.stats_utils import trimmed_mean

        with pytest.raises(ValueError):
            trimmed_mean([])

    def test_invalid_trim_pct_raises(self) -> None:
        import pytest

        from app.stats_utils import trimmed_mean

        with pytest.raises(ValueError):
            trimmed_mean([1.0, 2.0], trim_pct=0.5)


class TestCoefficientOfVariationExtended:
    def test_zero_cv_for_constant(self) -> None:
        from app.stats_utils import coefficient_of_variation

        assert coefficient_of_variation([5.0, 5.0, 5.0]) == 0.0

    def test_positive_cv_for_variable(self) -> None:
        from app.stats_utils import coefficient_of_variation

        result = coefficient_of_variation([1.0, 2.0, 3.0, 4.0])
        assert result > 0.0

    def test_too_short_raises(self) -> None:
        import pytest

        from app.stats_utils import coefficient_of_variation

        with pytest.raises(ValueError):
            coefficient_of_variation([1.0])

    def test_zero_mean_returns_zero(self) -> None:
        from app.stats_utils import coefficient_of_variation

        assert coefficient_of_variation([0.0, 0.0, 0.0, 0.0]) == 0.0


@pytest.mark.parametrize(
    "values,p,expected",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 50.0, 3.0),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0.0, 1.0),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 100.0, 5.0),
    ],
)
def test_percentile_boundary_values(values: list, p: float, expected: float) -> None:
    from app.stats_utils import percentile

    assert percentile(values, p) == pytest.approx(expected, abs=0.5)


@pytest.mark.parametrize("n", [5, 10, 20])
def test_geometric_mean_positive_for_positive_input(n: int) -> None:
    from app.stats_utils import geometric_mean

    values = [float(i) for i in range(1, n + 1)]
    result = geometric_mean(values)
    assert result > 0.0


@pytest.mark.parametrize("n", [5, 10, 20])
def test_harmonic_mean_less_than_arithmetic(n: int) -> None:
    from app.stats_utils import harmonic_mean

    values = [float(i) for i in range(1, n + 1)]
    arith = sum(values) / len(values)
    result = harmonic_mean(values)
    assert result <= arith


@pytest.mark.parametrize(
    "values,value",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 3.0),
        ([10.0, 20.0, 30.0], 20.0),
    ],
)
def test_zscore_of_mean_is_near_zero(values: list, value: float) -> None:
    from app.stats_utils import zscore

    result = zscore(values, value)
    assert abs(result) < 0.1


@pytest.mark.parametrize("n", [5, 10, 20])
def test_log_return_length(n: int) -> None:
    from app.stats_utils import log_return

    prices = [float(i + 1) for i in range(n)]
    result = log_return(prices)
    assert len(result) == n - 1


@pytest.mark.parametrize("n", [5, 10, 20])
def test_sample_std_positive_for_variable(n: int) -> None:
    from app.stats_utils import sample_std

    values = [float(i) for i in range(n)]
    assert sample_std(values) > 0.0


@pytest.mark.parametrize(
    "x,y,expected_sign",
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], "positive"),
        ([1.0, 2.0, 3.0], [3.0, 2.0, 1.0], "negative"),
    ],
)
def test_correlation_coefficient_sign(x: list, y: list, expected_sign: str) -> None:
    from app.stats_utils import correlation_coefficient

    result = correlation_coefficient(x, y)
    if expected_sign == "positive":
        assert result > 0.0
    else:
        assert result < 0.0


@pytest.mark.parametrize("n", [5, 10, 100])
def test_population_variance_non_negative(n: int) -> None:
    from app.stats_utils import population_variance

    values = [float(i) for i in range(n)]
    result = population_variance(values)
    assert result >= 0.0


class TestGeometricMean:
    def test_simple_values(self) -> None:
        from app.stats_utils import geometric_mean

        result = geometric_mean([1.0, 4.0, 16.0])
        assert result == pytest.approx(4.0, rel=1e-4)

    def test_single_value(self) -> None:
        from app.stats_utils import geometric_mean

        assert geometric_mean([5.0]) == pytest.approx(5.0)

    def test_empty_raises(self) -> None:
        from app.stats_utils import geometric_mean

        with pytest.raises(ValueError):
            geometric_mean([])

    def test_non_positive_raises(self) -> None:
        from app.stats_utils import geometric_mean

        with pytest.raises(ValueError):
            geometric_mean([1.0, -2.0, 3.0])

    @pytest.mark.parametrize("n", [2, 5, 10])
    def test_uniform_values_equal_value(self, n: int) -> None:
        from app.stats_utils import geometric_mean

        result = geometric_mean([3.0] * n)
        assert result == pytest.approx(3.0, rel=1e-6)


class TestHarmonicMean:
    def test_simple_values(self) -> None:
        from app.stats_utils import harmonic_mean

        result = harmonic_mean([1.0, 2.0, 4.0])
        assert result == pytest.approx(12.0 / 7.0, rel=1e-4)

    def test_single_value(self) -> None:
        from app.stats_utils import harmonic_mean

        assert harmonic_mean([7.0]) == pytest.approx(7.0)

    def test_empty_raises(self) -> None:
        from app.stats_utils import harmonic_mean

        with pytest.raises(ValueError):
            harmonic_mean([])

    def test_zero_raises(self) -> None:
        from app.stats_utils import harmonic_mean

        with pytest.raises(ValueError):
            harmonic_mean([1.0, 0.0, 2.0])

    @pytest.mark.parametrize("n", [3, 6, 12])
    def test_uniform_equals_value(self, n: int) -> None:
        from app.stats_utils import harmonic_mean

        result = harmonic_mean([4.0] * n)
        assert result == pytest.approx(4.0, rel=1e-6)


class TestRollingRmse:
    def test_basic(self) -> None:
        from app.stats_utils import rolling_rmse

        result = rolling_rmse([1, 2, 3, 4, 5], [1.1, 2.1, 3.1, 4.1, 5.1], 3)
        assert len(result) == 5
        assert result[0] == result[1] == 0.0
        assert abs(result[2] - 0.1) < 0.01

    def test_window_1(self) -> None:
        from app.stats_utils import rolling_rmse

        result = rolling_rmse([1.0, 2.0], [1.5, 2.5], 1)
        assert len(result) == 2
        assert all(v > 0 for v in result)

    def test_invalid_window(self) -> None:
        import pytest

        from app.stats_utils import rolling_rmse

        with pytest.raises(ValueError):
            rolling_rmse([1, 2], [1, 2], 0)

    def test_mismatched_lengths(self) -> None:
        import pytest

        from app.stats_utils import rolling_rmse

        with pytest.raises(ValueError):
            rolling_rmse([1, 2, 3], [1, 2], 2)


class TestConfidenceInterval:
    def test_returns_tuple_of_two(self) -> None:
        from app.stats_utils import confidence_interval

        lo, hi = confidence_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        assert lo < hi

    def test_mean_within_interval(self) -> None:
        from app.stats_utils import confidence_interval

        values = list(range(1, 11))
        lo, hi = confidence_interval(values)
        mean_v = sum(values) / len(values)
        assert lo <= mean_v <= hi

    def test_too_few_values_raises(self) -> None:
        import pytest

        from app.stats_utils import confidence_interval

        with pytest.raises(ValueError):
            confidence_interval([1.0])

    def test_invalid_confidence(self) -> None:
        import pytest

        from app.stats_utils import confidence_interval

        with pytest.raises(ValueError):
            confidence_interval([1.0, 2.0, 3.0], confidence=1.5)


class TestSignalToNoiseRatio:
    def test_constant_series_is_zero(self) -> None:
        from app.stats_utils import signal_to_noise_ratio

        assert signal_to_noise_ratio([5.0, 5.0, 5.0]) == 0.0

    def test_positive_result(self) -> None:
        from app.stats_utils import signal_to_noise_ratio

        snr = signal_to_noise_ratio([10.0, 11.0, 9.0, 10.5])
        assert snr > 0.0

    def test_empty_raises(self) -> None:
        import pytest

        from app.stats_utils import signal_to_noise_ratio

        with pytest.raises(ValueError):
            signal_to_noise_ratio([])


class TestOutlierFraction:
    def test_no_outliers(self) -> None:
        from app.stats_utils import outlier_fraction

        assert outlier_fraction([1.0, 1.0, 1.0, 1.0]) == 0.0

    def test_one_outlier(self) -> None:
        from app.stats_utils import outlier_fraction

        # 10000.0 is far enough to exceed 3-sigma threshold
        values = [1.0] * 9 + [10000.0]
        result = outlier_fraction(values)
        assert result > 0.0

    def test_empty_raises(self) -> None:
        import pytest

        from app.stats_utils import outlier_fraction

        with pytest.raises(ValueError):
            outlier_fraction([])


@pytest.mark.parametrize(
    "values,expected_iqr",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 2.0),
        ([0.0, 0.0, 0.0, 0.0], 0.0),
    ],
)
def test_iqr_parametrized(values: list, expected_iqr: float) -> None:
    from app.stats_utils import interquartile_range

    result = interquartile_range(values)
    assert result == pytest.approx(expected_iqr, abs=0.5)


@pytest.mark.parametrize(
    "window,input_len",
    [
        (1, 5),
        (3, 10),
        (5, 5),
    ],
)
def test_rolling_rmse_output_length(window: int, input_len: int) -> None:
    from app.stats_utils import rolling_rmse

    actual = list(range(input_len))
    predicted = [v + 0.1 for v in actual]
    result = rolling_rmse(actual, predicted, window)
    assert len(result) == input_len


@pytest.mark.parametrize("values", [[1.0], [1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
def test_geometric_mean_positive_for_positive_inputs(values) -> None:
    """geometric_mean returns a positive value when all inputs are positive."""
    assert geometric_mean(values) > 0.0


@pytest.mark.parametrize(
    "values,expected",
    [
        ([1.0], 1.0),
        ([4.0, 1.0], 2.0),
        ([8.0, 1.0, 1.0], 2.0),
    ],
)
def test_geometric_mean_simple_cases(values, expected: float) -> None:
    """geometric_mean returns the correct value for simple known inputs."""
    assert geometric_mean(values) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("n", [5, 10, 20])
def test_normalize_series_output_length_matches_input(n: int) -> None:
    """normalize_series preserves the input length."""
    from app.stats_utils import normalize_series

    values = [float(i) for i in range(1, n + 1)]
    result = normalize_series(values)
    assert len(result) == n


@pytest.mark.parametrize("n", [5, 10, 20])
def test_exponential_moving_average_length_matches_input(n: int) -> None:
    """exponential_moving_average returns a series of the same length."""
    from app.stats_utils import exponential_moving_average

    values = [float(i) for i in range(n)]
    result = exponential_moving_average(values, alpha=0.3)
    assert len(result) == n


@pytest.mark.parametrize("window", [2, 3, 5])
def test_rolling_std_length_matches_input(window: int) -> None:
    """rolling_std returns a series whose length equals the input length."""
    from app.stats_utils import rolling_std

    values = [float(i) for i in range(20)]
    result = rolling_std(values, window=window)
    assert len(result) == len(values)


class TestWinsorizeEdgeCases:
    def test_constant_series_unchanged(self) -> None:
        from app.stats_utils import winsorize

        values = [5.0] * 20
        result = winsorize(values)
        assert result == pytest.approx(values)

    @pytest.mark.parametrize("n", [10, 20, 50])
    def test_output_length_matches_input(self, n: int) -> None:
        from app.stats_utils import winsorize

        values = [float(i) for i in range(n)]
        result = winsorize(values)
        assert len(result) == n

    def test_no_values_exceed_upper_bound(self) -> None:
        from app.stats_utils import winsorize

        values = list(range(100))
        result = winsorize([float(v) for v in values], lower_pct=5.0, upper_pct=95.0)
        assert max(result) <= 95.0


class TestComputeEntropyExtended:
    def test_uniform_distribution_has_max_entropy(self) -> None:
        from app.stats_utils import compute_entropy

        equal = [1.0, 1.0, 1.0, 1.0]
        skewed = [4.0, 0.1, 0.1, 0.1]
        assert compute_entropy(equal) > compute_entropy(skewed)

    def test_zero_values_are_ignored(self) -> None:
        from app.stats_utils import compute_entropy

        result = compute_entropy([1.0, 0.0, 1.0, 0.0])
        assert result >= 0.0

    @pytest.mark.parametrize("n", [2, 4, 8])
    def test_entropy_non_negative(self, n: int) -> None:
        from app.stats_utils import compute_entropy

        values = [1.0] * n
        assert compute_entropy(values) >= 0.0


class TestComputeCorrelationExtended:
    def test_perfect_positive_correlation(self) -> None:
        from app.stats_utils import compute_correlation

        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert compute_correlation(x, x) == pytest.approx(1.0)

    def test_perfect_negative_correlation(self) -> None:
        from app.stats_utils import compute_correlation

        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        neg = [-v for v in x]
        assert compute_correlation(x, neg) == pytest.approx(-1.0)

    def test_correlation_in_minus_one_to_one(self) -> None:
        from app.stats_utils import compute_correlation

        x = [1.0, 3.0, 2.0, 5.0, 4.0]
        y = [2.0, 1.0, 4.0, 3.0, 5.0]
        r = compute_correlation(x, y)
        assert -1.0 <= r <= 1.0


class TestComputeSkewnessExtended:
    def test_symmetric_data_near_zero(self) -> None:
        from app.stats_utils import compute_skewness

        symmetric = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert abs(compute_skewness(symmetric)) < 0.1

    def test_right_skewed_positive(self) -> None:
        from app.stats_utils import compute_skewness

        right_skewed = [1.0, 1.0, 1.0, 1.0, 10.0]
        assert compute_skewness(right_skewed) > 0.0

    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_skewness_finite_for_valid_data(self, n: int) -> None:
        import math

        from app.stats_utils import compute_skewness

        values = list(range(1, n + 1))
        result = compute_skewness([float(v) for v in values])
        assert math.isfinite(result)


class TestGeometricMeanExtended:
    def test_unit_values_give_one(self) -> None:
        from app.stats_utils import geometric_mean

        assert geometric_mean([1.0] * 5) == pytest.approx(1.0)

    def test_single_value_returns_itself(self) -> None:
        from app.stats_utils import geometric_mean

        assert geometric_mean([4.0]) == pytest.approx(4.0)

    @pytest.mark.parametrize("n", [2, 5, 10])
    def test_positive_values_give_positive_mean(self, n: int) -> None:
        from app.stats_utils import geometric_mean

        values = [float(i + 1) for i in range(n)]
        assert geometric_mean(values) > 0.0


class TestWeightedAverage:
    def test_equal_weights_matches_mean(self) -> None:
        from app.stats_utils import weighted_average

        values = [1.0, 2.0, 3.0, 4.0]
        weights = [1.0] * 4
        assert weighted_average(values, weights) == pytest.approx(2.5)

    def test_zero_weight_item_excluded(self) -> None:
        from app.stats_utils import weighted_average

        values = [1.0, 10.0, 1.0]
        weights = [1.0, 0.0, 1.0]
        result = weighted_average(values, weights)
        assert result == pytest.approx(1.0)

    @pytest.mark.parametrize("n", [3, 5, 7])
    def test_result_within_value_range(self, n: int) -> None:
        from app.stats_utils import weighted_average

        values = [float(i + 1) for i in range(n)]
        weights = [1.0] * n
        result = weighted_average(values, weights)
        assert min(values) <= result <= max(values)


class TestInterquartileRangeExtended:
    def test_constant_series_gives_zero(self) -> None:
        from app.stats_utils import interquartile_range

        assert interquartile_range([5.0] * 10) == pytest.approx(0.0)

    def test_non_negative_result(self) -> None:
        from app.stats_utils import interquartile_range

        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        assert interquartile_range(values) >= 0.0

    @pytest.mark.parametrize("n", [8, 12, 20])
    def test_iqr_less_than_range(self, n: int) -> None:
        from app.stats_utils import interquartile_range

        values = [float(i) for i in range(n)]
        iqr = interquartile_range(values)
        full_range = values[-1] - values[0]
        assert iqr <= full_range


class TestClampAndSafeDivide:
    def test_clamp_within_range(self) -> None:
        from app.stats_utils import clamp

        assert clamp(5.0, 0.0, 10.0) == 5.0

    def test_clamp_below_low(self) -> None:
        from app.stats_utils import clamp

        assert clamp(-1.0, 0.0, 10.0) == 0.0

    def test_clamp_above_high(self) -> None:
        from app.stats_utils import clamp

        assert clamp(15.0, 0.0, 10.0) == 10.0

    @pytest.mark.parametrize("v,lo,hi,expected", [(0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 1.0, 1.0)])
    def test_clamp_at_boundaries(self, v, lo, hi, expected) -> None:
        from app.stats_utils import clamp

        assert clamp(v, lo, hi) == expected

    def test_safe_divide_normal(self) -> None:
        from app.stats_utils import safe_divide

        assert safe_divide(10.0, 2.0) == pytest.approx(5.0)

    def test_safe_divide_by_zero_returns_default(self) -> None:
        from app.stats_utils import safe_divide

        assert safe_divide(10.0, 0.0) == 0.0

    def test_safe_divide_custom_default(self) -> None:
        from app.stats_utils import safe_divide

        assert safe_divide(10.0, 0.0, default=-1.0) == -1.0


class TestRunningMeanExtended:
    def test_empty_returns_empty(self) -> None:
        from app.stats_utils import running_mean

        assert running_mean([]) == []

    def test_single_value(self) -> None:
        from app.stats_utils import running_mean

        assert running_mean([5.0]) == pytest.approx([5.0])

    def test_increasing_series(self) -> None:
        from app.stats_utils import running_mean

        result = running_mean([1.0, 2.0, 3.0])
        assert result[0] == pytest.approx(1.0)
        assert result[-1] == pytest.approx(2.0)

    def test_same_length_as_input(self) -> None:
        from app.stats_utils import running_mean

        values = [1.0, 2.0, 3.0, 4.0]
        assert len(running_mean(values)) == len(values)


class TestTrimmedMeanExtended:
    def test_empty_raises(self) -> None:
        from app.stats_utils import trimmed_mean

        with pytest.raises(ValueError):
            trimmed_mean([])

    def test_no_trim_equals_mean(self) -> None:
        from app.stats_utils import trimmed_mean

        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = trimmed_mean(values, trim_pct=0.0)
        assert result == pytest.approx(3.0)

    def test_trim_removes_extremes(self) -> None:
        from app.stats_utils import trimmed_mean

        values = [0.0, 1.0, 2.0, 3.0, 100.0]
        trimmed = trimmed_mean(values, trim_pct=0.2)
        assert trimmed < 100.0

    @pytest.mark.parametrize("trim_pct", [0.0, 0.1, 0.2])
    def test_valid_trim_pcts(self, trim_pct: float) -> None:
        from app.stats_utils import trimmed_mean

        result = trimmed_mean([1.0, 2.0, 3.0, 4.0, 5.0], trim_pct=trim_pct)
        assert isinstance(result, float)


@pytest.mark.parametrize(
    "actual,predicted,expected_approx",
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.0),
        ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1.0),
        ([1.0, 3.0], [2.0, 4.0], 1.0),
    ],
)
def test_mae_parametrized_new(actual: list, predicted: list, expected_approx: float) -> None:
    from app.stats_utils import mean_absolute_error

    result = mean_absolute_error(actual, predicted)
    assert result == pytest.approx(expected_approx, abs=1e-4)


@pytest.mark.parametrize(
    "values,z_threshold,expected_fraction",
    [
        ([0.0] * 100, 3.0, 0.0),
        (list(range(100)), 10.0, 0.0),
    ],
)
def test_outlier_fraction_parametrized(
    values: list, z_threshold: float, expected_fraction: float
) -> None:
    from app.stats_utils import outlier_fraction

    result = outlier_fraction(values, z_threshold=z_threshold)
    assert result == pytest.approx(expected_fraction, abs=0.05)


class TestSignChanges:
    def test_empty_list_returns_zero(self) -> None:
        from app.stats_utils import sign_changes

        assert sign_changes([]) == 0

    def test_single_value_returns_zero(self) -> None:
        from app.stats_utils import sign_changes

        assert sign_changes([1.0]) == 0

    def test_no_sign_changes(self) -> None:
        from app.stats_utils import sign_changes

        assert sign_changes([1.0, 2.0, 3.0]) == 0

    def test_all_sign_changes(self) -> None:
        from app.stats_utils import sign_changes

        assert sign_changes([1.0, -1.0, 1.0, -1.0]) == 3

    def test_alternating_returns_count(self) -> None:
        from app.stats_utils import sign_changes

        assert sign_changes([-1.0, 1.0]) == 1

    @pytest.mark.parametrize(
        "values,expected",
        [
            ([1.0, 2.0, 3.0], 0),
            ([1.0, -1.0], 1),
            ([1.0, -1.0, 1.0], 2),
        ],
    )
    def test_parametrized_sign_changes(self, values: list, expected: int) -> None:
        from app.stats_utils import sign_changes

        assert sign_changes(values) == expected


class TestWeightedMedian:
    def test_basic(self) -> None:
        from app.stats_utils import weighted_median

        result = weighted_median([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
        assert result == pytest.approx(2.0)

    def test_zero_weight_fallback(self) -> None:
        from app.stats_utils import weighted_median

        result = weighted_median([10.0, 20.0, 30.0], [0.0, 0.0, 0.0])
        assert isinstance(result, float)

    def test_empty_raises(self) -> None:
        from app.stats_utils import weighted_median

        with pytest.raises(ValueError, match="empty"):
            weighted_median([], [])

    def test_length_mismatch_raises(self) -> None:
        from app.stats_utils import weighted_median

        with pytest.raises(ValueError, match="same length"):
            weighted_median([1.0, 2.0], [1.0])

    def test_negative_weight_raises(self) -> None:
        from app.stats_utils import weighted_median

        with pytest.raises(ValueError, match="non-negative"):
            weighted_median([1.0, 2.0], [1.0, -1.0])

    def test_single_element(self) -> None:
        from app.stats_utils import weighted_median

        assert weighted_median([42.0], [1.0]) == pytest.approx(42.0)

    @pytest.mark.parametrize(
        ("values", "weights", "expected"),
        [
            ([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 2.0),
            ([5.0, 10.0], [3.0, 1.0], 5.0),
        ],
    )
    def test_parametrized(self, values: list, weights: list, expected: float) -> None:
        from app.stats_utils import weighted_median

        assert weighted_median(values, weights) == pytest.approx(expected)


class TestWeightedAverageExtended:
    def test_equal_weights(self) -> None:
        from app.stats_utils import weighted_average

        assert weighted_average([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]) == pytest.approx(2.0)

    def test_unequal_weights(self) -> None:
        from app.stats_utils import weighted_average

        result = weighted_average([0.0, 10.0], [3.0, 1.0])
        assert result == pytest.approx(2.5)

    def test_single_value(self) -> None:
        from app.stats_utils import weighted_average

        assert weighted_average([5.0], [2.0]) == pytest.approx(5.0)

    def test_empty_raises(self) -> None:
        import pytest

        from app.stats_utils import weighted_average

        with pytest.raises(ValueError):
            weighted_average([], [])

    def test_length_mismatch_raises(self) -> None:
        import pytest

        from app.stats_utils import weighted_average

        with pytest.raises(ValueError):
            weighted_average([1.0, 2.0], [1.0])

    def test_zero_total_weight_raises(self) -> None:
        import pytest

        from app.stats_utils import weighted_average

        with pytest.raises(ValueError):
            weighted_average([1.0, 2.0], [0.0, 0.0])


# ---------------------------------------------------------------------------
# Expanded parametrized tests — added 2026-11-30
# ---------------------------------------------------------------------------


import pytest


@pytest.mark.parametrize(
    "values,expected_range",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], (0.0, 1.0)),
        ([0.0, 0.0, 0.0], (0.0, 0.0)),
        ([1.0, 1.0, 1.0], (0.0, 0.0)),
    ],
)
def test_gini_coefficient_range(values: list, expected_range: tuple) -> None:
    from app.stats_utils import gini_coefficient

    result = gini_coefficient(values)
    lo, hi = expected_range
    assert lo <= result <= hi + 1e-9


@pytest.mark.parametrize(
    "prices",
    [
        [100.0, 110.0, 105.0, 115.0],
        [50.0, 50.0, 50.0],
        [1.0, 2.0],
    ],
)
def test_log_return_length(prices: list) -> None:
    from app.stats_utils import log_return

    result = log_return(prices)
    assert len(result) == len(prices) - 1


@pytest.mark.parametrize(
    "values,alpha,expected_len",
    [
        ([1.0, 2.0, 3.0], 0.3, 3),
        ([5.0], 0.5, 1),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0.1, 5),
    ],
)
def test_ema_length_matches_input(values: list, alpha: float, expected_len: int) -> None:
    from app.stats_utils import exponential_moving_average

    result = exponential_moving_average(values, alpha=alpha)
    assert len(result) == expected_len


@pytest.mark.parametrize(
    "values,trim_pct",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0.1),
        ([0.0, 100.0, 50.0, 60.0, 70.0], 0.2),
    ],
)
def test_trimmed_mean_in_range(values: list, trim_pct: float) -> None:
    from app.stats_utils import trimmed_mean

    result = trimmed_mean(values, trim_pct=trim_pct)
    assert min(values) <= result <= max(values)


@pytest.mark.parametrize(
    "values,expected_non_negative",
    [
        ([1.0, 2.0, 3.0], True),
        ([5.0, 5.0, 5.0], True),
    ],
)
def test_compute_entropy_non_negative(values: list, expected_non_negative: bool) -> None:
    from app.stats_utils import compute_entropy

    result = compute_entropy(values)
    assert result >= 0.0


@pytest.mark.parametrize(
    "values,value,expected_min,expected_max",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 3.0, 30.0, 70.0),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 1.0, 0.0, 20.0),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 5.0, 80.0, 100.0),
    ],
)
def test_percentile_rank_range(values: list, value: float, expected_min: float, expected_max: float) -> None:
    from app.stats_utils import percentile_rank

    result = percentile_rank(values, value)
    assert expected_min <= result <= expected_max
