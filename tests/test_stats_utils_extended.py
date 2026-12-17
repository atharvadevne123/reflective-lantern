"""Extended tests for app.stats_utils."""
from __future__ import annotations

import pytest

from app.stats_utils import (
    correlation_coefficient,
    mean,
    median,
    outlier_fraction,
    percentile,
    population_variance,
    sample_std,
    sign_changes,
    signal_to_noise_ratio,
    std_dev,
    variance,
    z_scores,
)


class TestMean:
    def test_basic(self):
        assert mean([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(3.0)

    def test_single_element(self):
        assert mean([7.0]) == pytest.approx(7.0)

    def test_negative_values(self):
        assert mean([-2.0, 0.0, 2.0]) == pytest.approx(0.0)

    def test_floats(self):
        assert mean([0.1, 0.2, 0.3]) == pytest.approx(0.2, rel=1e-6)


class TestVariance:
    def test_population(self):
        assert variance([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) == pytest.approx(4.0)

    def test_constant_series(self):
        assert variance([5.0, 5.0, 5.0]) == pytest.approx(0.0)

    def test_sample_ddof1(self):
        result = variance([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], ddof=1)
        assert result == pytest.approx(32.0 / 7.0, rel=1e-5)


class TestStdDev:
    def test_population(self):
        assert std_dev([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) == pytest.approx(2.0)

    def test_constant_series(self):
        assert std_dev([3.0, 3.0, 3.0]) == pytest.approx(0.0)


class TestMedian:
    def test_odd_count(self):
        assert median([3.0, 1.0, 4.0, 1.0, 5.0]) == pytest.approx(3.0)

    def test_even_count(self):
        assert median([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)

    def test_single(self):
        assert median([42.0]) == pytest.approx(42.0)


class TestPercentile:
    def test_p50_is_median(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert percentile(vals, 50) == pytest.approx(median(vals))

    def test_p0_is_min(self):
        vals = [5.0, 1.0, 3.0]
        assert percentile(vals, 0) == pytest.approx(1.0)

    def test_p100_is_max(self):
        vals = [5.0, 1.0, 3.0]
        assert percentile(vals, 100) == pytest.approx(5.0)


class TestZScores:
    def test_zero_mean_unit_std(self):
        vals = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        zs = z_scores(vals)
        assert pytest.approx(sum(zs), abs=1e-10) == 0.0

    def test_constant_series_raises_or_zeros(self):
        try:
            zs = z_scores([5.0, 5.0, 5.0])
            assert all(z == 0.0 for z in zs)
        except (ValueError, ZeroDivisionError):
            pass


class TestPopulationVariance:
    def test_basic(self):
        assert population_variance([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) == pytest.approx(4.0)


class TestSampleStd:
    def test_two_elements(self):
        result = sample_std([0.0, 2.0])
        assert result == pytest.approx(2.0 ** 0.5, rel=1e-6)


class TestCorrelationCoefficient:
    def test_perfect_positive(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        assert correlation_coefficient(x, y) == pytest.approx(1.0)

    def test_perfect_negative(self):
        x = [1.0, 2.0, 3.0]
        y = [3.0, 2.0, 1.0]
        assert correlation_coefficient(x, y) == pytest.approx(-1.0)

    def test_low_correlation(self):
        x = [1.0, 2.0, 3.0, 4.0]
        y = [4.0, 3.0, 4.0, 3.0]
        r = correlation_coefficient(x, y)
        assert abs(r) < 0.6


class TestSignalToNoiseRatio:
    def test_pure_signal_zero_noise(self):
        result = signal_to_noise_ratio([5.0, 5.0, 5.0])
        assert result == pytest.approx(0.0)

    def test_noisy_signal(self):
        vals = [0.0, 10.0, 0.0, 10.0]
        result = signal_to_noise_ratio(vals)
        assert result >= 0.0


class TestOutlierFraction:
    def test_no_outliers(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert outlier_fraction(vals) == pytest.approx(0.0)

    def test_obvious_outlier(self):
        vals = [1.0] * 50 + [1000.0]
        frac = outlier_fraction(vals)
        assert 0 < frac <= 1.0 / 51.0 + 0.01


class TestSignChanges:
    def test_alternating(self):
        assert sign_changes([1.0, -1.0, 1.0, -1.0]) == 3

    def test_no_changes(self):
        assert sign_changes([1.0, 2.0, 3.0]) == 0

    def test_single_change(self):
        assert sign_changes([1.0, 2.0, -1.0]) == 1
