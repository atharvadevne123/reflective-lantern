"""Extended tests for stats_utils module."""
import pytest

from app.stats_utils import (
    coefficient_of_variation,
    geometric_mean,
    gini_coefficient,
    mape,
    r_squared,
)


class TestCoefficientOfVariation:
    def test_uniform_series(self):
        assert coefficient_of_variation([10.0, 10.0, 10.0]) == pytest.approx(0.0)

    def test_nonzero_cv(self):
        result = coefficient_of_variation([10.0, 20.0, 30.0])
        assert result > 0.0

    def test_single_element_raises(self):
        with pytest.raises(ValueError):
            coefficient_of_variation([5.0])


class TestGeometricMean:
    def test_powers_of_two(self):
        assert geometric_mean([1.0, 4.0, 16.0]) == pytest.approx(4.0)

    def test_all_ones(self):
        assert geometric_mean([1.0, 1.0, 1.0]) == pytest.approx(1.0)

    def test_two_values(self):
        assert geometric_mean([2.0, 8.0]) == pytest.approx(4.0)


class TestGiniCoefficient:
    def test_perfect_equality(self):
        assert gini_coefficient([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0)

    def test_high_inequality(self):
        result = gini_coefficient([0.0, 0.0, 0.0, 100.0])
        assert result > 0.5

    def test_between_zero_and_one(self):
        result = gini_coefficient([1.0, 2.0, 3.0, 10.0])
        assert 0.0 <= result <= 1.0


class TestMape:
    def test_perfect_forecast(self):
        assert mape([10.0, 20.0], [10.0, 20.0]) == pytest.approx(0.0)

    def test_ten_percent_error(self):
        assert mape([10.0, 20.0], [11.0, 18.0]) == pytest.approx(10.0, rel=1e-3)

    def test_symmetric_errors(self):
        actual = [100.0, 100.0]
        predicted = [110.0, 90.0]
        assert mape(actual, predicted) == pytest.approx(10.0, rel=1e-3)


class TestRSquared:
    def test_perfect_fit(self):
        assert r_squared([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)

    def test_partial_fit(self):
        result = r_squared([1, 2, 3, 4, 5], [2, 2, 3, 4, 4])
        assert 0.0 < result < 1.0

    def test_constant_actual(self):
        result = r_squared([5.0, 5.0, 5.0], [4.0, 5.0, 6.0])
        assert result <= 0.0
