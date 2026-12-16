"""Extended tests (batch 2) for app.trend_analysis."""
import pytest

from app.trend_analysis import (
    compound_annual_growth_rate,
    cumulative_growth,
    linear_trend,
    percentage_change,
    rolling_mean,
)


class TestLinearTrend:
    def test_flat_series_zero_slope(self) -> None:
        result = linear_trend([10.0] * 10)
        assert result.slope == pytest.approx(0.0, abs=1e-6)

    def test_increasing_series_positive_slope(self) -> None:
        result = linear_trend([float(i) for i in range(10)])
        assert result.slope > 0.0

    def test_decreasing_series_negative_slope(self) -> None:
        result = linear_trend([float(10 - i) for i in range(10)])
        assert result.slope < 0.0

    def test_has_direction_label(self) -> None:
        result = linear_trend([1.0, 2.0, 3.0, 4.0])
        assert isinstance(result.direction, str)


class TestCompoundAnnualGrowthRate:
    def test_no_growth_zero_cagr(self) -> None:
        assert compound_annual_growth_rate(100.0, 100.0, 5.0) == pytest.approx(0.0)

    def test_doubling_in_one_year(self) -> None:
        assert compound_annual_growth_rate(100.0, 200.0, 1.0) == pytest.approx(1.0)

    def test_proportional_direction(self) -> None:
        # Decline → negative CAGR
        result = compound_annual_growth_rate(200.0, 100.0, 5.0)
        assert result < 0.0


class TestPercentageChange:
    def test_no_change_zero(self) -> None:
        assert percentage_change(100.0, 100.0) == pytest.approx(0.0)

    def test_double_100_pct(self) -> None:
        assert percentage_change(100.0, 200.0) == pytest.approx(100.0)

    def test_halving_minus_50(self) -> None:
        assert percentage_change(200.0, 100.0) == pytest.approx(-50.0)

    def test_zero_old_zero(self) -> None:
        assert percentage_change(0.0, 100.0) == pytest.approx(0.0)


class TestRollingMean:
    def test_flat_series_unchanged(self) -> None:
        result = rolling_mean([10.0] * 10, window=3)
        assert all(v == pytest.approx(10.0) for v in result)

    def test_length_preserved(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = rolling_mean(values, window=3)
        assert len(result) == len(values)


class TestCumulativeGrowth:
    def test_flat_series_all_zeros(self) -> None:
        result = cumulative_growth([10.0] * 5)
        assert all(v == pytest.approx(0.0) for v in result)

    def test_first_element_zero(self) -> None:
        result = cumulative_growth([10.0, 20.0, 30.0])
        assert result[0] == pytest.approx(0.0)

    def test_doubles_gives_one(self) -> None:
        result = cumulative_growth([10.0, 20.0])
        assert result[1] == pytest.approx(1.0)
