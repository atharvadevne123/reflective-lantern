"""Extended tests (batch 2) for app.energy_budget."""
import pytest

from app.energy_budget import budget_forecast_to_year_end, compute_budget_variance


class TestComputeBudgetVariance:
    def test_no_variance_when_equal(self) -> None:
        result = compute_budget_variance([100.0, 100.0], [100.0, 100.0])
        assert result["total_budget_kwh"] == pytest.approx(200.0)
        assert result["total_actual_kwh"] == pytest.approx(200.0)
        assert result["total_variance_kwh"] == pytest.approx(0.0)

    def test_over_budget_positive_variance(self) -> None:
        result = compute_budget_variance([100.0], [150.0])
        assert result["total_actual_kwh"] > result["total_budget_kwh"]

    def test_under_budget(self) -> None:
        result = compute_budget_variance([100.0], [80.0])
        assert result["total_actual_kwh"] < result["total_budget_kwh"]

    def test_period_variances_computed(self) -> None:
        result = compute_budget_variance([100.0, 200.0], [110.0, 190.0])
        assert "periods" in result


class TestBudgetForecastToYearEnd:
    def test_on_budget_no_variance(self) -> None:
        # 6 months elapsed, consumed half of annual budget → on track
        result = budget_forecast_to_year_end(6, 500.0, 1000.0)
        assert result["forecast_annual_kwh"] == pytest.approx(1000.0)

    def test_over_pace_exceeds_budget(self) -> None:
        # Consumed 700 in 6 months → forecast 1400 vs budget 1000
        result = budget_forecast_to_year_end(6, 700.0, 1000.0)
        assert result["forecast_annual_kwh"] > 1000.0

    def test_forecast_proportional_to_actual(self) -> None:
        r1 = budget_forecast_to_year_end(6, 500.0, 1200.0)
        r2 = budget_forecast_to_year_end(6, 1000.0, 1200.0)
        assert r2["forecast_annual_kwh"] == pytest.approx(2 * r1["forecast_annual_kwh"])

    def test_full_year_no_extrapolation(self) -> None:
        result = budget_forecast_to_year_end(12, 1000.0, 1000.0)
        assert result["forecast_annual_kwh"] == pytest.approx(1000.0)
