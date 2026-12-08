"""Extended tests for budget_forecast_to_year_end in app.energy_budget."""

from __future__ import annotations

import pytest

from app.energy_budget import budget_forecast_to_year_end


class TestBudgetForecastToYearEnd:
    def test_on_track_at_mid_year(self) -> None:
        result = budget_forecast_to_year_end(6, 50000.0, 100000.0)
        assert result["forecast_annual_kwh"] == pytest.approx(100000.0)
        assert result["variance_pct"] == pytest.approx(0.0)

    def test_over_budget_positive_variance(self) -> None:
        result = budget_forecast_to_year_end(6, 60000.0, 100000.0)
        assert result["forecast_annual_kwh"] == pytest.approx(120000.0)
        assert result["variance_pct"] > 0.0

    def test_under_budget_negative_variance(self) -> None:
        result = budget_forecast_to_year_end(6, 40000.0, 100000.0)
        assert result["forecast_annual_kwh"] == pytest.approx(80000.0)
        assert result["variance_pct"] < 0.0

    def test_remaining_budget_calculated(self) -> None:
        result = budget_forecast_to_year_end(3, 20000.0, 100000.0)
        assert result["remaining_budget_kwh"] == pytest.approx(80000.0)

    def test_zero_months_raises(self) -> None:
        with pytest.raises(ValueError):
            budget_forecast_to_year_end(0, 10000.0, 100000.0)

    def test_thirteen_months_raises(self) -> None:
        with pytest.raises(ValueError):
            budget_forecast_to_year_end(13, 10000.0, 100000.0)

    def test_negative_actual_raises(self) -> None:
        with pytest.raises(ValueError):
            budget_forecast_to_year_end(6, -1.0, 100000.0)

    def test_zero_budget_raises(self) -> None:
        with pytest.raises(ValueError):
            budget_forecast_to_year_end(6, 50000.0, 0.0)

    def test_full_year_no_extrapolation(self) -> None:
        result = budget_forecast_to_year_end(12, 100000.0, 100000.0)
        assert result["forecast_annual_kwh"] == pytest.approx(100000.0)

    @pytest.mark.parametrize(
        "months,actual,budget,expected_forecast",
        [
            (3, 25000.0, 100000.0, 100000.0),
            (4, 40000.0, 100000.0, 120000.0),
            (12, 90000.0, 100000.0, 90000.0),
        ],
    )
    def test_parametrized(
        self, months: int, actual: float, budget: float, expected_forecast: float
    ) -> None:
        result = budget_forecast_to_year_end(months, actual, budget)
        assert result["forecast_annual_kwh"] == pytest.approx(expected_forecast, rel=1e-5)
