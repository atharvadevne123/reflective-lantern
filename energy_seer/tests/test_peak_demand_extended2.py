"""Extended tests for energy_seer app/peak_demand.py (batch 2)."""

from __future__ import annotations

import pytest

from app.peak_demand import (
    demand_flexibility_score,
    estimate_peak_shaving_savings,
    find_peak_hours,
)


class TestFindPeakHoursExtended:
    def test_empty_returns_empty_peaks(self) -> None:
        result = find_peak_hours([])
        assert result["peak_hours"] == []
        assert result["peak_values"] == []

    def test_top_n_respected(self) -> None:
        forecasts = list(range(1, 25))
        result = find_peak_hours(forecasts, top_n=3)
        assert len(result["peak_hours"]) == 3

    def test_peaks_sorted_descending(self) -> None:
        forecasts = [5.0, 10.0, 3.0, 8.0, 15.0]
        result = find_peak_hours(forecasts, top_n=3)
        values = result["peak_values"]
        assert values == sorted(values, reverse=True)

    def test_has_all_expected_keys(self) -> None:
        result = find_peak_hours([10.0, 5.0, 8.0])
        for key in ("peak_hours", "peak_values", "avg_kwh", "total_kwh", "peak_to_avg_ratio"):
            assert key in result

    def test_avg_kwh_correct(self) -> None:
        result = find_peak_hours([10.0, 20.0, 30.0])
        assert result["avg_kwh"] == pytest.approx(20.0, rel=1e-3)

    def test_total_kwh_correct(self) -> None:
        result = find_peak_hours([10.0, 20.0, 30.0])
        assert result["total_kwh"] == pytest.approx(60.0, rel=1e-3)

    def test_peak_to_avg_ratio_positive(self) -> None:
        result = find_peak_hours([10.0, 20.0, 30.0], top_n=1)
        assert result["peak_to_avg_ratio"] > 1.0

    def test_top_n_capped_at_len(self) -> None:
        result = find_peak_hours([5.0, 10.0], top_n=10)
        assert len(result["peak_hours"]) == 2

    def test_single_value(self) -> None:
        result = find_peak_hours([42.0], top_n=1)
        assert result["peak_values"][0] == pytest.approx(42.0)

    @pytest.mark.parametrize("n", [1, 2, 5])
    def test_various_top_n(self, n: int) -> None:
        forecasts = [float(i) for i in range(1, 25)]
        result = find_peak_hours(forecasts, top_n=n)
        assert len(result["peak_hours"]) == n


class TestEstimatePeakShavingSavingsExtended:
    def test_has_expected_keys(self) -> None:
        result = estimate_peak_shaving_savings([10.0] * 24)
        for key in ("savings_kwh", "savings_cost", "shave_pct", "peak_threshold_kwh"):
            assert key in result

    def test_flat_forecast_minimal_savings(self) -> None:
        result = estimate_peak_shaving_savings([100.0] * 24)
        assert result["savings_kwh"] == pytest.approx(0.0, abs=0.1)

    def test_savings_non_negative(self) -> None:
        forecasts = [float(i) for i in range(1, 25)]
        result = estimate_peak_shaving_savings(forecasts)
        assert result["savings_kwh"] >= 0.0
        assert result["savings_cost"] >= 0.0

    def test_higher_shave_pct_more_savings(self) -> None:
        forecasts = [float(i) for i in range(1, 25)]
        low = estimate_peak_shaving_savings(forecasts, shave_pct=0.05)
        high = estimate_peak_shaving_savings(forecasts, shave_pct=0.30)
        assert high["savings_kwh"] >= low["savings_kwh"]

    def test_cost_proportional_to_savings_kwh(self) -> None:
        forecasts = [float(i) for i in range(1, 25)]
        result = estimate_peak_shaving_savings(forecasts, cost_per_kwh=0.10)
        assert result["savings_cost"] == pytest.approx(result["savings_kwh"] * 0.10, rel=1e-3)


class TestDemandFlexibilityScoreExtended:
    def test_has_expected_keys(self) -> None:
        result = demand_flexibility_score([50.0] * 24)
        for key in ("flexible_kwh", "peak_kwh", "flexibility_ratio", "shiftable_pct"):
            assert key in result

    def test_ratio_between_zero_and_one(self) -> None:
        result = demand_flexibility_score([float(i) for i in range(24)])
        assert 0.0 <= result["flexibility_ratio"] <= 1.0

    def test_all_flexible_hours_ratio_is_one(self) -> None:
        forecasts = [100.0] * 24
        result = demand_flexibility_score(forecasts, flexible_hours=list(range(24)))
        assert result["flexibility_ratio"] == pytest.approx(1.0, abs=0.01)

    def test_no_flexible_hours_ratio_is_zero(self) -> None:
        forecasts = [100.0] * 24
        result = demand_flexibility_score(forecasts, flexible_hours=[])
        assert result["flexibility_ratio"] == pytest.approx(0.0, abs=0.01)

    def test_custom_flexible_hours(self) -> None:
        forecasts = [0.0] * 24
        forecasts[5] = 100.0
        result = demand_flexibility_score(forecasts, flexible_hours=[5])
        assert result["flexibility_ratio"] == pytest.approx(1.0, abs=0.01)
