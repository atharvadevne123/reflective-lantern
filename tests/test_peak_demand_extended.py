"""Extended tests for app.peak_demand – demand_diversity_factor, demand_response_savings, ratchet_demand."""

from __future__ import annotations

import pytest

from app.peak_demand import (
    demand_diversity_factor,
    demand_response_savings,
    ratchet_demand,
)


class TestDemandDiversityFactor:
    def test_fully_coincident_returns_one(self) -> None:
        assert demand_diversity_factor([50.0, 50.0], 100.0) == pytest.approx(1.0)

    def test_non_coincident_above_one(self) -> None:
        result = demand_diversity_factor([100.0, 100.0], 150.0)
        assert result > 1.0

    def test_single_load_returns_one(self) -> None:
        assert demand_diversity_factor([75.0], 75.0) == pytest.approx(1.0)

    def test_zero_coincident_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_diversity_factor([100.0, 50.0], 0.0)

    def test_empty_list_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_diversity_factor([], 100.0)

    def test_negative_coincident_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_diversity_factor([100.0], -10.0)

    @pytest.mark.parametrize(
        "peaks,coincident,expected",
        [
            ([100.0, 80.0, 60.0], 200.0, 240.0 / 200.0),
            ([50.0, 50.0, 50.0], 100.0, 150.0 / 100.0),
            ([200.0], 200.0, 1.0),
        ],
    )
    def test_parametrized(self, peaks: list[float], coincident: float, expected: float) -> None:
        assert demand_diversity_factor(peaks, coincident) == pytest.approx(expected, rel=1e-5)


class TestDemandResponseSavings:
    def test_zero_curtailment(self) -> None:
        assert demand_response_savings(100.0, 100.0, rate_per_kw=10.0) == pytest.approx(0.0)

    def test_full_curtailment(self) -> None:
        assert demand_response_savings(100.0, 0.0, rate_per_kw=10.0) == pytest.approx(1000.0)

    def test_partial_curtailment(self) -> None:
        assert demand_response_savings(100.0, 60.0, rate_per_kw=15.0) == pytest.approx(600.0)

    def test_curtailed_above_original_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_response_savings(50.0, 60.0)

    def test_negative_peak_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_response_savings(-10.0, 0.0)

    @pytest.mark.parametrize("rate", [5.0, 10.0, 20.0])
    def test_various_rates(self, rate: float) -> None:
        savings = demand_response_savings(80.0, 50.0, rate_per_kw=rate)
        assert savings == pytest.approx(30.0 * rate)


class TestRatchetDemand:
    def test_current_month_is_highest(self) -> None:
        # current=200, historical max (prev 12)=150 → ratchet=0.85*150=127.5 < 200
        result = ratchet_demand([100.0, 150.0, 200.0])
        assert result == pytest.approx(200.0)

    def test_ratchet_kicks_in(self) -> None:
        # current=100, historical max=200 → ratchet=0.85*200=170 > 100 → billed=170
        result = ratchet_demand([200.0, 150.0, 100.0])
        assert result == pytest.approx(0.85 * 200.0)

    def test_empty_list_raises(self) -> None:
        with pytest.raises(ValueError):
            ratchet_demand([])

    def test_negative_peak_raises(self) -> None:
        with pytest.raises(ValueError):
            ratchet_demand([100.0, -10.0, 80.0])

    def test_single_month(self) -> None:
        result = ratchet_demand([150.0])
        assert result == pytest.approx(150.0)
