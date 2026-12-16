"""Extended tests for rate_calculator module."""
import pytest

from app.rate_calculator import (
    TierRate,
    TouRate,
    compute_demand_charge,
    compute_tiered_cost,
    compute_tou_cost,
)


class TestComputeDemandCharge:
    def test_basic(self):
        assert compute_demand_charge(10.0, 5.0) == pytest.approx(50.0)

    def test_zero_peak(self):
        assert compute_demand_charge(0.0, 5.0) == pytest.approx(0.0)

    def test_zero_rate(self):
        assert compute_demand_charge(10.0, 0.0) == pytest.approx(0.0)

    def test_fractional(self):
        assert compute_demand_charge(2.5, 4.0) == pytest.approx(10.0)


class TestComputeTieredCost:
    def test_single_tier_within(self):
        tiers = [TierRate(limit_kwh=100.0, rate_per_kwh=0.10)]
        assert compute_tiered_cost(50.0, tiers) == pytest.approx(5.0)

    def test_two_tiers_spills(self):
        tiers = [
            TierRate(limit_kwh=100.0, rate_per_kwh=0.10),
            TierRate(limit_kwh=float("inf"), rate_per_kwh=0.20),
        ]
        assert compute_tiered_cost(150.0, tiers) == pytest.approx(100 * 0.10 + 50 * 0.20)

    def test_exact_tier_boundary(self):
        tiers = [
            TierRate(limit_kwh=100.0, rate_per_kwh=0.10),
            TierRate(limit_kwh=float("inf"), rate_per_kwh=0.20),
        ]
        assert compute_tiered_cost(100.0, tiers) == pytest.approx(10.0)

    def test_zero_kwh(self):
        tiers = [TierRate(limit_kwh=100.0, rate_per_kwh=0.10)]
        assert compute_tiered_cost(0.0, tiers) == pytest.approx(0.0)


class TestComputeTouCost:
    def test_all_offpeak(self):
        tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.10, peak_start_hour=9, peak_end_hour=21)
        hourly = [1.0] * 24
        result = compute_tou_cost(hourly, tou)
        assert result["off_peak_cost"] == pytest.approx(12 * 0.10)
        assert result["on_peak_cost"] == pytest.approx(12 * 0.20)

    def test_all_zero_usage(self):
        tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.10)
        hourly = [0.0] * 24
        result = compute_tou_cost(hourly, tou)
        assert result["total_cost"] == pytest.approx(0.0)

    def test_total_equals_sum(self):
        tou = TouRate(on_peak_rate=0.30, off_peak_rate=0.15)
        hourly = [float(i % 3 + 1) for i in range(24)]
        result = compute_tou_cost(hourly, tou)
        assert result["total_cost"] == pytest.approx(result["on_peak_cost"] + result["off_peak_cost"])
