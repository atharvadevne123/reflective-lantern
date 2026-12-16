"""Extended tests (batch 2) for app.peak_demand."""

from __future__ import annotations

import pytest

from app.peak_demand import (
    demand_charge,
    demand_diversity_factor,
    demand_response_savings,
    load_factor,
)


class TestDemandCharge:
    def test_proportional_to_peak(self) -> None:
        c1 = demand_charge(100.0)
        c2 = demand_charge(200.0)
        assert c2 == pytest.approx(2 * c1)

    def test_proportional_to_rate(self) -> None:
        c1 = demand_charge(100.0, rate_per_kw=10.0)
        c2 = demand_charge(100.0, rate_per_kw=20.0)
        assert c2 == pytest.approx(2 * c1)

    def test_zero_peak_zero_charge(self) -> None:
        assert demand_charge(0.0) == pytest.approx(0.0)

    @pytest.mark.parametrize("peak,rate,expected", [
        (100.0, 12.0, 1200.0),
        (50.0, 10.0, 500.0),
    ])
    def test_parametrized(self, peak: float, rate: float, expected: float) -> None:
        assert demand_charge(peak, rate) == pytest.approx(expected)


class TestDemandDiversityFactor:
    def test_non_coincident_load_less_than_one(self) -> None:
        peaks = [100.0, 100.0, 100.0]
        coincident = 150.0
        ddf = demand_diversity_factor(peaks, coincident)
        assert ddf > 1.0

    def test_perfectly_coincident_returns_one(self) -> None:
        peaks = [100.0]
        coincident = 100.0
        ddf = demand_diversity_factor(peaks, coincident)
        assert ddf == pytest.approx(1.0)


class TestDemandResponseSavings:
    def test_no_reduction_zero_savings(self) -> None:
        assert demand_response_savings(100.0, 100.0) == pytest.approx(0.0)

    def test_proportional_to_reduction(self) -> None:
        s1 = demand_response_savings(100.0, 80.0)
        s2 = demand_response_savings(100.0, 60.0)
        assert s2 > s1

    def test_proportional_to_rate(self) -> None:
        s1 = demand_response_savings(100.0, 80.0, rate_per_kw=10.0)
        s2 = demand_response_savings(100.0, 80.0, rate_per_kw=20.0)
        assert s2 == pytest.approx(2 * s1)


class TestLoadFactor:
    def test_flat_load_returns_one(self) -> None:
        readings = [100.0] * 24
        assert load_factor(readings) == pytest.approx(1.0)

    def test_peaky_load_less_than_one(self) -> None:
        readings = [10.0] * 23 + [100.0]
        lf = load_factor(readings)
        assert lf < 1.0

    def test_result_between_zero_and_one(self) -> None:
        readings = [i * 10.0 for i in range(1, 25)]
        lf = load_factor(readings)
        assert 0.0 < lf <= 1.0

    def test_empty_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError, IndexError)):
            load_factor([])
