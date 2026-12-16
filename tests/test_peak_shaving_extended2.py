"""Extended tests (batch 2) for app.peak_shaving."""
import pytest

from app.peak_shaving import (
    battery_cycles_per_year,
    demand_charge_reduction,
    net_demand_after_shaving,
    shaving_effectiveness,
)


class TestNetDemandAfterShaving:
    def test_no_peak_above_threshold_unchanged(self) -> None:
        demand = [50.0, 60.0, 70.0]
        result = net_demand_after_shaving(demand, 100.0)
        assert result == pytest.approx([50.0, 60.0, 70.0])

    def test_all_above_threshold_clipped(self) -> None:
        demand = [100.0, 200.0, 150.0]
        result = net_demand_after_shaving(demand, 80.0)
        assert all(v <= 80.0 for v in result)
        assert result == pytest.approx([80.0, 80.0, 80.0])

    def test_mixed_profile(self) -> None:
        demand = [30.0, 90.0, 50.0, 110.0]
        result = net_demand_after_shaving(demand, 70.0)
        assert result[0] == pytest.approx(30.0)
        assert result[1] == pytest.approx(70.0)
        assert result[2] == pytest.approx(50.0)
        assert result[3] == pytest.approx(70.0)

    def test_empty_list_returns_empty(self) -> None:
        result = net_demand_after_shaving([], 100.0)
        assert result == []

    def test_length_preserved(self) -> None:
        demand = [10.0, 20.0, 30.0, 40.0, 50.0]
        result = net_demand_after_shaving(demand, 25.0)
        assert len(result) == 5


class TestDemandChargeReduction:
    def test_zero_reduction_when_equal(self) -> None:
        assert demand_charge_reduction(100.0, 100.0, 10.0) == pytest.approx(0.0)

    def test_proportional_to_rate(self) -> None:
        r1 = demand_charge_reduction(100.0, 80.0, 5.0)
        r2 = demand_charge_reduction(100.0, 80.0, 10.0)
        assert r2 == pytest.approx(2 * r1)

    def test_proportional_to_peak_reduction(self) -> None:
        r1 = demand_charge_reduction(100.0, 80.0, 10.0)
        r2 = demand_charge_reduction(100.0, 60.0, 10.0)
        assert r2 > r1

    def test_known_value(self) -> None:
        # (120 - 100) * 15 = 300
        assert demand_charge_reduction(120.0, 100.0, 15.0) == pytest.approx(300.0)


class TestShavingEffectiveness:
    def test_no_shaving_zero(self) -> None:
        assert shaving_effectiveness(100.0, 100.0) == pytest.approx(0.0)

    def test_full_shaving_one(self) -> None:
        assert shaving_effectiveness(100.0, 0.0) == pytest.approx(1.0)

    def test_half_shaving(self) -> None:
        assert shaving_effectiveness(100.0, 50.0) == pytest.approx(0.5)

    def test_result_bounded(self) -> None:
        result = shaving_effectiveness(80.0, 60.0)
        assert 0.0 <= result <= 1.0


class TestBatteryCyclesPerYear:
    def test_one_cycle_per_day(self) -> None:
        # 10 kWh daily / 10 kWh capacity = 1 cycle/day, 365/year
        result = battery_cycles_per_year(10.0, 10.0)
        assert result == pytest.approx(365.0)

    def test_half_cycle_per_day(self) -> None:
        result = battery_cycles_per_year(5.0, 10.0)
        assert result == pytest.approx(182.5)

    def test_proportional_to_charge(self) -> None:
        r1 = battery_cycles_per_year(10.0, 20.0)
        r2 = battery_cycles_per_year(20.0, 20.0)
        assert r2 == pytest.approx(2 * r1)
