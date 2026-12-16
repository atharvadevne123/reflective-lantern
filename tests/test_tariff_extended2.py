"""Extended tests (batch 2) for app.tariff."""
import pytest

from app.tariff import (
    annual_cost_estimate,
    flat_rate_cost,
    peak_shift_saving,
    time_of_use_cost,
)


class TestFlatRateCost:
    def test_known_value(self) -> None:
        # 10 kWh at 0.20/kWh = 2.00
        assert flat_rate_cost([10.0], 0.20) == pytest.approx(2.0)

    def test_zero_consumption_zero_cost(self) -> None:
        assert flat_rate_cost([0.0, 0.0, 0.0], 0.15) == pytest.approx(0.0)

    def test_proportional_to_consumption(self) -> None:
        c1 = flat_rate_cost([5.0, 5.0], 0.10)
        c2 = flat_rate_cost([10.0, 10.0], 0.10)
        assert c2 == pytest.approx(2 * c1)

    def test_proportional_to_rate(self) -> None:
        c1 = flat_rate_cost([10.0] * 24, 0.10)
        c2 = flat_rate_cost([10.0] * 24, 0.20)
        assert c2 == pytest.approx(2 * c1)


class TestTimeOfUseCost:
    def test_all_off_peak_uses_off_peak_rate(self) -> None:
        # 24 hours, none in peak hours (16-20), so only off-peak rate
        hourly = [1.0] * 24
        cost_tou = time_of_use_cost(hourly, peak_hours=(25,), peak_rate=1.0, off_peak_rate=0.09)
        cost_flat = flat_rate_cost(hourly, 0.09)
        assert cost_tou == pytest.approx(cost_flat)

    def test_peak_hours_more_expensive(self) -> None:
        hourly = [1.0] * 24
        cost_tou = time_of_use_cost(hourly)
        cost_flat = flat_rate_cost(hourly, 0.09)
        assert cost_tou > cost_flat


class TestPeakShiftSaving:
    def test_zero_shiftable_zero_saving(self) -> None:
        hourly = [1.0] * 24
        result = peak_shift_saving(hourly, 0.0)
        assert result == pytest.approx(0.0)

    def test_positive_saving_with_shift(self) -> None:
        hourly = [1.0] * 24
        result = peak_shift_saving(hourly, 0.5)
        assert result >= 0.0

    def test_larger_shift_larger_saving(self) -> None:
        hourly = [2.0] * 24
        s1 = peak_shift_saving(hourly, 0.2)
        s2 = peak_shift_saving(hourly, 0.5)
        assert s2 >= s1


class TestAnnualCostEstimate:
    def test_twelve_months_full_year(self) -> None:
        monthly = [100.0] * 12  # 1200 kWh total
        result = annual_cost_estimate(monthly, 0.15)
        assert result == pytest.approx(180.0)

    def test_proportional_to_rate(self) -> None:
        monthly = [100.0] * 12
        c1 = annual_cost_estimate(monthly, 0.10)
        c2 = annual_cost_estimate(monthly, 0.20)
        assert c2 == pytest.approx(2 * c1)

    def test_proportional_to_consumption(self) -> None:
        m1 = [100.0] * 12
        m2 = [200.0] * 12
        c1 = annual_cost_estimate(m1, 0.15)
        c2 = annual_cost_estimate(m2, 0.15)
        assert c2 == pytest.approx(2 * c1)
