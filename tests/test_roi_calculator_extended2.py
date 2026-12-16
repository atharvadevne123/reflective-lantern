"""Extended tests (batch 2) for app.roi_calculator."""
import math

import pytest

from app.roi_calculator import (
    energy_cost_savings,
    lifetime_savings,
    net_present_value,
    roi_percent,
    simple_payback,
)


class TestSimplePayback:
    def test_known_value(self) -> None:
        # 10000 / 2000 = 5 years
        assert simple_payback(10000.0, 2000.0) == pytest.approx(5.0)

    def test_zero_savings_raises_or_inf(self) -> None:
        try:
            result = simple_payback(10000.0, 0.0)
            assert math.isinf(result)
        except (ValueError, ZeroDivisionError):
            pass

    def test_higher_savings_shorter_payback(self) -> None:
        p1 = simple_payback(10000.0, 1000.0)
        p2 = simple_payback(10000.0, 2000.0)
        assert p2 < p1


class TestRoiPercent:
    def test_break_even_zero_roi(self) -> None:
        assert roi_percent(10000.0, 10000.0) == pytest.approx(0.0)

    def test_double_savings_100pct_roi(self) -> None:
        assert roi_percent(10000.0, 20000.0) == pytest.approx(100.0)

    def test_negative_roi_when_loss(self) -> None:
        result = roi_percent(10000.0, 5000.0)
        assert result < 0.0


class TestNetPresentValue:
    def test_zero_discount_sum_minus_capex(self) -> None:
        # NPV with 0% discount = sum(cashflows) - capex
        cashflows = [1000.0] * 5
        result = net_present_value(3000.0, cashflows, 0.0)
        assert result == pytest.approx(2000.0)

    def test_positive_discount_lowers_npv(self) -> None:
        cashflows = [1000.0] * 5
        npv0 = net_present_value(3000.0, cashflows, 0.0)
        npv5 = net_present_value(3000.0, cashflows, 0.05)
        assert npv5 < npv0

    def test_bad_project_negative_npv(self) -> None:
        cashflows = [100.0] * 3  # only 300 total vs 1000 capex
        result = net_present_value(1000.0, cashflows, 0.05)
        assert result < 0.0


class TestEnergyCostSavings:
    def test_known_value(self) -> None:
        # 1000 kWh * 0.15/kWh = 150
        assert energy_cost_savings(1000.0, 0.15) == pytest.approx(150.0)

    def test_om_savings_added(self) -> None:
        s1 = energy_cost_savings(1000.0, 0.15, 0.0)
        s2 = energy_cost_savings(1000.0, 0.15, 50.0)
        assert s2 == pytest.approx(s1 + 50.0)

    def test_proportional_to_kwh_saved(self) -> None:
        s1 = energy_cost_savings(500.0, 0.20)
        s2 = energy_cost_savings(1000.0, 0.20)
        assert s2 == pytest.approx(2 * s1)


class TestLifetimeSavings:
    def test_zero_escalation_linear(self) -> None:
        result = lifetime_savings(1000.0, 10, 0.0)
        assert result == pytest.approx(10000.0)

    def test_positive_escalation_above_linear(self) -> None:
        s0 = lifetime_savings(1000.0, 10, 0.0)
        s3 = lifetime_savings(1000.0, 10, 0.03)
        assert s3 > s0

    def test_proportional_to_annual_savings(self) -> None:
        s1 = lifetime_savings(1000.0, 5, 0.0)
        s2 = lifetime_savings(2000.0, 5, 0.0)
        assert s2 == pytest.approx(2 * s1)
