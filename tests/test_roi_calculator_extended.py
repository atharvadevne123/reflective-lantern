"""Extended tests for app.roi_calculator."""
from __future__ import annotations

import pytest

from app.roi_calculator import (
    analyse_investment,
    energy_cost_savings,
    lifetime_savings,
    net_present_value,
    roi_percent,
    simple_payback,
)


class TestSimplePayback:
    def test_basic(self):
        assert simple_payback(10000.0, 2000.0) == pytest.approx(5.0)

    def test_zero_savings_returns_inf(self):
        assert simple_payback(5000.0, 0.0) == float("inf")

    def test_negative_capex_raises(self):
        with pytest.raises(ValueError):
            simple_payback(-100.0, 50.0)

    def test_negative_savings_raises(self):
        with pytest.raises(ValueError):
            simple_payback(100.0, -50.0)

    def test_zero_capex(self):
        assert simple_payback(0.0, 100.0) == pytest.approx(0.0)


class TestNetPresentValue:
    def test_zero_discount_rate(self):
        npv = net_present_value(1000.0, [400.0, 400.0, 400.0], 0.0)
        assert npv == pytest.approx(200.0)

    def test_positive_npv(self):
        npv = net_present_value(100.0, [60.0, 60.0], 0.0)
        assert npv > 0.0

    def test_negative_npv(self):
        npv = net_present_value(500.0, [10.0, 10.0], 0.0)
        assert npv < 0.0

    def test_negative_capex_raises(self):
        with pytest.raises(ValueError):
            net_present_value(-100.0, [50.0], 0.08)

    def test_bad_discount_rate_raises(self):
        with pytest.raises(ValueError):
            net_present_value(100.0, [50.0], -1.5)


class TestLifetimeSavings:
    def test_zero_escalation(self):
        result = lifetime_savings(1000.0, 5, escalation_rate=0.0)
        assert result == pytest.approx(5000.0)

    def test_with_escalation(self):
        result = lifetime_savings(1000.0, 1, escalation_rate=0.05)
        assert result == pytest.approx(1000.0)

    def test_two_years_with_escalation(self):
        result = lifetime_savings(1000.0, 2, escalation_rate=0.10)
        assert result == pytest.approx(1000.0 + 1100.0)

    def test_zero_lifetime_raises(self):
        with pytest.raises(ValueError):
            lifetime_savings(1000.0, 0)

    def test_negative_savings_raises(self):
        with pytest.raises(ValueError):
            lifetime_savings(-100.0, 5)


class TestRoiPercent:
    def test_break_even(self):
        assert roi_percent(1000.0, 1000.0) == pytest.approx(0.0)

    def test_double_return(self):
        assert roi_percent(1000.0, 2000.0) == pytest.approx(100.0)

    def test_loss(self):
        assert roi_percent(1000.0, 500.0) == pytest.approx(-50.0)

    def test_zero_capex_returns_zero(self):
        assert roi_percent(0.0, 500.0) == pytest.approx(0.0)

    def test_negative_capex_raises(self):
        with pytest.raises(ValueError):
            roi_percent(-100.0, 500.0)


class TestAnalyseInvestment:
    def test_returns_roi_result(self):
        result = analyse_investment(10000.0, 2000.0, lifetime_years=10)
        assert result.capex == 10000.0
        assert result.annual_savings == 2000.0
        assert result.simple_payback_years == pytest.approx(5.0)
        assert isinstance(result.npv, float)

    def test_profitable_project_positive_roi(self):
        result = analyse_investment(1000.0, 500.0, lifetime_years=20)
        assert result.roi_percent > 0.0

    def test_to_dict_has_all_keys(self):
        result = analyse_investment(1000.0, 200.0)
        d = result.to_dict()
        for key in ("capex", "annual_savings", "simple_payback_years", "npv", "lifetime_savings", "roi_percent"):
            assert key in d


class TestEnergyCostSavings:
    def test_basic(self):
        assert energy_cost_savings(1000.0, 0.15) == pytest.approx(150.0)

    def test_with_om_savings(self):
        assert energy_cost_savings(1000.0, 0.15, 50.0) == pytest.approx(200.0)

    def test_zero_kwh(self):
        assert energy_cost_savings(0.0, 0.15) == pytest.approx(0.0)

    def test_negative_values_raise(self):
        with pytest.raises(ValueError):
            energy_cost_savings(-10.0, 0.15)
