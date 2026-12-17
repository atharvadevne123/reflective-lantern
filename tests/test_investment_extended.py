"""Extended tests for app.investment."""
from __future__ import annotations

import math

import pytest

from app.investment import (
    discounted_cash_flow,
    investment_score_label,
    irr_estimate,
    margin_of_safety,
    mortgage_payment,
    payback_period,
    price_to_income_ratio,
    roi_percentage,
)


class TestMortgagePayment:
    def test_zero_rate_no_interest(self):
        payment = mortgage_payment(100000.0, 0.0, term_years=10, down_payment_pct=0.0)
        assert payment == pytest.approx(100000.0 / 120, rel=1e-4)

    def test_positive_rate(self):
        payment = mortgage_payment(500000.0, 0.065, term_years=30, down_payment_pct=0.20)
        assert 2000.0 < payment < 4000.0

    def test_full_down_payment_zero(self):
        assert mortgage_payment(500000.0, 0.065, down_payment_pct=1.0) == pytest.approx(0.0)


class TestRoiPercentage:
    def test_profitable(self):
        roi = roi_percentage(
            predicted_value=120000.0,
            purchase_price=100000.0,
            annual_income=10000.0,
            annual_expenses=6000.0,
            hold_years=5,
        )
        assert roi > 0.0

    def test_zero_purchase_price(self):
        roi = roi_percentage(100000.0, 0.0, 10000.0, 5000.0)
        assert roi == 0.0


class TestPriceToIncomeRatio:
    def test_basic(self):
        assert price_to_income_ratio(300000.0, 60000.0) == pytest.approx(5.0)

    def test_zero_income_returns_inf(self):
        assert price_to_income_ratio(300000.0, 0.0) == math.inf

    def test_negative_income_returns_inf(self):
        assert price_to_income_ratio(300000.0, -1000.0) == math.inf


class TestInvestmentScoreLabel:
    @pytest.mark.parametrize("score,expected", [
        (9.0, "excellent"),
        (7.0, "good"),
        (5.0, "fair"),
        (3.0, "poor"),
        (1.0, "avoid"),
    ])
    def test_ten_point_scale(self, score, expected):
        assert investment_score_label(score) == expected

    @pytest.mark.parametrize("score,expected", [
        (90.0, "Excellent"),
        (70.0, "Good"),
        (50.0, "Fair"),
        (30.0, "Poor"),
        (15.0, "Avoid"),
    ])
    def test_hundred_point_scale(self, score, expected):
        assert investment_score_label(score) == expected


class TestDiscountedCashFlow:
    def test_zero_discount_rate(self):
        result = discounted_cash_flow([100.0, 100.0, 100.0], 0.0)
        assert result == pytest.approx(300.0)

    def test_with_terminal_value(self):
        result = discounted_cash_flow([100.0], 0.10, terminal_value=1000.0)
        assert result > 0.0

    def test_empty_cash_flows(self):
        assert discounted_cash_flow([], 0.08) == pytest.approx(0.0)

    def test_negative_rate_raises(self):
        with pytest.raises(ValueError):
            discounted_cash_flow([100.0], -0.05)


class TestPaybackPeriod:
    def test_keyword_api(self):
        result = payback_period(purchase_price=1000.0, annual_cash_flow=200.0)
        assert result == pytest.approx(5.0)

    def test_positional_api(self):
        result = payback_period(1000.0, [300.0, 300.0, 300.0, 300.0])
        assert result < 4.0

    def test_zero_flow_inf(self):
        result = payback_period(purchase_price=1000.0, annual_cash_flow=0.0)
        assert result == float("inf")

    def test_negative_investment_raises(self):
        with pytest.raises(ValueError):
            payback_period(purchase_price=-100.0, annual_cash_flow=50.0)


class TestMarginOfSafety:
    def test_undervalued(self):
        result = margin_of_safety(100.0, 80.0)
        assert result == pytest.approx(20.0)

    def test_overvalued(self):
        result = margin_of_safety(100.0, 120.0)
        assert result == pytest.approx(-20.0)

    def test_zero_intrinsic(self):
        assert margin_of_safety(0.0, 50.0) == pytest.approx(0.0)


class TestIrrEstimate:
    def test_positive_irr(self):
        irr = irr_estimate(1000.0, [200.0, 300.0, 400.0, 500.0])
        assert 0.0 < irr < 1.0

    def test_zero_initial_raises(self):
        with pytest.raises(ValueError):
            irr_estimate(0.0, [100.0])

    def test_negative_initial_raises(self):
        with pytest.raises(ValueError):
            irr_estimate(-500.0, [100.0])
