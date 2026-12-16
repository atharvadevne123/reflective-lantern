"""Extended tests (batch 2) for app.investment."""
import pytest

from app.investment import (
    capitalisation_rate,
    debt_service_coverage_ratio,
    gross_yield,
    mortgage_payment,
    net_operating_income,
)


class TestGrossYield:
    def test_known_value(self) -> None:
        # 10000 / 200000 * 100 = 5%
        assert gross_yield(10000.0, 200000.0) == pytest.approx(5.0)

    def test_proportional_to_rent(self) -> None:
        y1 = gross_yield(5000.0, 100000.0)
        y2 = gross_yield(10000.0, 100000.0)
        assert y2 == pytest.approx(2 * y1)

    def test_zero_value_returns_zero(self) -> None:
        assert gross_yield(10000.0, 0.0) == pytest.approx(0.0)


class TestNetOperatingIncome:
    def test_no_vacancy_no_expenses(self) -> None:
        assert net_operating_income(100000.0, 0.0, 0.0) == pytest.approx(100000.0)

    def test_full_vacancy_zero_income(self) -> None:
        result = net_operating_income(100000.0, 100.0, 0.0)
        assert result == pytest.approx(0.0)

    def test_expenses_reduce_noi(self) -> None:
        result = net_operating_income(100000.0, 0.0, 20000.0)
        assert result == pytest.approx(80000.0)


class TestCapitalisationRate:
    def test_known_value(self) -> None:
        # 10000 / 200000 * 100 = 5%
        assert capitalisation_rate(10000.0, 200000.0) == pytest.approx(5.0)

    def test_proportional_to_noi(self) -> None:
        c1 = capitalisation_rate(5000.0, 100000.0)
        c2 = capitalisation_rate(10000.0, 100000.0)
        assert c2 == pytest.approx(2 * c1)


class TestMortgagePayment:
    def test_zero_rate_flat_amortization(self) -> None:
        # 0% interest: payment = principal * (1 - down) / (term * 12)
        result = mortgage_payment(100000.0, 0.0, term_years=10, down_payment_pct=0.0)
        assert result == pytest.approx(100000.0 / 120, rel=1e-3)

    def test_higher_rate_higher_payment(self) -> None:
        p1 = mortgage_payment(100000.0, 0.03)
        p2 = mortgage_payment(100000.0, 0.06)
        assert p2 > p1

    def test_non_negative(self) -> None:
        result = mortgage_payment(200000.0, 0.05)
        assert result >= 0.0


class TestDebtServiceCoverageRatio:
    def test_known_value(self) -> None:
        assert debt_service_coverage_ratio(12000.0, 10000.0) == pytest.approx(1.2)

    def test_ratio_above_one_profitable(self) -> None:
        result = debt_service_coverage_ratio(15000.0, 10000.0)
        assert result > 1.0

    def test_ratio_below_one_problematic(self) -> None:
        result = debt_service_coverage_ratio(8000.0, 10000.0)
        assert result < 1.0
