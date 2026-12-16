"""Extended tests (batch 2) for app.energy_poverty."""
import pytest

from app.energy_poverty import (
    after_fuel_costs_income,
    energy_cost_ratio,
    fuel_poverty_rate,
    vulnerability_score,
)


class TestEnergyCostRatio:
    def test_known_value(self) -> None:
        # 1000 / 20000 = 0.05
        assert energy_cost_ratio(1000.0, 20000.0) == pytest.approx(0.05)

    def test_zero_income_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            energy_cost_ratio(1000.0, 0.0)

    def test_proportional_to_energy_cost(self) -> None:
        r1 = energy_cost_ratio(500.0, 10000.0)
        r2 = energy_cost_ratio(1000.0, 10000.0)
        assert r2 == pytest.approx(2 * r1)

    def test_full_income_one(self) -> None:
        assert energy_cost_ratio(10000.0, 10000.0) == pytest.approx(1.0)


class TestAfterFuelCostsIncome:
    def test_basic_subtraction(self) -> None:
        assert after_fuel_costs_income(20000.0, 1500.0) == pytest.approx(18500.0)

    def test_zero_energy_cost_full_income(self) -> None:
        assert after_fuel_costs_income(20000.0, 0.0) == pytest.approx(20000.0)

    def test_proportional_reduction(self) -> None:
        r1 = after_fuel_costs_income(20000.0, 1000.0)
        r2 = after_fuel_costs_income(20000.0, 2000.0)
        assert r1 > r2


class TestVulnerabilityScore:
    def test_elderly_disabled_poor_epc(self) -> None:
        result = vulnerability_score(80, True, "F")
        assert result > 0.0

    def test_young_no_disability_good_epc(self) -> None:
        result = vulnerability_score(30, False, "A")
        assert result >= 0.0

    def test_disability_raises_score(self) -> None:
        s1 = vulnerability_score(50, False, "C")
        s2 = vulnerability_score(50, True, "C")
        assert s2 >= s1

    def test_score_non_negative(self) -> None:
        result = vulnerability_score(25, False, "B")
        assert result >= 0.0


class TestFuelPovertyRate:
    def test_empty_list_zero(self) -> None:
        assert fuel_poverty_rate([]) == pytest.approx(0.0)

    def test_all_poor_one(self) -> None:
        from app.energy_poverty import FuelPovertyAssessment, PovertyMethod
        assessments = [
            FuelPovertyAssessment("h1", 3000.0, 10000.0, 0.3, True, PovertyMethod.TEN_PERCENT, 2.0, []),
            FuelPovertyAssessment("h2", 4000.0, 12000.0, 0.33, True, PovertyMethod.TEN_PERCENT, 2.0, []),
        ]
        assert fuel_poverty_rate(assessments) == pytest.approx(1.0)

    def test_none_poor_zero(self) -> None:
        from app.energy_poverty import FuelPovertyAssessment, PovertyMethod
        assessments = [
            FuelPovertyAssessment("h1", 500.0, 50000.0, 0.01, False, PovertyMethod.TEN_PERCENT, 0.0, []),
        ]
        assert fuel_poverty_rate(assessments) == pytest.approx(0.0)
