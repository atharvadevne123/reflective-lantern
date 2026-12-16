"""Extended tests (batch 2) for app.cogeneration."""
import pytest

from app.cogeneration import (
    chp_electrical_efficiency,
    chp_thermal_efficiency,
    co2_savings,
    heat_to_power_ratio,
    total_cogeneration_efficiency,
)


class TestChpElectricalEfficiency:
    def test_fifty_percent(self) -> None:
        assert chp_electrical_efficiency(50.0, 100.0) == pytest.approx(0.5)

    def test_full_efficiency(self) -> None:
        assert chp_electrical_efficiency(100.0, 100.0) == pytest.approx(1.0)

    def test_zero_output_raises_or_zero(self) -> None:
        try:
            result = chp_electrical_efficiency(0.0, 100.0)
            assert result == pytest.approx(0.0)
        except ValueError:
            pass

    def test_proportional_to_output(self) -> None:
        e1 = chp_electrical_efficiency(30.0, 100.0)
        e2 = chp_electrical_efficiency(60.0, 100.0)
        assert e2 == pytest.approx(2 * e1)


class TestChpThermalEfficiency:
    def test_seventy_percent(self) -> None:
        assert chp_thermal_efficiency(70.0, 100.0) == pytest.approx(0.7)

    def test_zero_heat_raises_or_zero(self) -> None:
        try:
            result = chp_thermal_efficiency(0.0, 100.0)
            assert result == pytest.approx(0.0)
        except ValueError:
            pass


class TestTotalCogenerationEfficiency:
    def test_combined_above_individual(self) -> None:
        elec = chp_electrical_efficiency(35.0, 100.0)
        therm = chp_thermal_efficiency(50.0, 100.0)
        total = total_cogeneration_efficiency(35.0, 50.0, 100.0)
        assert total == pytest.approx(elec + therm)

    def test_cap_at_one(self) -> None:
        # electrical + thermal should not exceed 1.0 for valid inputs
        result = total_cogeneration_efficiency(40.0, 55.0, 100.0)
        assert result <= 1.0

    def test_known_value(self) -> None:
        assert total_cogeneration_efficiency(30.0, 55.0, 100.0) == pytest.approx(0.85)


class TestHeatToPowerRatio:
    def test_equal_heat_and_power(self) -> None:
        assert heat_to_power_ratio(50.0, 50.0) == pytest.approx(1.0)

    def test_more_heat_than_power(self) -> None:
        assert heat_to_power_ratio(100.0, 50.0) == pytest.approx(2.0)

    def test_more_power_than_heat(self) -> None:
        result = heat_to_power_ratio(30.0, 60.0)
        assert result == pytest.approx(0.5)


class TestCo2Savings:
    def test_nonzero_savings_for_nonzero_production(self) -> None:
        result = co2_savings(100.0, 200.0)
        assert result != 0.0

    def test_zero_production_zero_savings(self) -> None:
        result = co2_savings(0.0, 0.0)
        assert result == pytest.approx(0.0)

    def test_more_electricity_more_savings(self) -> None:
        s1 = co2_savings(100.0, 200.0)
        s2 = co2_savings(200.0, 200.0)
        assert s2 > s1
