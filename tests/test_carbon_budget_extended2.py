"""Extended tests (batch 2) for app.carbon_budget."""
import pytest

from app.carbon_budget import (
    carbon_intensity,
    emissions_per_unit,
    net_zero_year,
    reduction_target_kg,
    total_emissions,
)


class TestTotalEmissions:
    def test_empty_list_zero(self) -> None:
        assert total_emissions([]) == pytest.approx(0.0)

    def test_single_entry(self) -> None:
        from app.carbon_budget import EmissionEntry, ScopeCategory
        entry = EmissionEntry(category="gas", scope=ScopeCategory.SCOPE_1, kg_co2e=500.0)
        assert total_emissions([entry]) == pytest.approx(500.0)

    def test_sums_multiple_entries(self) -> None:
        from app.carbon_budget import EmissionEntry, ScopeCategory
        entries = [
            EmissionEntry(category="gas", scope=ScopeCategory.SCOPE_1, kg_co2e=300.0),
            EmissionEntry(category="elec", scope=ScopeCategory.SCOPE_2, kg_co2e=200.0),
        ]
        assert total_emissions(entries) == pytest.approx(500.0)


class TestCarbonIntensity:
    def test_known_value(self) -> None:
        # 1000 kg / 10000 m2 = 0.1
        assert carbon_intensity(1000.0, 10000.0) == pytest.approx(0.1)

    def test_proportional_to_emissions(self) -> None:
        i1 = carbon_intensity(500.0, 1000.0)
        i2 = carbon_intensity(1000.0, 1000.0)
        assert i2 == pytest.approx(2 * i1)

    def test_zero_activity_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            carbon_intensity(1000.0, 0.0)


class TestReductionTargetKg:
    def test_zero_reduction_unchanged(self) -> None:
        assert reduction_target_kg(10000.0, 0.0) == pytest.approx(10000.0)

    def test_full_reduction_zero(self) -> None:
        assert reduction_target_kg(10000.0, 1.0) == pytest.approx(0.0)

    def test_half_reduction(self) -> None:
        assert reduction_target_kg(10000.0, 0.5) == pytest.approx(5000.0)


class TestNetZeroYear:
    def test_already_zero_current_year_raises(self) -> None:
        # At 0 emissions baseline, function raises ValueError
        with pytest.raises(ValueError):
            net_zero_year(2024, 0.0, 0.1)

    def test_high_reduction_rate_sooner(self) -> None:
        y1 = net_zero_year(2024, 10000.0, 0.1)
        y2 = net_zero_year(2024, 10000.0, 0.2)
        assert y2 <= y1

    def test_future_year(self) -> None:
        result = net_zero_year(2024, 10000.0, 0.05)
        assert result > 2024


class TestEmissionsPerUnit:
    def test_known_value(self) -> None:
        assert emissions_per_unit(500.0, 1000.0) == pytest.approx(0.5)

    def test_zero_units_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            emissions_per_unit(500.0, 0.0)

    def test_proportional_to_emissions(self) -> None:
        e1 = emissions_per_unit(500.0, 1000.0)
        e2 = emissions_per_unit(1000.0, 1000.0)
        assert e2 == pytest.approx(2 * e1)
