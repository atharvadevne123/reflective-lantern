"""Extended tests (batch 2) for app.emissions_factor."""

from __future__ import annotations

import pytest

from app.emissions_factor import (
    Region,
    calculate_co2,
    co2_intensity_label,
    emissions_factor_kg_per_kwh,
)


class TestEmissionsFactorKgPerKwh:
    def test_returns_positive_float(self) -> None:
        for region in list(Region)[:3]:
            factor = emissions_factor_kg_per_kwh(region)
            assert isinstance(factor, float)
            assert factor >= 0.0

    def test_different_regions_different_factors(self) -> None:
        factors = {emissions_factor_kg_per_kwh(r) for r in Region}
        assert len(factors) > 1


class TestCalculateCo2:
    def test_zero_energy_zero_emissions(self) -> None:
        region = list(Region)[0]
        result = calculate_co2(0.0, region)
        assert result.co2_kg == pytest.approx(0.0)

    def test_proportional_to_energy(self) -> None:
        region = list(Region)[0]
        r1 = calculate_co2(100.0, region)
        r2 = calculate_co2(200.0, region)
        assert r2.co2_kg == pytest.approx(2 * r1.co2_kg)

    def test_result_has_co2_kg_attribute(self) -> None:
        region = list(Region)[0]
        result = calculate_co2(100.0, region)
        assert hasattr(result, "co2_kg")


class TestCo2IntensityLabel:
    def test_returns_string(self) -> None:
        for region in list(Region)[:3]:
            label = co2_intensity_label(region)
            assert isinstance(label, str)
            assert len(label) > 0

    def test_all_regions_get_label(self) -> None:
        for region in Region:
            label = co2_intensity_label(region)
            assert label is not None


class TestRegion:
    def test_has_multiple_regions(self) -> None:
        assert len(list(Region)) >= 2

    def test_region_values_are_strings(self) -> None:
        for region in Region:
            assert isinstance(region.value, str)
