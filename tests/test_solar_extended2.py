"""Extended tests (batch 2) for app.solar."""
import pytest

from app.solar import (
    capacity_factor,
    generation_kwh,
    panel_efficiency_ratio,
    payback_years,
    self_consumption,
)


class TestGenerationKwh:
    def test_area_based_basic(self) -> None:
        result = generation_kwh(array_area_m2=10.0, irradiance_kwh_per_m2=5.0)
        assert result > 0.0

    def test_peak_kw_based_basic(self) -> None:
        result = generation_kwh(peak_kw=5.0, irradiance_kwh_per_sqm=5.0)
        assert result > 0.0

    def test_larger_area_more_generation(self) -> None:
        r1 = generation_kwh(array_area_m2=10.0, irradiance_kwh_per_m2=5.0)
        r2 = generation_kwh(array_area_m2=20.0, irradiance_kwh_per_m2=5.0)
        assert r2 == pytest.approx(2 * r1)

    def test_higher_irradiance_more_generation(self) -> None:
        r1 = generation_kwh(array_area_m2=10.0, irradiance_kwh_per_m2=3.0)
        r2 = generation_kwh(array_area_m2=10.0, irradiance_kwh_per_m2=6.0)
        assert r2 == pytest.approx(2 * r1)

    def test_zero_area_zero_generation(self) -> None:
        result = generation_kwh(array_area_m2=0.0, irradiance_kwh_per_m2=5.0)
        assert result == pytest.approx(0.0)


class TestCapacityFactor:
    def test_full_capacity_one(self) -> None:
        # 1 kW for 8760h = 8760 kWh at max → CF = 1.0
        result = capacity_factor(8760.0, 1.0, 8760.0)
        assert result == pytest.approx(1.0)

    def test_typical_solar_range(self) -> None:
        result = capacity_factor(1500.0, 1.0, 8760.0)
        assert 0.0 < result < 1.0

    def test_proportional_to_actual(self) -> None:
        r1 = capacity_factor(1000.0, 1.0, 8760.0)
        r2 = capacity_factor(2000.0, 1.0, 8760.0)
        assert r2 == pytest.approx(2 * r1, rel=1e-4)


class TestPaybackYears:
    def test_no_degradation_simple_ratio(self) -> None:
        # 10000 / 1000 = 10 years approx (with tiny degradation)
        result = payback_years(10000.0, 1000.0, 0.0)
        assert result == pytest.approx(10.0)

    def test_higher_benefit_shorter_payback(self) -> None:
        r1 = payback_years(10000.0, 1000.0, 0.0)
        r2 = payback_years(10000.0, 2000.0, 0.0)
        assert r2 < r1

    def test_zero_benefit_returns_inf(self) -> None:
        import math
        result = payback_years(10000.0, 0.0)
        assert math.isinf(result)


class TestSelfConsumption:
    def test_all_consumed_no_export(self) -> None:
        gen = [5.0, 5.0, 5.0]
        con = [10.0, 10.0, 10.0]
        consumed, exported, imported = self_consumption(gen, con)
        assert consumed == pytest.approx(15.0)
        assert exported == pytest.approx(0.0)

    def test_all_exported_no_self_consume(self) -> None:
        gen = [10.0, 10.0]
        con = [0.0, 0.0]
        consumed, exported, imported = self_consumption(gen, con)
        assert consumed == pytest.approx(0.0)
        assert exported == pytest.approx(20.0)

    def test_balanced_case(self) -> None:
        gen = [5.0]
        con = [5.0]
        consumed, exported, imported = self_consumption(gen, con)
        assert consumed == pytest.approx(5.0)
        assert exported == pytest.approx(0.0)
        assert imported == pytest.approx(0.0)


class TestPanelEfficiencyRatio:
    def test_perfect_efficiency_one(self) -> None:
        assert panel_efficiency_ratio(100.0, 100.0) == pytest.approx(1.0)

    def test_below_rated(self) -> None:
        result = panel_efficiency_ratio(80.0, 100.0)
        assert result == pytest.approx(0.8)

    def test_zero_actual_zero_ratio(self) -> None:
        assert panel_efficiency_ratio(0.0, 100.0) == pytest.approx(0.0)
