"""Extended tests (batch 2) for app.solar_pv."""
import pytest

from app.solar_pv import annual_yield_kwh, array_power_kw, capacity_factor, specific_yield


class TestArrayPowerKw:
    def test_zero_panels_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            array_power_kw(0, 300.0, 25.0, 1000.0)

    def test_proportional_to_panel_count(self) -> None:
        p1 = array_power_kw(10, 300.0, 25.0, 1000.0)
        p2 = array_power_kw(20, 300.0, 1000.0, 25.0)
        # Note arg order: panel_count, panel_watt_peak, temperature_c, irradiance
        p1 = array_power_kw(10, 300.0, 25.0, 1000.0)
        p2 = array_power_kw(20, 300.0, 25.0, 1000.0)
        assert p2 == pytest.approx(2 * p1)

    def test_zero_irradiance_zero_power(self) -> None:
        result = array_power_kw(10, 300.0, 25.0, 0.0)
        assert result == pytest.approx(0.0)

    def test_standard_test_conditions(self) -> None:
        # At STC: 10 panels * 300 Wp = 3000 Wp = 3 kW (approx, before temp derating)
        result = array_power_kw(10, 300.0, 25.0, 1000.0)
        assert 2.0 < result < 4.0


class TestSpecificYield:
    def test_known_value(self) -> None:
        # 1000 kWh / 1 kWp = 1000 kWh/kWp
        assert specific_yield(1000.0, 1.0) == pytest.approx(1000.0)

    def test_proportional_to_production(self) -> None:
        s1 = specific_yield(1000.0, 2.0)
        s2 = specific_yield(2000.0, 2.0)
        assert s2 == pytest.approx(2 * s1)

    def test_zero_kwp_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            specific_yield(1000.0, 0.0)


class TestCapacityFactor:
    def test_full_capacity(self) -> None:
        # 8760 kWh / 1 kW / 8760 h = 1.0
        result = capacity_factor(8760.0, 1.0)
        assert result == pytest.approx(1.0)

    def test_typical_solar_range(self) -> None:
        result = capacity_factor(1500.0, 1.0)
        assert 0.0 < result < 1.0

    def test_proportional_to_production(self) -> None:
        cf1 = capacity_factor(1000.0, 1.0)
        cf2 = capacity_factor(2000.0, 1.0)
        assert cf2 == pytest.approx(2 * cf1, rel=1e-3)


class TestAnnualYieldKwh:
    def test_proportional_to_peak_kw(self) -> None:
        y1 = annual_yield_kwh(5.0, 4.0)
        y2 = annual_yield_kwh(10.0, 4.0)
        assert y2 == pytest.approx(2 * y1)

    def test_proportional_to_sun_hours(self) -> None:
        y1 = annual_yield_kwh(5.0, 3.0)
        y2 = annual_yield_kwh(5.0, 6.0)
        assert y2 == pytest.approx(2 * y1)

    def test_known_value(self) -> None:
        # 10 kWp * 4 h/day * 365 * 0.75 = 10950 kWh
        assert annual_yield_kwh(10.0, 4.0, 0.75) == pytest.approx(10950.0)
