"""Extended tests (batch 2) for app.insulation_calculator."""
import pytest

from app.insulation_calculator import (
    annual_heat_loss_kwh,
    combined_u_value,
    heat_loss_rate,
    r_value_from_u,
    u_value_from_r,
)


class TestHeatLossRate:
    def test_zero_delta_t_zero_loss(self) -> None:
        assert heat_loss_rate(10.0, 1.0, 0.0) == pytest.approx(0.0)

    def test_proportional_to_area(self) -> None:
        r1 = heat_loss_rate(10.0, 1.0, 20.0)
        r2 = heat_loss_rate(20.0, 1.0, 20.0)
        assert r2 == pytest.approx(2 * r1)

    def test_proportional_to_u_value(self) -> None:
        r1 = heat_loss_rate(10.0, 1.0, 20.0)
        r2 = heat_loss_rate(10.0, 2.0, 20.0)
        assert r2 == pytest.approx(2 * r1)

    def test_known_value(self) -> None:
        # 10 m2 * 2 W/m2K * 10 K = 200 W
        assert heat_loss_rate(10.0, 2.0, 10.0) == pytest.approx(200.0)


class TestAnnualHeatLossKwh:
    def test_proportional_to_hours(self) -> None:
        r1 = annual_heat_loss_kwh(1000.0, 4380.0)
        r2 = annual_heat_loss_kwh(1000.0, 8760.0)
        assert r2 == pytest.approx(2 * r1)

    def test_known_value(self) -> None:
        # 1000 W * 4380 h / 1000 = 4380 kWh
        assert annual_heat_loss_kwh(1000.0, 4380.0) == pytest.approx(4380.0)

    def test_zero_watts_zero_loss(self) -> None:
        assert annual_heat_loss_kwh(0.0) == pytest.approx(0.0)


class TestRValueFromU:
    def test_inverse_of_u_value(self) -> None:
        assert r_value_from_u(2.0) == pytest.approx(0.5)

    def test_known_value(self) -> None:
        assert r_value_from_u(0.5) == pytest.approx(2.0)

    def test_roundtrip(self) -> None:
        u = 1.5
        assert u_value_from_r(r_value_from_u(u)) == pytest.approx(u)


class TestUValueFromR:
    def test_inverse_of_r_value(self) -> None:
        assert u_value_from_r(4.0) == pytest.approx(0.25)

    def test_zero_r_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            u_value_from_r(0.0)


class TestCombinedUValue:
    def test_single_layer(self) -> None:
        # one layer R=2 → U = 0.5
        assert combined_u_value([2.0]) == pytest.approx(0.5)

    def test_multiple_layers_adds_resistance(self) -> None:
        # R1=1 + R2=1 = R=2 → U = 0.5
        assert combined_u_value([1.0, 1.0]) == pytest.approx(0.5)

    def test_more_layers_lower_u_value(self) -> None:
        u1 = combined_u_value([2.0])
        u2 = combined_u_value([2.0, 2.0])
        assert u2 < u1
