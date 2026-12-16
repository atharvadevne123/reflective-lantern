"""Extended tests (batch 2) for app.hvac_estimator."""
import pytest

from app.hvac_estimator import (
    cooling_degree_days,
    cooling_kwh_from_cdd,
    heating_degree_days,
    heating_kwh_from_hdd,
)


class TestHeatingDegreeDays:
    def test_above_base_no_hdd(self) -> None:
        assert heating_degree_days([25.0, 25.0, 25.0]) == pytest.approx(0.0)

    def test_below_base_accumulates(self) -> None:
        assert heating_degree_days([10.0] * 7) == pytest.approx(56.0)

    def test_proportional_to_days(self) -> None:
        hdd1 = heating_degree_days([5.0] * 10)
        hdd2 = heating_degree_days([5.0] * 20)
        assert hdd2 == pytest.approx(2 * hdd1)


class TestCoolingDegreeDays:
    def test_below_base_no_cdd(self) -> None:
        assert cooling_degree_days([10.0, 12.0, 15.0]) == pytest.approx(0.0)

    def test_above_base_accumulates(self) -> None:
        assert cooling_degree_days([25.0] * 7) == pytest.approx(49.0)


class TestHeatingKwhFromHdd:
    def test_zero_hdd_zero_kwh(self) -> None:
        assert heating_kwh_from_hdd(0.0, 0.5) == pytest.approx(0.0)

    def test_proportional_to_hdd(self) -> None:
        k1 = heating_kwh_from_hdd(100.0, 0.5)
        k2 = heating_kwh_from_hdd(200.0, 0.5)
        assert k2 == pytest.approx(2 * k1)

    def test_proportional_to_coefficient(self) -> None:
        k1 = heating_kwh_from_hdd(100.0, 0.5)
        k2 = heating_kwh_from_hdd(100.0, 1.0)
        assert k2 == pytest.approx(2 * k1)


class TestCoolingKwhFromCdd:
    def test_zero_cdd_zero_kwh(self) -> None:
        assert cooling_kwh_from_cdd(0.0, 1.0) == pytest.approx(0.0)

    def test_proportional_to_cdd(self) -> None:
        c1 = cooling_kwh_from_cdd(100.0, 1.0)
        c2 = cooling_kwh_from_cdd(200.0, 1.0)
        assert c2 == pytest.approx(2 * c1)

    def test_higher_cop_less_energy(self) -> None:
        c1 = cooling_kwh_from_cdd(100.0, 1.0, cop=2.0)
        c2 = cooling_kwh_from_cdd(100.0, 1.0, cop=4.0)
        assert c2 < c1
