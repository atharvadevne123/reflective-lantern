"""Extended tests for insulation_calculator module."""

from __future__ import annotations

import pytest

from app.insulation_calculator import (
    InsulationUpgradeResult,
    analyse_insulation_upgrade,
    annual_heat_loss_kwh,
    combined_u_value,
    heat_loss_rate,
    heat_loss_watts,
    r_value_from_u,
    thermal_resistance_sum,
    u_value_from_r,
)


def test_heat_loss_watts_basic() -> None:
    result = heat_loss_watts(1.0, 10.0, 20.0)
    assert result == 200.0


def test_heat_loss_watts_zero_delta() -> None:
    result = heat_loss_watts(1.5, 10.0, 0.0)
    assert result == 0.0


def test_heat_loss_watts_invalid_u() -> None:
    with pytest.raises(ValueError):
        heat_loss_watts(0.0, 10.0, 20.0)
    with pytest.raises(ValueError):
        heat_loss_watts(-1.0, 10.0, 20.0)


def test_heat_loss_watts_invalid_area() -> None:
    with pytest.raises(ValueError):
        heat_loss_watts(1.0, 0.0, 20.0)


def test_heat_loss_watts_negative_delta() -> None:
    with pytest.raises(ValueError):
        heat_loss_watts(1.0, 10.0, -1.0)


def test_heat_loss_rate_matches_watts() -> None:
    assert heat_loss_rate(10.0, 1.0, 20.0) == heat_loss_watts(1.0, 10.0, 20.0)


def test_r_value_from_u_basic() -> None:
    assert r_value_from_u(2.0) == 0.5


def test_r_value_from_u_invalid() -> None:
    with pytest.raises(ValueError):
        r_value_from_u(0.0)


def test_u_value_from_r_basic() -> None:
    assert u_value_from_r(2.0) == 0.5


def test_u_value_from_r_invalid() -> None:
    with pytest.raises(ValueError):
        u_value_from_r(0.0)


def test_r_u_roundtrip() -> None:
    u = 1.5
    r = r_value_from_u(u)
    assert abs(u_value_from_r(r) - u) < 1e-5


def test_combined_u_value_basic() -> None:
    result = combined_u_value([0.5, 0.5])
    assert abs(result - 1.0) < 1e-5


def test_combined_u_value_empty() -> None:
    with pytest.raises(ValueError):
        combined_u_value([])


def test_combined_u_value_nonpositive() -> None:
    with pytest.raises(ValueError):
        combined_u_value([0.5, 0.0])


def test_annual_heat_loss_kwh_basic() -> None:
    result = annual_heat_loss_kwh(1000.0, 4380.0)
    assert result == 4380.0


def test_annual_heat_loss_kwh_zero() -> None:
    assert annual_heat_loss_kwh(0.0) == 0.0


def test_annual_heat_loss_kwh_negative() -> None:
    with pytest.raises(ValueError):
        annual_heat_loss_kwh(-1.0)


def test_analyse_insulation_upgrade_basic() -> None:
    result = analyse_insulation_upgrade(
        area_m2=10.0,
        existing_u=2.0,
        upgraded_u=0.3,
        delta_t_k=20.0,
        installation_cost=1000.0,
        energy_rate=0.15,
    )
    assert isinstance(result, InsulationUpgradeResult)
    assert result.heat_loss_reduction_w > 0
    assert result.annual_energy_saved_kwh > 0
    assert result.co2_saved_kg > 0


def test_analyse_insulation_upgrade_no_improvement() -> None:
    with pytest.raises(ValueError):
        analyse_insulation_upgrade(
            area_m2=10.0,
            existing_u=1.0,
            upgraded_u=1.5,
            delta_t_k=20.0,
        )


def test_analyse_insulation_upgrade_zero_cost() -> None:
    result = analyse_insulation_upgrade(
        area_m2=10.0,
        existing_u=2.0,
        upgraded_u=0.3,
        delta_t_k=20.0,
        installation_cost=0.0,
        energy_rate=0.10,
    )
    assert result.simple_payback_years == 0.0


def test_insulation_result_to_dict() -> None:
    result = analyse_insulation_upgrade(10.0, 2.0, 0.3, 20.0)
    d = result.to_dict()
    assert "existing_heat_loss_w" in d
    assert "simple_payback_years" in d


def test_insulation_result_payback_years_alias() -> None:
    result = analyse_insulation_upgrade(10.0, 2.0, 0.3, 20.0, installation_cost=0.0)
    assert result.payback_years is not None


def test_insulation_result_infinite_payback() -> None:
    result = analyse_insulation_upgrade(
        area_m2=10.0,
        existing_u=2.0,
        upgraded_u=1.9,
        delta_t_k=20.0,
        installation_cost=100000.0,
        energy_rate=0.0,
    )
    assert result.simple_payback_years == float("inf")
    assert result.payback_years is None


def test_thermal_resistance_sum_basic() -> None:
    assert thermal_resistance_sum([0.5, 1.0, 0.25]) == pytest.approx(1.75)


def test_thermal_resistance_sum_empty() -> None:
    assert thermal_resistance_sum([]) == 0.0


def test_thermal_resistance_sum_negative() -> None:
    with pytest.raises(ValueError):
        thermal_resistance_sum([0.5, -0.1])
