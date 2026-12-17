"""Extended tests for microGrid_controller module."""

from __future__ import annotations

import pytest

from app.microGrid_controller import (
    DispatchDecision,
    DispatchMode,
    MicrogridState,
    dispatch_self_consumption,
    net_load_kw,
    self_consumption_ratio,
    self_sufficiency_ratio,
)


def test_dispatch_mode_values() -> None:
    assert DispatchMode.GRID_CONNECTED == "grid_connected"
    assert DispatchMode.ISLAND_MODE == "island_mode"
    assert DispatchMode.PEAK_SHAVING == "peak_shaving"
    assert DispatchMode.SELF_CONSUMPTION == "self_consumption"


def test_microgrid_state_creation() -> None:
    state = MicrogridState(
        pv_generation_kw=5.0,
        battery_soc_pct=80.0,
        grid_import_kw=0.0,
        grid_export_kw=2.0,
        load_kw=3.0,
        mode=DispatchMode.SELF_CONSUMPTION,
    )
    assert state.pv_generation_kw == 5.0
    assert state.mode == DispatchMode.SELF_CONSUMPTION


def test_dispatch_decision_creation() -> None:
    decision = DispatchDecision(
        battery_charge_kw=1.0,
        battery_discharge_kw=0.0,
        grid_import_kw=0.0,
        grid_export_kw=2.0,
        curtailed_pv_kw=0.0,
        unmet_load_kw=0.0,
    )
    assert decision.battery_charge_kw == 1.0
    assert decision.grid_export_kw == 2.0


def test_net_load_surplus_pv() -> None:
    result = net_load_kw(3.0, 5.0)
    assert result == -2.0


def test_net_load_zero() -> None:
    assert net_load_kw(5.0, 5.0) == 0.0


def test_net_load_negative_load() -> None:
    with pytest.raises(ValueError):
        net_load_kw(-1.0, 5.0)


def test_net_load_negative_pv() -> None:
    with pytest.raises(ValueError):
        net_load_kw(5.0, -1.0)


def test_self_consumption_ratio_full() -> None:
    result = self_consumption_ratio(10.0, 10.0, exported_kwh=0.0)
    assert result == pytest.approx(1.0)


def test_self_consumption_ratio_partial() -> None:
    result = self_consumption_ratio(10.0, 10.0, exported_kwh=5.0)
    assert result == pytest.approx(0.5)


def test_self_consumption_ratio_invalid_pv() -> None:
    with pytest.raises(ValueError):
        self_consumption_ratio(10.0, 0.0, 0.0)


def test_self_consumption_ratio_export_exceeds_pv() -> None:
    with pytest.raises(ValueError):
        self_consumption_ratio(10.0, 5.0, 10.0)


def test_self_sufficiency_full() -> None:
    result = self_sufficiency_ratio(10.0, 0.0)
    assert result == pytest.approx(1.0)


def test_self_sufficiency_zero() -> None:
    result = self_sufficiency_ratio(10.0, 10.0)
    assert result == pytest.approx(0.0)


def test_self_sufficiency_clamped() -> None:
    result = self_sufficiency_ratio(5.0, 10.0)
    assert result == 0.0


def test_self_sufficiency_invalid() -> None:
    with pytest.raises(ValueError):
        self_sufficiency_ratio(0.0, 1.0)


def test_dispatch_self_consumption_basic() -> None:
    decision = dispatch_self_consumption(
        load_kw=5.0,
        pv_kw=3.0,
        battery_soc_pct=80.0,
        battery_capacity_kwh=10.0,
        max_charge_kw=2.0,
        max_discharge_kw=2.0,
    )
    assert isinstance(decision, DispatchDecision)
    assert decision.unmet_load_kw >= 0.0
