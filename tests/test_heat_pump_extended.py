"""Extended tests for annual_savings_vs_boiler in app.heat_pump."""

from __future__ import annotations

import pytest

from app.heat_pump import annual_savings_vs_boiler


class TestAnnualSavingsVsBoiler:
    def test_zero_demand_returns_zero(self) -> None:
        assert annual_savings_vs_boiler(0.0, 3.0) == pytest.approx(0.0)

    def test_high_scop_saves_money(self) -> None:
        savings = annual_savings_vs_boiler(10_000.0, 4.0)
        assert savings > 0

    def test_very_low_scop_may_cost_more(self) -> None:
        savings = annual_savings_vs_boiler(
            10_000.0, 1.0, electricity_price_per_kwh=0.30, gas_price_per_kwh=0.04
        )
        assert savings < 0

    def test_negative_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_savings_vs_boiler(-1.0, 3.0)

    def test_zero_scop_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_savings_vs_boiler(10_000.0, 0.0)

    def test_negative_scop_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_savings_vs_boiler(10_000.0, -2.0)

    @pytest.mark.parametrize(
        "demand,scop,boiler_eff,elec,gas",
        [
            (5_000.0, 3.5, 0.90, 0.28, 0.07),
            (8_000.0, 2.5, 0.85, 0.25, 0.06),
            (12_000.0, 4.0, 0.90, 0.30, 0.08),
        ],
    )
    def test_parametrized_calculation(
        self,
        demand: float,
        scop: float,
        boiler_eff: float,
        elec: float,
        gas: float,
    ) -> None:
        result = annual_savings_vs_boiler(demand, scop, boiler_eff, elec, gas)
        expected = (demand / boiler_eff) * gas - (demand / scop) * elec
        assert result == pytest.approx(expected, rel=1e-4)
