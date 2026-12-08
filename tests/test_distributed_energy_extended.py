"""Extended tests for portfolio_capacity_kw in app.distributed_energy."""

from __future__ import annotations

import pytest

from app.distributed_energy import (
    DERPortfolio,
    DERStatus,
    DERType,
    DERUnit,
    portfolio_capacity_kw,
)


def _unit(uid: str, der_type: DERType, kw: float) -> DERUnit:
    return DERUnit(
        asset_id=uid,
        der_type=der_type,
        rated_power_kw=kw,
        status=DERStatus.ONLINE,
    )


class TestPortfolioCapacityKw:
    def test_empty_portfolio_returns_zero(self) -> None:
        p = DERPortfolio(portfolio_id="p1", assets=[])
        assert portfolio_capacity_kw(p) == 0.0

    def test_single_asset_total(self) -> None:
        p = DERPortfolio(
            portfolio_id="p1",
            assets=[_unit("u1", DERType.SOLAR_PV, 100.0)],
        )
        assert portfolio_capacity_kw(p) == pytest.approx(100.0)

    def test_mixed_types_total_all(self) -> None:
        p = DERPortfolio(
            portfolio_id="p1",
            assets=[
                _unit("u1", DERType.SOLAR_PV, 100.0),
                _unit("u2", DERType.WIND, 200.0),
                _unit("u3", DERType.BATTERY, 50.0),
            ],
        )
        assert portfolio_capacity_kw(p) == pytest.approx(350.0)

    def test_filter_by_type(self) -> None:
        p = DERPortfolio(
            portfolio_id="p1",
            assets=[
                _unit("u1", DERType.SOLAR_PV, 100.0),
                _unit("u2", DERType.WIND, 200.0),
                _unit("u3", DERType.SOLAR_PV, 50.0),
            ],
        )
        assert portfolio_capacity_kw(p, DERType.SOLAR_PV) == pytest.approx(150.0)
        assert portfolio_capacity_kw(p, DERType.WIND) == pytest.approx(200.0)

    def test_filter_missing_type_returns_zero(self) -> None:
        p = DERPortfolio(
            portfolio_id="p1",
            assets=[_unit("u1", DERType.SOLAR_PV, 100.0)],
        )
        assert portfolio_capacity_kw(p, DERType.BATTERY) == pytest.approx(0.0)
