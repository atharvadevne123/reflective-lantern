"""Extended tests for audit_savings_estimate in app.energy_audit."""

from __future__ import annotations

import pytest

from app.energy_audit import AuditOpportunity, EndUseCategory, audit_savings_estimate


def _make_opportunity(
    kwh: float = 1000.0,
    cost: float = 150.0,
    impl_cost: float = 2000.0,
    payback: float = 13.3,
    priority: str = "high",
) -> AuditOpportunity:
    return AuditOpportunity(
        description="test",
        category=EndUseCategory.LIGHTING,
        estimated_annual_savings_kwh=kwh,
        estimated_annual_savings_cost=cost,
        implementation_cost=impl_cost,
        simple_payback_years=payback,
        priority=priority,
    )


class TestAuditSavingsEstimate:
    def test_single_opportunity(self) -> None:
        result = audit_savings_estimate([_make_opportunity(1000.0, 150.0, payback=10.0)])
        assert result["total_kwh"] == pytest.approx(1000.0)
        assert result["total_cost"] == pytest.approx(150.0)
        assert result["average_payback_years"] == pytest.approx(10.0)

    def test_multiple_opportunities_sum(self) -> None:
        ops = [
            _make_opportunity(1000.0, 100.0, payback=5.0),
            _make_opportunity(2000.0, 200.0, payback=10.0),
        ]
        result = audit_savings_estimate(ops)
        assert result["total_kwh"] == pytest.approx(3000.0)
        assert result["total_cost"] == pytest.approx(300.0)

    def test_average_payback_computed(self) -> None:
        ops = [_make_opportunity(payback=4.0), _make_opportunity(payback=8.0)]
        result = audit_savings_estimate(ops)
        assert result["average_payback_years"] == pytest.approx(6.0)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            audit_savings_estimate([])

    def test_zero_cost_raises(self) -> None:
        with pytest.raises(ValueError):
            audit_savings_estimate([_make_opportunity()], energy_cost_per_kwh=0.0)

    def test_negative_cost_raises(self) -> None:
        with pytest.raises(ValueError):
            audit_savings_estimate([_make_opportunity()], energy_cost_per_kwh=-0.1)

    def test_returns_dict_keys(self) -> None:
        result = audit_savings_estimate([_make_opportunity()])
        assert set(result.keys()) == {"total_kwh", "total_cost", "average_payback_years"}
