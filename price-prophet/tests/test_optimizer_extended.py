"""Extended tests for price-prophet app/pricing/optimizer.py."""

from __future__ import annotations

import pytest

from app.pricing.optimizer import PriceOptimizer


class _ConstantModel:
    """Always predicts a fixed demand value."""

    def __init__(self, demand: float) -> None:
        self._demand = demand

    def predict(self, X: list[list[float]]) -> list[float]:
        return [self._demand] * len(X)


class _LinearModel:
    """Demand decreases linearly with price feature at index 0."""

    def predict(self, X: list[list[float]]) -> list[float]:
        return [max(0.0, 100.0 - X[i][0]) for i in range(len(X))]


class TestPriceOptimizerExtended:
    def test_returns_float(self) -> None:
        opt = PriceOptimizer(_ConstantModel(10.0))
        result = opt.optimize(100.0, [0.0, 0.0])
        assert isinstance(result, float)

    def test_result_within_bounds(self) -> None:
        opt = PriceOptimizer(_ConstantModel(10.0), min_multiplier=0.5, max_multiplier=2.0)
        result = opt.optimize(100.0, [0.0, 0.0])
        assert 50.0 <= result <= 200.0

    def test_constant_demand_prefers_max_price(self) -> None:
        opt = PriceOptimizer(_ConstantModel(5.0), min_multiplier=0.5, max_multiplier=2.0)
        result = opt.optimize(100.0, [0.0, 0.0])
        assert result >= 150.0

    def test_n_candidates_one_still_returns_price(self) -> None:
        opt = PriceOptimizer(_ConstantModel(1.0))
        result = opt.optimize(100.0, [0.0], n_candidates=1)
        assert isinstance(result, float)

    def test_revenue_at_price_non_negative(self) -> None:
        opt = PriceOptimizer(_ConstantModel(10.0))
        assert opt.revenue_at_price(50.0, [0.0]) >= 0.0

    def test_revenue_at_price_zero_price_gives_zero(self) -> None:
        opt = PriceOptimizer(_ConstantModel(10.0))
        assert opt.revenue_at_price(0.0, [0.0]) == pytest.approx(0.0)

    def test_revenue_proportional_to_price_constant_demand(self) -> None:
        opt = PriceOptimizer(_ConstantModel(10.0))
        r1 = opt.revenue_at_price(50.0, [0.0])
        r2 = opt.revenue_at_price(100.0, [0.0])
        assert r2 == pytest.approx(r1 * 2)

    def test_min_max_multiplier_stored(self) -> None:
        opt = PriceOptimizer(_ConstantModel(1.0), min_multiplier=0.3, max_multiplier=4.0)
        assert opt.min_multiplier == pytest.approx(0.3)
        assert opt.max_multiplier == pytest.approx(4.0)

    def test_model_stored(self) -> None:
        model = _ConstantModel(5.0)
        opt = PriceOptimizer(model)
        assert opt.model is model

    @pytest.mark.parametrize("n", [5, 10, 20, 50])
    def test_various_n_candidates_valid_result(self, n: int) -> None:
        opt = PriceOptimizer(_ConstantModel(10.0))
        result = opt.optimize(100.0, [0.0], n_candidates=n)
        assert isinstance(result, float)
        assert result > 0.0
