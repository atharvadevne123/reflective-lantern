"""Extended tests for price-prophet app/data/features.py."""

from __future__ import annotations

import pytest

from app.data.features import (
    build_feature_matrix,
    competitive_gap,
    demand_elasticity_feature,
    price_momentum,
    price_ratio,
)


class TestPriceRatioExtended:
    def test_equal_prices_gives_one(self) -> None:
        assert price_ratio(100.0, 100.0) == pytest.approx(1.0)

    def test_zero_reference_returns_one(self) -> None:
        assert price_ratio(50.0, 0.0) == pytest.approx(1.0)

    def test_half_price_gives_half(self) -> None:
        assert price_ratio(50.0, 100.0) == pytest.approx(0.5)

    def test_double_price_gives_two(self) -> None:
        assert price_ratio(200.0, 100.0) == pytest.approx(2.0)

    def test_zero_price_gives_zero(self) -> None:
        assert price_ratio(0.0, 100.0) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "price,ref,expected",
        [
            (100.0, 100.0, 1.0),
            (150.0, 100.0, 1.5),
            (75.0, 100.0, 0.75),
        ],
    )
    def test_various_values(self, price: float, ref: float, expected: float) -> None:
        assert price_ratio(price, ref) == pytest.approx(expected)


class TestDemandElasticityFeatureExtended:
    def test_same_price_gives_zero(self) -> None:
        assert demand_elasticity_feature(2.0, 100.0, 100.0) == pytest.approx(0.0)

    def test_zero_base_price_gives_zero(self) -> None:
        assert demand_elasticity_feature(2.0, 100.0, 0.0) == pytest.approx(0.0)

    def test_returns_float(self) -> None:
        result = demand_elasticity_feature(0.5, 110.0, 100.0)
        assert isinstance(result, float)

    def test_price_increase_negative_elasticity(self) -> None:
        result = demand_elasticity_feature(0.5, 110.0, 100.0)
        assert result < 0.0


class TestCompetitiveGapExtended:
    def test_equal_prices_zero_gap(self) -> None:
        assert competitive_gap(100.0, 100.0) == pytest.approx(0.0)

    def test_above_competitor_positive_gap(self) -> None:
        assert competitive_gap(110.0, 100.0) > 0.0

    def test_below_competitor_negative_gap(self) -> None:
        assert competitive_gap(90.0, 100.0) < 0.0

    def test_zero_competitor_returns_zero(self) -> None:
        assert competitive_gap(100.0, 0.0) == pytest.approx(0.0)

    def test_negative_competitor_returns_zero(self) -> None:
        assert competitive_gap(100.0, -50.0) == pytest.approx(0.0)

    def test_10pct_above_gives_0_1(self) -> None:
        assert competitive_gap(110.0, 100.0) == pytest.approx(0.1)

    def test_10pct_below_gives_minus_0_1(self) -> None:
        assert competitive_gap(90.0, 100.0) == pytest.approx(-0.1)


class TestPriceMomentumExtended:
    def test_empty_returns_empty(self) -> None:
        assert price_momentum([]) == []

    def test_single_value_returns_zero(self) -> None:
        result = price_momentum([100.0])
        assert len(result) == 1

    def test_output_length_matches_input(self) -> None:
        prices = [100.0, 102.0, 98.0, 105.0, 101.0]
        result = price_momentum(prices, window=3)
        assert len(result) == len(prices)

    def test_stable_prices_zero_momentum(self) -> None:
        prices = [100.0] * 5
        result = price_momentum(prices, window=3)
        assert all(abs(v) < 0.01 for v in result)

    def test_increasing_prices_positive_momentum(self) -> None:
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = price_momentum(prices, window=2)
        assert any(v > 0 for v in result[1:])


class TestBuildFeatureMatrixExtended:
    def _record(self, **overrides) -> dict:
        base = {
            "price": 100.0,
            "base_price": 90.0,
            "competitor_price": 95.0,
            "demand": 1.0,
        }
        base.update(overrides)
        return base

    def test_empty_records_returns_empty(self) -> None:
        assert build_feature_matrix([]) == []

    def test_one_record_gives_one_row(self) -> None:
        result = build_feature_matrix([self._record()])
        assert len(result) == 1

    def test_each_row_is_list_of_floats(self) -> None:
        result = build_feature_matrix([self._record()])
        for val in result[0]:
            assert isinstance(val, float)

    def test_multiple_records_multiple_rows(self) -> None:
        records = [self._record(price=float(100 + i)) for i in range(5)]
        result = build_feature_matrix(records)
        assert len(result) == 5

    def test_all_rows_same_length(self) -> None:
        records = [self._record(price=float(100 + i)) for i in range(3)]
        result = build_feature_matrix(records)
        lengths = [len(row) for row in result]
        assert len(set(lengths)) == 1
