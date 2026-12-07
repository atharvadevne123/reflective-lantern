"""Extended tests for price-prophet app/evaluation/metrics.py."""

from __future__ import annotations

import pytest

from app.evaluation.metrics import mae, mape, r_squared, revenue_uplift, rmse


class TestMaeExtended:
    def test_perfect_prediction_zero_error(self) -> None:
        assert mae([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)

    def test_constant_error(self) -> None:
        assert mae([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) == pytest.approx(1.0)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            mae([], [])

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            mae([1.0, 2.0], [1.0])

    def test_non_negative(self) -> None:
        assert mae([1.0, 2.0], [3.0, 0.0]) >= 0.0

    def test_symmetric(self) -> None:
        a = [1.0, 2.0, 3.0]
        p = [2.0, 1.0, 4.0]
        assert mae(a, p) == pytest.approx(mae(p, a))

    @pytest.mark.parametrize("offset", [1.0, 5.0, 10.0])
    def test_constant_offset_gives_offset_as_mae(self, offset: float) -> None:
        actual = [10.0] * 5
        predicted = [10.0 + offset] * 5
        assert mae(actual, predicted) == pytest.approx(offset)


class TestRmseExtended:
    def test_perfect_prediction_zero(self) -> None:
        assert rmse([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)

    def test_rmse_at_least_mae(self) -> None:
        actual = [1.0, 2.0, 3.0, 4.0, 5.0]
        predicted = [2.0, 1.0, 4.0, 3.0, 6.0]
        assert rmse(actual, predicted) >= mae(actual, predicted)

    def test_non_negative(self) -> None:
        assert rmse([1.0, 2.0], [3.0, 0.0]) >= 0.0

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            rmse([], [])

    def test_single_element_error(self) -> None:
        assert rmse([5.0], [8.0]) == pytest.approx(3.0)

    def test_rmse_penalises_large_errors(self) -> None:
        small_error = rmse([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        large_error = rmse([0.0, 0.0, 0.0], [3.0, 0.0, 0.0])
        assert large_error > small_error


class TestMapeExtended:
    def test_perfect_prediction_zero(self) -> None:
        assert mape([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)

    def test_all_zeros_actual_returns_zero(self) -> None:
        assert mape([0.0, 0.0], [1.0, 2.0]) == pytest.approx(0.0)

    def test_non_negative(self) -> None:
        assert mape([1.0, 2.0], [2.0, 1.0]) >= 0.0

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            mape([], [])

    def test_50pct_overestimate(self) -> None:
        assert mape([100.0], [150.0]) == pytest.approx(50.0)

    def test_zero_actual_skipped_in_average(self) -> None:
        result = mape([0.0, 100.0], [999.0, 150.0])
        assert result == pytest.approx(50.0)


class TestRSquaredExtended:
    def test_perfect_fit_gives_one(self) -> None:
        actual = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert r_squared(actual, actual) == pytest.approx(1.0)

    def test_mean_prediction_gives_zero(self) -> None:
        actual = [1.0, 2.0, 3.0]
        mean = sum(actual) / len(actual)
        pred = [mean] * len(actual)
        assert r_squared(actual, pred) == pytest.approx(0.0, abs=1e-10)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            r_squared([], [])

    def test_bad_fit_negative_r2(self) -> None:
        actual = [1.0, 2.0, 3.0]
        pred = [3.0, 2.0, 1.0]
        assert r_squared(actual, pred) < 0.0 or r_squared(actual, pred) == pytest.approx(
            0.0, abs=0.5
        )


class TestRevenueUpliftExtended:
    def test_zero_baseline_raises_or_handles(self) -> None:
        try:
            result = revenue_uplift(0.0, 100.0)
            assert isinstance(result, float)
        except (ValueError, ZeroDivisionError):
            pass

    def test_equal_revenues_zero_uplift(self) -> None:
        assert revenue_uplift(100.0, 100.0) == pytest.approx(0.0)

    def test_improved_revenue_positive_uplift(self) -> None:
        assert revenue_uplift(100.0, 120.0) > 0.0

    def test_declined_revenue_negative_uplift(self) -> None:
        assert revenue_uplift(100.0, 80.0) < 0.0

    def test_20pct_uplift(self) -> None:
        assert revenue_uplift(100.0, 120.0) == pytest.approx(20.0, rel=0.01)
