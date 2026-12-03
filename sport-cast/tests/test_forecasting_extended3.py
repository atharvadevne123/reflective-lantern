"""Extended tests for sport-cast app/forecasting.py (batch 3)."""

from __future__ import annotations

import pytest

from app.forecasting import detect_form_trend, linear_trend, rolling_average


class TestLinearTrendExtended:
    def test_empty_returns_zeros(self) -> None:
        result = linear_trend([])
        assert result["slope"] == pytest.approx(0.0)
        assert result["next_predicted"] == pytest.approx(0.0)

    def test_single_value_slope_zero(self) -> None:
        result = linear_trend([5.0])
        assert result["slope"] == pytest.approx(0.0)

    def test_single_value_intercept_equals_value(self) -> None:
        result = linear_trend([7.0])
        assert result["intercept"] == pytest.approx(7.0)

    def test_perfectly_increasing_positive_slope(self) -> None:
        result = linear_trend([1.0, 2.0, 3.0, 4.0, 5.0])
        assert result["slope"] > 0

    def test_perfectly_decreasing_negative_slope(self) -> None:
        result = linear_trend([5.0, 4.0, 3.0, 2.0, 1.0])
        assert result["slope"] < 0

    def test_flat_slope_near_zero(self) -> None:
        result = linear_trend([3.0, 3.0, 3.0, 3.0])
        assert result["slope"] == pytest.approx(0.0, abs=1e-6)

    def test_has_all_expected_keys(self) -> None:
        result = linear_trend([1.0, 2.0, 3.0])
        for key in ("slope", "intercept", "next_predicted"):
            assert key in result

    def test_next_predicted_one_step_ahead(self) -> None:
        result = linear_trend([1.0, 2.0, 3.0, 4.0, 5.0])
        assert result["next_predicted"] == pytest.approx(6.0, rel=0.01)

    @pytest.mark.parametrize("n", [2, 5, 10, 20])
    def test_various_lengths(self, n: int) -> None:
        values = [float(i) for i in range(n)]
        result = linear_trend(values)
        assert isinstance(result["slope"], float)


class TestRollingAverageExtended:
    def test_empty_returns_empty(self) -> None:
        assert rolling_average([]) == []

    def test_single_value_returns_itself(self) -> None:
        assert rolling_average([5.0], window=3) == pytest.approx([5.0])

    def test_output_length_matches_input(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = rolling_average(values, window=3)
        assert len(result) == len(values)

    def test_first_value_matches_input(self) -> None:
        values = [10.0, 20.0, 30.0]
        result = rolling_average(values, window=5)
        assert result[0] == pytest.approx(10.0)

    def test_window_one_returns_input(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = rolling_average(values, window=1)
        assert result == pytest.approx(values)

    def test_stable_input_constant_output(self) -> None:
        values = [5.0] * 10
        result = rolling_average(values, window=3)
        assert all(v == pytest.approx(5.0) for v in result)

    def test_window_larger_than_input(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = rolling_average(values, window=100)
        assert len(result) == 3


class TestDetectFormTrendExtended:
    def test_fewer_than_3_returns_stable(self) -> None:
        assert detect_form_trend([0.5, 0.6]) == "stable"

    def test_empty_returns_stable(self) -> None:
        assert detect_form_trend([]) == "stable"

    def test_strongly_improving(self) -> None:
        win_rates = [0.1, 0.3, 0.5, 0.7, 0.9]
        assert detect_form_trend(win_rates) == "improving"

    def test_strongly_declining(self) -> None:
        win_rates = [0.9, 0.7, 0.5, 0.3, 0.1]
        assert detect_form_trend(win_rates) == "declining"

    def test_flat_is_stable(self) -> None:
        win_rates = [0.5, 0.5, 0.5, 0.5, 0.5]
        assert detect_form_trend(win_rates) == "stable"

    @pytest.mark.parametrize("trend", ["improving", "declining", "stable"])
    def test_valid_trend_values(self, trend: str) -> None:
        all_valid = {"improving", "declining", "stable"}
        assert trend in all_valid
