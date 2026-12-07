"""Fourth extended batch of tests for sport-cast forecasting utilities."""

from __future__ import annotations

import pytest

from app.forecasting import (
    detect_form_trend,
    linear_trend,
    rolling_average,
)


class TestLinearTrend:
    def test_empty_returns_zeros(self):
        result = linear_trend([])
        assert result["slope"] == 0.0
        assert result["intercept"] == 0.0
        assert result["next_predicted"] == 0.0

    def test_single_value(self):
        result = linear_trend([5.0])
        assert result["slope"] == 0.0
        assert result["intercept"] == pytest.approx(5.0)

    def test_rising_sequence_positive_slope(self):
        result = linear_trend([1.0, 2.0, 3.0, 4.0, 5.0])
        assert result["slope"] > 0

    def test_falling_sequence_negative_slope(self):
        result = linear_trend([5.0, 4.0, 3.0, 2.0, 1.0])
        assert result["slope"] < 0

    def test_flat_sequence_zero_slope(self):
        result = linear_trend([3.0, 3.0, 3.0, 3.0])
        assert result["slope"] == pytest.approx(0.0, abs=1e-6)

    def test_has_all_keys(self):
        result = linear_trend([1.0, 2.0, 3.0])
        assert set(result.keys()) == {"slope", "intercept", "next_predicted"}

    def test_next_predicted_beyond_last(self):
        result = linear_trend([1.0, 2.0, 3.0])
        assert result["next_predicted"] > result["intercept"]

    def test_returns_floats(self):
        result = linear_trend([1.0, 2.0, 3.0])
        assert isinstance(result["slope"], float)
        assert isinstance(result["intercept"], float)
        assert isinstance(result["next_predicted"], float)


class TestRollingAverage:
    def test_empty_returns_empty(self):
        assert rolling_average([]) == []

    def test_window_one_returns_values(self):
        values = [1.0, 2.0, 3.0]
        result = rolling_average(values, window=1)
        assert result == pytest.approx(values)

    def test_length_preserved(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = rolling_average(values, window=3)
        assert len(result) == len(values)

    def test_first_element_equal_first_value(self):
        values = [10.0, 20.0, 30.0]
        result = rolling_average(values, window=3)
        assert result[0] == pytest.approx(10.0)

    def test_full_window_average_correct(self):
        values = [1.0, 2.0, 3.0]
        result = rolling_average(values, window=3)
        assert result[-1] == pytest.approx(2.0)

    def test_constant_series_unchanged(self):
        values = [5.0, 5.0, 5.0, 5.0]
        result = rolling_average(values)
        assert all(v == pytest.approx(5.0) for v in result)

    @pytest.mark.parametrize("window", [1, 2, 3, 5])
    def test_various_windows(self, window):
        values = [float(i) for i in range(10)]
        result = rolling_average(values, window=window)
        assert len(result) == len(values)


class TestDetectFormTrend:
    def test_too_short_returns_stable(self):
        assert detect_form_trend([0.5, 0.6]) == "stable"

    def test_empty_returns_stable(self):
        assert detect_form_trend([]) == "stable"

    def test_rising_trend_improving(self):
        result = detect_form_trend([0.2, 0.4, 0.6, 0.8, 1.0])
        assert result == "improving"

    def test_falling_trend_declining(self):
        result = detect_form_trend([1.0, 0.8, 0.6, 0.4, 0.2])
        assert result == "declining"

    def test_flat_trend_stable(self):
        result = detect_form_trend([0.5, 0.5, 0.5, 0.5, 0.5])
        assert result == "stable"

    def test_valid_trend_values(self):
        for rates in [
            [0.3, 0.5, 0.7],
            [0.7, 0.5, 0.3],
            [0.5, 0.5, 0.5],
        ]:
            result = detect_form_trend(rates)
            assert result in ("improving", "declining", "stable")

    @pytest.mark.parametrize(
        "rates,expected",
        [
            ([0.1, 0.5, 0.9], "improving"),
            ([0.9, 0.5, 0.1], "declining"),
            ([0.5, 0.51, 0.49], "stable"),
        ],
    )
    def test_specific_patterns(self, rates, expected):
        assert detect_form_trend(rates) == expected
