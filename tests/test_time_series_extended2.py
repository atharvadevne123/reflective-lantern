"""Extended tests (batch 2) for app.time_series."""
import pytest

from app.time_series import (
    cumulative_consumption,
    daily_totals,
    detect_spikes,
    load_factor,
    simple_moving_average,
)


class TestSimpleMovingAverage:
    def test_flat_series_converges_to_value(self) -> None:
        result = simple_moving_average([10.0] * 10, window=3)
        # After the warm-up period, values should equal 10.0
        assert result[-1] == pytest.approx(10.0)
        assert result[2] == pytest.approx(10.0)

    def test_length_preserved(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = simple_moving_average(values, window=3)
        assert len(result) == len(values)

    def test_known_average(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = simple_moving_average(values, window=3)
        # Last position: (3+4+5)/3 = 4.0
        assert result[-1] == pytest.approx(4.0)


class TestCumulativeConsumption:
    def test_zero_series_all_zeros(self) -> None:
        result = cumulative_consumption([0.0] * 5)
        assert all(v == pytest.approx(0.0) for v in result)

    def test_monotonically_increasing(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        result = cumulative_consumption(values)
        for i in range(1, len(result)):
            assert result[i] >= result[i - 1]

    def test_last_element_equals_total(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = cumulative_consumption(values)
        assert result[-1] == pytest.approx(sum(values))


class TestDailyTotals:
    def test_full_days(self) -> None:
        values = [1.0] * 48  # 2 days of 24
        result = daily_totals(values, period=24)
        assert len(result) == 2
        assert all(v == pytest.approx(24.0) for v in result)

    def test_single_day(self) -> None:
        values = [2.0] * 24
        result = daily_totals(values)
        assert result[0] == pytest.approx(48.0)


class TestLoadFactor:
    def test_flat_load_one(self) -> None:
        assert load_factor([10.0] * 24) == pytest.approx(1.0)

    def test_peaky_load_less_than_one(self) -> None:
        values = [1.0] * 23 + [100.0]
        result = load_factor(values)
        assert result < 1.0

    def test_range(self) -> None:
        values = [i * 5.0 for i in range(1, 25)]
        result = load_factor(values)
        assert 0.0 < result <= 1.0


class TestDetectSpikes:
    def test_flat_series_no_spikes(self) -> None:
        values = [10.0] * 20
        result = detect_spikes(values)
        assert result == []

    def test_single_spike_detected(self) -> None:
        values = [10.0] * 20
        values[10] = 1000.0
        result = detect_spikes(values)
        assert 10 in result

    def test_returns_list_of_indices(self) -> None:
        values = [1.0] * 10
        result = detect_spikes(values)
        assert isinstance(result, list)
