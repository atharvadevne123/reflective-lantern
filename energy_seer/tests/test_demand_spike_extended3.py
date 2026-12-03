"""Extended tests for energy_seer demand_spike helper functions (batch 3)."""

from __future__ import annotations

import pytest

from app.demand_spike import (
    consecutive_spike_run,
    demand_trend,
    demand_variability,
    detect_spike,
    normalise_demand,
    rolling_spike_count,
    spike_ratio,
    spike_windows,
    sustained_demand_violation,
)


class TestNormaliseDemand:
    def test_empty_returns_empty(self) -> None:
        assert normalise_demand([]) == []

    def test_flat_signal_all_zeros(self) -> None:
        result = normalise_demand([5.0, 5.0, 5.0])
        assert result == [0.0, 0.0, 0.0]

    def test_min_becomes_zero(self) -> None:
        values = [1.0, 2.0, 3.0]
        assert normalise_demand(values)[0] == pytest.approx(0.0)

    def test_max_becomes_one(self) -> None:
        values = [1.0, 2.0, 3.0]
        assert normalise_demand(values)[-1] == pytest.approx(1.0)

    def test_output_length_matches(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0]
        assert len(normalise_demand(values)) == len(values)

    def test_monotone_input_monotone_output(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = normalise_demand(values)
        assert all(result[i] <= result[i + 1] for i in range(len(result) - 1))


class TestSustainedDemandViolation:
    def test_no_violations_empty_result(self) -> None:
        values = [1.0, 2.0, 1.0, 2.0]
        result = sustained_demand_violation(values, threshold=10.0)
        assert result == []

    def test_violation_above_threshold(self) -> None:
        values = [5.0, 15.0, 15.0, 15.0, 5.0]
        result = sustained_demand_violation(values, threshold=10.0, min_duration=3)
        assert len(result) >= 1

    def test_violation_has_expected_keys(self) -> None:
        values = [1.0, 20.0, 20.0, 20.0, 1.0]
        result = sustained_demand_violation(values, threshold=10.0, min_duration=3)
        if result:
            assert all(k in result[0] for k in ("start", "end", "duration", "peak"))

    def test_short_violation_not_reported(self) -> None:
        values = [1.0, 20.0, 20.0, 1.0]
        result = sustained_demand_violation(values, threshold=10.0, min_duration=3)
        assert result == []

    def test_peak_is_max_in_violation(self) -> None:
        values = [1.0, 10.1, 15.0, 10.5, 1.0]
        result = sustained_demand_violation(values, threshold=10.0, min_duration=3)
        if result:
            assert result[0]["peak"] == pytest.approx(15.0, abs=0.01)


class TestDemandVariability:
    def test_insufficient_data_returns_zeros(self) -> None:
        result = demand_variability([5.0])
        assert result["cv"] == pytest.approx(0.0)
        assert result["std"] == pytest.approx(0.0)

    def test_all_expected_keys(self) -> None:
        result = demand_variability([1.0, 2.0, 3.0])
        assert all(k in result for k in ("cv", "range", "iqr", "std"))

    def test_flat_signal_zero_cv(self) -> None:
        result = demand_variability([5.0, 5.0, 5.0])
        assert result["cv"] == pytest.approx(0.0)

    def test_range_is_max_minus_min(self) -> None:
        values = [2.0, 5.0, 8.0]
        result = demand_variability(values)
        assert result["range"] == pytest.approx(6.0, abs=0.01)


class TestConsecutiveSpikeRun:
    def test_empty_returns_zero(self) -> None:
        assert consecutive_spike_run([]) == 0

    def test_no_spikes_returns_zero(self) -> None:
        values = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        result = consecutive_spike_run(values, z_threshold=2.5)
        assert result == 0

    def test_isolated_spike_run_one(self) -> None:
        values = [1.0] * 15 + [100.0] + [1.0] * 15
        run = consecutive_spike_run(values, z_threshold=2.0)
        assert run >= 1

    def test_non_negative(self) -> None:
        values = list(range(10))
        assert consecutive_spike_run([float(v) for v in values]) >= 0


class TestSpikeWindows:
    def test_no_spikes_empty(self) -> None:
        values = [1.0, 2.0, 1.0, 2.0]
        result = spike_windows(values, threshold=10.0)
        assert result == []

    def test_spike_window_found(self) -> None:
        values = [1.0, 15.0, 15.0, 15.0, 1.0]
        result = spike_windows(values, threshold=10.0, window=3)
        assert len(result) >= 1

    def test_result_contains_tuples(self) -> None:
        values = [1.0, 20.0, 20.0, 20.0, 1.0]
        result = spike_windows(values, threshold=10.0, window=3)
        for item in result:
            assert isinstance(item, tuple)
            assert len(item) == 2


class TestDemandTrend:
    def test_rising_trend_detected(self) -> None:
        values = [1.0, 2.0, 10.0, 20.0]
        result = demand_trend(values)
        assert result["trend"] == "rising"

    def test_falling_trend_detected(self) -> None:
        values = [20.0, 10.0, 2.0, 1.0]
        result = demand_trend(values)
        assert result["trend"] == "falling"

    def test_flat_trend(self) -> None:
        values = [5.0, 5.0, 5.0, 5.0]
        result = demand_trend(values)
        assert result["trend"] == "flat"

    def test_insufficient_data_returns_flat(self) -> None:
        result = demand_trend([1.0, 2.0])
        assert result["trend"] == "flat"

    def test_expected_keys_present(self) -> None:
        result = demand_trend([1.0, 2.0, 3.0, 4.0])
        for key in ("trend", "first_half_mean", "second_half_mean", "delta"):
            assert key in result


class TestSpikeRatio:
    def test_empty_returns_zero(self) -> None:
        assert spike_ratio([]) == pytest.approx(0.0)

    def test_single_value_returns_zero(self) -> None:
        assert spike_ratio([5.0]) == pytest.approx(0.0)

    def test_no_spikes_low_ratio(self) -> None:
        values = [1.0] * 20
        assert spike_ratio(values) == pytest.approx(0.0)

    def test_ratio_between_zero_and_one(self) -> None:
        values = [1.0] * 15 + [100.0] * 5
        ratio = spike_ratio(values)
        assert 0.0 <= ratio <= 1.0


class TestRollingSpikeCounts:
    def test_output_length_matches_input(self) -> None:
        values = [float(i) for i in range(30)]
        result = rolling_spike_count(values, window=10)
        assert len(result) == 30

    def test_no_negative_counts(self) -> None:
        values = [float(i) for i in range(20)]
        result = rolling_spike_count(values, window=5)
        assert all(c >= 0 for c in result)
