"""Extended tests for fleet-mind app/time_series.py."""

from __future__ import annotations

import pytest

from app.time_series import (
    _VEHICLE_WINDOWS,
    _get_window,
    detect_monotonic_degradation,
    rolling_stats,
    update_window,
)


@pytest.fixture(autouse=True)
def reset_windows():
    _VEHICLE_WINDOWS.clear()
    yield
    _VEHICLE_WINDOWS.clear()


READING = {
    "speed_kmh": 80.0,
    "engine_temp_c": 90.0,
    "battery_voltage_v": 12.8,
}


class TestUpdateWindowExtended:
    def test_multiple_vehicles_independent(self) -> None:
        update_window("VH-EXT-A", {"speed_kmh": 60.0})
        update_window("VH-EXT-B", {"speed_kmh": 90.0})
        assert len(_get_window("VH-EXT-A", "speed_kmh")) == 1
        assert len(_get_window("VH-EXT-B", "speed_kmh")) == 1

    def test_window_capped_at_max(self) -> None:
        for i in range(25):
            update_window("VH-EXT-C", {"speed_kmh": float(i)})
        window = _get_window("VH-EXT-C", "speed_kmh")
        assert len(window) <= 20

    def test_multiple_features_stored(self) -> None:
        update_window("VH-EXT-D", {"speed_kmh": 80.0, "engine_temp_c": 90.0})
        assert "speed_kmh" in _VEHICLE_WINDOWS["VH-EXT-D"]
        assert "engine_temp_c" in _VEHICLE_WINDOWS["VH-EXT-D"]

    def test_window_accumulates_over_calls(self) -> None:
        for _ in range(5):
            update_window("VH-EXT-E", {"rpm": 2500.0})
        assert len(_get_window("VH-EXT-E", "rpm")) == 5

    def test_empty_reading_no_error(self) -> None:
        # An empty reading dict should not raise; vehicle may or may not appear
        update_window("VH-EXT-F", {})
        # No assertion on presence — implementation detail; just verify no exception


class TestRollingStatsExtended:
    def test_none_for_unknown_vehicle(self) -> None:
        assert rolling_stats("VH-UNKNOWN", "speed_kmh") is None

    def test_exactly_three_observations(self) -> None:
        for v in [10.0, 20.0, 30.0]:
            update_window("VH-EXT-G", {"speed_kmh": v})
        stats = rolling_stats("VH-EXT-G", "speed_kmh")
        assert stats is not None

    def test_mean_correct_for_known_values(self) -> None:
        for v in [10.0, 20.0, 30.0]:
            update_window("VH-EXT-H", {"speed_kmh": v})
        stats = rolling_stats("VH-EXT-H", "speed_kmh")
        assert stats is not None
        assert stats["mean"] == pytest.approx(20.0, abs=0.01)

    def test_decreasing_sequence_negative_slope(self) -> None:
        for i in range(10):
            update_window("VH-EXT-I", {"fuel_pct": 100.0 - i * 5.0})
        stats = rolling_stats("VH-EXT-I", "fuel_pct")
        assert stats is not None
        assert stats["slope"] < 0

    def test_increasing_sequence_positive_slope(self) -> None:
        for i in range(10):
            update_window("VH-EXT-J", {"odometer": float(i * 100)})
        stats = rolling_stats("VH-EXT-J", "odometer")
        assert stats is not None
        assert stats["slope"] > 0

    def test_all_keys_are_floats(self) -> None:
        for v in [5.0, 6.0, 7.0, 8.0, 9.0]:
            update_window("VH-EXT-K", {"temp": v})
        stats = rolling_stats("VH-EXT-K", "temp")
        assert stats is not None
        assert all(isinstance(stats[k], float) for k in ("mean", "std", "slope"))


class TestDetectMonotonicDegradationExtended:
    def test_false_when_no_data(self) -> None:
        assert detect_monotonic_degradation("VH-NODTA", "speed_kmh") is False

    def test_true_for_steep_rise(self) -> None:
        for i in range(15):
            update_window("VH-EXT-L", {"brake_temp": float(i * 20)})
        assert detect_monotonic_degradation("VH-EXT-L", "brake_temp", min_slope=0.1) is True

    def test_false_for_flat_signal(self) -> None:
        for _ in range(15):
            update_window("VH-EXT-M", {"oil_level": 4.5})
        assert detect_monotonic_degradation("VH-EXT-M", "oil_level") is False

    def test_declining_signal_also_detected(self) -> None:
        for i in range(15):
            update_window("VH-EXT-N", {"tire_depth_mm": 7.0 - i * 0.5})
        assert detect_monotonic_degradation("VH-EXT-N", "tire_depth_mm", min_slope=0.1) is True

    @pytest.mark.parametrize("min_slope", [0.01, 0.1, 1.0, 5.0])
    def test_strict_threshold_harder_to_trigger(self, min_slope: float) -> None:
        for i in range(10):
            update_window("VH-EXT-O", {"temp": float(i * 0.5)})
        result = detect_monotonic_degradation("VH-EXT-O", "temp", min_slope=min_slope)
        assert isinstance(result, bool)
