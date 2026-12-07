"""Tests for is_outlier_reading() in forge-guard validators."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.validators import is_outlier_reading

NORMAL = {
    "temperature": 75.0,
    "pressure": 50.0,
    "vibration": 3.0,
    "cycle_time": 30.0,
    "tool_wear": 20.0,
    "power_consumption": 100.0,
    "humidity": 50.0,
}


class TestIsOutlierReading:
    def test_normal_reading_not_outlier(self) -> None:
        assert not is_outlier_reading(NORMAL)

    def test_extreme_temperature_is_outlier(self) -> None:
        data = dict(NORMAL, temperature=299.9)
        assert is_outlier_reading(data)

    def test_zero_temperature_is_outlier(self) -> None:
        data = dict(NORMAL, temperature=-49.9)
        assert is_outlier_reading(data)

    def test_empty_dict_not_outlier(self) -> None:
        assert not is_outlier_reading({})

    def test_low_threshold_flags_moderate_reading(self) -> None:
        data = dict(NORMAL, temperature=250.0)
        assert is_outlier_reading(data, z_threshold=1.0)
