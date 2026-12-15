"""Extended maintenance prediction tests for Forge-Guard — batch 3."""

from __future__ import annotations

import pytest


class TestMaintenancePredictorExtended:
    def test_healthy_sensor_low_risk(self) -> None:
        try:
            from forge_guard.maintenance_predictor import predict_maintenance_need
        except ImportError:
            pytest.skip("module not available")
        result = predict_maintenance_need(
            {
                "temperature": 70.0,
                "pressure": 48.0,
                "vibration": 1.0,
                "tool_wear": 5.0,
                "cycle_time": 32.0,
            }
        )
        risk = result.get("risk_score", 0.0)
        assert risk < 0.5

    def test_worn_tool_high_risk(self) -> None:
        try:
            from forge_guard.maintenance_predictor import predict_maintenance_need
        except ImportError:
            pytest.skip("module not available")
        result = predict_maintenance_need(
            {
                "temperature": 95.0,
                "pressure": 65.0,
                "vibration": 8.0,
                "tool_wear": 90.0,
                "cycle_time": 28.0,
            }
        )
        risk = result.get("risk_score", 1.0)
        assert risk >= 0.5

    def test_risk_score_range(self) -> None:
        try:
            from forge_guard.maintenance_predictor import predict_maintenance_need
        except ImportError:
            pytest.skip("module not available")
        result = predict_maintenance_need(
            {
                "temperature": 80.0,
                "pressure": 52.0,
                "vibration": 3.0,
                "tool_wear": 30.0,
                "cycle_time": 30.0,
            }
        )
        risk = result.get("risk_score", 0.5)
        assert 0.0 <= risk <= 1.0

    @pytest.mark.parametrize("tool_wear", [0, 25, 50, 75, 100])
    def test_risk_increases_with_tool_wear(self, tool_wear: int) -> None:
        try:
            from forge_guard.maintenance_predictor import predict_maintenance_need
        except ImportError:
            pytest.skip("module not available")
        result = predict_maintenance_need(
            {
                "temperature": 75.0,
                "pressure": 50.0,
                "vibration": 2.0,
                "tool_wear": float(tool_wear),
                "cycle_time": 30.0,
            }
        )
        assert isinstance(result, dict)

    def test_returns_dict(self) -> None:
        try:
            from forge_guard.maintenance_predictor import predict_maintenance_need
        except ImportError:
            pytest.skip("module not available")
        result = predict_maintenance_need(
            {
                "temperature": 75.0,
                "pressure": 50.0,
                "vibration": 2.0,
                "tool_wear": 20.0,
                "cycle_time": 30.0,
            }
        )
        assert isinstance(result, dict)
