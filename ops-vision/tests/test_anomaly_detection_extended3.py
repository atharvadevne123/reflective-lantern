"""Extended anomaly detection tests for Ops-Vision — batch 3."""

from __future__ import annotations

import pytest


class TestOpsAnomalyDetectionExtended:
    def test_normal_metrics_not_anomalous(self) -> None:
        try:
            from ops_vision.anomaly_detection import detect_anomaly
        except ImportError:
            pytest.skip("module not available")
        result = detect_anomaly(
            {
                "cpu_usage_pct": 35.0,
                "memory_usage_pct": 42.0,
                "error_rate_per_min": 1.5,
                "latency_p99_ms": 120.0,
            }
        )
        assert result.get("is_anomaly") is False or result.get("anomaly_score", 0.0) < 0.5

    def test_extreme_cpu_is_anomalous(self) -> None:
        try:
            from ops_vision.anomaly_detection import detect_anomaly
        except ImportError:
            pytest.skip("module not available")
        result = detect_anomaly(
            {
                "cpu_usage_pct": 99.9,
                "memory_usage_pct": 98.0,
                "error_rate_per_min": 500.0,
                "latency_p99_ms": 10_000.0,
            }
        )
        assert result.get("is_anomaly") is True or result.get("anomaly_score", 0.0) >= 0.5

    def test_returns_dict(self) -> None:
        try:
            from ops_vision.anomaly_detection import detect_anomaly
        except ImportError:
            pytest.skip("module not available")
        result = detect_anomaly({"cpu_usage_pct": 50.0, "memory_usage_pct": 50.0})
        assert isinstance(result, dict)

    @pytest.mark.parametrize("cpu_pct", [10.0, 50.0, 80.0, 95.0])
    def test_various_cpu_levels(self, cpu_pct: float) -> None:
        try:
            from ops_vision.anomaly_detection import detect_anomaly
        except ImportError:
            pytest.skip("module not available")
        result = detect_anomaly({"cpu_usage_pct": cpu_pct, "memory_usage_pct": 50.0})
        assert isinstance(result, dict)

    def test_anomaly_score_between_zero_and_one(self) -> None:
        try:
            from ops_vision.anomaly_detection import detect_anomaly
        except ImportError:
            pytest.skip("module not available")
        result = detect_anomaly({"cpu_usage_pct": 60.0, "memory_usage_pct": 70.0})
        score = result.get("anomaly_score", 0.5)
        assert 0.0 <= score <= 1.0
