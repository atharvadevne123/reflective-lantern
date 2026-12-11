"""Extended tests for temporal-pulse app/schemas.py (batch 3)."""

from __future__ import annotations

import math
from datetime import datetime

import pytest

from app.schemas import (
    AnomalyResult,
    BatchSensorReadings,
    DriftReport,
    ForecastResult,
    MetricsResponse,
    SensorReading,
)


class TestSensorReadingValidation:
    def test_valid_reading(self) -> None:
        r = SensorReading(
            sensor_id="s1",
            timestamp=datetime(2026, 1, 1, 12, 0),
            values={"temp": 25.0},
        )
        assert r.sensor_id == "s1"

    def test_empty_sensor_id_rejected(self) -> None:
        with pytest.raises(Exception):
            SensorReading(
                sensor_id="",
                timestamp=datetime(2026, 1, 1),
                values={"temp": 25.0},
            )

    def test_nan_value_rejected(self) -> None:
        with pytest.raises(Exception):
            SensorReading(
                sensor_id="s1",
                timestamp=datetime(2026, 1, 1),
                values={"temp": float("nan")},
            )

    def test_inf_value_rejected(self) -> None:
        with pytest.raises(Exception):
            SensorReading(
                sensor_id="s1",
                timestamp=datetime(2026, 1, 1),
                values={"temp": math.inf},
            )

    def test_negative_inf_rejected(self) -> None:
        with pytest.raises(Exception):
            SensorReading(
                sensor_id="s1",
                timestamp=datetime(2026, 1, 1),
                values={"temp": -math.inf},
            )

    def test_multiple_channels_valid(self) -> None:
        r = SensorReading(
            sensor_id="s1",
            timestamp=datetime(2026, 1, 1),
            values={"a": 1.0, "b": 2.0, "c": 3.0},
        )
        assert len(r.values) == 3

    def test_sensor_id_max_length_ok(self) -> None:
        SensorReading(
            sensor_id="x" * 64,
            timestamp=datetime(2026, 1, 1),
            values={"v": 1.0},
        )

    def test_sensor_id_too_long_rejected(self) -> None:
        with pytest.raises(Exception):
            SensorReading(
                sensor_id="x" * 65,
                timestamp=datetime(2026, 1, 1),
                values={"v": 1.0},
            )


class TestBatchSensorReadings:
    def _make_reading(self, sid: str = "s1") -> SensorReading:
        return SensorReading(
            sensor_id=sid,
            timestamp=datetime(2026, 1, 1),
            values={"temp": 25.0},
        )

    def test_default_horizon(self) -> None:
        batch = BatchSensorReadings(readings=[self._make_reading()])
        assert batch.horizon == 5

    def test_custom_horizon(self) -> None:
        batch = BatchSensorReadings(readings=[self._make_reading()], horizon=10)
        assert batch.horizon == 10

    def test_horizon_min_boundary(self) -> None:
        BatchSensorReadings(readings=[self._make_reading()], horizon=1)

    def test_horizon_max_boundary(self) -> None:
        BatchSensorReadings(readings=[self._make_reading()], horizon=100)

    def test_horizon_above_max_rejected(self) -> None:
        with pytest.raises(Exception):
            BatchSensorReadings(readings=[self._make_reading()], horizon=101)


class TestAnomalyResult:
    def test_valid_result(self) -> None:
        r = AnomalyResult(
            sensor_id="s1",
            timestamp=datetime(2026, 1, 1),
            anomaly_score=0.75,
            is_anomaly=True,
            threshold=0.5,
        )
        assert r.anomaly_score == 0.75

    def test_score_above_one_rejected(self) -> None:
        with pytest.raises(Exception):
            AnomalyResult(
                sensor_id="s1",
                timestamp=datetime(2026, 1, 1),
                anomaly_score=1.1,
                is_anomaly=False,
                threshold=0.5,
            )

    def test_score_below_zero_rejected(self) -> None:
        with pytest.raises(Exception):
            AnomalyResult(
                sensor_id="s1",
                timestamp=datetime(2026, 1, 1),
                anomaly_score=-0.1,
                is_anomaly=False,
                threshold=0.5,
            )


class TestDriftReport:
    def test_minimal_drift_report(self) -> None:
        r = DriftReport(feature="age", drift_detected=False)
        assert r.feature == "age"
        assert r.drift_detected is False

    def test_optional_fields_default_none(self) -> None:
        r = DriftReport(feature="x", drift_detected=True)
        assert r.ks_statistic is None
        assert r.p_value is None
        assert r.reason is None


class TestMetricsResponse:
    def test_minimal_metrics(self) -> None:
        m = MetricsResponse(total_predictions=100)
        assert m.total_predictions == 100
        assert m.anomaly_score_mean is None

    @pytest.mark.parametrize("count", [0, 1, 100, 10000])
    def test_various_prediction_counts(self, count: int) -> None:
        m = MetricsResponse(total_predictions=count)
        assert m.total_predictions == count
