"""Extended tests for energy_seer app/grid_report.py (batch 2)."""

from __future__ import annotations

import pytest

from app.grid_report import (
    generate_grid_report,
    report_status_code,
    summarise_alerts,
)


def _pred_stats(**overrides) -> dict:
    base = {"mean_kwh": 100.0, "std_kwh": 10.0, "count": 24}
    base.update(overrides)
    return base


def _no_drift() -> dict:
    return {"feature_a": {"drift_detected": False}, "feature_b": {"drift_detected": False}}


def _drift_on(feature: str) -> dict:
    return {feature: {"drift_detected": True}}


class TestGenerateGridReportExtended:
    def test_healthy_status_no_issues(self) -> None:
        result = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=0)
        assert result["status"] == "healthy"

    def test_has_all_expected_keys(self) -> None:
        result = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=0)
        for key in (
            "status",
            "window_hours",
            "anomaly_count",
            "anomaly_rate_per_hour",
            "drifted_features",
            "alerts",
            "recommendations",
            "prediction_stats",
        ):
            assert key in result

    def test_drift_causes_warning(self) -> None:
        result = generate_grid_report(_pred_stats(), _drift_on("cpu"), anomaly_count=0)
        assert result["status"] in ("warning", "critical")

    def test_drifted_features_listed(self) -> None:
        result = generate_grid_report(_pred_stats(), _drift_on("voltage"), anomaly_count=0)
        assert "voltage" in result["drifted_features"]

    def test_high_anomaly_rate_causes_warning(self) -> None:
        result = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=5, window_hours=24)
        assert result["status"] in ("warning", "critical")

    def test_very_high_anomaly_rate_causes_critical(self) -> None:
        result = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=20, window_hours=24)
        assert result["status"] == "critical"

    def test_anomaly_rate_per_hour_correct(self) -> None:
        result = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=12, window_hours=24)
        assert result["anomaly_rate_per_hour"] == pytest.approx(0.5, rel=1e-3)

    def test_no_issues_no_alerts(self) -> None:
        result = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=0)
        assert result["alerts"] == []

    def test_drift_adds_recommendation(self) -> None:
        result = generate_grid_report(_pred_stats(), _drift_on("x"), anomaly_count=0)
        assert len(result["recommendations"]) > 0

    def test_high_variance_adds_alert(self) -> None:
        stats = _pred_stats(mean_kwh=10.0, std_kwh=100.0)
        result = generate_grid_report(stats, _no_drift(), anomaly_count=0)
        assert len(result["alerts"]) > 0

    def test_window_hours_stored(self) -> None:
        result = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=0, window_hours=48)
        assert result["window_hours"] == 48

    def test_prediction_stats_passed_through(self) -> None:
        stats = _pred_stats(mean_kwh=42.0)
        result = generate_grid_report(stats, _no_drift(), anomaly_count=0)
        assert result["prediction_stats"]["mean_kwh"] == pytest.approx(42.0)


class TestSummariseAlertsExtended:
    def test_no_alerts_returns_no_alerts_string(self) -> None:
        report = generate_grid_report(_pred_stats(), _no_drift(), anomaly_count=0)
        assert summarise_alerts(report) == "No alerts."

    def test_alerts_formatted_with_dashes(self) -> None:
        report = generate_grid_report(_pred_stats(), _drift_on("x"), anomaly_count=0)
        summary = summarise_alerts(report)
        assert summary.startswith("- ")

    def test_multiple_alerts_on_separate_lines(self) -> None:
        report = generate_grid_report(
            _pred_stats(mean_kwh=10.0, std_kwh=100.0), _drift_on("x"), anomaly_count=10
        )
        lines = summarise_alerts(report).strip().split("\n")
        assert len(lines) >= 2

    def test_empty_report_no_alerts(self) -> None:
        assert summarise_alerts({"alerts": []}) == "No alerts."


class TestReportStatusCodeExtended:
    def test_healthy_gives_200(self) -> None:
        assert report_status_code({"status": "healthy"}) == 200

    def test_warning_gives_non_200(self) -> None:
        code = report_status_code({"status": "warning"})
        assert code != 200

    def test_critical_gives_non_200(self) -> None:
        code = report_status_code({"status": "critical"})
        assert code != 200

    @pytest.mark.parametrize(
        "status,expected", [("healthy", 200), ("warning", 207), ("critical", 503)]
    )
    def test_status_to_code_mapping(self, status: str, expected: int) -> None:
        assert report_status_code({"status": status}) == expected
