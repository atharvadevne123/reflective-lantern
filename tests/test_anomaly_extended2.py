"""Extended tests for anomaly detection module."""
import pytest

from app.anomaly import (
    anomaly_rate,
    anomaly_summary,
    compute_severity,
    compute_z_score,
    flag_z_score_outliers,
)


class TestComputeZScore:
    def test_zero_deviation(self):
        assert compute_z_score(10.0, 10.0, 2.0) == pytest.approx(0.0)

    def test_positive_deviation(self):
        assert compute_z_score(14.0, 10.0, 2.0) == pytest.approx(2.0)

    def test_negative_deviation(self):
        assert compute_z_score(6.0, 10.0, 2.0) == pytest.approx(-2.0)

    def test_large_std(self):
        assert compute_z_score(10.0, 10.0, 100.0) == pytest.approx(0.0)


class TestComputeSeverity:
    def test_normal_value(self):
        ref = [10.0] * 20
        result = compute_severity(10.0, ref)
        assert result["severity"] == "none"
        assert result["z_flag"] is False

    def test_outlier_iqr_warning(self):
        ref = [10.0] * 20
        result = compute_severity(100.0, ref)
        assert result["severity"] in ("warning", "critical")

    def test_has_expected_keys(self):
        ref = list(range(1, 21))
        result = compute_severity(10.0, ref)
        assert "z_flag" in result
        assert "iqr_flag" in result
        assert "severity" in result


class TestAnomalyRate:
    def test_empty_list(self):
        assert anomaly_rate([]) == pytest.approx(0.0)

    def test_all_none(self):
        sevs = [{"severity": "none"}, {"severity": "none"}]
        assert anomaly_rate(sevs) == pytest.approx(0.0)

    def test_mixed(self):
        sevs = [{"severity": "critical"}, {"severity": "none"}, {"severity": "warning"}]
        assert anomaly_rate(sevs) == pytest.approx(2 / 3, rel=1e-3)

    def test_all_critical(self):
        sevs = [{"severity": "critical"}] * 5
        assert anomaly_rate(sevs) == pytest.approx(1.0)


class TestAnomalySummary:
    def test_counts_each_level(self):
        sevs = [
            {"severity": "critical"},
            {"severity": "none"},
            {"severity": "warning"},
            {"severity": "none"},
        ]
        result = anomaly_summary(sevs)
        assert result["none"] == 2
        assert result["warning"] == 1
        assert result["critical"] == 1


class TestFlagZScoreOutliers:
    def test_no_outliers(self):
        values = [10.0] * 10
        assert flag_z_score_outliers(values, 3.0) == []

    def test_detects_outlier_index(self):
        values = [10.0] * 8 + [100.0]
        result = flag_z_score_outliers(values, 2.0)
        assert 8 in result

    def test_threshold_sensitivity(self):
        values = [10.0] * 8 + [15.0]
        strict = flag_z_score_outliers(values, 1.0)
        lenient = flag_z_score_outliers(values, 5.0)
        assert len(strict) >= len(lenient)
