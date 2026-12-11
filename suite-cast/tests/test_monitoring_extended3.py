"""Extended tests for suite-cast app/monitoring.py (batch 3) — drift, severity."""

from __future__ import annotations

import pytest

from app.monitoring import compute_drift, drift_severity


class TestComputeDrift:
    def test_insufficient_reference(self) -> None:
        result = compute_drift([0.1, 0.2], list(range(10)))
        assert result["drift_detected"] is False
        assert result["reason"] == "insufficient_data"

    def test_insufficient_current(self) -> None:
        result = compute_drift(list(range(10)), [0.1, 0.2])
        assert result["drift_detected"] is False
        assert result["reason"] == "insufficient_data"

    def test_identical_distributions_no_drift(self) -> None:
        data = [float(i) / 10 for i in range(50)]
        result = compute_drift(data, data)
        assert result["drift_detected"] is False

    def test_very_different_distributions_drift(self) -> None:
        ref = [0.0] * 50
        cur = [1.0] * 50
        result = compute_drift(ref, cur)
        assert result["drift_detected"] is True

    def test_has_ks_statistic_key(self) -> None:
        data = [float(i) for i in range(20)]
        result = compute_drift(data, data)
        assert "ks_statistic" in result

    def test_has_p_value_key(self) -> None:
        data = [float(i) for i in range(20)]
        result = compute_drift(data, data)
        assert "p_value" in result

    def test_p_value_range(self) -> None:
        data = [float(i) for i in range(30)]
        result = compute_drift(data, data)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_ks_statistic_range(self) -> None:
        ref = [float(i) for i in range(30)]
        cur = [float(i) + 10 for i in range(30)]
        result = compute_drift(ref, cur)
        assert 0.0 <= result["ks_statistic"] <= 1.0

    def test_minimum_data_exactly_five(self) -> None:
        data = [0.1, 0.2, 0.3, 0.4, 0.5]
        result = compute_drift(data, data)
        assert "ks_statistic" in result
        assert result.get("reason") is None


class TestDriftSeverity:
    @pytest.mark.parametrize(
        "ks_val,expected",
        [
            (0.0, "none"),
            (0.09, "none"),
            (0.10, "mild"),
            (0.24, "mild"),
            (0.25, "moderate"),
            (0.49, "moderate"),
            (0.50, "severe"),
            (1.0, "severe"),
        ],
    )
    def test_severity_mapping(self, ks_val: float, expected: str) -> None:
        assert drift_severity(ks_val) == expected

    def test_zero_ks_is_none(self) -> None:
        assert drift_severity(0.0) == "none"

    def test_max_ks_is_severe(self) -> None:
        assert drift_severity(1.0) == "severe"
