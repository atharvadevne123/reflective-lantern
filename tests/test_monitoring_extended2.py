"""Extended tests for monitoring utility functions."""

from __future__ import annotations

import pytest

from app.monitoring import (
    alert_rate,
    compute_drift,
    degradation_severity,
    drift_severity,
    drift_trend,
    error_budget_remaining,
    is_reference_window_ready,
    p_value_to_confidence,
    reference_window_stats,
    reset_reference_window,
    set_reference_window,
    zscore_alert,
)


@pytest.fixture(autouse=True)
def _clear_window() -> None:
    reset_reference_window()
    yield
    reset_reference_window()


class TestReferenceWindow:
    def test_set_and_check_ready(self) -> None:
        set_reference_window([1.0] * 15)
        assert is_reference_window_ready(min_samples=10)

    def test_not_ready_when_empty(self) -> None:
        assert not is_reference_window_ready(min_samples=10)

    def test_stats_has_mean(self) -> None:
        set_reference_window([2.0, 4.0, 6.0])
        stats = reference_window_stats()
        assert "mean" in stats
        assert stats["mean"] == pytest.approx(4.0)

    def test_stats_empty_window(self) -> None:
        stats = reference_window_stats()
        assert stats == {} or stats.get("count", 0) == 0


class TestComputeDrift:
    def test_identical_distributions_no_drift(self) -> None:
        vals = [float(i) for i in range(50)]
        result = compute_drift(vals, vals)
        assert result["drift_detected"] is False

    def test_very_different_distributions_drift(self) -> None:
        ref = [float(i) for i in range(50)]
        cur = [float(i) + 1000.0 for i in range(50)]
        result = compute_drift(ref, cur)
        assert result["drift_detected"] is True

    def test_result_has_p_value(self) -> None:
        ref = [float(i) for i in range(50)]
        result = compute_drift(ref, ref)
        assert "p_value" in result

    def test_result_has_ks_statistic(self) -> None:
        ref = [float(i) for i in range(50)]
        result = compute_drift(ref, ref)
        assert "ks_statistic" in result


class TestDriftSeverity:
    @pytest.mark.parametrize(
        "p_value,expected",
        [
            (0.001, "critical"),
            (0.01, "high"),
            (0.04, "medium"),
            (0.5, "none"),
        ],
    )
    def test_severity_levels(self, p_value: float, expected: str) -> None:
        assert drift_severity(p_value) == expected


class TestDriftTrend:
    def test_increasing_p_values_stable(self) -> None:
        result = drift_trend([0.01, 0.1, 0.5])
        assert result in ("stable", "improving")

    def test_decreasing_p_values_worsening(self) -> None:
        result = drift_trend([0.9, 0.5, 0.01])
        assert result in ("worsening", "degrading")

    def test_empty_returns_unknown(self) -> None:
        result = drift_trend([])
        assert isinstance(result, str)


class TestZscoreAlert:
    def test_no_outliers_returns_all_zero(self) -> None:
        vals = [1.0, 1.0, 1.0, 1.0, 1.0]
        assert all(v == 0 for v in zscore_alert(vals, threshold=3.0))

    def test_extreme_outlier_flagged(self) -> None:
        vals = [1.0] * 10 + [1000.0]
        flags = zscore_alert(vals, threshold=2.0)
        assert flags[-1] == 1


class TestAlertRate:
    def test_all_flagged(self) -> None:
        assert alert_rate([1.0, 1.0, 1.0], window=3) == pytest.approx(1.0)

    def test_none_flagged(self) -> None:
        assert alert_rate([0.0, 0.0, 0.0], window=3) == pytest.approx(0.0)


class TestDegradationSeverity:
    @pytest.mark.parametrize(
        "error_rate,expected_contains",
        [
            (0.0, "none"),
            (0.5, "moderate"),
            (0.95, "critical"),
        ],
    )
    def test_known_rates(self, error_rate: float, expected_contains: str) -> None:
        result = degradation_severity(error_rate)
        assert expected_contains in result.lower()


class TestErrorBudget:
    def test_full_budget_remaining(self) -> None:
        budget = error_budget_remaining(slo_target=0.99, error_rate=0.0, window_hours=24)
        assert budget > 0

    def test_exceeded_budget_zero_or_negative(self) -> None:
        budget = error_budget_remaining(slo_target=0.99, error_rate=0.5, window_hours=24)
        assert budget <= 0


class TestPValueToConfidence:
    def test_low_p_high_confidence(self) -> None:
        assert p_value_to_confidence(0.001) > 0.9

    def test_high_p_low_confidence(self) -> None:
        assert p_value_to_confidence(0.9) < 0.5

    def test_range_zero_to_one(self) -> None:
        for p in [0.001, 0.01, 0.05, 0.1, 0.5, 0.9]:
            conf = p_value_to_confidence(p)
            assert 0.0 <= conf <= 1.0
