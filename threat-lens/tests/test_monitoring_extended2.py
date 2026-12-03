"""Extended tests for threat-lens app/monitoring.py (batch 2)."""

from __future__ import annotations

import pytest

from app.monitoring import DRIFT_THRESHOLD, REFERENCE_WINDOW, compute_drift


class TestComputeDriftExtended:
    def test_identical_distributions_no_drift(self) -> None:
        data = [float(i) for i in range(50)]
        result = compute_drift(data, data)
        assert result["drift_detected"] is False

    def test_highly_different_distributions_drift(self) -> None:
        ref = [0.0] * 100
        cur = [100.0] * 100
        result = compute_drift(ref, cur)
        assert result["drift_detected"] is True

    def test_too_few_reference_no_drift(self) -> None:
        result = compute_drift([1.0], [1.0, 2.0, 3.0])
        assert result["drift_detected"] is False

    def test_too_few_current_no_drift(self) -> None:
        result = compute_drift([1.0, 2.0, 3.0], [1.0])
        assert result["drift_detected"] is False

    def test_has_all_expected_keys(self) -> None:
        result = compute_drift(list(range(20)), list(range(20)))
        for key in ("ks_statistic", "p_value", "drift_detected"):
            assert key in result

    def test_ks_statistic_non_negative(self) -> None:
        result = compute_drift(list(range(50)), list(range(50)))
        assert result["ks_statistic"] >= 0.0

    def test_p_value_between_zero_and_one(self) -> None:
        result = compute_drift(list(range(50)), list(range(50)))
        assert 0.0 <= result["p_value"] <= 1.0

    def test_p_value_one_for_identical(self) -> None:
        data = [1.0] * 50
        result = compute_drift(data, data)
        assert result["p_value"] == pytest.approx(1.0, abs=0.01)

    def test_drift_detected_is_bool(self) -> None:
        result = compute_drift(list(range(20)), list(range(20)))
        assert isinstance(result["drift_detected"], bool)

    def test_empty_reference_no_drift(self) -> None:
        result = compute_drift([], [1.0, 2.0])
        assert result["drift_detected"] is False

    def test_empty_current_no_drift(self) -> None:
        result = compute_drift([1.0, 2.0], [])
        assert result["drift_detected"] is False

    @pytest.mark.parametrize("size", [10, 50, 100, 200])
    def test_various_sample_sizes(self, size: int) -> None:
        data = [float(i) for i in range(size)]
        result = compute_drift(data, data)
        assert isinstance(result["ks_statistic"], float)


class TestMonitoringConstantsExtended:
    def test_reference_window_positive(self) -> None:
        assert REFERENCE_WINDOW > 0

    def test_drift_threshold_in_unit_interval(self) -> None:
        assert 0.0 < DRIFT_THRESHOLD < 1.0

    def test_reference_window_is_int(self) -> None:
        assert isinstance(REFERENCE_WINDOW, int)

    def test_drift_threshold_is_float(self) -> None:
        assert isinstance(DRIFT_THRESHOLD, float)
