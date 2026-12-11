"""Extended tests for News-Guard app/monitoring.py (batch 2)."""

from __future__ import annotations

import pytest

from app.monitoring import compute_drift


class TestComputeDrift:
    def test_insufficient_current_no_drift(self) -> None:
        ref = [0.5] * 20
        cur = [0.5] * 5
        result = compute_drift(ref, cur)
        assert result["drift_detected"] is False
        assert result["ks_statistic"] == 0.0
        assert result["p_value"] == 1.0

    def test_has_note_on_insufficient(self) -> None:
        result = compute_drift([0.5] * 20, [0.5] * 5)
        assert "note" in result
        assert result["note"] == "insufficient_samples"

    def test_identical_distributions_no_drift(self) -> None:
        data = [float(i) / 100 for i in range(50)]
        result = compute_drift(data, data)
        assert result["drift_detected"] is False

    def test_very_different_distributions_drift(self) -> None:
        ref = [0.1] * 50
        cur = [0.9] * 50
        result = compute_drift(ref, cur)
        assert result["drift_detected"] is True

    def test_has_ks_statistic_key(self) -> None:
        ref = [float(i) / 100 for i in range(50)]
        cur = [float(i) / 100 for i in range(50)]
        result = compute_drift(ref, cur)
        assert "ks_statistic" in result

    def test_has_p_value_key(self) -> None:
        ref = [float(i) / 100 for i in range(50)]
        cur = [float(i) / 100 for i in range(50)]
        result = compute_drift(ref, cur)
        assert "p_value" in result

    def test_p_value_in_range(self) -> None:
        ref = [float(i) / 50 for i in range(50)]
        cur = [float(i) / 50 for i in range(50)]
        result = compute_drift(ref, cur)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_ks_statistic_in_range(self) -> None:
        ref = [0.1] * 20
        cur = [0.9] * 20
        result = compute_drift(ref, cur)
        assert 0.0 <= result["ks_statistic"] <= 1.0

    def test_exact_minimum_samples(self) -> None:
        ref = [0.5] * 10
        cur = [0.5] * 10
        result = compute_drift(ref, cur)
        assert "ks_statistic" in result
        assert result.get("note") is None

    @pytest.mark.parametrize(
        "current_size,should_have_note",
        [
            (5, True),
            (9, True),
            (10, False),
            (50, False),
        ],
    )
    def test_sample_size_threshold(self, current_size: int, should_have_note: bool) -> None:
        ref = [0.5] * 50
        cur = [0.5] * current_size
        result = compute_drift(ref, cur)
        assert ("note" in result) == should_have_note
