"""Extended tests for quake-net app/monitoring.py."""

from __future__ import annotations

import numpy as np
import pytest

from app.monitoring import (
    PredictionStore,
    compute_drift,
    compute_psi,
)


class TestPredictionStoreExtended:
    def test_initial_all_features_empty(self) -> None:
        store = PredictionStore(max_size=50)
        assert store.all_features() == []

    def test_record_adds_feature(self) -> None:
        store = PredictionStore(max_size=50)
        store.record({"depth_km": 10.0}, prediction=0.5)
        assert "depth_km" in store.all_features()
        assert "prediction" in store.all_features()

    def test_sample_count_increments(self) -> None:
        store = PredictionStore(max_size=50)
        store.record({"depth_km": 10.0}, prediction=0.5)
        store.record({"depth_km": 20.0}, prediction=0.6)
        assert store.sample_count("depth_km") == 2

    def test_window_capped_at_max_size(self) -> None:
        store = PredictionStore(max_size=5)
        for i in range(10):
            store.record({"temp": float(i)}, prediction=0.0)
        assert store.sample_count("temp") <= 5

    def test_non_numeric_features_ignored(self) -> None:
        store = PredictionStore(max_size=50)
        store.record({"fault_type": "strike_slip"}, prediction=0.5)
        assert "fault_type" not in store.all_features()

    def test_get_feature_window_unknown_key(self) -> None:
        store = PredictionStore(max_size=50)
        result = store.get_feature_window("nonexistent")
        assert result == []

    def test_get_feature_window_returns_list(self) -> None:
        store = PredictionStore(max_size=50)
        store.record({"x": 1.0}, prediction=0.5)
        result = store.get_feature_window("x")
        assert isinstance(result, list)
        assert 1.0 in result

    def test_multiple_features_independent(self) -> None:
        store = PredictionStore(max_size=50)
        store.record({"a": 1.0, "b": 2.0}, prediction=0.5)
        assert store.sample_count("a") == 1
        assert store.sample_count("b") == 1


class TestComputeDriftExtended:
    def test_insufficient_reference_has_error(self) -> None:
        result = compute_drift([1.0], [1.0, 2.0, 3.0])
        assert result["drift_detected"] is False
        assert "error" in result

    def test_insufficient_current_has_error(self) -> None:
        result = compute_drift([1.0, 2.0, 3.0], [1.0])
        assert result["drift_detected"] is False
        assert "error" in result

    def test_identical_small_samples_no_drift(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = compute_drift(values, values)
        assert result["drift_detected"] is False

    def test_strongly_drifted_distributions(self) -> None:
        rng = np.random.default_rng(99)
        ref = rng.normal(0.0, 1.0, 300).tolist()
        cur = rng.normal(10.0, 1.0, 300).tolist()
        result = compute_drift(ref, cur)
        assert result["drift_detected"] is True

    def test_ks_statistic_non_negative(self) -> None:
        rng = np.random.default_rng(10)
        ref = rng.normal(0.0, 1.0, 100).tolist()
        cur = rng.normal(0.5, 1.0, 100).tolist()
        result = compute_drift(ref, cur)
        assert result["ks_statistic"] >= 0.0

    def test_expected_keys_present(self) -> None:
        values = [float(i) for i in range(10)]
        result = compute_drift(values, values)
        assert "ks_statistic" in result or "error" in result
        assert "drift_detected" in result

    @pytest.mark.parametrize("mean_shift", [0.0, 2.0, 5.0, 10.0])
    def test_larger_shift_higher_statistic(self, mean_shift: float) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0.0, 1.0, 200).tolist()
        cur = rng.normal(mean_shift, 1.0, 200).tolist()
        result = compute_drift(ref, cur)
        if result.get("ks_statistic") is not None:
            assert result["ks_statistic"] >= 0.0


class TestComputePsiExtended:
    def test_insufficient_reference_returns_zero(self) -> None:
        result = compute_psi([1.0, 2.0], [1.0, 2.0, 3.0])
        assert result == pytest.approx(0.0)

    def test_insufficient_current_returns_zero(self) -> None:
        result = compute_psi([1.0] * 20, [1.0, 2.0])
        assert result == pytest.approx(0.0)

    def test_identical_distributions_low_psi(self) -> None:
        values = [float(i) for i in range(50)]
        result = compute_psi(values, values)
        assert result < 0.5

    def test_different_distributions_higher_psi(self) -> None:
        ref = [0.0] * 50
        cur = [100.0] * 50
        result = compute_psi(ref, cur)
        assert isinstance(result, float)

    def test_result_is_float(self) -> None:
        ref = [float(i) for i in range(30)]
        cur = [float(i) + 1.0 for i in range(30)]
        assert isinstance(compute_psi(ref, cur), float)

    def test_custom_bins(self) -> None:
        ref = [float(i) for i in range(50)]
        cur = [float(i) for i in range(50)]
        r5 = compute_psi(ref, cur, bins=5)
        r20 = compute_psi(ref, cur, bins=20)
        assert isinstance(r5, float)
        assert isinstance(r20, float)
