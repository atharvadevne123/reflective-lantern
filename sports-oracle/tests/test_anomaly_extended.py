"""Extended tests for sports-oracle anomaly detection module."""

from __future__ import annotations

import numpy as np
import pytest

from app.anomaly import iqr_anomalies, zscore_anomalies


class TestZscoreAnomaliesExtended:
    """Extended tests for Z-score anomaly detection."""

    def test_fewer_than_3_returns_empty(self):
        assert zscore_anomalies([1.0, 2.0]) == []
        assert zscore_anomalies([1.0]) == []
        assert zscore_anomalies([]) == []

    def test_exactly_3_values_processed(self):
        result = zscore_anomalies([1.0, 2.0, 100.0], threshold=2.0)
        assert isinstance(result, list)

    def test_no_anomalies_in_uniform_data(self):
        values = [5.0] * 20
        assert zscore_anomalies(values) == []

    def test_single_outlier_detected(self):
        values = [1.0] * 50 + [1000.0]
        result = zscore_anomalies(values, threshold=2.0)
        assert 50 in result

    def test_multiple_outliers_detected(self):
        values = [1.0] * 20 + [1000.0, -1000.0]
        result = zscore_anomalies(values, threshold=2.0)
        assert len(result) >= 2

    def test_returns_sorted_indices(self):
        values = [1000.0] + [1.0] * 20 + [-1000.0]
        result = zscore_anomalies(values, threshold=2.0)
        assert result == sorted(result)

    def test_all_indices_valid(self):
        values = [float(i) for i in range(50)] + [10000.0]
        result = zscore_anomalies(values, threshold=2.0)
        assert all(0 <= idx < len(values) for idx in result)

    def test_high_threshold_no_anomalies(self):
        values = [1.0] * 10 + [100.0]
        result = zscore_anomalies(values, threshold=100.0)
        assert result == []

    def test_low_threshold_more_anomalies(self):
        values = list(range(50))
        result_low = zscore_anomalies(values, threshold=1.0)
        result_high = zscore_anomalies(values, threshold=3.0)
        assert len(result_low) >= len(result_high)

    def test_constant_values_no_anomalies(self):
        values = [42.0] * 30
        assert zscore_anomalies(values) == []

    def test_returns_int_indices(self):
        values = list(range(10)) + [1000.0]
        result = zscore_anomalies(values, threshold=2.0)
        assert all(isinstance(i, int) for i in result)

    @pytest.mark.parametrize("threshold", [1.0, 2.0, 3.0, 5.0])
    def test_various_thresholds(self, threshold):
        values = [1.0] * 50 + [9999.0]
        result = zscore_anomalies(values, threshold=threshold)
        assert isinstance(result, list)


class TestIqrAnomaliesExtended:
    """Extended tests for IQR-based anomaly detection."""

    def test_fewer_than_4_returns_empty(self):
        assert iqr_anomalies([1.0, 2.0, 3.0]) == []
        assert iqr_anomalies([1.0, 2.0]) == []
        assert iqr_anomalies([]) == []

    def test_exactly_4_values_processed(self):
        result = iqr_anomalies([1.0, 2.0, 3.0, 100.0])
        assert isinstance(result, list)

    def test_outlier_beyond_fence_detected(self):
        values = [10.0] * 20 + [1000.0]
        result = iqr_anomalies(values, multiplier=1.5)
        assert 20 in result

    def test_no_outliers_in_uniform_data(self):
        values = [5.0] * 20
        assert iqr_anomalies(values) == []

    def test_negative_outlier_detected(self):
        values = [100.0] * 20 + [-1000.0]
        result = iqr_anomalies(values, multiplier=1.5)
        assert 20 in result

    def test_multiple_outliers(self):
        values = [10.0] * 20 + [1000.0, -1000.0]
        result = iqr_anomalies(values, multiplier=1.5)
        assert len(result) >= 2

    def test_returns_sorted_indices(self):
        values = [1000.0] + [5.0] * 20 + [-1000.0]
        result = iqr_anomalies(values, multiplier=1.5)
        assert result == sorted(result)

    def test_all_indices_valid(self):
        values = list(range(50)) + [10000.0]
        result = iqr_anomalies(values, multiplier=1.5)
        assert all(0 <= idx < len(values) for idx in result)

    def test_high_multiplier_fewer_anomalies(self):
        values = list(range(100))
        low = iqr_anomalies(values, multiplier=0.5)
        high = iqr_anomalies(values, multiplier=5.0)
        assert len(low) >= len(high)

    def test_zero_iqr_no_anomalies(self):
        values = [5.0] * 25
        assert iqr_anomalies(values) == []

    def test_returns_int_indices(self):
        values = list(range(10)) + [1000.0]
        result = iqr_anomalies(values)
        assert all(isinstance(i, int) for i in result)

    @pytest.mark.parametrize("multiplier", [0.5, 1.0, 1.5, 2.0, 3.0])
    def test_various_multipliers(self, multiplier):
        values = list(range(50))
        result = iqr_anomalies(values, multiplier=multiplier)
        assert isinstance(result, list)

    def test_gaussian_data_low_false_positives(self):
        rng = np.random.default_rng(42)
        values = rng.normal(0, 1, 500).tolist()
        result = iqr_anomalies(values, multiplier=3.0)
        assert len(result) < 50
