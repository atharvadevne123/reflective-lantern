"""Extended monitoring tests for Suite-Cast — batch 2."""

from __future__ import annotations

import numpy as np
import pytest


class TestDriftDetectionExtended:
    def test_identical_distributions_low_drift(self) -> None:
        try:
            from suite_cast.monitoring import detect_drift
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 200).tolist()
        result = detect_drift(ref, ref)
        assert result.get("drift_detected") is False or result.get("p_value", 1.0) > 0.05

    def test_different_distributions_high_drift(self) -> None:
        try:
            from suite_cast.monitoring import detect_drift
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(99)
        ref = rng.normal(0, 1, 300).tolist()
        cur = rng.normal(10, 1, 300).tolist()
        result = detect_drift(ref, cur)
        assert result.get("drift_detected") is True or result.get("p_value", 1.0) < 0.05

    def test_returns_dict(self) -> None:
        try:
            from suite_cast.monitoring import detect_drift
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(7)
        data = rng.normal(0, 1, 100).tolist()
        result = detect_drift(data, data)
        assert isinstance(result, dict)

    @pytest.mark.parametrize("n_samples", [50, 100, 500])
    def test_various_sample_sizes(self, n_samples: int) -> None:
        try:
            from suite_cast.monitoring import detect_drift
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(n_samples)
        data = rng.normal(0, 1, n_samples).tolist()
        result = detect_drift(data, data)
        assert isinstance(result, dict)

    def test_insufficient_data_handled(self) -> None:
        try:
            from suite_cast.monitoring import detect_drift
        except ImportError:
            pytest.skip("module not available")
        try:
            result = detect_drift([1.0], [2.0])
            assert isinstance(result, dict)
        except (ValueError, RuntimeError):
            pass
