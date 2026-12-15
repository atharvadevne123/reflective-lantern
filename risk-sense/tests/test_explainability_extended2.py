"""Extended explainability tests for Risk-Sense — batch 2."""

from __future__ import annotations

import numpy as np
import pytest


class TestFeatureImportanceExtended:
    def test_importances_sum_to_one(self) -> None:
        try:
            from risk_sense.explainability import compute_feature_importances
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (200, 5))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        importances = compute_feature_importances(X, y, feature_names=["f1", "f2", "f3", "f4", "f5"])
        total = sum(importances.values())
        assert abs(total - 1.0) < 0.01

    def test_top_feature_has_highest_importance(self) -> None:
        try:
            from risk_sense.explainability import compute_feature_importances
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(99)
        X = rng.normal(0, 1, (300, 3))
        y = (X[:, 0] > 0).astype(int)
        importances = compute_feature_importances(X, y, feature_names=["dominant", "noise1", "noise2"])
        top_feature = max(importances, key=importances.get)
        assert top_feature == "dominant"

    def test_returns_dict(self) -> None:
        try:
            from risk_sense.explainability import compute_feature_importances
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(7)
        X = rng.normal(0, 1, (100, 3))
        y = rng.integers(0, 2, 100)
        result = compute_feature_importances(X, y, feature_names=["a", "b", "c"])
        assert isinstance(result, dict)

    def test_all_features_present_in_output(self) -> None:
        try:
            from risk_sense.explainability import compute_feature_importances
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(13)
        names = ["f1", "f2", "f3", "f4"]
        X = rng.normal(0, 1, (150, len(names)))
        y = rng.integers(0, 2, 150)
        result = compute_feature_importances(X, y, feature_names=names)
        assert all(name in result for name in names)

    @pytest.mark.parametrize("n_features", [2, 5, 10])
    def test_various_feature_counts(self, n_features: int) -> None:
        try:
            from risk_sense.explainability import compute_feature_importances
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(n_features)
        X = rng.normal(0, 1, (200, n_features))
        y = rng.integers(0, 2, 200)
        names = [f"feature_{i}" for i in range(n_features)]
        result = compute_feature_importances(X, y, feature_names=names)
        assert len(result) == n_features
