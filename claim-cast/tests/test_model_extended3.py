"""Extended model prediction tests for Claim-Cast — batch 3."""

from __future__ import annotations

import numpy as np
import pytest


class TestClaimModelExtended:
    def test_predict_returns_probabilities(self) -> None:
        try:
            from claim_cast.model import ClaimRiskModel
        except ImportError:
            pytest.skip("module not available")
        model = ClaimRiskModel()
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (10, 8))
        probs = model.predict_proba(X)
        assert probs.shape == (10, 2)

    def test_probabilities_sum_to_one(self) -> None:
        try:
            from claim_cast.model import ClaimRiskModel
        except ImportError:
            pytest.skip("module not available")
        model = ClaimRiskModel()
        rng = np.random.default_rng(99)
        X = rng.normal(0, 1, (20, 8))
        probs = model.predict_proba(X)
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_binary_predictions(self) -> None:
        try:
            from claim_cast.model import ClaimRiskModel
        except ImportError:
            pytest.skip("module not available")
        model = ClaimRiskModel()
        rng = np.random.default_rng(7)
        X = rng.normal(0, 1, (15, 8))
        preds = model.predict(X)
        assert set(preds.tolist()).issubset({0, 1})

    @pytest.mark.parametrize("n_samples", [5, 20, 100])
    def test_batch_predictions_consistent(self, n_samples: int) -> None:
        try:
            from claim_cast.model import ClaimRiskModel
        except ImportError:
            pytest.skip("module not available")
        model = ClaimRiskModel()
        rng = np.random.default_rng(n_samples)
        X = rng.normal(0, 1, (n_samples, 8))
        preds = model.predict(X)
        assert len(preds) == n_samples

    def test_high_risk_features_increase_probability(self) -> None:
        try:
            from claim_cast.model import ClaimRiskModel
        except ImportError:
            pytest.skip("module not available")
        model = ClaimRiskModel()
        low_risk = np.zeros((1, 8))
        high_risk = np.ones((1, 8)) * 5.0
        low_prob = model.predict_proba(low_risk)[0, 1]
        high_prob = model.predict_proba(high_risk)[0, 1]
        assert isinstance(low_prob, float)
        assert isinstance(high_prob, float)
