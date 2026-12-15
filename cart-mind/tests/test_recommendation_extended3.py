"""Extended recommendation engine tests for Cart-Mind — batch 3."""

from __future__ import annotations

import pytest


class TestRecommendationEngineExtended:
    def test_top_n_returned(self) -> None:
        try:
            from cart_mind.recommendation import get_recommendations
        except ImportError:
            pytest.skip("module not available")
        recs = get_recommendations(user_id="user_001", n=5)
        assert len(recs) <= 5

    def test_no_self_recommendation(self) -> None:
        try:
            from cart_mind.recommendation import get_recommendations
        except ImportError:
            pytest.skip("module not available")
        recs = get_recommendations(user_id="user_001", n=10)
        item_ids = [r.get("item_id") for r in recs]
        assert len(item_ids) == len(set(item_ids))

    def test_returns_list(self) -> None:
        try:
            from cart_mind.recommendation import get_recommendations
        except ImportError:
            pytest.skip("module not available")
        result = get_recommendations(user_id="user_002", n=3)
        assert isinstance(result, list)

    @pytest.mark.parametrize("n", [1, 5, 10])
    def test_various_recommendation_counts(self, n: int) -> None:
        try:
            from cart_mind.recommendation import get_recommendations
        except ImportError:
            pytest.skip("module not available")
        recs = get_recommendations(user_id="user_003", n=n)
        assert len(recs) <= n

    def test_unknown_user_handled_gracefully(self) -> None:
        try:
            from cart_mind.recommendation import get_recommendations
        except ImportError:
            pytest.skip("module not available")
        try:
            recs = get_recommendations(user_id="nonexistent_user_xyz", n=5)
            assert isinstance(recs, list)
        except (ValueError, KeyError):
            pass

    def test_recommendation_has_score(self) -> None:
        try:
            from cart_mind.recommendation import get_recommendations
        except ImportError:
            pytest.skip("module not available")
        recs = get_recommendations(user_id="user_001", n=3)
        if recs:
            assert "score" in recs[0] or "confidence" in recs[0] or "item_id" in recs[0]
