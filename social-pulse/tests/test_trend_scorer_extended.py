"""Extended tests for social-pulse app/trend_scorer.py."""

from __future__ import annotations

import pytest

from app.trend_scorer import (
    TrendScore,
    avg_score,
    filter_by_tier,
    rank_posts,
    score_post,
    top_n_posts,
)


def _make_score(post_id: str = "p1", trend_score: float = 0.5, tier: str = "Medium") -> TrendScore:
    return TrendScore(
        post_id=post_id,
        viral_probability=0.5,
        engagement_potential=0.5,
        trend_score=trend_score,
        tier=tier,
    )


class TestTrendScoreExtended:
    def test_to_dict_has_all_keys(self) -> None:
        s = _make_score()
        d = s.to_dict()
        for key in ("post_id", "viral_probability", "engagement_potential", "trend_score", "tier"):
            assert key in d

    def test_to_dict_values_rounded(self) -> None:
        s = TrendScore("p", 0.123456, 0.654321, 0.333333, "Low")
        d = s.to_dict()
        assert d["viral_probability"] == pytest.approx(0.1235, abs=0.0001)

    def test_post_id_stored(self) -> None:
        s = _make_score(post_id="abc123")
        assert s.post_id == "abc123"


class TestScorePostExtended:
    def test_returns_trend_score(self) -> None:
        result = score_post("p1", 0.8, 1000, 3, True, 2)
        assert isinstance(result, TrendScore)

    def test_post_id_stored(self) -> None:
        result = score_post("my_post", 0.5, 500, 2, False, 1)
        assert result.post_id == "my_post"

    def test_trend_score_between_zero_and_one(self) -> None:
        result = score_post("p", 0.7, 10000, 5, True, 3)
        assert 0.0 <= result.trend_score <= 1.0

    def test_tier_valid(self) -> None:
        result = score_post("p", 0.7, 10000, 5, True, 3)
        assert result.tier in ("Viral", "High", "Medium", "Low")

    def test_viral_probability_stored(self) -> None:
        result = score_post("p", 0.75, 1000, 2, False, 0)
        assert result.viral_probability == pytest.approx(0.75)

    def test_zero_followers_valid(self) -> None:
        result = score_post("p", 0.5, 0, 0, False, 0)
        assert isinstance(result, TrendScore)

    def test_high_viral_probability_gives_higher_score(self) -> None:
        low = score_post("p", 0.1, 100, 1, False, 0)
        high = score_post("p", 0.9, 100, 1, False, 0)
        assert high.trend_score > low.trend_score


class TestRankPostsExtended:
    def test_empty_returns_empty(self) -> None:
        assert rank_posts([]) == []

    def test_ranked_descending_by_score(self) -> None:
        scores = [_make_score("a", 0.3), _make_score("b", 0.8), _make_score("c", 0.5)]
        ranked = rank_posts(scores)
        vals = [s.trend_score for s in ranked]
        assert vals == sorted(vals, reverse=True)

    def test_output_length_matches_input(self) -> None:
        scores = [_make_score(str(i), float(i) / 10) for i in range(5)]
        assert len(rank_posts(scores)) == 5


class TestTopNPostsExtended:
    def test_empty_returns_empty(self) -> None:
        assert top_n_posts([]) == []

    def test_n_respected(self) -> None:
        scores = [_make_score(str(i), float(i) / 10) for i in range(10)]
        assert len(top_n_posts(scores, n=3)) == 3

    def test_top_post_has_highest_score(self) -> None:
        scores = [_make_score("a", 0.9), _make_score("b", 0.3), _make_score("c", 0.6)]
        result = top_n_posts(scores, n=1)
        assert result[0].trend_score == pytest.approx(0.9)


class TestFilterByTierExtended:
    def test_empty_returns_empty(self) -> None:
        assert filter_by_tier([], "High") == []

    def test_filters_correctly(self) -> None:
        scores = [
            _make_score("a", tier="High"),
            _make_score("b", tier="Low"),
            _make_score("c", tier="High"),
        ]
        result = filter_by_tier(scores, "High")
        assert all(s.tier == "High" for s in result)
        assert len(result) == 2

    def test_no_match_returns_empty(self) -> None:
        scores = [_make_score("a", tier="Low")]
        assert filter_by_tier(scores, "Viral") == []


class TestAvgScoreExtended:
    def test_empty_returns_zero(self) -> None:
        assert avg_score([]) == pytest.approx(0.0)

    def test_single_score(self) -> None:
        scores = [_make_score(trend_score=0.7)]
        assert avg_score(scores) == pytest.approx(0.7)

    def test_average_correct(self) -> None:
        scores = [_make_score(trend_score=0.4), _make_score(trend_score=0.6)]
        assert avg_score(scores) == pytest.approx(0.5)
