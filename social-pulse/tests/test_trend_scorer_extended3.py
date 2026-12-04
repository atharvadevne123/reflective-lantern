"""Third extended test batch for social-pulse trend scoring utilities."""

from __future__ import annotations

import pytest

from app.trend_scorer import (
    TrendScore,
    avg_score,
    filter_by_tier,
    get_trending_hashtags,
    rank_posts,
    score_post,
    top_n_posts,
)


def _make_score(post_id: str, trend_score: float, tier: str = "Medium") -> TrendScore:
    return TrendScore(
        post_id=post_id,
        viral_probability=0.5,
        engagement_potential=0.5,
        trend_score=trend_score,
        tier=tier,
    )


class TestTrendScoreDataclass:
    def test_to_dict_has_required_keys(self):
        s = _make_score("p1", 0.75)
        d = s.to_dict()
        assert "post_id" in d
        assert "viral_probability" in d
        assert "engagement_potential" in d
        assert "trend_score" in d
        assert "tier" in d

    def test_to_dict_post_id_matches(self):
        s = _make_score("unique-id-123", 0.5)
        assert s.to_dict()["post_id"] == "unique-id-123"

    def test_to_dict_values_rounded(self):
        s = TrendScore("p", 0.123456, 0.654321, 0.333333, "Medium")
        d = s.to_dict()
        assert d["viral_probability"] == pytest.approx(0.1235, abs=1e-4)
        assert d["engagement_potential"] == pytest.approx(0.6543, abs=1e-4)

    def test_tier_attribute_stored(self):
        s = _make_score("p", 0.9, tier="Viral")
        assert s.tier == "Viral"


class TestScorePostExtended:
    def test_returns_trend_score(self):
        result = score_post("post-1", 0.8, 10000, 3, True, 2)
        assert isinstance(result, TrendScore)

    def test_viral_probability_stored(self):
        result = score_post("post-2", 0.95, 500000, 5, True, 10)
        assert result.viral_probability == pytest.approx(0.95)

    def test_post_id_stored(self):
        result = score_post("my-post-id", 0.5, 1000, 1, False, 0)
        assert result.post_id == "my-post-id"

    def test_trend_score_in_range(self):
        result = score_post("p", 0.7, 50000, 3, True, 5)
        assert 0.0 <= result.trend_score <= 1.0

    def test_tier_label_one_of_valid(self):
        result = score_post("p", 0.5, 10000, 2, False, 1)
        assert result.tier in {"Viral", "High", "Medium", "Low"}

    def test_high_viral_probability_tier_viral(self):
        result = score_post("p", 1.0, 1_000_000, 10, True, 20)
        assert result.tier in {"Viral", "High"}

    def test_low_viral_probability_tier_low(self):
        result = score_post("p", 0.0, 0, 0, False, 0)
        assert result.tier in {"Low", "Medium"}

    def test_zero_followers_no_error(self):
        result = score_post("p", 0.5, 0, 0, False, 0)
        assert isinstance(result, TrendScore)

    def test_engagement_potential_in_range(self):
        result = score_post("p", 0.6, 100000, 5, True, 3)
        assert 0.0 <= result.engagement_potential <= 1.0

    @pytest.mark.parametrize("viral_prob", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_various_viral_probabilities(self, viral_prob):
        result = score_post("p", viral_prob, 10000, 2, False, 1)
        assert 0.0 <= result.trend_score <= 1.0

    @pytest.mark.parametrize("followers", [0, 100, 10000, 1_000_000])
    def test_various_follower_counts(self, followers):
        result = score_post("p", 0.5, followers, 2, False, 1)
        assert isinstance(result, TrendScore)


class TestRankPostsExtended:
    def test_sorted_descending(self):
        scores = [_make_score(f"p{i}", float(i) / 10) for i in range(5)]
        ranked = rank_posts(scores)
        for i in range(len(ranked) - 1):
            assert ranked[i].trend_score >= ranked[i + 1].trend_score

    def test_empty_list_returns_empty(self):
        assert rank_posts([]) == []

    def test_single_item_unchanged(self):
        s = _make_score("only", 0.5)
        ranked = rank_posts([s])
        assert ranked[0].post_id == "only"

    def test_original_list_unmodified(self):
        scores = [_make_score(f"p{i}", float(i) / 10) for i in range(5)]
        original_order = [s.post_id for s in scores]
        rank_posts(scores)
        assert [s.post_id for s in scores] == original_order

    def test_ties_all_returned(self):
        scores = [_make_score(f"p{i}", 0.5) for i in range(5)]
        ranked = rank_posts(scores)
        assert len(ranked) == 5


class TestTopNPostsExtended:
    def test_returns_at_most_n(self):
        scores = [_make_score(f"p{i}", float(i) / 10) for i in range(10)]
        result = top_n_posts(scores, n=3)
        assert len(result) == 3

    def test_top_n_are_highest_scores(self):
        scores = [_make_score(f"p{i}", float(i) / 10) for i in range(10)]
        result = top_n_posts(scores, n=3)
        assert result[0].trend_score >= result[1].trend_score >= result[2].trend_score

    def test_n_larger_than_list(self):
        scores = [_make_score("p", 0.5)]
        result = top_n_posts(scores, n=100)
        assert len(result) == 1

    def test_empty_list(self):
        assert top_n_posts([], n=5) == []

    def test_default_n_10(self):
        scores = [_make_score(f"p{i}", float(i) / 20) for i in range(20)]
        result = top_n_posts(scores)
        assert len(result) == 10


class TestFilterByTierExtended:
    def test_filter_viral(self):
        scores = [
            _make_score("p1", 0.95, "Viral"),
            _make_score("p2", 0.5, "Medium"),
            _make_score("p3", 0.9, "Viral"),
        ]
        result = filter_by_tier(scores, "Viral")
        assert len(result) == 2
        assert all(s.tier == "Viral" for s in result)

    def test_case_insensitive(self):
        scores = [_make_score("p1", 0.5, "Medium")]
        assert len(filter_by_tier(scores, "medium")) == 1
        assert len(filter_by_tier(scores, "MEDIUM")) == 1

    def test_no_match_returns_empty(self):
        scores = [_make_score("p1", 0.5, "Low")]
        assert filter_by_tier(scores, "Viral") == []

    def test_empty_list(self):
        assert filter_by_tier([], "High") == []


class TestAvgScoreExtended:
    def test_empty_returns_zero(self):
        assert avg_score([]) == 0.0

    def test_single_score(self):
        result = avg_score([_make_score("p", 0.6)])
        assert result == pytest.approx(0.6)

    def test_average_calculation(self):
        scores = [_make_score(f"p{i}", float(i) / 4) for i in range(5)]
        result = avg_score(scores)
        assert result == pytest.approx(0.5)

    def test_all_zero_scores(self):
        scores = [_make_score(f"p{i}", 0.0) for i in range(5)]
        assert avg_score(scores) == 0.0


class TestGetTrendingHashtags:
    def test_extracts_hashtags_from_top_posts(self):
        scores = [_make_score("p1", 0.9), _make_score("p2", 0.8)]
        posts = [
            {"post_id": "p1", "text": "Hello #python #ai world"},
            {"post_id": "p2", "text": "Check out #python #ml"},
        ]
        result = get_trending_hashtags(scores, posts, top_k=2)
        assert "python" in result

    def test_returns_sorted_by_frequency(self):
        scores = [_make_score("p1", 0.9), _make_score("p2", 0.8), _make_score("p3", 0.7)]
        posts = [
            {"post_id": "p1", "text": "#a #b #b"},
            {"post_id": "p2", "text": "#b #c"},
            {"post_id": "p3", "text": "#a"},
        ]
        result = get_trending_hashtags(scores, posts, top_k=3)
        assert result[0] == "b"

    def test_no_matching_posts(self):
        scores = [_make_score("p1", 0.9)]
        posts = [{"post_id": "p2", "text": "#python"}]
        result = get_trending_hashtags(scores, posts, top_k=1)
        assert result == []

    def test_empty_text_no_hashtags(self):
        scores = [_make_score("p1", 0.9)]
        posts = [{"post_id": "p1", "text": ""}]
        result = get_trending_hashtags(scores, posts, top_k=1)
        assert result == []

    def test_empty_scores_empty_result(self):
        result = get_trending_hashtags([], [], top_k=5)
        assert result == []
