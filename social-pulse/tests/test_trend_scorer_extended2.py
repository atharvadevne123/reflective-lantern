"""Extended tests for trend scoring utilities."""

from __future__ import annotations

import pytest

from app.trend_scorer import (
    TrendScore,
    avg_score,
    filter_by_tier,
    get_trending_hashtags,
    median_score,
    rank_posts,
    score_distribution,
    score_post,
    top_n_posts,
)


def _post_kwargs(
    post_id: str = "p1",
    viral_prob: float = 0.7,
    followers: int = 10_000,
    hashtag_count: int = 2,
    has_media: bool = True,
    mention_count: int = 1,
) -> dict:
    return {
        "post_id": post_id,
        "viral_probability": viral_prob,
        "author_followers": followers,
        "hashtag_count": hashtag_count,
        "has_media": has_media,
        "mention_count": mention_count,
    }


def test_score_post_returns_trend_score() -> None:
    result = score_post(**_post_kwargs())
    assert isinstance(result, TrendScore)
    assert 0.0 <= result.trend_score <= 1.0


def test_score_post_tier_viral() -> None:
    result = score_post(**_post_kwargs(viral_prob=0.99, followers=1_000_000))
    assert result.tier == "Viral"


def test_score_post_tier_low() -> None:
    result = score_post(
        **_post_kwargs(
            viral_prob=0.05, followers=10, has_media=False, hashtag_count=0, mention_count=0
        )
    )
    assert result.tier == "Low"


def test_rank_posts_sorted_descending() -> None:
    scores = [
        score_post(**_post_kwargs("a", viral_prob=0.3)),
        score_post(**_post_kwargs("b", viral_prob=0.9)),
        score_post(**_post_kwargs("c", viral_prob=0.6)),
    ]
    ranked = rank_posts(scores)
    values = [r.trend_score for r in ranked]
    assert values == sorted(values, reverse=True)


def test_top_n_posts_returns_n() -> None:
    scores = [score_post(**_post_kwargs(str(i), viral_prob=i * 0.1)) for i in range(1, 6)]
    top = top_n_posts(scores, n=3)
    assert len(top) == 3


def test_filter_by_tier_viral() -> None:
    scores = [
        score_post(**_post_kwargs("a", viral_prob=0.99, followers=1_000_000)),
        score_post(
            **_post_kwargs(
                "b", viral_prob=0.1, followers=10, has_media=False, hashtag_count=0, mention_count=0
            )
        ),
    ]
    viral = filter_by_tier(scores, tier="Viral")
    assert len(viral) >= 1
    assert all(ts.tier == "Viral" for ts in viral)


def test_median_score_returns_float() -> None:
    scores = [score_post(**_post_kwargs(str(i), viral_prob=0.1 * i)) for i in range(1, 6)]
    m = median_score(scores)
    assert 0.0 <= m <= 1.0


def test_avg_score_single_post() -> None:
    ts = score_post(**_post_kwargs(viral_prob=0.5))
    result = avg_score([ts])
    assert result == pytest.approx(ts.trend_score)


def test_score_distribution_keys() -> None:
    scores = [score_post(**_post_kwargs(str(i), viral_prob=0.1 * i)) for i in range(1, 10)]
    dist = score_distribution(scores)
    assert set(dist.keys()).issubset({"Viral", "High", "Medium", "Low"})


def test_score_distribution_sums_to_total() -> None:
    scores = [score_post(**_post_kwargs(str(i), viral_prob=0.1 * i)) for i in range(1, 10)]
    dist = score_distribution(scores)
    assert sum(dist.values()) == len(scores)


def test_get_trending_hashtags_returns_list() -> None:
    posts = [
        {"post_id": "a", "text": "Hello #python #ai"},
        {"post_id": "b", "text": "World #python"},
    ]
    scores = [
        score_post(**_post_kwargs("a", viral_prob=0.8)),
        score_post(**_post_kwargs("b", viral_prob=0.6)),
    ]
    ranked = rank_posts(scores)
    tags = get_trending_hashtags(ranked, posts=posts, top_k=5)
    assert isinstance(tags, list)


def test_trend_score_to_dict() -> None:
    ts = score_post(**_post_kwargs())
    d = ts.to_dict()
    assert "trend_score" in d
    assert "tier" in d
    assert "post_id" in d
