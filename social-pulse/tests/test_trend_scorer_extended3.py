"""Extended tests for batch_score_posts and weighted_avg_score in trend_scorer.py."""

from __future__ import annotations

import pytest

from app.trend_scorer import (
    TrendScore,
    avg_score,
    batch_score_posts,
    score_post,
    weighted_avg_score,
)


def _post(post_id: str = "p1", viral_prob: float = 0.5) -> dict:
    return {
        "post_id": post_id,
        "viral_probability": viral_prob,
        "author_followers": 1000,
        "hashtag_count": 2,
        "has_media": True,
        "mention_count": 1,
    }


def test_batch_score_posts_returns_sorted() -> None:
    posts = [_post("a", 0.3), _post("b", 0.9), _post("c", 0.6)]
    scored = batch_score_posts(posts)
    scores = [s.trend_score for s in scored]
    assert scores == sorted(scores, reverse=True)


def test_batch_score_posts_empty_list() -> None:
    assert batch_score_posts([]) == []


def test_batch_score_posts_count() -> None:
    posts = [_post(str(i)) for i in range(5)]
    scored = batch_score_posts(posts)
    assert len(scored) == 5


def test_batch_score_posts_post_ids_preserved() -> None:
    posts = [_post("x1"), _post("x2")]
    scored = batch_score_posts(posts)
    ids = {s.post_id for s in scored}
    assert ids == {"x1", "x2"}


def test_weighted_avg_score_equal_weights() -> None:
    posts = [_post(str(i), viral_prob=0.5) for i in range(3)]
    scored = batch_score_posts(posts)
    equal_weights = [1.0] * 3
    w_avg = weighted_avg_score(scored, weights=equal_weights)
    u_avg = avg_score(scored)
    assert w_avg == pytest.approx(u_avg, rel=1e-3)


def test_weighted_avg_score_no_weights_fallback() -> None:
    posts = [_post(str(i)) for i in range(3)]
    scored = batch_score_posts(posts)
    result = weighted_avg_score(scored)
    expected = avg_score(scored)
    assert result == pytest.approx(expected, rel=1e-3)


def test_weighted_avg_score_empty() -> None:
    assert weighted_avg_score([]) == 0.0


def test_weighted_avg_score_zero_total_weight_fallback() -> None:
    posts = [_post(str(i)) for i in range(2)]
    scored = batch_score_posts(posts)
    result = weighted_avg_score(scored, weights=[0.0, 0.0])
    expected = avg_score(scored)
    assert result == pytest.approx(expected, rel=1e-3)
