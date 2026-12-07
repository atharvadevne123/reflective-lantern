"""Tests for median_score() in social-pulse trend_scorer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.trend_scorer import TrendScore, median_score


def _make(score: float) -> TrendScore:
    return TrendScore(
        post_id="p",
        viral_probability=score,
        engagement_potential=score,
        trend_score=score,
        tier="Medium",
    )


class TestMedianScore:
    def test_empty_returns_zero(self) -> None:
        assert median_score([]) == 0.0

    def test_single_item(self) -> None:
        assert median_score([_make(0.6)]) == 0.6

    def test_odd_count(self) -> None:
        scores = [_make(0.1), _make(0.5), _make(0.9)]
        assert median_score(scores) == 0.5

    def test_even_count(self) -> None:
        scores = [_make(0.2), _make(0.4), _make(0.6), _make(0.8)]
        assert median_score(scores) == 0.5

    def test_unsorted_input(self) -> None:
        scores = [_make(0.9), _make(0.1), _make(0.5)]
        assert median_score(scores) == 0.5
