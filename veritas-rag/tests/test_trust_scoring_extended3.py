"""Extended tests for veritas-rag app/scoring/trust.py (batch 3)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.schemas import Chunk, ScoredChunk
from app.scoring.trust import (
    SOURCE_QUALITY_PRIORS,
    above_threshold_ratio,
    answer_confidence,
    consistency_score,
    freshness_score,
    min_trust_gate,
    normalize_trust_scores,
    source_quality_score,
    top_k_trust,
    trust_tier,
    trust_variance,
    weighted_answer_confidence,
)


def _make_chunk(source_type: str = "pdf") -> Chunk:
    return Chunk(
        chunk_id="doc:1:0",
        doc_id="doc1",
        source="test.pdf",
        source_type=source_type,
        page=1,
        seq=0,
        text="sample text",
        created_at=(datetime.now(UTC) - timedelta(days=10)).isoformat(),
    )


def _make_scored(trust: float = 0.5, rerank: float = 0.5) -> ScoredChunk:
    sc = ScoredChunk(chunk=_make_chunk(), rerank_score=rerank)
    sc.trust = trust
    return sc


class TestFreshnessScore:
    def test_very_recent_near_one(self) -> None:
        created = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        score = freshness_score(created)
        assert score > 0.99

    def test_very_old_near_zero(self) -> None:
        created = (datetime.now(UTC) - timedelta(days=3650)).isoformat()
        score = freshness_score(created)
        assert score < 0.1

    def test_malformed_date_neutral(self) -> None:
        assert freshness_score("not-a-date") == pytest.approx(0.5)

    def test_half_life_at_one_year(self) -> None:
        created = (datetime.now(UTC) - timedelta(days=365)).isoformat()
        score = freshness_score(created, half_life_days=365.0)
        assert score == pytest.approx(0.5, abs=0.02)

    def test_naive_datetime_accepted(self) -> None:
        created = "2026-01-01T00:00:00"
        score = freshness_score(created)
        assert 0.0 < score <= 1.0


class TestSourceQualityScore:
    @pytest.mark.parametrize("source_type", list(SOURCE_QUALITY_PRIORS.keys()))
    def test_known_types_match_priors(self, source_type: str) -> None:
        assert source_quality_score(source_type) == SOURCE_QUALITY_PRIORS[source_type]

    def test_unknown_type_returns_default(self) -> None:
        score = source_quality_score("csv")
        assert 0.0 < score <= 1.0

    def test_pdf_highest_quality(self) -> None:
        pdf_score = source_quality_score("pdf")
        email_score = source_quality_score("email")
        assert pdf_score > email_score


class TestConsistencyScore:
    def test_both_rank_one_high_score(self) -> None:
        score = consistency_score(1, 1, 1.0, 10)
        assert score > 0.5

    def test_neither_rank_low_score(self) -> None:
        score = consistency_score(None, None, 0.0, 10)
        assert score == pytest.approx(0.0)

    def test_high_rerank_boosts_score(self) -> None:
        low = consistency_score(None, None, 0.0, 10)
        high = consistency_score(None, None, 1.0, 10)
        assert high > low

    def test_score_in_range(self) -> None:
        score = consistency_score(2, 3, 0.7, 10)
        assert 0.0 <= score <= 1.0


class TestTrustTier:
    @pytest.mark.parametrize(
        "score,tier",
        [
            (0.0, "minimal"),
            (0.24, "minimal"),
            (0.25, "low"),
            (0.49, "low"),
            (0.50, "medium"),
            (0.74, "medium"),
            (0.75, "high"),
            (1.0, "high"),
        ],
    )
    def test_tier_mapping(self, score: float, tier: str) -> None:
        assert trust_tier(score) == tier


class TestAnswerConfidence:
    def test_empty_list_zero(self) -> None:
        assert answer_confidence([]) == pytest.approx(0.0)

    def test_single_chunk(self) -> None:
        sc = _make_scored(trust=0.8)
        assert answer_confidence([sc]) == pytest.approx(0.8)

    def test_mean_trust(self) -> None:
        chunks = [_make_scored(trust=0.6), _make_scored(trust=0.4)]
        assert answer_confidence(chunks) == pytest.approx(0.5)


class TestMinTrustGate:
    def test_all_pass_threshold(self) -> None:
        chunks = [_make_scored(trust=0.8), _make_scored(trust=0.6)]
        result = min_trust_gate(chunks, threshold=0.5)
        assert len(result) == 2

    def test_none_pass_threshold(self) -> None:
        chunks = [_make_scored(trust=0.3)]
        result = min_trust_gate(chunks, threshold=0.5)
        assert result == []

    def test_partial_pass(self) -> None:
        chunks = [_make_scored(trust=0.8), _make_scored(trust=0.3)]
        result = min_trust_gate(chunks, threshold=0.5)
        assert len(result) == 1
        assert result[0].trust == 0.8


class TestTrustVariance:
    def test_single_chunk_zero_variance(self) -> None:
        assert trust_variance([_make_scored(trust=0.5)]) == pytest.approx(0.0)

    def test_identical_scores_zero_variance(self) -> None:
        chunks = [_make_scored(trust=0.5), _make_scored(trust=0.5)]
        assert trust_variance(chunks) == pytest.approx(0.0)

    def test_different_scores_nonzero_variance(self) -> None:
        chunks = [_make_scored(trust=0.0), _make_scored(trust=1.0)]
        assert trust_variance(chunks) > 0.0


class TestTopKTrust:
    def test_returns_top_k(self) -> None:
        chunks = [_make_scored(trust=float(i) / 10) for i in range(10)]
        result = top_k_trust(chunks, k=3)
        assert len(result) == 3

    def test_sorted_descending(self) -> None:
        chunks = [_make_scored(trust=0.3), _make_scored(trust=0.9), _make_scored(trust=0.6)]
        result = top_k_trust(chunks, k=3)
        trusts = [c.trust for c in result]
        assert trusts == sorted(trusts, reverse=True)

    def test_fewer_than_k_returns_all(self) -> None:
        chunks = [_make_scored(trust=0.5)]
        result = top_k_trust(chunks, k=5)
        assert len(result) == 1


class TestAboveThresholdRatio:
    def test_empty_list_zero(self) -> None:
        assert above_threshold_ratio([]) == pytest.approx(0.0)

    def test_all_above_one(self) -> None:
        chunks = [_make_scored(trust=0.8), _make_scored(trust=0.9)]
        assert above_threshold_ratio(chunks, threshold=0.5) == pytest.approx(1.0)

    def test_half_above(self) -> None:
        chunks = [_make_scored(trust=0.8), _make_scored(trust=0.3)]
        assert above_threshold_ratio(chunks, threshold=0.5) == pytest.approx(0.5)


class TestNormalizeTrustScores:
    def test_max_becomes_one(self) -> None:
        chunks = [_make_scored(trust=0.4), _make_scored(trust=0.8)]
        result = normalize_trust_scores(chunks)
        assert max(c.trust for c in result) == pytest.approx(1.0)

    def test_empty_list_no_error(self) -> None:
        assert normalize_trust_scores([]) == []

    def test_all_zero_unchanged(self) -> None:
        chunks = [_make_scored(trust=0.0)]
        result = normalize_trust_scores(chunks)
        assert result[0].trust == pytest.approx(0.0)
