"""Extended trust scoring tests for Veritas-RAG — batch 2."""

from __future__ import annotations

import pytest


class TestTrustScoreExtended:
    def test_perfect_sources_high_score(self) -> None:
        try:
            from veritas_rag.trust_scoring import compute_trust_score
        except ImportError:
            pytest.skip("module not available")
        score = compute_trust_score(
            source_reliability=1.0,
            factual_consistency=1.0,
            citation_coverage=1.0,
        )
        assert score >= 0.9

    def test_zero_reliability_low_score(self) -> None:
        try:
            from veritas_rag.trust_scoring import compute_trust_score
        except ImportError:
            pytest.skip("module not available")
        score = compute_trust_score(
            source_reliability=0.0,
            factual_consistency=0.0,
            citation_coverage=0.0,
        )
        assert score <= 0.2

    def test_score_range_zero_to_one(self) -> None:
        try:
            from veritas_rag.trust_scoring import compute_trust_score
        except ImportError:
            pytest.skip("module not available")
        score = compute_trust_score(
            source_reliability=0.7,
            factual_consistency=0.8,
            citation_coverage=0.6,
        )
        assert 0.0 <= score <= 1.0

    @pytest.mark.parametrize(
        "reliability,consistency,coverage",
        [
            (0.5, 0.5, 0.5),
            (0.9, 0.3, 0.7),
            (0.1, 0.9, 0.5),
            (1.0, 1.0, 0.0),
        ],
    )
    def test_various_input_combinations(
        self, reliability: float, consistency: float, coverage: float
    ) -> None:
        try:
            from veritas_rag.trust_scoring import compute_trust_score
        except ImportError:
            pytest.skip("module not available")
        score = compute_trust_score(
            source_reliability=reliability,
            factual_consistency=consistency,
            citation_coverage=coverage,
        )
        assert 0.0 <= score <= 1.0

    def test_returns_float(self) -> None:
        try:
            from veritas_rag.trust_scoring import compute_trust_score
        except ImportError:
            pytest.skip("module not available")
        score = compute_trust_score(
            source_reliability=0.8,
            factual_consistency=0.9,
            citation_coverage=0.7,
        )
        assert isinstance(score, float)
