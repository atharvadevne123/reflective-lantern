"""Extended tests for sport-cast similarity search module."""

from __future__ import annotations

import numpy as np
import pytest

from app.similarity import _BruteForceIndex, build_index, search_similar_matches


class TestBruteForceIndex:
    def test_search_returns_list(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]], dtype=np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        results = idx.search(query, top_k=2)
        assert isinstance(results, list)

    def test_search_returns_expected_keys(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        results = idx.search(query, top_k=1)
        assert set(results[0].keys()) == {"rank", "distance", "index"}

    def test_nearest_has_rank_1(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]], dtype=np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        results = idx.search(query, top_k=3)
        assert results[0]["rank"] == 1

    def test_exact_match_zero_distance(self):
        vecs = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.array([[1.0, 2.0]], dtype=np.float32)
        results = idx.search(query, top_k=1)
        assert results[0]["distance"] == pytest.approx(0.0)

    def test_top_k_limits_results(self):
        vecs = np.random.rand(10, 4).astype(np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.random.rand(1, 4).astype(np.float32)
        results = idx.search(query, top_k=3)
        assert len(results) == 3

    def test_top_k_larger_than_index(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        results = idx.search(query, top_k=100)
        assert len(results) <= 2

    def test_distance_nonnegative(self):
        vecs = np.random.rand(5, 3).astype(np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.random.rand(1, 3).astype(np.float32)
        results = idx.search(query, top_k=5)
        for r in results:
            assert r["distance"] >= 0.0

    def test_ranks_increase(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]], dtype=np.float32)
        idx = _BruteForceIndex(vecs)
        query = np.array([[0.0, 0.0]], dtype=np.float32)
        results = idx.search(query, top_k=3)
        ranks = [r["rank"] for r in results]
        assert ranks == sorted(ranks)


class TestBuildIndex:
    def test_returns_object(self):
        vecs = np.random.rand(5, 4).astype(np.float32)
        idx = build_index(vecs)
        assert idx is not None

    def test_index_is_searchable(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]], dtype=np.float32)
        idx = build_index(vecs)
        query = np.array([1.0, 0.0])
        results = search_similar_matches(query, top_k=1, index=idx)
        assert len(results) >= 1


class TestSearchSimilarMatches:
    def test_no_index_returns_empty(self):
        import app.similarity as sim

        original = sim._INDEX
        sim._INDEX = None
        try:
            query = np.array([1.0, 0.0])
            results = search_similar_matches(query, top_k=3)
            assert results == []
        finally:
            sim._INDEX = original

    def test_returns_rank_distance_index(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]], dtype=np.float32)
        idx = build_index(vecs)
        query = np.array([1.0, 0.0])
        results = search_similar_matches(query, top_k=2, index=idx)
        for r in results:
            assert "rank" in r
            assert "distance" in r
            assert "index" in r

    def test_top_k_honored(self):
        vecs = np.random.rand(10, 4).astype(np.float32)
        idx = build_index(vecs)
        query = np.random.rand(4)
        results = search_similar_matches(query, top_k=3, index=idx)
        assert len(results) <= 3

    @pytest.mark.parametrize("top_k", [1, 2, 5])
    def test_various_top_k(self, top_k):
        vecs = np.random.rand(10, 4).astype(np.float32)
        idx = build_index(vecs)
        query = np.random.rand(4)
        results = search_similar_matches(query, top_k=top_k, index=idx)
        assert len(results) <= top_k
