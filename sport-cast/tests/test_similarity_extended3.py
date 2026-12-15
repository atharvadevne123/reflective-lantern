"""Extended tests for sport-cast app/similarity.py (batch 3) — brute force fallback."""

from __future__ import annotations

import numpy as np
import pytest

from app.similarity import _BruteForceIndex, build_index, search_similar_matches


@pytest.fixture
def vectors() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.random((50, 10)).astype(np.float32)


@pytest.fixture
def brute_index(vectors: np.ndarray) -> _BruteForceIndex:
    return _BruteForceIndex(vectors)


class TestBruteForceIndex:
    def test_search_returns_list(self, brute_index: _BruteForceIndex, vectors: np.ndarray) -> None:
        query = vectors[0:1]
        result = brute_index.search(query, top_k=3)
        assert isinstance(result, list)

    def test_search_returns_top_k(self, brute_index: _BruteForceIndex, vectors: np.ndarray) -> None:
        query = vectors[0:1]
        result = brute_index.search(query, top_k=5)
        assert len(result) == 5

    def test_each_entry_has_all_keys(
        self, brute_index: _BruteForceIndex, vectors: np.ndarray
    ) -> None:
        query = vectors[0:1]
        results = brute_index.search(query, top_k=3)
        for entry in results:
            assert "rank" in entry
            assert "distance" in entry
            assert "index" in entry

    def test_ranks_are_sequential(self, brute_index: _BruteForceIndex, vectors: np.ndarray) -> None:
        query = vectors[0:1]
        results = brute_index.search(query, top_k=4)
        ranks = [r["rank"] for r in results]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_distances_non_negative(
        self, brute_index: _BruteForceIndex, vectors: np.ndarray
    ) -> None:
        query = vectors[0:1]
        results = brute_index.search(query, top_k=5)
        for r in results:
            assert r["distance"] >= 0.0

    def test_distances_sorted_ascending(
        self, brute_index: _BruteForceIndex, vectors: np.ndarray
    ) -> None:
        query = vectors[0:1]
        results = brute_index.search(query, top_k=10)
        dists = [r["distance"] for r in results]
        assert dists == sorted(dists)

    def test_top_k_larger_than_index_capped(self) -> None:
        small_vectors = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        idx = _BruteForceIndex(small_vectors)
        query = np.array([[1.0, 2.0]], dtype=np.float32)
        results = idx.search(query, top_k=10)
        assert len(results) <= 2

    def test_exact_match_zero_distance(self) -> None:
        vec = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        idx = _BruteForceIndex(vec)
        results = idx.search(vec, top_k=1)
        assert results[0]["distance"] == pytest.approx(0.0)


class TestBuildIndex:
    def test_returns_non_none(self, vectors: np.ndarray) -> None:
        index = build_index(vectors)
        assert index is not None

    def test_index_searchable(self, vectors: np.ndarray) -> None:
        index = build_index(vectors)
        query = vectors[0]
        results = search_similar_matches(query, top_k=3, index=index)
        assert isinstance(results, list)


class TestSearchSimilarMatches:
    def test_no_index_returns_empty(self) -> None:
        query = np.zeros(10, dtype=np.float32)
        result = search_similar_matches(query, top_k=5, index=None)
        assert result == []

    def test_top_k_respected(self, vectors: np.ndarray) -> None:
        index = _BruteForceIndex(vectors)
        query = vectors[0]
        result = search_similar_matches(query, top_k=3, index=index)
        assert len(result) <= 3

    def test_entries_have_rank_key(self, vectors: np.ndarray) -> None:
        index = _BruteForceIndex(vectors)
        query = vectors[0]
        results = search_similar_matches(query, top_k=2, index=index)
        for r in results:
            assert "rank" in r

    @pytest.mark.parametrize("top_k", [1, 3, 5])
    def test_various_top_k(self, vectors: np.ndarray, top_k: int) -> None:
        index = _BruteForceIndex(vectors)
        query = vectors[0]
        result = search_similar_matches(query, top_k=top_k, index=index)
        assert len(result) <= top_k
