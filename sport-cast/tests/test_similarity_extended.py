"""Extended tests for sport-cast app/similarity.py."""

from __future__ import annotations

import numpy as np
import pytest

from app.similarity import _BruteForceIndex, build_index, search_similar_matches


class TestBruteForceIndexExtended:
    def _make_vectors(self, n: int = 5, dim: int = 4) -> np.ndarray:
        rng = np.random.default_rng(42)
        return rng.random((n, dim)).astype(np.float32)

    def test_search_returns_list(self) -> None:
        idx = _BruteForceIndex(self._make_vectors())
        query = self._make_vectors(1)
        result = idx.search(query, top_k=3)
        assert isinstance(result, list)

    def test_search_top_k_respected(self) -> None:
        idx = _BruteForceIndex(self._make_vectors(10))
        query = self._make_vectors(1)
        result = idx.search(query, top_k=3)
        assert len(result) == 3

    def test_search_top_k_capped_at_n(self) -> None:
        idx = _BruteForceIndex(self._make_vectors(2))
        query = self._make_vectors(1)
        result = idx.search(query, top_k=10)
        assert len(result) == 2

    def test_each_result_has_rank_distance_index(self) -> None:
        idx = _BruteForceIndex(self._make_vectors())
        query = self._make_vectors(1)
        for item in idx.search(query, top_k=2):
            assert "rank" in item
            assert "distance" in item
            assert "index" in item

    def test_distances_sorted_ascending(self) -> None:
        idx = _BruteForceIndex(self._make_vectors(10))
        query = self._make_vectors(1)
        result = idx.search(query, top_k=5)
        dists = [r["distance"] for r in result]
        assert dists == sorted(dists)

    def test_rank_starts_at_one(self) -> None:
        idx = _BruteForceIndex(self._make_vectors())
        query = self._make_vectors(1)
        result = idx.search(query, top_k=1)
        assert result[0]["rank"] == 1

    def test_distances_non_negative(self) -> None:
        idx = _BruteForceIndex(self._make_vectors())
        query = self._make_vectors(1)
        for item in idx.search(query, top_k=3):
            assert item["distance"] >= 0.0

    def test_exact_match_zero_distance(self) -> None:
        vectors = self._make_vectors(5)
        idx = _BruteForceIndex(vectors)
        result = idx.search(vectors[0:1], top_k=1)
        assert result[0]["distance"] == pytest.approx(0.0, abs=1e-5)


class TestBuildIndexExtended:
    def _make_vectors(self, n: int = 5, dim: int = 4) -> np.ndarray:
        rng = np.random.default_rng(1)
        return rng.random((n, dim)).astype(np.float32)

    def test_build_index_returns_object(self) -> None:
        idx = build_index(self._make_vectors())
        assert idx is not None

    def test_built_index_searchable(self) -> None:
        vectors = self._make_vectors(10)
        idx = build_index(vectors)
        query = self._make_vectors(1)
        result = search_similar_matches(query[0], top_k=3, index=idx)
        assert isinstance(result, list)


class TestSearchSimilarMatchesExtended:
    def _make_vectors(self, n: int = 10, dim: int = 4) -> np.ndarray:
        rng = np.random.default_rng(7)
        return rng.random((n, dim)).astype(np.float32)

    def test_results_non_negative_distances(self) -> None:
        vectors = self._make_vectors()
        idx = build_index(vectors)
        result = search_similar_matches(vectors[0], top_k=5, index=idx)
        for item in result:
            assert item["distance"] >= 0.0

    def test_results_have_rank(self) -> None:
        vectors = self._make_vectors()
        idx = build_index(vectors)
        result = search_similar_matches(vectors[0], top_k=3, index=idx)
        for item in result:
            assert "rank" in item

    def test_results_ordered_by_distance(self) -> None:
        vectors = self._make_vectors()
        idx = build_index(vectors)
        result = search_similar_matches(vectors[0], top_k=5, index=idx)
        if len(result) >= 2:
            assert result[0]["distance"] <= result[1]["distance"]

    def test_top_k_one_returns_one_result(self) -> None:
        vectors = self._make_vectors()
        idx = build_index(vectors)
        result = search_similar_matches(vectors[0], top_k=1, index=idx)
        assert len(result) == 1
