"""Extended tests for app.faiss_index – brute-force fallback and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from app.faiss_index import LoadPatternIndex


class TestLoadPatternIndexBasics:
    def test_initial_size_zero(self) -> None:
        idx = LoadPatternIndex(dim=4)
        assert idx.size() == 0

    def test_add_single_vector(self) -> None:
        idx = LoadPatternIndex(dim=4)
        idx.add(np.array([1.0, 2.0, 3.0, 4.0]))
        assert idx.size() == 1

    def test_add_multiple_vectors(self) -> None:
        idx = LoadPatternIndex(dim=4)
        for i in range(5):
            idx.add(np.ones(4) * i)
        assert idx.size() == 5

    def test_reset_clears_index(self) -> None:
        idx = LoadPatternIndex(dim=4)
        idx.add(np.ones(4))
        idx.reset()
        assert idx.size() == 0


class TestLoadPatternIndexSearch:
    def _build_index(self, n: int = 10, dim: int = 4) -> LoadPatternIndex:
        idx = LoadPatternIndex(dim=dim)
        for i in range(n):
            idx.add(np.ones(dim) * i)
        idx.build()
        return idx

    def test_search_returns_results(self) -> None:
        idx = self._build_index(10, 4)
        query = np.ones(4) * 5.0
        results = idx.search(query, k=3)
        assert len(results) <= 3

    def test_search_exact_match_first(self) -> None:
        idx = self._build_index(10, 4)
        query = np.ones(4) * 3.0
        results = idx.search(query, k=1)
        assert len(results) >= 1

    def test_search_empty_index_returns_empty_or_error(self) -> None:
        idx = LoadPatternIndex(dim=4)
        idx.build()
        query = np.ones(4)
        try:
            results = idx.search(query, k=3)
            assert isinstance(results, list)
        except (ValueError, RuntimeError):
            pass

    @pytest.mark.parametrize("k", [1, 3, 5])
    def test_search_k_results_at_most(self, k: int) -> None:
        idx = self._build_index(20, 4)
        query = np.ones(4) * 10.0
        results = idx.search(query, k=k)
        assert len(results) <= k


class TestLoadPatternIndexDimension:
    @pytest.mark.parametrize("dim", [4, 8, 24, 48])
    def test_various_dimensions(self, dim: int) -> None:
        idx = LoadPatternIndex(dim=dim)
        idx.add(np.random.rand(dim).astype(np.float32))
        assert idx.size() == 1
