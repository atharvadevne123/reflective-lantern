"""Extended tests for ticket-oracle FAISS similarity search module."""

from __future__ import annotations

import numpy as np
import pytest

import app.similarity as sim_module
from app.similarity import build_index, is_index_built, search_similar


@pytest.fixture(autouse=True)
def reset_index():
    """Reset the similarity index state before each test."""
    sim_module._index = None
    sim_module._metadata = []
    yield
    sim_module._index = None
    sim_module._metadata = []


def _make_vectors(n: int, d: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((n, d)).astype(np.float32)


def _make_metadata(n: int) -> list[dict]:
    return [{"ticket_id": f"TKT-{i:04d}", "priority": "P2"} for i in range(n)]


class TestBuildIndexExtended:
    def test_index_built_flag(self):
        vectors = _make_vectors(10, 8)
        build_index(vectors, _make_metadata(10))
        assert is_index_built() is True

    def test_metadata_stored(self):
        vectors = _make_vectors(5, 4)
        meta = _make_metadata(5)
        build_index(vectors, meta)
        assert sim_module._metadata == meta

    def test_rebuild_replaces_index(self):
        build_index(_make_vectors(5, 4), _make_metadata(5))
        build_index(_make_vectors(10, 4), _make_metadata(10))
        assert len(sim_module._metadata) == 10

    def test_single_vector(self):
        vectors = _make_vectors(1, 4)
        build_index(vectors, _make_metadata(1))
        assert is_index_built() is True

    def test_float64_converted_to_float32(self):
        vectors = np.random.rand(5, 4).astype(np.float64)
        build_index(vectors, _make_metadata(5))
        assert is_index_built() is True

    def test_metadata_list_copy(self):
        meta = _make_metadata(5)
        build_index(_make_vectors(5, 4), meta)
        original_meta = meta[:]
        meta.append({"ticket_id": "extra"})
        assert len(sim_module._metadata) == len(original_meta)


class TestSearchSimilarExtended:
    def test_raises_when_no_index(self):
        q = np.random.rand(4).astype(np.float32)
        with pytest.raises(RuntimeError, match="not built"):
            search_similar(q, top_k=1)

    def test_returns_list(self):
        build_index(_make_vectors(10, 4), _make_metadata(10))
        q = np.random.rand(4).astype(np.float32)
        result = search_similar(q, top_k=3)
        assert isinstance(result, list)

    def test_returns_at_most_top_k(self):
        build_index(_make_vectors(10, 4), _make_metadata(10))
        q = np.random.rand(4).astype(np.float32)
        result = search_similar(q, top_k=3)
        assert len(result) <= 3

    def test_result_has_distance_key(self):
        build_index(_make_vectors(5, 4), _make_metadata(5))
        q = np.random.rand(4).astype(np.float32)
        result = search_similar(q, top_k=1)
        assert len(result) >= 1
        assert "distance" in result[0]

    def test_result_has_metadata_keys(self):
        build_index(_make_vectors(5, 4), _make_metadata(5))
        q = np.random.rand(4).astype(np.float32)
        result = search_similar(q, top_k=1)
        assert "ticket_id" in result[0]

    def test_top_k_larger_than_index(self):
        build_index(_make_vectors(3, 4), _make_metadata(3))
        q = np.random.rand(4).astype(np.float32)
        result = search_similar(q, top_k=100)
        assert len(result) == 3

    def test_exact_match_zero_distance(self):
        vectors = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        build_index(vectors, [{"ticket_id": "exact"}])
        result = search_similar(vectors[0], top_k=1)
        assert result[0]["distance"] == pytest.approx(0.0, abs=1e-5)

    def test_query_as_2d_array(self):
        build_index(_make_vectors(5, 4), _make_metadata(5))
        q = np.random.rand(1, 4).astype(np.float32)
        result = search_similar(q, top_k=2)
        assert isinstance(result, list)

    def test_distance_is_non_negative(self):
        build_index(_make_vectors(10, 4), _make_metadata(10))
        q = np.random.rand(4).astype(np.float32)
        result = search_similar(q, top_k=5)
        assert all(r["distance"] >= 0.0 for r in result)

    @pytest.mark.parametrize("top_k", [1, 2, 5, 10])
    def test_various_top_k_values(self, top_k):
        build_index(_make_vectors(20, 8), _make_metadata(20))
        q = np.random.rand(8).astype(np.float32)
        result = search_similar(q, top_k=top_k)
        assert len(result) == min(top_k, 20)


class TestIsIndexBuilt:
    def test_false_before_build(self):
        assert is_index_built() is False

    def test_true_after_build(self):
        build_index(_make_vectors(5, 4), _make_metadata(5))
        assert is_index_built() is True

    def test_false_after_reset(self):
        build_index(_make_vectors(5, 4), _make_metadata(5))
        sim_module._index = None
        assert is_index_built() is False
