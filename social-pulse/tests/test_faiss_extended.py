"""Extended tests for social-pulse faiss_index module."""

from __future__ import annotations

import numpy as np
import pytest


def test_similar_post_dataclass():
    """SimilarPost stores index, distance, and metadata correctly."""
    from app.faiss_index import SimilarPost

    sp = SimilarPost(index=5, distance=0.123, metadata={"post_id": "abc"})
    assert sp.index == 5
    assert sp.distance == pytest.approx(0.123)
    assert sp.metadata["post_id"] == "abc"


def test_similar_post_default_metadata():
    """SimilarPost defaults metadata to empty dict."""
    from app.faiss_index import SimilarPost

    sp = SimilarPost(index=0, distance=1.0)
    assert sp.metadata == {}


def test_post_index_add_wrong_dim():
    """PostIndex.add raises ValueError when vector dim mismatches."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=4)
    vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)  # dim=3, not 4
    with pytest.raises(ValueError, match="Expected dim=4"):
        idx.add(vec)


def test_post_index_size_starts_zero():
    """PostIndex starts with zero vectors."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=8)
    assert idx.size() == 0


def test_post_index_size_after_add():
    """PostIndex.size increments after adding vectors."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=4)
    idx.add(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    idx.add(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    assert idx.size() == 2


def test_post_index_search_returns_list():
    """PostIndex.search returns a list of SimilarPost instances."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=4)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    idx.add(vec, metadata={"id": "post1"})
    query = np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32)
    results = idx.search(query, k=1)
    assert isinstance(results, list)
    assert len(results) == 1


def test_post_index_search_empty_index():
    """PostIndex.search on empty index returns empty list."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=4)
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = idx.search(query, k=5)
    assert results == []


def test_post_index_search_respects_k():
    """PostIndex.search returns at most k results."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=4)
    for i in range(10):
        v = np.zeros(4, dtype=np.float32)
        v[i % 4] = float(i + 1)
        idx.add(v)
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = idx.search(query, k=3)
    assert len(results) <= 3


def test_post_index_clear():
    """PostIndex.clear resets the index to zero entries."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=4)
    idx.add(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    idx.clear()
    assert idx.size() == 0


def test_post_index_metadata_preserved():
    """PostIndex preserves metadata associated with a vector."""
    from app.faiss_index import PostIndex

    idx = PostIndex(dim=4)
    meta = {"post_id": "xyz123", "author": "alice"}
    idx.add(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), metadata=meta)
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = idx.search(query, k=1)
    assert results[0].metadata["post_id"] == "xyz123"
