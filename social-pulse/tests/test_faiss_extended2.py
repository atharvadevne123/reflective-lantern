"""Extended tests for PostIndex is_empty and get_metadata helpers."""

from __future__ import annotations

import numpy as np
import pytest

from app.faiss_index import PostIndex


DIM = 8


def _vec(val: float = 1.0) -> np.ndarray:
    return np.ones(DIM, dtype=np.float32) * val


def test_is_empty_on_new_index() -> None:
    idx = PostIndex(dim=DIM)
    assert idx.is_empty() is True


def test_is_empty_false_after_add() -> None:
    idx = PostIndex(dim=DIM)
    idx.add(_vec())
    assert idx.is_empty() is False


def test_is_empty_true_after_clear() -> None:
    idx = PostIndex(dim=DIM)
    idx.add(_vec())
    idx.clear()
    assert idx.is_empty() is True


def test_get_metadata_returns_stored_dict() -> None:
    idx = PostIndex(dim=DIM)
    idx.add(_vec(), metadata={"post_id": "abc"})
    assert idx.get_metadata(0) == {"post_id": "abc"}


def test_get_metadata_out_of_range_returns_empty() -> None:
    idx = PostIndex(dim=DIM)
    assert idx.get_metadata(99) == {}


def test_get_metadata_negative_index_returns_empty() -> None:
    idx = PostIndex(dim=DIM)
    idx.add(_vec())
    assert idx.get_metadata(-1) == {}


def test_add_multiple_and_size() -> None:
    idx = PostIndex(dim=DIM)
    for i in range(5):
        idx.add(_vec(float(i)), metadata={"i": i})
    assert idx.size == 5


def test_bulk_add_inserts_all() -> None:
    idx = PostIndex(dim=DIM)
    vecs = [_vec(float(i)) for i in range(3)]
    n = idx.bulk_add(vecs)
    assert n == 3
    assert idx.size == 3


def test_dim_mismatch_raises() -> None:
    idx = PostIndex(dim=DIM)
    with pytest.raises(ValueError):
        idx.add(np.ones(DIM + 1, dtype=np.float32))


def test_search_returns_results() -> None:
    idx = PostIndex(dim=DIM)
    for i in range(10):
        idx.add(_vec(float(i)), metadata={"i": i})
    results = idx.search(_vec(5.0), k=3)
    assert len(results) <= 3
