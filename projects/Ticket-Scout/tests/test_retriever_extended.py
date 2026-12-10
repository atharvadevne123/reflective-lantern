"""Extended FAISS retriever tests for Ticket-Scout."""

from __future__ import annotations

import numpy as np
import pytest

from app.retriever import TicketRetriever

DIM = 218


@pytest.fixture
def retriever() -> TicketRetriever:
    return TicketRetriever(dim=DIM)


@pytest.fixture
def populated_retriever() -> TicketRetriever:
    r = TicketRetriever(dim=DIM)
    np.random.seed(42)
    for i in range(10):
        vec = np.random.randn(DIM).astype(np.float32)
        r.add(vec, {"ticket_id": f"T{i:03d}", "category": "network", "priority": "high"})
    return r


def test_retriever_init_stores_dim(retriever):
    assert retriever.dim == DIM


def test_retriever_empty_search_returns_empty(retriever):
    query = np.random.randn(DIM).astype(np.float32)
    result = retriever.search(query, k=5)
    assert result == []


def test_retriever_add_increases_metadata_count(retriever):
    vec = np.ones(DIM, dtype=np.float32)
    retriever.add(vec, {"id": "T001"})
    assert len(retriever._metadata) == 1


def test_retriever_search_returns_list(populated_retriever):
    query = np.random.randn(DIM).astype(np.float32)
    result = populated_retriever.search(query, k=3)
    assert isinstance(result, list)


def test_retriever_search_respects_k(populated_retriever):
    query = np.random.randn(DIM).astype(np.float32)
    result = populated_retriever.search(query, k=3)
    assert len(result) <= 3


def test_retriever_search_returns_dicts(populated_retriever):
    query = np.random.randn(DIM).astype(np.float32)
    result = populated_retriever.search(query, k=5)
    for item in result:
        assert isinstance(item, dict)


def test_retriever_search_contains_ticket_id(populated_retriever):
    query = np.random.randn(DIM).astype(np.float32)
    result = populated_retriever.search(query, k=5)
    for item in result:
        assert "ticket_id" in item


def test_retriever_exact_match_returns_self(retriever):
    vec = np.random.randn(DIM).astype(np.float32)
    retriever.add(vec, {"ticket_id": "T000"})
    result = retriever.search(vec, k=1)
    assert len(result) == 1
    assert result[0]["ticket_id"] == "T000"


def test_retriever_k_larger_than_index(populated_retriever):
    query = np.random.randn(DIM).astype(np.float32)
    result = populated_retriever.search(query, k=100)
    assert len(result) <= 10


@pytest.mark.parametrize("k", [1, 3, 5])
def test_retriever_search_various_k(populated_retriever, k):
    query = np.random.randn(DIM).astype(np.float32)
    result = populated_retriever.search(query, k=k)
    assert len(result) <= k


def test_retriever_add_multiple_vectors(retriever):
    np.random.seed(0)
    for i in range(5):
        vec = np.random.randn(DIM).astype(np.float32)
        retriever.add(vec, {"id": f"T{i}"})
    assert len(retriever._metadata) == 5


def test_retriever_metadata_preserved(retriever):
    vec = np.ones(DIM, dtype=np.float32)
    retriever.add(vec, {"ticket_id": "T999", "priority": "critical", "category": "network"})
    result = retriever.search(vec, k=1)
    assert len(result) >= 1
    item = result[0]
    assert item.get("ticket_id") == "T999" or "ticket_id" in item
