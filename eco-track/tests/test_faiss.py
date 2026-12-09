"""FAISS similarity index tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.faiss_index import ActivityIndex, FAISS_AVAILABLE


@pytest.fixture()
def index():
    return ActivityIndex(dim=7)


@pytest.fixture()
def sample_records():
    return [
        {
            "transport_km": 50.0,
            "flight_hours": 2.0,
            "electricity_kwh": 300.0,
            "natural_gas_m3": 35.0,
            "meat_meals_per_week": 5.0,
            "dairy_servings_per_day": 2.0,
            "recycling_rate": 0.6,
        },
        {
            "transport_km": 10.0,
            "flight_hours": 0.0,
            "electricity_kwh": 100.0,
            "natural_gas_m3": 5.0,
            "meat_meals_per_week": 0.0,
            "dairy_servings_per_day": 0.5,
            "recycling_rate": 0.9,
        },
        {
            "transport_km": 200.0,
            "flight_hours": 8.0,
            "electricity_kwh": 900.0,
            "natural_gas_m3": 100.0,
            "meat_meals_per_week": 14.0,
            "dairy_servings_per_day": 5.0,
            "recycling_rate": 0.1,
        },
    ]


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
def test_index_starts_empty(index):
    assert len(index.records) == 0


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
def test_add_records(index, sample_records):
    index.add(sample_records)
    assert len(index.records) == 3


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
def test_search_returns_results(index, sample_records):
    index.add(sample_records)
    query = {"transport_km": 50.0, "electricity_kwh": 300.0, "recycling_rate": 0.6}
    results, distances = index.search(query, k=2)
    assert len(results) == 2
    assert len(distances) == 2


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
def test_search_empty_index_returns_empty(index):
    results, distances = index.search({"transport_km": 50.0}, k=3)
    assert results == []
    assert distances == []


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
def test_search_k_capped_at_index_size(index, sample_records):
    index.add(sample_records)
    results, _ = index.search({"transport_km": 50.0}, k=100)
    assert len(results) <= len(sample_records)


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
def test_similar_profile_closest_first(index, sample_records):
    index.add(sample_records)
    # Query close to low-carbon profile
    query = {
        "transport_km": 12.0,
        "flight_hours": 0.0,
        "electricity_kwh": 110.0,
        "natural_gas_m3": 6.0,
        "meat_meals_per_week": 0.0,
        "dairy_servings_per_day": 0.6,
        "recycling_rate": 0.88,
    }
    results, distances = index.search(query, k=1)
    # The nearest should be the low-carbon record
    assert results[0]["transport_km"] == pytest.approx(10.0)
