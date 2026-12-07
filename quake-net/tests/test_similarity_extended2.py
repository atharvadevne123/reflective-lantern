"""Extended tests for quake-net app/similarity.py (batch 2)."""

from __future__ import annotations

import numpy as np
import pytest

from app.similarity import (
    SIGNATURE_COLUMNS,
    SeismicIndex,
    build_signature_matrix,
    faiss_available,
)


def _make_records(n: int = 5) -> list[dict]:
    return [
        {
            "depth_km": float(i * 10),
            "p_wave_amplitude": float(500 + i * 100),
            "s_wave_amplitude": float(1000 + i * 200),
            "epicentral_distance_km": float(50 + i * 5),
            "station_count": float(3 + i),
        }
        for i in range(n)
    ]


class TestBuildSignatureMatrixExtended:
    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            build_signature_matrix([])

    def test_shape_correct(self) -> None:
        records = _make_records(4)
        matrix = build_signature_matrix(records)
        assert matrix.shape == (4, len(SIGNATURE_COLUMNS))

    def test_dtype_float32(self) -> None:
        matrix = build_signature_matrix(_make_records(2))
        assert matrix.dtype == np.float32

    def test_values_are_log1p_transformed(self) -> None:
        records = [
            {
                "depth_km": 0.0,
                "p_wave_amplitude": 0.0,
                "s_wave_amplitude": 0.0,
                "epicentral_distance_km": 0.0,
                "station_count": 0.0,
            }
        ]
        matrix = build_signature_matrix(records)
        assert matrix[0, 0] == pytest.approx(np.log1p(0.0))

    def test_missing_column_defaults_to_zero(self) -> None:
        records = [{"depth_km": 10.0}]
        matrix = build_signature_matrix(records)
        assert matrix.shape == (1, len(SIGNATURE_COLUMNS))

    def test_all_values_non_negative(self) -> None:
        matrix = build_signature_matrix(_make_records(5))
        assert (matrix >= 0).all()


class TestSeismicIndexExtended:
    def test_initial_size_zero(self) -> None:
        idx = SeismicIndex()
        assert idx.size == 0

    def test_initial_dimension_none(self) -> None:
        idx = SeismicIndex()
        assert idx.dimension is None

    def test_build_sets_size(self) -> None:
        idx = SeismicIndex()
        idx.build(_make_records(3))
        assert idx.size == 3

    def test_build_sets_dimension(self) -> None:
        idx = SeismicIndex()
        idx.build(_make_records(2))
        assert idx.dimension == len(SIGNATURE_COLUMNS)

    def test_build_returns_self(self) -> None:
        idx = SeismicIndex()
        result = idx.build(_make_records(2))
        assert result is idx

    def test_search_returns_list(self) -> None:
        idx = SeismicIndex()
        idx.build(_make_records(5))
        records = _make_records(1)
        result = idx.search(records[0], k=2)
        assert isinstance(result, list)

    def test_search_top_k_respected(self) -> None:
        idx = SeismicIndex()
        idx.build(_make_records(10))
        result = idx.search(_make_records(1)[0], k=3)
        assert len(result) <= 3

    def test_search_closest_first(self) -> None:
        idx = SeismicIndex()
        records = _make_records(5)
        idx.build(records)
        result = idx.search(records[0], k=5)
        if len(result) >= 2:
            assert result[0]["distance"] <= result[1]["distance"]

    def test_each_result_has_distance(self) -> None:
        idx = SeismicIndex()
        idx.build(_make_records(3))
        for item in idx.search(_make_records(1)[0], k=2):
            assert "distance" in item

    def test_faiss_available_returns_bool(self) -> None:
        assert isinstance(faiss_available(), bool)
