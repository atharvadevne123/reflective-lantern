"""Extended tests for risk-sense app/batch.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.batch import batch_score, chunk_list, summarise_batch_results


class TestChunkListExtended:
    def test_empty_list_returns_empty(self) -> None:
        assert chunk_list([], 10) == []

    def test_exact_multiple(self) -> None:
        result = chunk_list(list(range(6)), 3)
        assert result == [[0, 1, 2], [3, 4, 5]]

    def test_non_multiple_last_chunk_smaller(self) -> None:
        result = chunk_list(list(range(5)), 3)
        assert result[-1] == [3, 4]

    def test_chunk_size_one(self) -> None:
        result = chunk_list([1, 2, 3], 1)
        assert len(result) == 3

    def test_chunk_size_larger_than_list(self) -> None:
        result = chunk_list([1, 2, 3], 100)
        assert len(result) == 1
        assert result[0] == [1, 2, 3]

    def test_zero_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError):
            chunk_list([1, 2], 0)

    def test_negative_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError):
            chunk_list([1, 2], -1)

    def test_total_items_preserved(self) -> None:
        items = list(range(17))
        chunks = chunk_list(items, 4)
        assert sum(len(c) for c in chunks) == 17

    @pytest.mark.parametrize("size", [1, 2, 5, 10, 50])
    def test_various_chunk_sizes(self, size: int) -> None:
        items = list(range(100))
        chunks = chunk_list(items, size)
        assert sum(len(c) for c in chunks) == 100


class TestSummariseBatchResultsExtended:
    def test_empty_scores_returns_zero_scored(self) -> None:
        result = summarise_batch_results([])
        assert result["scored"] == 0
        assert result["total"] == 0

    def test_all_nan_returns_zero_scored(self) -> None:
        result = summarise_batch_results([float("nan"), float("nan")])
        assert result["scored"] == 0
        assert result["failed"] == 2

    def test_no_nan_all_scored(self) -> None:
        result = summarise_batch_results([0.1, 0.5, 0.9])
        assert result["scored"] == 3
        assert result["failed"] == 0

    def test_mixed_nan_counted_correctly(self) -> None:
        result = summarise_batch_results([0.1, float("nan"), 0.9])
        assert result["scored"] == 2
        assert result["failed"] == 1
        assert result["total"] == 3

    def test_mean_score_correct(self) -> None:
        result = summarise_batch_results([0.0, 1.0])
        assert result["mean_score"] == pytest.approx(0.5)

    def test_high_risk_count(self) -> None:
        result = summarise_batch_results([0.1, 0.5, 0.6, 0.9])
        assert result["high_risk_count"] == 3

    def test_high_risk_rate(self) -> None:
        result = summarise_batch_results([0.0, 0.0, 1.0, 1.0])
        assert result["high_risk_rate"] == pytest.approx(0.5)

    def test_all_low_risk(self) -> None:
        result = summarise_batch_results([0.1, 0.2, 0.3])
        assert result["high_risk_count"] == 0

    def test_all_high_risk(self) -> None:
        result = summarise_batch_results([0.6, 0.7, 0.8, 0.9])
        assert result["high_risk_rate"] == pytest.approx(1.0)


class TestBatchScoreExtended:
    def _make_model_and_fns(self) -> tuple:
        def extract_fn(app: dict) -> np.ndarray:
            return np.array([[app.get("score", 0.5)]])

        def predict_fn(model: object, X: np.ndarray, pipeline: object) -> np.ndarray:
            return X[:, 0]

        return object(), object(), extract_fn, predict_fn

    def test_empty_applications_returns_empty(self) -> None:
        model, pipeline, extract_fn, predict_fn = self._make_model_and_fns()
        result = batch_score([], model, pipeline, extract_fn, predict_fn)
        assert result == []

    def test_single_application_scored(self) -> None:
        model, pipeline, extract_fn, predict_fn = self._make_model_and_fns()
        result = batch_score([{"score": 0.7}], model, pipeline, extract_fn, predict_fn)
        assert len(result) == 1
        assert result[0] == pytest.approx(0.7)

    def test_output_length_matches_input(self) -> None:
        model, pipeline, extract_fn, predict_fn = self._make_model_and_fns()
        apps = [{"score": float(i) / 10} for i in range(10)]
        result = batch_score(apps, model, pipeline, extract_fn, predict_fn)
        assert len(result) == 10

    def test_scores_in_expected_order(self) -> None:
        model, pipeline, extract_fn, predict_fn = self._make_model_and_fns()
        apps = [{"score": 0.1}, {"score": 0.5}, {"score": 0.9}]
        result = batch_score(apps, model, pipeline, extract_fn, predict_fn)
        assert result[0] == pytest.approx(0.1)
        assert result[1] == pytest.approx(0.5)
        assert result[2] == pytest.approx(0.9)

    def test_failed_chunk_pads_with_nan(self) -> None:
        def bad_extract(app: dict) -> np.ndarray:
            raise RuntimeError("boom")

        model, pipeline, _, predict_fn = self._make_model_and_fns()
        result = batch_score([{"x": 1}], model, pipeline, bad_extract, predict_fn)
        assert len(result) == 1
        assert math.isnan(result[0])

    def test_chunk_size_one_works(self) -> None:
        model, pipeline, extract_fn, predict_fn = self._make_model_and_fns()
        apps = [{"score": float(i) / 5} for i in range(5)]
        result = batch_score(apps, model, pipeline, extract_fn, predict_fn, chunk_size=1)
        assert len(result) == 5
