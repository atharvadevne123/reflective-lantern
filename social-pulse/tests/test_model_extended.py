"""Extended tests for social-pulse model module."""

from __future__ import annotations

import numpy as np
import pytest


def test_train_result_defaults():
    """TrainResult has sensible zero defaults."""
    from app.model import TrainResult

    r = TrainResult()
    assert r.auc_roc == 0.0
    assert r.f1 == 0.0
    assert r.train_samples == 0
    assert r.cv_auc_scores == []
    assert r.feature_names == []
    assert isinstance(r.run_id, str) and len(r.run_id) > 0
    assert r.model_version == "1.0.0"


def test_predict_result_defaults():
    """PredictResult fields are stored correctly."""
    from app.model import PredictResult

    r = PredictResult(
        viral_probability=0.75,
        viral_label=True,
        ensemble_confidence=0.5,
        model_version="2.0.0",
        latency_ms=12.3,
    )
    assert r.viral_probability == 0.75
    assert r.viral_label is True
    assert r.ensemble_confidence == 0.5
    assert r.model_version == "2.0.0"
    assert r.latency_ms == pytest.approx(12.3)
    assert r.similar_posts == []


def test_to_dense_sparse_matrix():
    """_to_dense converts a sparse matrix to a dense numpy array."""
    from scipy.sparse import csr_matrix

    from app.model import _to_dense

    sparse = csr_matrix(np.array([[1, 0, 2], [0, 3, 0]], dtype=np.float32))
    dense = _to_dense(sparse)
    assert isinstance(dense, np.ndarray)
    assert dense.shape == (2, 3)
    assert dense[0, 2] == pytest.approx(2.0)


def test_to_dense_already_dense():
    """_to_dense returns a numpy array unchanged (no copy contract)."""
    from app.model import _to_dense

    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    result = _to_dense(arr)
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, arr)


def test_generate_synthetic_data_shape():
    """generate_synthetic_data returns correct lengths and label distribution."""
    from app.model import generate_synthetic_data

    samples, labels = generate_synthetic_data(n=100)
    assert len(samples) == 100
    assert len(labels) == 100
    assert all(lbl in (0, 1) for lbl in labels)


def test_generate_synthetic_data_sample_keys():
    """Every synthetic sample contains the required feature keys."""
    from app.model import generate_synthetic_data

    samples, _ = generate_synthetic_data(n=10)
    required = {
        "text",
        "author_followers",
        "has_media",
        "has_link",
        "hashtag_count",
        "mention_count",
        "hour_of_day",
        "day_of_week",
    }
    for s in samples:
        assert required.issubset(s.keys())


def test_load_model_returns_none_when_missing(tmp_path, monkeypatch):
    """load_model returns None when model files do not exist."""
    import app.model as model_mod

    monkeypatch.setattr(model_mod, "CURRENT_MODEL_PATH", tmp_path / "model.pkl")
    monkeypatch.setattr(model_mod, "CURRENT_PIPELINE_PATH", tmp_path / "pipeline.pkl")
    result = model_mod.load_model()
    assert result is None


def test_build_base_estimators_contains_rf_lr():
    """_build_base_estimators always includes RF and LR."""
    from app.model import _build_base_estimators

    estimators = _build_base_estimators()
    names = [name for name, _ in estimators]
    assert "rf" in names
    assert "lr" in names


def test_predict_result_similar_posts_field():
    """PredictResult.similar_posts defaults to empty list and can be set."""
    from app.model import PredictResult

    r = PredictResult(
        viral_probability=0.1,
        viral_label=False,
        ensemble_confidence=0.8,
        model_version="1.0.0",
        latency_ms=5.0,
        similar_posts=[{"id": "abc"}],
    )
    assert len(r.similar_posts) == 1
    assert r.similar_posts[0]["id"] == "abc"


def test_generate_synthetic_data_text_bounded():
    """Synthetic post text never exceeds 280 characters."""
    from app.model import generate_synthetic_data

    samples, _ = generate_synthetic_data(n=200)
    for s in samples:
        assert len(s["text"]) <= 280
