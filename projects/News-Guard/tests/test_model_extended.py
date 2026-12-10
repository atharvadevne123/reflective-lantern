"""Extended model training and prediction tests for News-Guard."""

from __future__ import annotations

import pandas as pd
import pytest

from app.model import NewsGuardModel, generate_synthetic_data


def test_synthetic_data_has_expected_columns():
    df, y = generate_synthetic_data(n_samples=50)
    for col in ["headline", "body", "source_domain", "publication_hour", "share_count"]:
        assert col in df.columns, f"Missing column: {col}"


def test_synthetic_data_label_balance():
    _, y = generate_synthetic_data(n_samples=200)
    fake_ratio = sum(y) / len(y)
    assert 0.2 <= fake_ratio <= 0.8, "Labels too imbalanced"


def test_model_predict_batch(trained_model):
    df, _ = generate_synthetic_data(n_samples=10)
    for i in range(len(df)):
        result = trained_model.predict(df.iloc[[i]])
        assert "prediction" in result
        assert result["prediction"] in ("FAKE", "REAL")


def test_model_predict_confidence_range(trained_model):
    df, _ = generate_synthetic_data(n_samples=20)
    for i in range(len(df)):
        result = trained_model.predict(df.iloc[[i]])
        assert 0.0 <= result["confidence"] <= 1.0


def test_model_credibility_score_range(trained_model):
    df, _ = generate_synthetic_data(n_samples=20)
    for i in range(len(df)):
        result = trained_model.predict(df.iloc[[i]])
        assert 0.0 <= result["credibility_score"] <= 1.0


def test_model_reference_features_non_empty(trained_model):
    refs = trained_model.get_reference_features()
    assert isinstance(refs, list)
    assert len(refs) > 0


def test_model_reference_features_all_floats(trained_model):
    refs = trained_model.get_reference_features()
    for val in refs:
        assert isinstance(val, float)


def test_model_version_attribute_exists(trained_model):
    assert hasattr(trained_model, "version")
    assert isinstance(trained_model.version, str)


def test_model_has_inner_pipeline(trained_model):
    assert trained_model._inner_pipeline is not None


def test_model_predict_fake_probability_in_range(trained_model, sample_article_df):
    result = trained_model.predict(sample_article_df)
    assert 0.0 <= result["fake_probability"] <= 1.0


def test_model_predict_real_probability_in_range(trained_model, sample_article_df):
    result = trained_model.predict(sample_article_df)
    assert 0.0 <= result["real_probability"] <= 1.0


def test_model_predict_probabilities_complement(trained_model, sample_article_df):
    result = trained_model.predict(sample_article_df)
    total = result["fake_probability"] + result["real_probability"]
    assert abs(total - 1.0) < 1e-3


@pytest.mark.parametrize("n_samples", [50, 100, 200])
def test_synthetic_data_size_parametrized(n_samples):
    df, y = generate_synthetic_data(n_samples=n_samples)
    assert len(df) == n_samples
    assert len(y) == n_samples


def test_model_load_returns_trained_instance():
    m = NewsGuardModel.load()
    assert m._inner_pipeline is not None


def test_model_trained_on_small_dataset():
    df, y = generate_synthetic_data(n_samples=100)
    m = NewsGuardModel()
    m.train(df, y)
    result = m.predict(df.iloc[[0]])
    assert result["prediction"] in ("FAKE", "REAL")


def test_model_predict_real_article(trained_model, real_article_df):
    result = trained_model.predict(real_article_df)
    assert result["prediction"] in ("FAKE", "REAL")
    assert result["confidence"] >= 0.0
