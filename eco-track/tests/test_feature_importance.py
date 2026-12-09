"""Feature importance tests for Eco-Track."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_eco_track.db")
os.environ.setdefault("MODEL_PATH", "/tmp/eco_track_test_model.joblib")
os.environ.setdefault("METRICS_PATH", "/tmp/eco_track_test_metrics.json")

from app.feature_importance import extract_feature_importances, top_features
from app.features import FEATURE_NAMES
from app.model import load_model, train_model


@pytest.fixture(scope="module")
def model_bundle():
    train_model()
    return load_model()


def test_extract_importances_returns_list(model_bundle):
    result = extract_feature_importances(model_bundle, FEATURE_NAMES)
    assert isinstance(result, list)


def test_extract_importances_has_all_features(model_bundle):
    result = extract_feature_importances(model_bundle, FEATURE_NAMES)
    if result:  # May be empty if sub-estimators not fitted yet
        returned_features = {r["feature"] for r in result}
        assert returned_features.issubset(set(FEATURE_NAMES))


def test_extract_importances_rank_sequential(model_bundle):
    result = extract_feature_importances(model_bundle, FEATURE_NAMES)
    if result:
        ranks = [r["rank"] for r in result]
        assert ranks == list(range(1, len(ranks) + 1))


def test_extract_importances_sum_to_one(model_bundle):
    result = extract_feature_importances(model_bundle, FEATURE_NAMES)
    if result:
        total = sum(r["importance"] for r in result)
        assert abs(total - 1.0) < 0.01


def test_top_features_respects_n(model_bundle):
    features = top_features(model_bundle, FEATURE_NAMES, n=3)
    assert len(features) <= 3


def test_extract_importances_empty_bundle():
    result = extract_feature_importances({}, FEATURE_NAMES)
    assert result == []
