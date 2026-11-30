"""Tests for the model explainer module."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.model_explainer import (
    ExplanationReport,
    FeatureImportance,
    ModelExplainer,
    explain_prediction,
)


@pytest.fixture(scope="module")
def rf_model():
    X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def ridge_model():
    X, y = make_regression(n_samples=100, n_features=4, noise=0.1, random_state=42)
    model = Ridge()
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def pipeline_model():
    X, y = make_regression(n_samples=100, n_features=3, noise=0.1, random_state=42)
    model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])
    model.fit(X, y)
    return model


FEATURE_NAMES_5 = ["dist_km", "weight_kg", "hour", "day", "carrier_enc"]
FEATURE_NAMES_4 = ["a", "b", "c", "d"]
FEATURE_NAMES_3 = ["x", "y", "z"]


# ---------------------------------------------------------------------------
# FeatureImportance
# ---------------------------------------------------------------------------


def test_feature_importance_ordering() -> None:
    fi1 = FeatureImportance(importance=0.8, name="a")
    fi2 = FeatureImportance(importance=0.2, name="b")
    assert fi1 > fi2


def test_feature_importance_to_dict_keys() -> None:
    fi = FeatureImportance(importance=0.5, name="feature_x", rank=1)
    d = fi.to_dict()
    assert set(d.keys()) == {"name", "importance", "rank"}


def test_feature_importance_to_dict_values() -> None:
    fi = FeatureImportance(importance=0.123456789, name="feat", rank=3)
    d = fi.to_dict()
    assert d["importance"] == round(0.123456789, 6)
    assert d["rank"] == 3


# ---------------------------------------------------------------------------
# ExplanationReport
# ---------------------------------------------------------------------------


def test_report_top_features_limited(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=FEATURE_NAMES_5, top_k=3)
    report = explainer.explain()
    assert len(report.top_features) == 3


def test_report_top_k_larger_than_features(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=FEATURE_NAMES_5, top_k=100)
    report = explainer.explain()
    assert len(report.top_features) == 5


def test_report_to_dict_structure(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=FEATURE_NAMES_5)
    report = explainer.explain(model_name="rf_test")
    d = report.to_dict()
    assert d["model_name"] == "rf_test"
    assert d["total_features"] == 5
    assert len(d["all_features"]) == 5


# ---------------------------------------------------------------------------
# ModelExplainer with RandomForest
# ---------------------------------------------------------------------------


def test_explainer_rf_returns_report(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=FEATURE_NAMES_5)
    report = explainer.explain()
    assert isinstance(report, ExplanationReport)
    assert len(report.features) == 5


def test_explainer_rf_importances_sum_to_one(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=FEATURE_NAMES_5)
    report = explainer.explain()
    total = sum(f.importance for f in report.features)
    assert abs(total - 1.0) < 1e-6


def test_explainer_rf_sorted_descending(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=FEATURE_NAMES_5)
    report = explainer.explain()
    importances = [f.importance for f in report.features]
    assert importances == sorted(importances, reverse=True)


def test_explainer_rf_ranks_assigned(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=FEATURE_NAMES_5)
    report = explainer.explain()
    ranks = [f.rank for f in report.features]
    assert ranks == list(range(1, 6))


def test_explainer_generic_names_used_when_none(rf_model) -> None:
    explainer = ModelExplainer(rf_model)
    report = explainer.explain()
    for f in report.features:
        assert f.name.startswith("f")


# ---------------------------------------------------------------------------
# ModelExplainer with Ridge (coef_)
# ---------------------------------------------------------------------------


def test_explainer_ridge_returns_report(ridge_model) -> None:
    explainer = ModelExplainer(ridge_model, feature_names=FEATURE_NAMES_4)
    report = explainer.explain(model_name="ridge")
    assert isinstance(report, ExplanationReport)
    assert len(report.features) == 4


def test_explainer_ridge_importances_non_negative(ridge_model) -> None:
    explainer = ModelExplainer(ridge_model, feature_names=FEATURE_NAMES_4)
    report = explainer.explain()
    for f in report.features:
        assert f.importance >= 0.0


# ---------------------------------------------------------------------------
# ModelExplainer with Pipeline
# ---------------------------------------------------------------------------


def test_explainer_pipeline_unwraps_last_step(pipeline_model) -> None:
    explainer = ModelExplainer(pipeline_model, feature_names=FEATURE_NAMES_3)
    report = explainer.explain(model_name="pipeline")
    assert len(report.features) == 3


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_explainer_wrong_feature_names_length(rf_model) -> None:
    explainer = ModelExplainer(rf_model, feature_names=["a", "b"])
    with pytest.raises(ValueError, match="feature_names length"):
        explainer.explain()


def test_explainer_no_importances_raises() -> None:
    class FakeModel:
        pass

    explainer = ModelExplainer(FakeModel())
    with pytest.raises(AttributeError):
        explainer.explain()


# ---------------------------------------------------------------------------
# explain_prediction convenience wrapper
# ---------------------------------------------------------------------------


def test_explain_prediction_returns_dict(rf_model) -> None:
    result = explain_prediction(rf_model, feature_names=FEATURE_NAMES_5)
    assert isinstance(result, dict)
    assert "top_features" in result
    assert "all_features" in result


def test_explain_prediction_model_name(rf_model) -> None:
    result = explain_prediction(rf_model, feature_names=FEATURE_NAMES_5, model_name="my_rf")
    assert result["model_name"] == "my_rf"
