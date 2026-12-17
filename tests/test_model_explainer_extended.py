"""Extended tests for model_explainer module."""

from __future__ import annotations

from app.model_explainer import (
    ExplanationReport,
    FeatureImportance,
    ModelExplainer,
)


def test_feature_importance_to_dict() -> None:
    fi = FeatureImportance(importance=0.42, name="temperature", rank=1)
    d = fi.to_dict()
    assert d["name"] == "temperature"
    assert d["importance"] == 0.42
    assert d["rank"] == 1


def test_feature_importance_ordering() -> None:
    fi1 = FeatureImportance(importance=0.9, name="a", rank=1)
    fi2 = FeatureImportance(importance=0.3, name="b", rank=2)
    assert fi1 > fi2


def test_explanation_report_top_features() -> None:
    features = [
        FeatureImportance(importance=1.0 - i * 0.1, name=f"f{i}", rank=i + 1)
        for i in range(15)
    ]
    report = ExplanationReport(model_name="test_model", features=features, top_k=5)
    assert len(report.top_features) == 5
    assert report.top_features[0].rank == 1


def test_explanation_report_to_dict() -> None:
    report = ExplanationReport(
        model_name="my_model",
        features=[FeatureImportance(importance=0.8, name="x", rank=1)],
        top_k=3,
    )
    d = report.to_dict()
    assert d["model_name"] == "my_model"
    assert d["total_features"] == 1
    assert len(d["top_features"]) == 1


def test_explanation_report_top_k_exceeds_features() -> None:
    report = ExplanationReport(
        model_name="small",
        features=[FeatureImportance(importance=0.5, name="x", rank=1)],
        top_k=10,
    )
    assert len(report.top_features) == 1


def test_model_explainer_with_sklearn_model() -> None:
    import numpy as np
    from sklearn.tree import DecisionTreeRegressor

    model = DecisionTreeRegressor(random_state=42)
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    model.fit(X, y)
    explainer = ModelExplainer(model=model, feature_names=["a", "b"])
    report = explainer.explain()
    assert isinstance(report, ExplanationReport)
    assert len(report.features) == 2


def test_model_explainer_sorted_by_importance() -> None:
    import numpy as np
    from sklearn.tree import DecisionTreeRegressor

    model = DecisionTreeRegressor(random_state=42)
    X = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    model.fit(X, y)
    explainer = ModelExplainer(model=model, feature_names=["low", "high"])
    report = explainer.explain()
    if len(report.features) > 1:
        assert report.features[0].importance >= report.features[1].importance


def test_model_explainer_ranks_assigned() -> None:
    import numpy as np
    from sklearn.tree import DecisionTreeRegressor

    model = DecisionTreeRegressor(random_state=42)
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    model.fit(X, y)
    explainer = ModelExplainer(model=model, feature_names=["x", "y", "z"])
    report = explainer.explain()
    ranks = [f.rank for f in report.features]
    assert 1 in ranks
