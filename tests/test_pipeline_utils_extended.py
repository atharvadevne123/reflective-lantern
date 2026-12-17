"""Extended tests for pipeline_utils module."""

from __future__ import annotations

pytest = __import__("pytest")
sklearn = pytest.importorskip("sklearn")

from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

from app.pipeline_utils import (  # noqa: E402
    count_pipeline_steps,
    describe_pipeline,
    get_step_names,
    has_step,
    is_fitted,
)


def _make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", DecisionTreeRegressor()),
    ])


def test_get_step_names_basic() -> None:
    pipe = _make_pipeline()
    names = get_step_names(pipe)
    assert "scaler" in names
    assert "model" in names


def test_has_step_true() -> None:
    pipe = _make_pipeline()
    assert has_step(pipe, "scaler") is True


def test_has_step_false() -> None:
    pipe = _make_pipeline()
    assert has_step(pipe, "pca") is False


def test_count_pipeline_steps() -> None:
    pipe = _make_pipeline()
    assert count_pipeline_steps(pipe) == 2


def test_is_fitted_false() -> None:
    pipe = _make_pipeline()
    assert is_fitted(pipe) is False


def test_is_fitted_true() -> None:
    import numpy as np

    pipe = _make_pipeline()
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pipe.fit(X, y)
    assert is_fitted(pipe) is True


def test_describe_pipeline_basic() -> None:
    pipe = _make_pipeline()
    desc = describe_pipeline(pipe)
    assert isinstance(desc, dict)
    assert "steps" in desc or len(desc) > 0
