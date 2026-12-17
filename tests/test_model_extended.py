"""Extended tests for model module."""

from __future__ import annotations

pytest = __import__("pytest")

xgboost = pytest.importorskip("xgboost")
sklearn = pytest.importorskip("sklearn")
joblib = pytest.importorskip("joblib")


def test_model_constants() -> None:
    from app.model import MODEL_VERSION

    assert isinstance(MODEL_VERSION, str)
    assert len(MODEL_VERSION) > 0


def test_model_path_env_default() -> None:
    import os

    from app.model import MODEL_PATH

    assert os.getenv("MODEL_PATH", "model.joblib") == MODEL_PATH


def test_metrics_path_env_default() -> None:
    import os

    from app.model import METRICS_PATH

    assert os.getenv("METRICS_PATH", "metrics.json") == METRICS_PATH


def test_has_lightgbm_flag() -> None:
    import app.model as m

    assert isinstance(m._HAS_LGB, bool)


def test_build_ensemble_returns_voting_regressor() -> None:
    from sklearn.ensemble import VotingRegressor

    from app.model import _build_ensemble

    ensemble = _build_ensemble()
    assert isinstance(ensemble, VotingRegressor)


def test_build_ensemble_has_estimators() -> None:
    from app.model import _build_ensemble

    ensemble = _build_ensemble()
    names = [name for name, _ in ensemble.estimators]
    assert "xgb" in names
    assert "rf" in names


def test_load_model_missing_file(tmp_path: __import__("pathlib").Path) -> None:

    from app.model import load_model

    missing = str(tmp_path / "not_there.joblib")
    result = load_model(missing)
    assert result is None


def test_model_has_expected_functions() -> None:
    import app.model as m

    assert callable(m.load_model)
    assert callable(m.train_model)
    assert callable(m.predict)
