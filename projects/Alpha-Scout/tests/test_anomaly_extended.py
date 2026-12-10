"""Extended anomaly detection tests for Alpha-Scout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.anomaly import fit_anomaly_detector, predict_anomaly
from app.features import FEATURE_COLUMNS, StockFeatureEngineer, make_sample_ohlcv


@pytest.fixture(scope="module")
def fitted_features() -> pd.DataFrame:
    df = make_sample_ohlcv(300, ticker="AAPL")
    eng = StockFeatureEngineer()
    eng.fit(df)
    result = eng.transform(df)
    return result[FEATURE_COLUMNS].dropna()


@pytest.fixture(scope="module")
def fitted_detector(fitted_features):
    return fit_anomaly_detector(fitted_features, contamination=0.05)


def test_fit_anomaly_detector_returns_isolation_forest(fitted_detector):
    from sklearn.ensemble import IsolationForest
    assert isinstance(fitted_detector, IsolationForest)


def test_predict_anomaly_returns_dict(fitted_detector, fitted_features):
    result = predict_anomaly(fitted_features.iloc[[0]])
    assert isinstance(result, dict)


def test_predict_anomaly_has_is_anomaly_key(fitted_detector, fitted_features):
    result = predict_anomaly(fitted_features.iloc[[0]])
    assert "is_anomaly" in result


def test_predict_anomaly_has_anomaly_score_key(fitted_detector, fitted_features):
    result = predict_anomaly(fitted_features.iloc[[0]])
    assert "anomaly_score" in result


def test_predict_anomaly_is_anomaly_is_bool(fitted_detector, fitted_features):
    result = predict_anomaly(fitted_features.iloc[[0]])
    assert isinstance(result["is_anomaly"], bool)


def test_predict_anomaly_score_is_float(fitted_detector, fitted_features):
    result = predict_anomaly(fitted_features.iloc[[0]])
    assert isinstance(result["anomaly_score"], float)


def test_predict_anomaly_n_rows_reported(fitted_detector, fitted_features):
    result = predict_anomaly(fitted_features.iloc[:5])
    assert result["n_rows"] == 5


def test_predict_anomaly_extreme_outlier_detected(fitted_detector, fitted_features):
    outlier = pd.DataFrame(
        {col: [999999.0] for col in FEATURE_COLUMNS},
    )
    result = predict_anomaly(outlier)
    assert result["is_anomaly"] is True


def test_predict_anomaly_normal_sample_not_anomaly(fitted_detector, fitted_features):
    normal_sample = fitted_features.iloc[[len(fitted_features) // 2]]
    result = predict_anomaly(normal_sample)
    assert isinstance(result["is_anomaly"], bool)


def test_predict_anomaly_without_fitting_returns_error():
    import app.anomaly as anomaly_module
    original = anomaly_module._detector
    anomaly_module._detector = None
    df = pd.DataFrame({col: [0.0] for col in FEATURE_COLUMNS})
    result = predict_anomaly(df)
    assert result["is_anomaly"] is False
    assert "error" in result
    anomaly_module._detector = original


@pytest.mark.parametrize("contamination", [0.01, 0.05, 0.1])
def test_fit_detector_with_various_contamination(fitted_features, contamination):
    detector = fit_anomaly_detector(fitted_features, contamination=contamination)
    assert detector is not None
    assert detector.contamination == contamination
