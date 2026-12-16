"""Further extended anomaly detection tests for Cyber-Guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.anomaly import DEFAULT_CONTAMINATION, score_anomaly, train_anomaly_detector


@pytest.fixture(scope="module")
def synthetic_connection_df() -> pd.DataFrame:
    np.random.seed(42)
    n = 200
    protocols = np.random.choice(["tcp", "udp", "icmp"], n)
    services = np.random.choice(["http", "ftp", "smtp", "ssh", "dns", "other"], n)
    flags = np.random.choice(["SF", "S0", "REJ", "RSTO", "OTH"], n)
    return pd.DataFrame({
        "duration": np.random.exponential(0.5, n),
        "src_bytes": np.random.exponential(1000, n),
        "dst_bytes": np.random.exponential(500, n),
        "land": np.zeros(n),
        "wrong_fragment": np.random.poisson(0.1, n),
        "urgent": np.zeros(n),
        "protocol_type": protocols,
        "service": services,
        "flag": flags,
    })


@pytest.fixture(scope="module")
def trained_anomaly_pipeline(synthetic_connection_df, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("anomaly")
    model_path = str(tmp / "anomaly_model.joblib")
    return train_anomaly_detector(synthetic_connection_df, model_path=model_path)


def test_train_returns_pipeline(trained_anomaly_pipeline):
    from sklearn.pipeline import Pipeline
    assert isinstance(trained_anomaly_pipeline, Pipeline)


def test_score_anomaly_returns_dict(trained_anomaly_pipeline, synthetic_connection_df):
    row = synthetic_connection_df.iloc[[0]]
    result = score_anomaly(row, trained_anomaly_pipeline)
    assert isinstance(result, dict)


def test_score_anomaly_has_is_anomaly_key(trained_anomaly_pipeline, synthetic_connection_df):
    row = synthetic_connection_df.iloc[[0]]
    result = score_anomaly(row, trained_anomaly_pipeline)
    assert "is_anomaly" in result


def test_score_anomaly_has_anomaly_score_key(trained_anomaly_pipeline, synthetic_connection_df):
    row = synthetic_connection_df.iloc[[0]]
    result = score_anomaly(row, trained_anomaly_pipeline)
    assert "anomaly_score" in result


def test_score_anomaly_is_anomaly_is_bool(trained_anomaly_pipeline, synthetic_connection_df):
    row = synthetic_connection_df.iloc[[0]]
    result = score_anomaly(row, trained_anomaly_pipeline)
    assert isinstance(result["is_anomaly"], bool)


def test_score_anomaly_extreme_outlier_detected(trained_anomaly_pipeline):
    outlier = pd.DataFrame({
        "duration": [999999.0],
        "src_bytes": [999999999.0],
        "dst_bytes": [999999999.0],
        "land": [0.0],
        "wrong_fragment": [1000.0],
        "urgent": [1000.0],
        "protocol_type": ["tcp"],
        "service": ["http"],
        "flag": ["SF"],
    })
    result = score_anomaly(outlier, trained_anomaly_pipeline)
    assert result["is_anomaly"] is True


def test_default_contamination_value():
    assert 0.0 < DEFAULT_CONTAMINATION < 1.0


def test_train_detector_persists_model(synthetic_connection_df, tmp_path):
    model_path = str(tmp_path / "test_anomaly.joblib")
    train_anomaly_detector(synthetic_connection_df, model_path=model_path)
    import os
    assert os.path.exists(model_path)


@pytest.mark.parametrize("contamination", [0.01, 0.05, 0.1])
def test_train_various_contamination_rates(synthetic_connection_df, tmp_path, contamination):
    model_path = str(tmp_path / f"anomaly_{contamination}.joblib")
    pipe = train_anomaly_detector(synthetic_connection_df, contamination=contamination, model_path=model_path)
    assert pipe is not None
