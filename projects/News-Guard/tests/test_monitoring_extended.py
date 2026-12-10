"""Extended monitoring and drift detection tests for News-Guard."""

from __future__ import annotations

import pytest

from app.monitoring import compute_drift, get_monitoring_summary, get_recent_predictions


def test_compute_drift_insufficient_samples():
    result = compute_drift([0.1, 0.2, 0.3], [0.5, 0.6])
    assert result["drift_detected"] is False
    assert result["note"] == "insufficient_samples"
    assert result["ks_statistic"] == 0.0
    assert result["p_value"] == 1.0


def test_compute_drift_identical_distributions():
    ref = [0.3] * 50
    current = [0.3] * 50
    result = compute_drift(ref, current)
    assert result["drift_detected"] is False
    assert result["ks_statistic"] == 0.0


def test_compute_drift_clearly_different_distributions():
    ref = [0.1] * 50
    current = [0.9] * 50
    result = compute_drift(ref, current)
    assert result["drift_detected"] is True
    assert result["ks_statistic"] > 0.5


def test_compute_drift_returns_expected_keys():
    ref = [0.3] * 30
    current = [0.5] * 30
    result = compute_drift(ref, current)
    for key in ["ks_statistic", "p_value", "drift_detected"]:
        assert key in result


def test_compute_drift_ks_statistic_range():
    ref = [0.2, 0.4, 0.6, 0.8] * 20
    current = [0.1, 0.3, 0.5, 0.7] * 20
    result = compute_drift(ref, current)
    assert 0.0 <= result["ks_statistic"] <= 1.0


def test_compute_drift_p_value_range():
    ref = [0.3] * 30
    current = [0.4] * 30
    result = compute_drift(ref, current)
    assert 0.0 <= result["p_value"] <= 1.0


def test_get_recent_predictions_returns_list(db_session):
    result = get_recent_predictions(db_session)
    assert isinstance(result, list)


def test_get_recent_predictions_empty_db(db_session):
    result = get_recent_predictions(db_session, hours=1)
    assert isinstance(result, list)


def test_get_monitoring_summary_returns_dict(db_session):
    result = get_monitoring_summary(db_session)
    assert isinstance(result, dict)


@pytest.mark.parametrize(
    "ref_mean,cur_mean,expect_drift",
    [
        (0.5, 0.5, False),
        (0.1, 0.9, True),
        (0.3, 0.35, False),
    ],
)
def test_compute_drift_parametrized(ref_mean, cur_mean, expect_drift):
    ref = [ref_mean] * 60
    current = [cur_mean] * 60
    result = compute_drift(ref, current)
    if expect_drift:
        assert result["drift_detected"] is True
    else:
        assert result["drift_detected"] is False


def test_compute_drift_with_varied_reference():
    import random

    random.seed(42)
    ref = [random.gauss(0.3, 0.05) for _ in range(100)]
    current = [random.gauss(0.7, 0.05) for _ in range(100)]
    result = compute_drift(ref, current)
    assert result["drift_detected"] is True
    assert result["ks_statistic"] > 0.3


def test_compute_drift_exactly_ten_samples():
    ref = [0.3] * 30
    current = [0.6] * 10
    result = compute_drift(ref, current)
    assert "ks_statistic" in result
    assert "drift_detected" in result
