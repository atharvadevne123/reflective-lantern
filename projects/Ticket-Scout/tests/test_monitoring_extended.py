"""Extended monitoring and drift detection tests for Ticket-Scout."""

from __future__ import annotations

import pytest

from app.monitoring import (
    compute_drift,
    get_recent_predictions,
    set_reference_distribution,
)


def test_set_reference_distribution_stores_values():
    set_reference_distribution("test_feature", [0.1, 0.2, 0.3, 0.4, 0.5])
    from app.monitoring import _reference_features

    assert "test_feature" in _reference_features
    assert len(_reference_features["test_feature"]) == 5


def test_compute_drift_insufficient_samples():
    result = compute_drift([0.1] * 30, [0.5] * 5)
    assert result["drift_detected"] is False
    assert "note" in result


def test_compute_drift_identical_distributions():
    ref = [0.5] * 50
    cur = [0.5] * 50
    result = compute_drift(ref, cur)
    assert result["drift_detected"] is False
    assert result["ks_statistic"] == 0.0


def test_compute_drift_clearly_drifted():
    ref = [0.1] * 60
    cur = [0.9] * 60
    result = compute_drift(ref, cur)
    assert result["drift_detected"] is True


def test_compute_drift_returns_required_keys():
    ref = [0.3] * 50
    cur = [0.4] * 50
    result = compute_drift(ref, cur)
    for key in ["ks_statistic", "p_value", "drift_detected"]:
        assert key in result


def test_compute_drift_ks_statistic_non_negative():
    ref = [0.2, 0.4, 0.6] * 20
    cur = [0.1, 0.3, 0.5] * 20
    result = compute_drift(ref, cur)
    assert result["ks_statistic"] >= 0.0


def test_compute_drift_p_value_in_range():
    ref = [0.3] * 40
    cur = [0.4] * 40
    result = compute_drift(ref, cur)
    assert 0.0 <= result["p_value"] <= 1.0


def test_get_recent_predictions_returns_list(db_session):
    result = get_recent_predictions(db_session)
    assert isinstance(result, list)


def test_get_recent_predictions_empty_hours(db_session):
    result = get_recent_predictions(db_session, hours=0)
    assert isinstance(result, list)


@pytest.mark.parametrize(
    "ref_val,cur_val,should_drift",
    [
        (0.5, 0.5, False),
        (0.1, 0.9, True),
        (0.3, 0.32, False),
    ],
)
def test_compute_drift_parametrized(ref_val, cur_val, should_drift):
    ref = [ref_val] * 60
    cur = [cur_val] * 60
    result = compute_drift(ref, cur)
    if should_drift:
        assert result["drift_detected"] is True
    else:
        assert result["drift_detected"] is False


def test_multiple_reference_distributions():
    set_reference_distribution("feature_a", [0.1] * 20)
    set_reference_distribution("feature_b", [0.5] * 20)
    from app.monitoring import _reference_features

    assert "feature_a" in _reference_features
    assert "feature_b" in _reference_features
