"""Extended drift monitor tests for Ops-Vision — batch 2."""

from __future__ import annotations

import pytest

from app.monitoring import DRIFT_THRESHOLD, FEATURE_COLS, DriftMonitor, DriftResult, get_monitor


@pytest.fixture()
def monitor() -> DriftMonitor:
    return DriftMonitor(threshold=DRIFT_THRESHOLD)


@pytest.fixture()
def drift_result_stable() -> DriftResult:
    return DriftResult(feature_name="cpu_usage_pct", ks_statistic=0.03, p_value=0.4, drifted=False)


@pytest.fixture()
def drift_result_drifted() -> DriftResult:
    return DriftResult(
        feature_name="latency_p99_ms", ks_statistic=0.3, p_value=0.001, drifted=True
    )


def test_drift_result_to_dict_has_all_keys(drift_result_drifted):
    d = drift_result_drifted.to_dict()
    for key in ["feature_name", "ks_statistic", "p_value", "drifted", "timestamp"]:
        assert key in d


def test_drift_result_repr_contains_feature_name(drift_result_drifted):
    s = repr(drift_result_drifted)
    assert "latency_p99_ms" in s


def test_drift_result_repr_contains_drifted_status(drift_result_drifted):
    s = repr(drift_result_drifted)
    assert "DRIFTED" in s


def test_drift_result_repr_stable_status(drift_result_stable):
    s = repr(drift_result_stable)
    assert "stable" in s


def test_monitor_to_dict_has_expected_keys(monitor):
    d = monitor.to_dict()
    for key in ["reference_size", "current_size", "threshold", "feature_count", "feature_cols"]:
        assert key in d


def test_monitor_drifted_features_returns_only_drifted(
    monitor, drift_result_stable, drift_result_drifted
):
    results = [drift_result_stable, drift_result_drifted]
    drifted = monitor.drifted_features(results)
    assert "latency_p99_ms" in drifted
    assert "cpu_usage_pct" not in drifted


def test_monitor_stable_features_returns_only_stable(
    monitor, drift_result_stable, drift_result_drifted
):
    results = [drift_result_stable, drift_result_drifted]
    stable = monitor.stable_features(results)
    assert "cpu_usage_pct" in stable
    assert "latency_p99_ms" not in stable


def test_monitor_any_drifted_true_when_at_least_one(
    monitor, drift_result_stable, drift_result_drifted
):
    assert monitor.any_drifted([drift_result_stable, drift_result_drifted])


def test_monitor_any_drifted_false_when_none(monitor, drift_result_stable):
    assert not monitor.any_drifted([drift_result_stable])


def test_monitor_drift_rate_all_drifted(monitor, drift_result_drifted):
    rate = monitor.drift_rate([drift_result_drifted, drift_result_drifted])
    assert rate == pytest.approx(1.0, abs=1e-4)


def test_monitor_drift_rate_none_drifted(monitor, drift_result_stable):
    rate = monitor.drift_rate([drift_result_stable, drift_result_stable])
    assert rate == pytest.approx(0.0, abs=1e-4)


def test_monitor_drift_rate_empty_returns_zero(monitor):
    assert monitor.drift_rate([]) == pytest.approx(0.0, abs=1e-4)


def test_monitor_drift_summary_has_all_keys(monitor, drift_result_stable, drift_result_drifted):
    summary = monitor.drift_summary([drift_result_stable, drift_result_drifted])
    for key in [
        "any_drifted",
        "drift_rate",
        "drifted_features",
        "stable_features",
        "total_features",
    ]:
        assert key in summary


def test_get_monitor_returns_same_instance():
    m1 = get_monitor()
    m2 = get_monitor()
    assert m1 is m2


@pytest.mark.parametrize("feature", FEATURE_COLS[:3])
def test_feature_cols_present_in_monitor_to_dict(monitor, feature: str):
    d = monitor.to_dict()
    assert feature in d["feature_cols"]
