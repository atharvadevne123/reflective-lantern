"""Extended tests for ops-vision SRE incident prediction feature transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    LatencyErrRatioTransformer,
    LogLatencyTransformer,
    ResourcePressureTransformer,
    ThroughputPressureTransformer,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "cpu_usage_pct": [60.0, 90.0, 20.0],
            "memory_usage_pct": [50.0, 80.0, 30.0],
            "error_rate_per_min": [5.0, 0.0, 2.0],
            "latency_p99_ms": [100.0, 500.0, 50.0],
            "request_rate_per_sec": [100.0, 500.0, 20.0],
            "disk_io_util_pct": [30.0, 90.0, 10.0],
        }
    )


# ---------------------------------------------------------------------------
# ResourcePressureTransformer
# ---------------------------------------------------------------------------


def test_resource_pressure_adds_column(sample_df):
    result = ResourcePressureTransformer().fit_transform(sample_df)
    assert "resource_pressure" in result.columns


def test_resource_pressure_weighted_formula(sample_df):
    result = ResourcePressureTransformer().fit_transform(sample_df)
    for i in range(len(sample_df)):
        expected = (
            0.6 * sample_df["cpu_usage_pct"].iloc[i] + 0.4 * sample_df["memory_usage_pct"].iloc[i]
        ) / 100.0
        assert result["resource_pressure"].iloc[i] == pytest.approx(expected, rel=1e-5)


def test_resource_pressure_range(sample_df):
    result = ResourcePressureTransformer().fit_transform(sample_df)
    # Max CPU=100, memory=100 → pressure = 1.0
    assert (result["resource_pressure"] <= 1.0).all()
    assert (result["resource_pressure"] >= 0.0).all()


# ---------------------------------------------------------------------------
# LatencyErrRatioTransformer
# ---------------------------------------------------------------------------


def test_latency_err_ratio_adds_column(sample_df):
    result = LatencyErrRatioTransformer().fit_transform(sample_df)
    assert "latency_err_ratio" in result.columns


def test_latency_err_ratio_no_div_by_zero(sample_df):
    # Row 1: error_rate = 0.0 → clamped to 0.001
    result = LatencyErrRatioTransformer().fit_transform(sample_df)
    assert result["latency_err_ratio"].iloc[1] == pytest.approx(500.0 / 0.001, rel=1e-4)


def test_latency_err_ratio_positive(sample_df):
    result = LatencyErrRatioTransformer().fit_transform(sample_df)
    assert (result["latency_err_ratio"] > 0).all()


# ---------------------------------------------------------------------------
# ThroughputPressureTransformer
# ---------------------------------------------------------------------------


def test_throughput_pressure_adds_column(sample_df):
    result = ThroughputPressureTransformer().fit_transform(sample_df)
    assert "throughput_pressure" in result.columns


def test_throughput_pressure_formula(sample_df):
    result = ThroughputPressureTransformer().fit_transform(sample_df)
    for i in range(len(sample_df)):
        expected = sample_df["request_rate_per_sec"].iloc[i] * (
            1 + sample_df["disk_io_util_pct"].iloc[i] / 100.0
        )
        assert result["throughput_pressure"].iloc[i] == pytest.approx(expected, rel=1e-5)


def test_throughput_pressure_monotone_with_io():
    df = pd.DataFrame(
        {
            "request_rate_per_sec": [100.0, 100.0],
            "disk_io_util_pct": [10.0, 90.0],
        }
    )
    result = ThroughputPressureTransformer().fit_transform(df)
    assert result["throughput_pressure"].iloc[1] > result["throughput_pressure"].iloc[0]


# ---------------------------------------------------------------------------
# LogLatencyTransformer
# ---------------------------------------------------------------------------


def test_log_latency_adds_column(sample_df):
    result = LogLatencyTransformer().fit_transform(sample_df)
    assert "log_latency_p99" in result.columns


def test_log_latency_values(sample_df):
    result = LogLatencyTransformer().fit_transform(sample_df)
    for i in range(len(sample_df)):
        expected = float(np.log1p(sample_df["latency_p99_ms"].iloc[i]))
        assert result["log_latency_p99"].iloc[i] == pytest.approx(expected, rel=1e-5)


def test_log_latency_zero_input():
    df = pd.DataFrame({"latency_p99_ms": [0.0]})
    result = LogLatencyTransformer().fit_transform(df)
    assert result["log_latency_p99"].iloc[0] == 0.0
