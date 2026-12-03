"""Extended tests for ops-vision app/features.py (batch 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    ColumnSelector,
    LatencyErrRatioTransformer,
    LogLatencyTransformer,
    ResourcePressureTransformer,
    ThroughputPressureTransformer,
)


def _base_df(**overrides) -> pd.DataFrame:
    base = {
        "cpu_usage_pct": [50.0],
        "memory_usage_pct": [60.0],
        "error_rate_per_min": [5.0],
        "latency_p99_ms": [200.0],
        "request_rate_per_sec": [100.0],
        "disk_io_util_pct": [30.0],
    }
    base.update(overrides)
    return pd.DataFrame(base)


class TestResourcePressureTransformerExtended:
    def test_adds_resource_pressure_column(self) -> None:
        df = _base_df()
        result = ResourcePressureTransformer().fit_transform(df)
        assert "resource_pressure" in result.columns

    def test_does_not_modify_original(self) -> None:
        df = _base_df()
        ResourcePressureTransformer().transform(df)
        assert "resource_pressure" not in df.columns

    def test_zero_cpu_memory_gives_zero_pressure(self) -> None:
        df = _base_df(cpu_usage_pct=[0.0], memory_usage_pct=[0.0])
        result = ResourcePressureTransformer().transform(df)
        assert result["resource_pressure"].iloc[0] == pytest.approx(0.0)

    def test_full_cpu_full_memory_gives_one(self) -> None:
        df = _base_df(cpu_usage_pct=[100.0], memory_usage_pct=[100.0])
        result = ResourcePressureTransformer().transform(df)
        assert result["resource_pressure"].iloc[0] == pytest.approx(1.0)

    def test_weighted_sum_correct(self) -> None:
        df = _base_df(cpu_usage_pct=[80.0], memory_usage_pct=[50.0])
        result = ResourcePressureTransformer().transform(df)
        expected = (0.6 * 80.0 + 0.4 * 50.0) / 100.0
        assert result["resource_pressure"].iloc[0] == pytest.approx(expected)

    def test_fit_returns_self(self) -> None:
        t = ResourcePressureTransformer()
        assert t.fit(_base_df()) is t


class TestLatencyErrRatioTransformerExtended:
    def test_adds_latency_err_ratio_column(self) -> None:
        df = _base_df()
        result = LatencyErrRatioTransformer().transform(df)
        assert "latency_err_ratio" in result.columns

    def test_does_not_modify_original(self) -> None:
        df = _base_df()
        LatencyErrRatioTransformer().transform(df)
        assert "latency_err_ratio" not in df.columns

    def test_zero_error_rate_uses_clamp(self) -> None:
        df = _base_df(error_rate_per_min=[0.0])
        result = LatencyErrRatioTransformer().transform(df)
        assert result["latency_err_ratio"].iloc[0] > 0.0

    def test_ratio_proportional_to_latency(self) -> None:
        df1 = _base_df(latency_p99_ms=[100.0])
        df2 = _base_df(latency_p99_ms=[200.0])
        r1 = LatencyErrRatioTransformer().transform(df1)["latency_err_ratio"].iloc[0]
        r2 = LatencyErrRatioTransformer().transform(df2)["latency_err_ratio"].iloc[0]
        assert r2 == pytest.approx(r1 * 2, rel=1e-4)


class TestThroughputPressureTransformerExtended:
    def test_adds_throughput_pressure_column(self) -> None:
        df = _base_df()
        result = ThroughputPressureTransformer().transform(df)
        assert "throughput_pressure" in result.columns

    def test_zero_disk_io_gives_request_rate(self) -> None:
        df = _base_df(request_rate_per_sec=[100.0], disk_io_util_pct=[0.0])
        result = ThroughputPressureTransformer().transform(df)
        assert result["throughput_pressure"].iloc[0] == pytest.approx(100.0)

    def test_high_disk_io_amplifies_pressure(self) -> None:
        df1 = _base_df(disk_io_util_pct=[0.0])
        df2 = _base_df(disk_io_util_pct=[100.0])
        r1 = ThroughputPressureTransformer().transform(df1)["throughput_pressure"].iloc[0]
        r2 = ThroughputPressureTransformer().transform(df2)["throughput_pressure"].iloc[0]
        assert r2 > r1


class TestLogLatencyTransformerExtended:
    def test_adds_log_latency_column(self) -> None:
        df = _base_df()
        result = LogLatencyTransformer().transform(df)
        assert "log_latency_p99" in result.columns

    def test_zero_latency_gives_zero(self) -> None:
        df = _base_df(latency_p99_ms=[0.0])
        result = LogLatencyTransformer().transform(df)
        assert result["log_latency_p99"].iloc[0] == pytest.approx(0.0)

    def test_negative_latency_clamped_to_zero(self) -> None:
        df = _base_df(latency_p99_ms=[-100.0])
        result = LogLatencyTransformer().transform(df)
        assert result["log_latency_p99"].iloc[0] == pytest.approx(0.0)

    def test_log1p_monotone(self) -> None:
        df1 = _base_df(latency_p99_ms=[100.0])
        df2 = _base_df(latency_p99_ms=[200.0])
        r1 = LogLatencyTransformer().transform(df1)["log_latency_p99"].iloc[0]
        r2 = LogLatencyTransformer().transform(df2)["log_latency_p99"].iloc[0]
        assert r2 > r1


class TestColumnSelectorExtended:
    def test_selects_correct_columns(self) -> None:
        df = _base_df()
        result = ColumnSelector(["cpu_usage_pct", "memory_usage_pct"]).transform(df)
        assert result.shape[1] == 2

    def test_output_is_numpy_array(self) -> None:
        df = _base_df()
        result = ColumnSelector(["cpu_usage_pct"]).transform(df)
        assert isinstance(result, np.ndarray)

    def test_values_match_dataframe(self) -> None:
        df = _base_df(cpu_usage_pct=[42.0])
        result = ColumnSelector(["cpu_usage_pct"]).transform(df)
        assert result[0, 0] == pytest.approx(42.0)

    def test_fit_returns_self(self) -> None:
        cs = ColumnSelector(["cpu_usage_pct"])
        assert cs.fit(_base_df()) is cs
