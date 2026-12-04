"""Extended tests for temporal-pulse feature engineering module."""

from __future__ import annotations

import pandas as pd
import pytest

from app.features import (
    LAG_STEPS,
    WINDOW_SIZES,
    add_lag_features,
    add_rate_of_change,
    add_rolling_statistics,
    build_feature_matrix,
)


class TestWindowSizesAndLagSteps:
    def test_window_sizes_nonempty(self):
        assert len(WINDOW_SIZES) > 0

    def test_window_sizes_positive(self):
        assert all(w > 0 for w in WINDOW_SIZES)

    def test_lag_steps_nonempty(self):
        assert len(LAG_STEPS) > 0

    def test_lag_steps_positive(self):
        assert all(s > 0 for s in LAG_STEPS)


class TestAddRollingStatistics:
    def _make_df(self):
        return pd.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})

    def test_adds_roll_mean_columns(self):
        df = self._make_df()
        result = add_rolling_statistics(df, ["val"])
        for w in WINDOW_SIZES:
            assert f"val_roll_mean_{w}" in result.columns

    def test_adds_roll_std_columns(self):
        df = self._make_df()
        result = add_rolling_statistics(df, ["val"])
        for w in WINDOW_SIZES:
            assert f"val_roll_std_{w}" in result.columns

    def test_adds_roll_min_columns(self):
        df = self._make_df()
        result = add_rolling_statistics(df, ["val"])
        for w in WINDOW_SIZES:
            assert f"val_roll_min_{w}" in result.columns

    def test_adds_roll_max_columns(self):
        df = self._make_df()
        result = add_rolling_statistics(df, ["val"])
        for w in WINDOW_SIZES:
            assert f"val_roll_max_{w}" in result.columns

    def test_length_preserved(self):
        df = self._make_df()
        result = add_rolling_statistics(df, ["val"])
        assert len(result) == len(df)

    def test_no_nans_in_mean(self):
        df = self._make_df()
        result = add_rolling_statistics(df, ["val"])
        assert not result["val_roll_mean_5"].isna().any()

    def test_roll_max_gte_roll_min(self):
        df = self._make_df()
        result = add_rolling_statistics(df, ["val"])
        for w in WINDOW_SIZES:
            assert (result[f"val_roll_max_{w}"] >= result[f"val_roll_min_{w}"]).all()


class TestAddLagFeatures:
    def _make_df(self):
        return pd.DataFrame({"val": [10.0, 20.0, 30.0, 40.0, 50.0]})

    def test_adds_lag_columns(self):
        df = self._make_df()
        result = add_lag_features(df, ["val"])
        for lag in LAG_STEPS:
            assert f"val_lag_{lag}" in result.columns

    def test_length_preserved(self):
        df = self._make_df()
        result = add_lag_features(df, ["val"])
        assert len(result) == len(df)

    def test_lag_1_shifts_by_one(self):
        df = self._make_df()
        result = add_lag_features(df, ["val"])
        assert result["val_lag_1"].iloc[1] == pytest.approx(10.0)

    def test_no_nans_after_bfill(self):
        df = self._make_df()
        result = add_lag_features(df, ["val"])
        for lag in LAG_STEPS:
            assert not result[f"val_lag_{lag}"].isna().any()


class TestAddRateOfChange:
    def _make_df(self):
        return pd.DataFrame({"val": [1.0, 2.0, 4.0, 8.0, 16.0]})

    def test_adds_roc_column(self):
        df = self._make_df()
        result = add_rate_of_change(df, ["val"])
        assert "val_roc" in result.columns

    def test_adds_roc2_column(self):
        df = self._make_df()
        result = add_rate_of_change(df, ["val"])
        assert "val_roc2" in result.columns

    def test_length_preserved(self):
        df = self._make_df()
        result = add_rate_of_change(df, ["val"])
        assert len(result) == len(df)

    def test_first_roc_is_zero(self):
        df = self._make_df()
        result = add_rate_of_change(df, ["val"])
        assert result["val_roc"].iloc[0] == pytest.approx(0.0)

    def test_roc_no_nans(self):
        df = self._make_df()
        result = add_rate_of_change(df, ["val"])
        assert not result["val_roc"].isna().any()


class TestBuildFeatureMatrix:
    def test_returns_tuple(self):
        readings = [{"val": float(i)} for i in range(10)]
        df, cols = build_feature_matrix(readings, ["val"])
        assert isinstance(df, pd.DataFrame)
        assert isinstance(cols, list)

    def test_feature_cols_nonempty(self):
        readings = [{"val": float(i)} for i in range(10)]
        _, cols = build_feature_matrix(readings, ["val"])
        assert len(cols) > 0

    def test_no_nans_in_output(self):
        readings = [{"val": float(i)} for i in range(20)]
        df, cols = build_feature_matrix(readings, ["val"])
        assert not df[cols].isna().any().any()

    def test_length_preserved(self):
        readings = [{"val": float(i)} for i in range(10)]
        df, _ = build_feature_matrix(readings, ["val"])
        assert len(df) == 10
