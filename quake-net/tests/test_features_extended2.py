"""Extended tests for quake-net GeoFeatureEngineer and FaultTypeEncoder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    FAULT_TYPES,
    FaultTypeEncoder,
    GeoFeatureEngineer,
    LagRollingFeatures,
    make_synthetic_dataset,
)


@pytest.fixture
def sample_row():
    return pd.DataFrame(
        {
            "latitude": [35.0],
            "longitude": [139.0],
            "depth_km": [10.0],
            "station_count": [15],
            "p_wave_amplitude": [2.0],
            "s_wave_amplitude": [4.0],
            "epicentral_distance_km": [100.0],
            "fault_type": ["strike_slip"],
        }
    )


@pytest.fixture
def multi_row():
    return pd.DataFrame(
        {
            "latitude": [-10.0, 55.0, 0.0],
            "longitude": [170.0, -5.0, 90.0],
            "depth_km": [5.0, 50.0, 200.0],
            "station_count": [5, 20, 40],
            "p_wave_amplitude": [1.0, 3.0, 0.5],
            "s_wave_amplitude": [2.0, 6.0, 1.0],
            "epicentral_distance_km": [50.0, 200.0, 500.0],
            "fault_type": ["reverse", "normal", "unknown"],
        }
    )


# ---------------------------------------------------------------------------
# GeoFeatureEngineer
# ---------------------------------------------------------------------------


def test_geo_engineer_adds_expected_columns(sample_row):
    eng = GeoFeatureEngineer()
    result = eng.fit_transform(sample_row)
    for col in [
        "dist_to_equator",
        "dist_to_dateline",
        "p_seismic_moment",
        "s_seismic_moment",
        "sp_amplitude_ratio",
        "depth_corrected_p",
        "depth_corrected_s",
        "station_density",
        "log_depth",
        "total_wave_energy",
    ]:
        assert col in result.columns


def test_geo_engineer_dist_to_equator(sample_row):
    result = GeoFeatureEngineer().fit_transform(sample_row)
    assert result.loc[0, "dist_to_equator"] == pytest.approx(abs(35.0))


def test_geo_engineer_sp_ratio_positive(multi_row):
    result = GeoFeatureEngineer().fit_transform(multi_row)
    assert (result["sp_amplitude_ratio"] > 0).all()


def test_geo_engineer_total_wave_energy(sample_row):
    result = GeoFeatureEngineer().fit_transform(sample_row)
    expected = np.sqrt(2.0**2 + 4.0**2)
    assert result.loc[0, "total_wave_energy"] == pytest.approx(expected)


def test_geo_engineer_no_nan(multi_row):
    result = GeoFeatureEngineer().fit_transform(multi_row)
    assert result.isnull().sum().sum() == 0


# ---------------------------------------------------------------------------
# FaultTypeEncoder
# ---------------------------------------------------------------------------


def test_fault_encoder_drops_fault_type_column(sample_row):
    result = FaultTypeEncoder().fit_transform(sample_row)
    assert "fault_type" not in result.columns


def test_fault_encoder_adds_seismicity_score(sample_row):
    result = FaultTypeEncoder().fit_transform(sample_row)
    assert "fault_seismicity_score" in result.columns
    assert result.loc[0, "fault_seismicity_score"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    "ft,expected_score",
    [
        ("reverse", 0.9),
        ("strike_slip", 0.75),
        ("oblique", 0.6),
        ("normal", 0.5),
        ("unknown", 0.4),
    ],
)
def test_fault_encoder_seismicity_scores(ft, expected_score):
    df = pd.DataFrame({"fault_type": [ft], "depth_km": [10.0]})
    result = FaultTypeEncoder().fit_transform(df)
    assert result.loc[0, "fault_seismicity_score"] == pytest.approx(expected_score)


def test_fault_encoder_one_hot_indicators(multi_row):
    result = FaultTypeEncoder().fit_transform(multi_row)
    for ft in FAULT_TYPES:
        assert f"fault_{ft}" in result.columns


def test_fault_encoder_one_hot_exclusivity(sample_row):
    result = FaultTypeEncoder().fit_transform(sample_row)
    indicator_cols = [f"fault_{ft}" for ft in FAULT_TYPES]
    # exactly one indicator should be 1
    assert result[indicator_cols].sum(axis=1).iloc[0] == 1


# ---------------------------------------------------------------------------
# LagRollingFeatures
# ---------------------------------------------------------------------------


def test_lag_rolling_adds_columns(multi_row):
    result = LagRollingFeatures(windows=[3, 5]).fit_transform(multi_row)
    assert "p_wave_amplitude_roll_mean_3" in result.columns
    assert "p_wave_amplitude_lag1" in result.columns
    assert "s_wave_amplitude_lag2" in result.columns


def test_lag_rolling_no_nan(multi_row):
    result = LagRollingFeatures(windows=[3]).fit_transform(multi_row)
    assert result.isnull().sum().sum() == 0


# ---------------------------------------------------------------------------
# make_synthetic_dataset
# ---------------------------------------------------------------------------


def test_synthetic_dataset_shape():
    df = make_synthetic_dataset(n_samples=50, seed=0)
    assert df.shape[0] == 50
    assert "magnitude" in df.columns


def test_synthetic_dataset_magnitude_range():
    df = make_synthetic_dataset(n_samples=200, seed=1)
    assert df["magnitude"].between(0.1, 9.5).all()
