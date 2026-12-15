"""Extended tests for suite-cast hotel booking feature engineering."""

from __future__ import annotations

import pandas as pd
import pytest

from app.features import (
    HotelFeatureEngineer,
    lead_time_bucket_label,
    seasonality_score_for_month,
)


@pytest.fixture
def sample_bookings():
    return pd.DataFrame(
        {
            "lead_time": [1, 10, 30, 90],
            "length_of_stay": [2, 3, 7, 1],
            "guests_count": [2, 1, 4, 2],
            "checkin_month": [7, 12, 4, 9],  # summer, winter, spring, fall
            "checkin_dayofweek": [5, 1, 3, 6],  # 5=sat, 6=sun
            "is_weekend": [1, 0, 0, 1],
            "current_occ_rate": [0.85, 0.65, 0.70, 0.80],
            "prev_year_occ_rate": [0.80, 0.70, 0.68, 0.75],
            "room_rate": [200.0, 150.0, 120.0, 180.0],
            "competitor_avg_rate": [180.0, 160.0, 125.0, 170.0],
            "special_event": [1, 0, 0, 0],
            "room_type": ["deluxe", "standard", "suite", "standard"],
            "booking_channel": ["direct", "ota", "online", "direct"],
        }
    )


# ---------------------------------------------------------------------------
# HotelFeatureEngineer
# ---------------------------------------------------------------------------


def test_hotel_feature_engineer_output_columns(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    for col in (
        "lead_time_bucket",
        "seasonality_score",
        "competitor_rate_ratio",
        "weekend_summer_flag",
        "yoy_occ_delta",
    ):
        assert col in result.columns


def test_hotel_feature_engineer_shape(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    assert result.shape[0] == 4


def test_hotel_feature_engineer_seasonality_summer(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    # Row 0: checkin_month=7 (summer) → 1.4
    assert result["seasonality_score"].iloc[0] == pytest.approx(1.4)


def test_hotel_feature_engineer_seasonality_winter(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    # Row 1: checkin_month=12 (winter) → 0.7
    assert result["seasonality_score"].iloc[1] == pytest.approx(0.7)


def test_hotel_feature_engineer_weekend_summer_flag(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    # Row 0: is_weekend=1 AND summer → 1
    assert result["weekend_summer_flag"].iloc[0] == 1
    # Row 1: is_weekend=0 → 0
    assert result["weekend_summer_flag"].iloc[1] == 0


def test_hotel_feature_engineer_yoy_occ_delta(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    # Row 0: 0.85 - 0.80 = 0.05
    assert result["yoy_occ_delta"].iloc[0] == pytest.approx(0.05, abs=1e-5)


def test_hotel_feature_engineer_competitor_ratio_clamped(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    # All ratios should be in [0.5, 3.0]
    assert (result["competitor_rate_ratio"] >= 0.5).all()
    assert (result["competitor_rate_ratio"] <= 3.0).all()


def test_hotel_feature_engineer_room_type_enc(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    # standard=0, deluxe=1, suite=2 (from ROOM_TYPES)
    assert result["room_type_enc"].iloc[0] == 1.0  # deluxe
    assert result["room_type_enc"].iloc[1] == 0.0  # standard


def test_hotel_feature_engineer_no_nulls(sample_bookings):
    result = HotelFeatureEngineer().fit_transform(sample_bookings)
    assert result.isnull().sum().sum() == 0


# ---------------------------------------------------------------------------
# lead_time_bucket_label
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "days,expected",
    [
        (0, "last_minute"),
        (3, "last_minute"),
        (4, "short"),
        (14, "short"),
        (15, "medium"),
        (60, "medium"),
        (61, "advance"),
        (365, "advance"),
    ],
)
def test_lead_time_bucket_label(days, expected):
    assert lead_time_bucket_label(days) == expected


# ---------------------------------------------------------------------------
# seasonality_score_for_month
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "month,expected",
    [
        (7, 1.4),  # summer
        (12, 0.7),  # winter
        (4, 1.0),  # spring
        (10, 0.9),  # fall
    ],
)
def test_seasonality_score_for_month(month, expected):
    assert seasonality_score_for_month(month) == pytest.approx(expected)
