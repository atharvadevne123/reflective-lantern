"""Extended tests for app.constants – value sanity and consistency checks."""

from __future__ import annotations

import pytest

from app.constants import (
    DEFAULT_CACHE_MAX_SIZE,
    DEFAULT_CACHE_TTL_SECONDS,
    DEFAULT_RATE_LIMIT_PER_MINUTE,
    DRIFT_P_THRESHOLD,
    EFFICIENCY_GRADE_A_THRESHOLD,
    EFFICIENCY_GRADE_B_THRESHOLD,
    GRID_INTENSITY_KG_PER_KWH,
    IQR_MULTIPLIER,
    MAX_CONSUMPTION_KWH,
    MAX_FORECAST_HORIZON,
    MAX_HUMIDITY_PCT,
    MAX_OCCUPANCY,
    MAX_TEMPERATURE_C,
    MIN_CONSUMPTION_KWH,
    MIN_HUMIDITY_PCT,
    MIN_REFERENCE_SIZE,
    MIN_TEMPERATURE_C,
    REFERENCE_WINDOW_SIZE,
    ZSCORE_THRESHOLD,
)


class TestAnomalyConstants:
    def test_zscore_threshold_positive(self) -> None:
        assert ZSCORE_THRESHOLD > 0.0

    def test_iqr_multiplier_positive(self) -> None:
        assert IQR_MULTIPLIER > 0.0

    def test_min_reference_size_at_least_one(self) -> None:
        assert MIN_REFERENCE_SIZE >= 1


class TestDriftConstants:
    def test_reference_window_positive(self) -> None:
        assert REFERENCE_WINDOW_SIZE > 0

    def test_drift_p_threshold_valid_probability(self) -> None:
        assert 0.0 < DRIFT_P_THRESHOLD < 1.0


class TestEnergyBounds:
    def test_min_consumption_non_negative(self) -> None:
        assert MIN_CONSUMPTION_KWH >= 0.0

    def test_max_gt_min_consumption(self) -> None:
        assert MAX_CONSUMPTION_KWH > MIN_CONSUMPTION_KWH

    def test_temperature_range_valid(self) -> None:
        assert MIN_TEMPERATURE_C < MAX_TEMPERATURE_C

    def test_humidity_range_zero_to_hundred(self) -> None:
        assert MIN_HUMIDITY_PCT == 0.0
        assert MAX_HUMIDITY_PCT == 100.0

    def test_max_occupancy_positive(self) -> None:
        assert MAX_OCCUPANCY > 0

    def test_forecast_horizon_at_least_one_hour(self) -> None:
        assert MAX_FORECAST_HORIZON >= 1


class TestGridIntensity:
    def test_all_values_positive(self) -> None:
        for region, val in GRID_INTENSITY_KG_PER_KWH.items():
            assert val > 0.0, f"{region} intensity must be positive"

    def test_default_region_exists(self) -> None:
        assert "default" in GRID_INTENSITY_KG_PER_KWH

    @pytest.mark.parametrize(
        "region", ["northeast", "midwest", "south", "west", "texas"]
    )
    def test_known_regions_present(self, region: str) -> None:
        assert region in GRID_INTENSITY_KG_PER_KWH


class TestCacheAndRateLimits:
    def test_cache_ttl_positive(self) -> None:
        assert DEFAULT_CACHE_TTL_SECONDS > 0

    def test_cache_max_size_positive(self) -> None:
        assert DEFAULT_CACHE_MAX_SIZE > 0

    def test_rate_limit_positive(self) -> None:
        assert DEFAULT_RATE_LIMIT_PER_MINUTE > 0


class TestEfficiencyThresholds:
    def test_grade_a_above_grade_b(self) -> None:
        assert EFFICIENCY_GRADE_A_THRESHOLD > EFFICIENCY_GRADE_B_THRESHOLD

    def test_thresholds_between_zero_and_one(self) -> None:
        for t in (EFFICIENCY_GRADE_A_THRESHOLD, EFFICIENCY_GRADE_B_THRESHOLD):
            assert 0.0 < t < 1.0
