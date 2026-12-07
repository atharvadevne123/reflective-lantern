"""Second extended tests for fleet-mind domain constants."""

from __future__ import annotations

from app.constants import (
    BATTERY_VOLTAGE_CRITICAL_V,
    BATTERY_VOLTAGE_LOW_V,
    BATTERY_VOLTAGE_NOMINAL_V,
    BRAKE_PAD_CRITICAL_MM,
    BRAKE_PAD_NEW_MM,
    BRAKE_PAD_WORN_THRESHOLD_MM,
    DEFAULT_RATE_LIMIT_RPM,
    DRIFT_BASELINE_SAMPLES,
    DRIFT_MIN_OBSERVATIONS,
    ENGINE_TEMP_CRITICAL_C,
    ENGINE_TEMP_NORMAL_MAX_C,
    ENGINE_TEMP_WARNING_C,
    OIL_PRESSURE_CRITICAL_BAR,
    OIL_PRESSURE_MIN_BAR,
    RUL_KM_PER_MM_BRAKE,
    SCALER_WARMUP_ROWS,
    TIRE_PRESSURE_HIGH_BAR,
    TIRE_PRESSURE_LOW_BAR,
    TIRE_PRESSURE_NOMINAL_BAR,
)


class TestBrakePadConstants:
    def test_new_greater_than_worn(self):
        assert BRAKE_PAD_NEW_MM > BRAKE_PAD_WORN_THRESHOLD_MM

    def test_worn_greater_than_critical(self):
        assert BRAKE_PAD_WORN_THRESHOLD_MM > BRAKE_PAD_CRITICAL_MM

    def test_critical_positive(self):
        assert BRAKE_PAD_CRITICAL_MM > 0

    def test_new_is_12mm(self):
        assert BRAKE_PAD_NEW_MM == 12.0


class TestEngineTempConstants:
    def test_ascending_order(self):
        assert ENGINE_TEMP_NORMAL_MAX_C < ENGINE_TEMP_WARNING_C < ENGINE_TEMP_CRITICAL_C

    def test_normal_max_positive(self):
        assert ENGINE_TEMP_NORMAL_MAX_C > 0

    def test_critical_is_115(self):
        assert ENGINE_TEMP_CRITICAL_C == 115.0


class TestOilPressureConstants:
    def test_min_greater_than_critical(self):
        assert OIL_PRESSURE_MIN_BAR > OIL_PRESSURE_CRITICAL_BAR

    def test_critical_positive(self):
        assert OIL_PRESSURE_CRITICAL_BAR > 0


class TestBatteryVoltageConstants:
    def test_nominal_greater_than_low(self):
        assert BATTERY_VOLTAGE_NOMINAL_V > BATTERY_VOLTAGE_LOW_V

    def test_low_greater_than_critical(self):
        assert BATTERY_VOLTAGE_LOW_V > BATTERY_VOLTAGE_CRITICAL_V

    def test_nominal_is_12_6(self):
        assert BATTERY_VOLTAGE_NOMINAL_V == 12.6


class TestTirePressureConstants:
    def test_low_less_than_nominal(self):
        assert TIRE_PRESSURE_LOW_BAR < TIRE_PRESSURE_NOMINAL_BAR

    def test_nominal_less_than_high(self):
        assert TIRE_PRESSURE_NOMINAL_BAR < TIRE_PRESSURE_HIGH_BAR

    def test_nominal_is_2_4(self):
        assert TIRE_PRESSURE_NOMINAL_BAR == 2.4


class TestOtherConstants:
    def test_rul_km_per_mm_positive(self):
        assert RUL_KM_PER_MM_BRAKE > 0

    def test_drift_baseline_gt_min_obs(self):
        assert DRIFT_BASELINE_SAMPLES > DRIFT_MIN_OBSERVATIONS

    def test_default_rate_limit_positive(self):
        assert DEFAULT_RATE_LIMIT_RPM > 0

    def test_scaler_warmup_positive(self):
        assert SCALER_WARMUP_ROWS > 0

    def test_all_are_numbers(self):
        values = [
            BRAKE_PAD_NEW_MM,
            BRAKE_PAD_WORN_THRESHOLD_MM,
            BRAKE_PAD_CRITICAL_MM,
            ENGINE_TEMP_NORMAL_MAX_C,
            ENGINE_TEMP_WARNING_C,
            ENGINE_TEMP_CRITICAL_C,
            OIL_PRESSURE_MIN_BAR,
            OIL_PRESSURE_CRITICAL_BAR,
            BATTERY_VOLTAGE_NOMINAL_V,
            BATTERY_VOLTAGE_LOW_V,
            BATTERY_VOLTAGE_CRITICAL_V,
            TIRE_PRESSURE_NOMINAL_BAR,
            TIRE_PRESSURE_LOW_BAR,
            TIRE_PRESSURE_HIGH_BAR,
        ]
        for v in values:
            assert isinstance(v, (int, float))
