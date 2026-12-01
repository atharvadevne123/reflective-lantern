"""Tests for input validation utilities."""

from __future__ import annotations

from datetime import datetime

import pytest

from app.validation import (
    extract_temporal_from_datetime,
    is_weekend,
    validate_coordinate,
    validate_load_series,
    validate_price,
    validate_reading_dict,
    validate_region_id,
    validate_temporal_fields,
    validate_weather_fields,
)


class TestValidateTemporalFields:
    def test_valid_inputs_no_errors(self) -> None:
        assert validate_temporal_fields(14, 2, 7) == []

    def test_invalid_hour(self) -> None:
        errors = validate_temporal_fields(25, 0, 1)
        assert any("hour" in e for e in errors)

    def test_invalid_month(self) -> None:
        errors = validate_temporal_fields(12, 0, 13)
        assert any("month" in e for e in errors)

    def test_invalid_dow(self) -> None:
        errors = validate_temporal_fields(12, 7, 6)
        assert any("day_of_week" in e for e in errors)

    @pytest.mark.parametrize("hour", [0, 12, 23])
    def test_boundary_hours_valid(self, hour) -> None:
        assert validate_temporal_fields(hour, 0, 1) == []

    @pytest.mark.parametrize("month", [1, 6, 12])
    def test_boundary_months_valid(self, month) -> None:
        assert validate_temporal_fields(10, 0, month) == []


class TestValidateWeatherFields:
    def test_valid_weather_no_errors(self) -> None:
        assert validate_weather_fields(25.0, 60.0) == []

    def test_temperature_too_hot(self) -> None:
        errors = validate_weather_fields(999.0, 60.0)
        assert any("temperature" in e for e in errors)

    def test_humidity_out_of_range(self) -> None:
        errors = validate_weather_fields(20.0, -10.0)
        assert any("humidity" in e for e in errors)

    @pytest.mark.parametrize("temp", [-40.0, 0.0, 60.0])
    def test_boundary_temps_valid(self, temp) -> None:
        assert validate_weather_fields(temp, 50.0) == []


class TestValidateLoadSeries:
    def test_empty_series_no_errors(self) -> None:
        assert validate_load_series([]) == []

    def test_valid_loads_no_errors(self) -> None:
        assert validate_load_series([3000.0, 4000.0, 3500.0]) == []

    def test_out_of_range_load(self) -> None:
        errors = validate_load_series([-100.0, 3000.0])
        assert len(errors) > 0

    def test_nan_detected(self) -> None:
        errors = validate_load_series([float("nan"), 3000.0])
        assert any("NaN" in e for e in errors)


class TestHelpers:
    def test_weekend_saturday(self) -> None:
        assert is_weekend(5) is True

    def test_weekend_sunday(self) -> None:
        assert is_weekend(6) is True

    def test_weekday_monday(self) -> None:
        assert is_weekend(0) is False

    @pytest.mark.parametrize("dow", [0, 1, 2, 3, 4])
    def test_weekdays_not_weekend(self, dow) -> None:
        assert is_weekend(dow) is False

    def test_extract_temporal_from_datetime(self) -> None:
        dt = datetime(2026, 7, 10, 14, 30)
        result = extract_temporal_from_datetime(dt)
        assert result["hour"] == 14
        assert result["month"] == 7
        assert "is_weekend" in result

    def test_extract_temporal_keys_present(self) -> None:
        dt = datetime(2026, 1, 1, 0, 0)
        result = extract_temporal_from_datetime(dt)
        for key in ("hour", "day_of_week", "month", "is_weekend"):
            assert key in result

    @pytest.mark.parametrize(
        "hour,month,dow",
        [
            (0, 1, 0),
            (23, 12, 6),
            (12, 6, 3),
        ],
    )
    def test_validate_temporal_boundary_values(self, hour, month, dow) -> None:
        assert validate_temporal_fields(hour, dow, month) == []


class TestValidateLoadSeriesExtended:
    def test_single_valid_value(self) -> None:
        assert validate_load_series([5000.0]) == []

    def test_all_zeros_is_valid(self) -> None:
        assert validate_load_series([0.0, 0.0, 0.0]) == []

    @pytest.mark.parametrize("value", [float("inf"), float("-inf")])
    def test_inf_detected(self, value) -> None:
        errors = validate_load_series([value])
        assert len(errors) > 0


class TestValidateBuildingId:
    def test_valid_building_id(self) -> None:
        from app.validation import validate_building_id

        assert validate_building_id("bldg-001") == []

    def test_empty_building_id(self) -> None:
        from app.validation import validate_building_id

        errors = validate_building_id("")
        assert len(errors) > 0

    def test_building_id_too_long(self) -> None:
        from app.validation import validate_building_id

        errors = validate_building_id("a" * 65)
        assert len(errors) > 0

    def test_building_id_invalid_chars(self) -> None:
        from app.validation import validate_building_id

        errors = validate_building_id("bldg@123")
        assert len(errors) > 0

    @pytest.mark.parametrize("bid", ["a", "A1", "bldg-001", "BLDG_002"])
    def test_valid_building_ids(self, bid) -> None:
        from app.validation import validate_building_id

        assert validate_building_id(bid) == []


class TestValidateBatchSize:
    def test_valid_batch(self) -> None:
        from app.validation import validate_batch_size

        assert validate_batch_size(50) == []

    def test_oversized_batch(self) -> None:
        from app.validation import validate_batch_size

        errors = validate_batch_size(101)
        assert len(errors) > 0

    def test_zero_batch(self) -> None:
        from app.validation import validate_batch_size

        errors = validate_batch_size(0)
        assert len(errors) > 0

    @pytest.mark.parametrize("n", [1, 50, 100])
    def test_valid_batch_sizes(self, n) -> None:
        from app.validation import validate_batch_size

        assert validate_batch_size(n) == []


class TestValidateConsumptionKwh:
    def test_valid_value(self) -> None:
        from app.validation import validate_consumption_kwh

        assert validate_consumption_kwh(10.5) == []

    def test_negative_value(self) -> None:
        from app.validation import validate_consumption_kwh

        errors = validate_consumption_kwh(-1.0)
        assert len(errors) > 0

    def test_nan_value(self) -> None:
        import math

        from app.validation import validate_consumption_kwh

        errors = validate_consumption_kwh(math.nan)
        assert len(errors) > 0


class TestValidateFeatureVector:
    def test_valid_vector(self) -> None:
        from app.validation import validate_feature_vector

        assert validate_feature_vector([1.0, 2.0, 3.0]) == []

    def test_empty_vector(self) -> None:
        from app.validation import validate_feature_vector

        errors = validate_feature_vector([])
        assert len(errors) > 0

    def test_wrong_dim(self) -> None:
        from app.validation import validate_feature_vector

        errors = validate_feature_vector([1.0, 2.0, 3.0], expected_dim=5)
        assert len(errors) > 0

    def test_correct_dim(self) -> None:
        from app.validation import validate_feature_vector

        assert validate_feature_vector([1.0, 2.0, 3.0], expected_dim=3) == []


class TestValidateBuildingIdEdgeCases:
    def test_max_length_allowed(self) -> None:
        from app.validation import MAX_BUILDING_ID_LEN, validate_building_id

        bid = "x" * MAX_BUILDING_ID_LEN
        assert validate_building_id(bid) == []

    def test_over_max_length_rejected(self) -> None:
        from app.validation import MAX_BUILDING_ID_LEN, validate_building_id

        bid = "x" * (MAX_BUILDING_ID_LEN + 1)
        assert len(validate_building_id(bid)) > 0

    def test_alphanumeric_with_hyphens_valid(self) -> None:
        from app.validation import validate_building_id

        assert validate_building_id("bldg-001-main") == []

    def test_special_chars_rejected(self) -> None:
        from app.validation import validate_building_id

        assert len(validate_building_id("bldg@001!")) > 0


class TestValidateConsumptionEdgeCases:
    def test_exact_zero_valid(self) -> None:
        from app.validation import validate_consumption_kwh

        assert validate_consumption_kwh(0.0) == []

    def test_exact_max_valid(self) -> None:
        from app.validation import MAX_CONSUMPTION_KWH, validate_consumption_kwh

        assert validate_consumption_kwh(MAX_CONSUMPTION_KWH) == []

    def test_above_max_rejected(self) -> None:
        from app.validation import MAX_CONSUMPTION_KWH, validate_consumption_kwh

        assert len(validate_consumption_kwh(MAX_CONSUMPTION_KWH + 1.0)) > 0

    def test_negative_rejected(self) -> None:
        from app.validation import validate_consumption_kwh

        assert len(validate_consumption_kwh(-0.001)) > 0


def test_batch_validate_readings_all_valid() -> None:
    from app.validation import batch_validate_readings

    readings = [
        {
            "hour": 12,
            "day_of_week": 1,
            "month": 6,
            "temperature_c": 22.0,
            "humidity_pct": 60.0,
            "consumption_kwh": 15.0,
        },
        {
            "hour": 8,
            "day_of_week": 0,
            "month": 3,
            "temperature_c": 5.0,
            "humidity_pct": 40.0,
            "consumption_kwh": 10.0,
        },
    ]
    results = batch_validate_readings(readings)
    assert all(r["valid"] for r in results)
    assert len(results) == 2


def test_batch_validate_readings_detects_errors() -> None:
    from app.validation import batch_validate_readings

    readings = [
        {
            "hour": 25,
            "day_of_week": 1,
            "month": 6,
            "temperature_c": 22.0,
            "humidity_pct": 60.0,
            "consumption_kwh": 5.0,
        },
    ]
    results = batch_validate_readings(readings)
    assert not results[0]["valid"]
    assert any("hour" in e for e in results[0]["errors"])


def test_batch_validate_readings_preserves_index() -> None:
    from app.validation import batch_validate_readings

    readings = [
        {
            "hour": 0,
            "day_of_week": 0,
            "month": 1,
            "temperature_c": 10.0,
            "humidity_pct": 50.0,
            "consumption_kwh": 5.0,
        }
    ] * 5
    results = batch_validate_readings(readings)
    assert [r["index"] for r in results] == list(range(5))


def test_batch_validate_readings_empty() -> None:
    from app.validation import batch_validate_readings

    assert batch_validate_readings([]) == []


def test_batch_validate_readings_bad_temperature() -> None:
    from app.validation import batch_validate_readings

    readings = [
        {
            "hour": 12,
            "day_of_week": 2,
            "month": 7,
            "temperature_c": 200.0,
            "humidity_pct": 50.0,
            "consumption_kwh": 10.0,
        }
    ]
    results = batch_validate_readings(readings)
    assert not results[0]["valid"]
    assert any("temperature_c" in e for e in results[0]["errors"])


@pytest.mark.parametrize("bad_hour", [-1, 24, 100])
def test_batch_validate_readings_bad_hours(bad_hour) -> None:
    from app.validation import batch_validate_readings

    readings = [
        {
            "hour": bad_hour,
            "day_of_week": 0,
            "month": 1,
            "temperature_c": 10.0,
            "humidity_pct": 50.0,
            "consumption_kwh": 5.0,
        }
    ]
    results = batch_validate_readings(readings)
    assert not results[0]["valid"]


def test_validate_forecast_horizon_valid() -> None:
    from app.validation import validate_forecast_horizon

    assert validate_forecast_horizon(24) == []
    assert validate_forecast_horizon(1) == []
    assert validate_forecast_horizon(8760) == []


def test_validate_forecast_horizon_too_small() -> None:
    from app.validation import validate_forecast_horizon

    errors = validate_forecast_horizon(0)
    assert len(errors) > 0
    assert any("1" in e for e in errors)


def test_validate_forecast_horizon_too_large() -> None:
    from app.validation import validate_forecast_horizon

    errors = validate_forecast_horizon(9000, max_horizon=8760)
    assert len(errors) > 0


def test_validate_forecast_horizon_custom_max() -> None:
    from app.validation import validate_forecast_horizon

    assert validate_forecast_horizon(48, max_horizon=24) != []
    assert validate_forecast_horizon(24, max_horizon=24) == []


@pytest.mark.parametrize(
    "horizon,expected_valid",
    [
        (1, True),
        (24, True),
        (168, True),
        (8760, True),
        (0, False),
        (-1, False),
        (8761, False),
    ],
)
def test_validate_forecast_horizon_parametrized(horizon, expected_valid) -> None:
    from app.validation import validate_forecast_horizon

    errors = validate_forecast_horizon(horizon)
    assert (len(errors) == 0) == expected_valid


def test_is_valid_temporal_input_valid() -> None:
    from app.validation import is_valid_temporal_input

    assert is_valid_temporal_input(12, 3, 6) is True


def test_is_valid_temporal_input_bad_hour() -> None:
    from app.validation import is_valid_temporal_input

    assert is_valid_temporal_input(25, 3, 6) is False


def test_is_valid_temporal_input_bad_month() -> None:
    from app.validation import is_valid_temporal_input

    assert is_valid_temporal_input(0, 0, 13) is False


def test_is_valid_temporal_input_bad_dow() -> None:
    from app.validation import is_valid_temporal_input

    assert is_valid_temporal_input(0, 7, 1) is False


def test_clamp_consumption_within_range() -> None:
    from app.validation import clamp_consumption

    assert clamp_consumption(500.0) == pytest.approx(500.0)


def test_clamp_consumption_below_min() -> None:
    from app.validation import clamp_consumption

    assert clamp_consumption(-10.0) == pytest.approx(0.0)


def test_clamp_consumption_above_max() -> None:
    from app.validation import clamp_consumption

    assert clamp_consumption(999_999.0) == pytest.approx(100_000.0)


@pytest.mark.parametrize(
    "hour,dow,month,expected",
    [
        (0, 0, 1, True),
        (23, 6, 12, True),
        (24, 0, 1, False),
        (0, 0, 0, False),
    ],
)
def test_is_valid_temporal_input_parametrized(hour, dow, month, expected) -> None:
    from app.validation import is_valid_temporal_input

    assert is_valid_temporal_input(hour, dow, month) is expected


def test_clamp_consumption_below_min_v2() -> None:
    from app.validation import clamp_consumption

    result = clamp_consumption(-10.0)
    assert result == 0.0


def test_clamp_consumption_above_max_v2() -> None:
    from app.validation import MAX_CONSUMPTION_KWH, clamp_consumption

    result = clamp_consumption(MAX_CONSUMPTION_KWH + 1000)
    assert result == MAX_CONSUMPTION_KWH


def test_clamp_consumption_in_range_v2() -> None:
    from app.validation import clamp_consumption

    result = clamp_consumption(500.0)
    assert result == 500.0


def test_is_valid_temporal_input_valid_v2() -> None:
    from app.validation import is_valid_temporal_input

    assert is_valid_temporal_input(12, 3, 6) is True


def test_is_valid_temporal_input_invalid_hour() -> None:
    from app.validation import is_valid_temporal_input

    assert is_valid_temporal_input(25, 3, 6) is False


def test_extract_temporal_from_datetime() -> None:
    from datetime import datetime

    from app.validation import extract_temporal_from_datetime

    dt = datetime(2026, 6, 15, 14, 30)
    result = extract_temporal_from_datetime(dt)
    assert result["hour"] == 14
    assert result["month"] == 6
    assert "is_weekend" in result


@pytest.mark.parametrize(
    "horizon,expected_valid",
    [
        (1, True),
        (24, True),
        (8760, True),
        (0, False),
        (8761, False),
    ],
)
def test_validate_forecast_horizon_parametrized_v2(horizon, expected_valid) -> None:
    from app.validation import validate_forecast_horizon

    errors = validate_forecast_horizon(horizon)
    assert (len(errors) == 0) == expected_valid


def test_batch_validate_readings_mixed() -> None:
    from app.validation import batch_validate_readings

    readings = [
        {
            "hour": 10,
            "day_of_week": 1,
            "month": 6,
            "temperature_c": 22.0,
            "humidity_pct": 55.0,
            "consumption_kwh": 12.5,
        },
        {
            "hour": 99,
            "day_of_week": 1,
            "month": 6,
            "temperature_c": 22.0,
            "humidity_pct": 55.0,
            "consumption_kwh": 12.5,
        },
    ]
    results = batch_validate_readings(readings)
    assert results[0]["valid"] is True
    assert results[1]["valid"] is False


class TestValidateReadingDict:
    VALID_READING = {
        "hour": 10,
        "day_of_week": 2,
        "month": 6,
        "temperature_c": 22.0,
        "humidity_pct": 55.0,
        "consumption_kwh": 15.0,
        "building_id": "bldg-001",
    }

    def test_valid_reading_passes(self) -> None:
        result = validate_reading_dict(self.VALID_READING)
        assert result["valid"] is True
        assert result["errors"] == []

    def test_missing_consumption_fails(self) -> None:
        reading = {k: v for k, v in self.VALID_READING.items() if k != "consumption_kwh"}
        result = validate_reading_dict(reading)
        assert result["valid"] is False
        assert any("consumption_kwh" in e for e in result["errors"])

    def test_invalid_hour_fails(self) -> None:
        result = validate_reading_dict({**self.VALID_READING, "hour": 99})
        assert result["valid"] is False

    def test_invalid_temperature_fails(self) -> None:
        result = validate_reading_dict({**self.VALID_READING, "temperature_c": 200.0})
        assert result["valid"] is False

    def test_result_has_required_keys(self) -> None:
        result = validate_reading_dict(self.VALID_READING)
        assert "valid" in result
        assert "errors" in result
        assert "warnings" in result

    @pytest.mark.parametrize(
        "field,value",
        [
            ("hour", -1),
            ("hour", 24),
            ("month", 0),
            ("month", 13),
            ("day_of_week", 7),
        ],
    )
    def test_out_of_range_temporal_fails(self, field: str, value: int) -> None:
        result = validate_reading_dict({**self.VALID_READING, field: value})
        assert result["valid"] is False


class TestValidateCoordinate:
    def test_valid_coord(self) -> None:
        assert validate_coordinate(37.7749, -122.4194) == []

    def test_invalid_lat_too_high(self) -> None:
        errors = validate_coordinate(91.0, 0.0)
        assert any("latitude" in e for e in errors)

    def test_invalid_lat_too_low(self) -> None:
        errors = validate_coordinate(-91.0, 0.0)
        assert any("latitude" in e for e in errors)

    def test_invalid_lon_too_high(self) -> None:
        errors = validate_coordinate(0.0, 181.0)
        assert any("longitude" in e for e in errors)

    def test_invalid_lon_too_low(self) -> None:
        errors = validate_coordinate(0.0, -181.0)
        assert any("longitude" in e for e in errors)

    def test_boundary_values_valid(self) -> None:
        assert validate_coordinate(90.0, 180.0) == []
        assert validate_coordinate(-90.0, -180.0) == []

    @pytest.mark.parametrize(
        "lat,lon",
        [
            (0.0, 0.0),
            (51.5074, -0.1278),
            (-33.8688, 151.2093),
        ],
    )
    def test_valid_coords_parametrized(self, lat: float, lon: float) -> None:
        assert validate_coordinate(lat, lon) == []


class TestValidatePrice:
    def test_valid_price(self) -> None:
        assert validate_price(250000.0) == []

    def test_zero_price_valid(self) -> None:
        assert validate_price(0.0) == []

    def test_negative_price_invalid(self) -> None:
        errors = validate_price(-1.0)
        assert any("non-negative" in e for e in errors)

    def test_inf_price_invalid(self) -> None:
        errors = validate_price(float("inf"))
        assert len(errors) > 0

    def test_nan_price_invalid(self) -> None:
        import math

        errors = validate_price(math.nan)
        assert len(errors) > 0

    @pytest.mark.parametrize("price", [0.0, 1.0, 100000.0, 999999999.0])
    def test_valid_prices_parametrized(self, price: float) -> None:
        assert validate_price(price) == []


class TestValidatePercentage:
    def test_valid_zero(self) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(0.0) == []

    def test_valid_100(self) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(100.0) == []

    def test_below_range(self) -> None:
        from app.validation import validate_percentage

        errors = validate_percentage(-1.0)
        assert len(errors) > 0

    def test_above_range(self) -> None:
        from app.validation import validate_percentage

        errors = validate_percentage(101.0)
        assert len(errors) > 0

    def test_field_name_in_error(self) -> None:
        from app.validation import validate_percentage

        errors = validate_percentage(200.0, field_name="occupancy")
        assert any("occupancy" in e for e in errors)

    @pytest.mark.parametrize("pct", [0.0, 25.0, 50.0, 75.0, 100.0])
    def test_valid_values_parametrized(self, pct: float) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(pct) == []


class TestValidatePositiveFloat:
    def test_valid_positive(self) -> None:
        from app.validation import validate_positive_float

        assert validate_positive_float(5.0) == []

    def test_zero_invalid(self) -> None:
        from app.validation import validate_positive_float

        errors = validate_positive_float(0.0)
        assert len(errors) > 0

    def test_negative_invalid(self) -> None:
        from app.validation import validate_positive_float

        errors = validate_positive_float(-1.0)
        assert len(errors) > 0

    def test_inf_invalid(self) -> None:
        from app.validation import validate_positive_float

        errors = validate_positive_float(float("inf"))
        assert len(errors) > 0

    def test_field_name_in_error(self) -> None:
        from app.validation import validate_positive_float

        errors = validate_positive_float(0.0, field_name="price")
        assert any("price" in e for e in errors)

    @pytest.mark.parametrize("val", [0.001, 1.0, 100.0, 1e6])
    def test_valid_values_parametrized(self, val: float) -> None:
        from app.validation import validate_positive_float

        assert validate_positive_float(val) == []


class TestSanitizeStringInput:
    def test_strips_whitespace(self) -> None:
        from app.validation import sanitize_string_input

        assert sanitize_string_input("  hello  ") == "hello"

    def test_empty_raises(self) -> None:
        from app.validation import sanitize_string_input

        with pytest.raises(ValueError, match="empty"):
            sanitize_string_input("")

    def test_whitespace_only_raises(self) -> None:
        from app.validation import sanitize_string_input

        with pytest.raises(ValueError, match="empty"):
            sanitize_string_input("   ")

    def test_exceeds_max_length_raises(self) -> None:
        from app.validation import sanitize_string_input

        with pytest.raises(ValueError, match="max length"):
            sanitize_string_input("a" * 256, max_length=255)

    def test_exact_max_length_ok(self) -> None:
        from app.validation import sanitize_string_input

        result = sanitize_string_input("a" * 10, max_length=10)
        assert result == "a" * 10


class TestValidateNonNegativeFloat:
    def test_zero_valid(self) -> None:
        from app.validation import validate_non_negative_float

        assert validate_non_negative_float(0.0) == []

    def test_positive_valid(self) -> None:
        from app.validation import validate_non_negative_float

        assert validate_non_negative_float(5.0) == []

    def test_negative_invalid(self) -> None:
        from app.validation import validate_non_negative_float

        errors = validate_non_negative_float(-0.1)
        assert len(errors) > 0

    def test_nan_invalid(self) -> None:
        import math

        from app.validation import validate_non_negative_float

        errors = validate_non_negative_float(math.nan)
        assert len(errors) > 0

    def test_field_name_in_error(self) -> None:
        from app.validation import validate_non_negative_float

        errors = validate_non_negative_float(-1.0, field_name="consumption")
        assert any("consumption" in e for e in errors)


class TestValidateRegionId:
    def test_valid_id(self) -> None:
        assert validate_region_id("northeast") == []

    def test_valid_with_underscore(self) -> None:
        assert validate_region_id("pacific_nw") == []

    def test_empty_id(self) -> None:
        errors = validate_region_id("")
        assert len(errors) > 0

    def test_uppercase_rejected(self) -> None:
        errors = validate_region_id("Northeast")
        assert len(errors) > 0

    def test_special_chars_rejected(self) -> None:
        errors = validate_region_id("north-east")
        assert len(errors) > 0

    @pytest.mark.parametrize("rid", ["northeast", "midwest", "south", "west", "default"])
    def test_valid_known_ids(self, rid: str) -> None:
        assert validate_region_id(rid) == []


class TestValidatePercentageAdditional:
    def test_valid(self) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(50.0) == []

    def test_zero(self) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(0.0) == []

    def test_one_hundred(self) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(100.0) == []

    def test_negative_invalid(self) -> None:
        from app.validation import validate_percentage

        assert len(validate_percentage(-1.0)) == 1

    def test_over_hundred_invalid(self) -> None:
        from app.validation import validate_percentage

        assert len(validate_percentage(101.0)) == 1

    @pytest.mark.parametrize("pct", [0.0, 25.0, 50.0, 75.0, 100.0])
    def test_valid_values(self, pct: float) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(pct) == []


class TestValidatePositive:
    def test_positive_ok(self) -> None:
        from app.validation import validate_positive

        assert validate_positive(1.0) == []

    def test_zero_fails(self) -> None:
        from app.validation import validate_positive

        assert len(validate_positive(0.0)) == 1

    def test_negative_fails(self) -> None:
        from app.validation import validate_positive

        assert len(validate_positive(-0.001)) == 1

    def test_custom_field_name_in_error(self) -> None:
        from app.validation import validate_positive

        errors = validate_positive(-1.0, field_name="power_kw")
        assert "power_kw" in errors[0]


class TestValidateListLength:
    def test_valid(self) -> None:
        from app.validation import validate_list_length

        assert validate_list_length([1, 2, 3]) == []

    def test_empty_fails(self) -> None:
        from app.validation import validate_list_length

        assert len(validate_list_length([])) == 1

    def test_too_long_fails(self) -> None:
        from app.validation import validate_list_length

        assert len(validate_list_length([1, 2, 3], max_len=2)) == 1

    def test_within_bounds(self) -> None:
        from app.validation import validate_list_length

        assert validate_list_length([1, 2], min_len=2, max_len=5) == []

    @pytest.mark.parametrize(
        "length,min_len,max_len,expect_errors",
        [
            (3, 1, 5, False),
            (0, 1, 5, True),
            (6, 1, 5, True),
        ],
    )
    def test_parametrized(
        self, length: int, min_len: int, max_len: int, expect_errors: bool
    ) -> None:
        from app.validation import validate_list_length

        errors = validate_list_length(list(range(length)), min_len=min_len, max_len=max_len)
        assert bool(errors) == expect_errors


class TestValidateEnum:
    def test_valid(self) -> None:
        from app.validation import validate_enum

        assert validate_enum("up", ["up", "down", "flat"]) == []

    def test_invalid(self) -> None:
        from app.validation import validate_enum

        errors = validate_enum("sideways", ["up", "down", "flat"])
        assert len(errors) == 1
        assert "sideways" in errors[0]

    def test_custom_field_name(self) -> None:
        from app.validation import validate_enum

        errors = validate_enum("bad", ["good"], field_name="status")
        assert "status" in errors[0]

    @pytest.mark.parametrize(
        "value,allowed",
        [
            ("a", ["a", "b", "c"]),
            ("low", ["low", "medium", "high"]),
        ],
    )
    def test_parametrized_valid(self, value: str, allowed: list) -> None:
        from app.validation import validate_enum

        assert validate_enum(value, allowed) == []


class TestValidateDateString:
    def test_valid_date(self) -> None:
        from app.validation import validate_date_string

        assert validate_date_string("2024-01-15") == []

    def test_invalid_format(self) -> None:
        from app.validation import validate_date_string

        errors = validate_date_string("15/01/2024")
        assert len(errors) == 1

    def test_invalid_month(self) -> None:
        from app.validation import validate_date_string

        errors = validate_date_string("2024-13-01")
        assert len(errors) == 1

    def test_custom_field_name_in_error(self) -> None:
        from app.validation import validate_date_string

        errors = validate_date_string("bad", field_name="start_date")
        assert "start_date" in errors[0]


class TestValidateNonNegative:
    def test_positive_ok(self) -> None:
        from app.validation import validate_non_negative

        assert validate_non_negative(5.0) == []

    def test_zero_ok(self) -> None:
        from app.validation import validate_non_negative

        assert validate_non_negative(0.0) == []

    def test_negative_errors(self) -> None:
        from app.validation import validate_non_negative

        errors = validate_non_negative(-1.0)
        assert len(errors) == 1


class TestValidateUniqueIds:
    def test_all_unique(self) -> None:
        from app.validation import validate_unique_ids

        records = [{"id": "a"}, {"id": "b"}]
        assert validate_unique_ids(records) == []

    def test_duplicate_detected(self) -> None:
        from app.validation import validate_unique_ids

        records = [{"id": "x"}, {"id": "x"}]
        errors = validate_unique_ids(records)
        assert len(errors) == 1
        assert "x" in errors[0]

    def test_empty_returns_empty(self) -> None:
        from app.validation import validate_unique_ids

        assert validate_unique_ids([]) == []


@pytest.mark.parametrize(
    "hour,dow,month,expect_valid",
    [
        (0, 0, 1, True),
        (23, 6, 12, True),
        (-1, 0, 1, False),
        (24, 0, 1, False),
        (0, 7, 1, False),
        (0, 0, 0, False),
        (0, 0, 13, False),
    ],
)
def test_validate_temporal_fields_parametrized(
    hour: int, dow: int, month: int, expect_valid: bool
) -> None:
    from app.validation import validate_temporal_fields

    errors = validate_temporal_fields(hour, dow, month)
    assert (len(errors) == 0) == expect_valid


@pytest.mark.parametrize(
    "temp,humidity,expect_valid",
    [
        (20.0, 50.0, True),
        (-50.0, 50.0, True),
        (60.0, 100.0, True),
        (20.0, -1.0, False),
        (20.0, 101.0, False),
    ],
)
def test_validate_weather_fields_parametrized(
    temp: float, humidity: float, expect_valid: bool
) -> None:
    from app.validation import validate_weather_fields

    errors = validate_weather_fields(temp, humidity)
    assert (len(errors) == 0) == expect_valid


@pytest.mark.parametrize("consumption", [0.0, 1.0, 100.0, 9999.0])
def test_validate_consumption_valid_values(consumption: float) -> None:
    from app.validation import validate_consumption_kwh

    assert validate_consumption_kwh(consumption) == []


@pytest.mark.parametrize("consumption", [-1.0, -0.001])
def test_validate_consumption_negative_invalid(consumption: float) -> None:
    from app.validation import validate_consumption_kwh

    assert len(validate_consumption_kwh(consumption)) > 0


@pytest.mark.parametrize(
    "building_id,expect_valid",
    [
        ("building_001", True),
        ("B1", True),
        ("", False),
        ("a" * 65, False),
    ],
)
def test_validate_building_id_parametrized(building_id: str, expect_valid: bool) -> None:
    from app.validation import validate_building_id

    errors = validate_building_id(building_id)
    assert (len(errors) == 0) == expect_valid


@pytest.mark.parametrize("price", [0.01, 1.0, 999.99])
def test_validate_price_positive_no_errors(price: float) -> None:
    from app.validation import validate_price

    errors = validate_price(price)
    assert len(errors) == 0


@pytest.mark.parametrize("price", [-1.0, -100.0])
def test_validate_price_non_positive_has_errors(price: float) -> None:
    from app.validation import validate_price

    errors = validate_price(price)
    assert len(errors) > 0


@pytest.mark.parametrize(
    "lat,lon,expect_valid",
    [
        (0.0, 0.0, True),
        (90.0, 180.0, True),
        (91.0, 0.0, False),
        (0.0, 181.0, False),
    ],
)
def test_validate_coordinate_parametrized(lat: float, lon: float, expect_valid: bool) -> None:
    from app.validation import validate_coordinate

    errors = validate_coordinate(lat, lon)
    assert (len(errors) == 0) == expect_valid


@pytest.mark.parametrize("pct", [0.0, 50.0, 100.0])
def test_validate_percentage_valid_range(pct: float) -> None:
    from app.validation import validate_percentage

    errors = validate_percentage(pct)
    assert len(errors) == 0


@pytest.mark.parametrize("pct", [-1.0, 101.0, 200.0])
def test_validate_percentage_out_of_range(pct: float) -> None:
    from app.validation import validate_percentage

    errors = validate_percentage(pct)
    assert len(errors) > 0


class TestValidateYear:
    def test_valid_year(self) -> None:
        from app.validation import validate_year

        assert validate_year(2026) == []

    def test_too_old(self) -> None:
        from app.validation import validate_year

        errors = validate_year(1800)
        assert len(errors) > 0

    def test_too_far_future(self) -> None:
        from app.validation import validate_year

        errors = validate_year(2500)
        assert len(errors) > 0

    def test_boundary_min(self) -> None:
        from app.validation import validate_year

        assert validate_year(1900) == []

    def test_boundary_max(self) -> None:
        from app.validation import validate_year

        assert validate_year(2200) == []


class TestValidateEnergySeries:
    def test_valid_series(self) -> None:
        from app.validation import validate_energy_series

        assert validate_energy_series([0.0, 1.5, 3.0]) == []

    def test_empty_series(self) -> None:
        from app.validation import validate_energy_series

        errors = validate_energy_series([])
        assert len(errors) > 0

    def test_negative_value(self) -> None:
        from app.validation import validate_energy_series

        errors = validate_energy_series([1.0, -0.5, 2.0])
        assert any("-0.5" in e for e in errors)


class TestValidateRatio:
    def test_valid_ratio(self) -> None:
        from app.validation import validate_ratio

        assert validate_ratio(0.5) == []

    def test_boundary_zero(self) -> None:
        from app.validation import validate_ratio

        assert validate_ratio(0.0) == []

    def test_boundary_one(self) -> None:
        from app.validation import validate_ratio

        assert validate_ratio(1.0) == []

    def test_above_one(self) -> None:
        from app.validation import validate_ratio

        errors = validate_ratio(1.1)
        assert len(errors) > 0

    def test_below_zero(self) -> None:
        from app.validation import validate_ratio

        errors = validate_ratio(-0.1)
        assert len(errors) > 0


@pytest.mark.parametrize("ratio", [0.0, 0.5, 1.0])
def test_validate_ratio_valid_values(ratio: float) -> None:
    """validate_ratio returns no errors for values in [0, 1]."""
    from app.validation import validate_ratio

    assert validate_ratio(ratio) == []


@pytest.mark.parametrize("ratio", [-0.01, -1.0, 1.01, 2.0])
def test_validate_ratio_invalid_values(ratio: float) -> None:
    """validate_ratio returns at least one error for out-of-range values."""
    from app.validation import validate_ratio

    assert len(validate_ratio(ratio)) > 0


@pytest.mark.parametrize("hour", [0, 12, 23])
def test_validate_temporal_valid_hours(hour: int) -> None:
    """validate_temporal_fields accepts all valid hours 0-23."""
    from app.validation import validate_temporal_fields

    assert validate_temporal_fields(hour=hour, day_of_week=0, month=1) == []


@pytest.mark.parametrize("hour", [-1, 24, 100])
def test_validate_temporal_invalid_hours(hour: int) -> None:
    """validate_temporal_fields rejects hours outside 0-23."""
    from app.validation import validate_temporal_fields

    assert len(validate_temporal_fields(hour=hour, day_of_week=0, month=1)) > 0


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0, 100.0])
def test_validate_non_negative_float_accepts_zero_and_positive(value: float) -> None:
    """validate_non_negative_float returns no errors for zero or positive values."""
    from app.validation import validate_non_negative_float

    assert validate_non_negative_float(value) == []


def test_validate_non_negative_float_rejects_negative() -> None:
    from app.validation import validate_non_negative_float

    assert len(validate_non_negative_float(-0.1)) > 0


@pytest.mark.parametrize("value", [0.1, 1.0, 999.9])
def test_validate_positive_float_accepts_positive(value: float) -> None:
    """validate_positive_float returns no errors for strictly positive values."""
    from app.validation import validate_positive_float

    assert validate_positive_float(value) == []


def test_validate_positive_float_rejects_zero() -> None:
    from app.validation import validate_positive_float

    assert len(validate_positive_float(0.0)) > 0


class TestValidateCoordinateExtended:
    def test_valid_coordinate_no_errors(self) -> None:
        from app.validation import validate_coordinate

        assert validate_coordinate(51.5, -0.1) == []

    def test_invalid_lat_returns_error(self) -> None:
        from app.validation import validate_coordinate

        errors = validate_coordinate(91.0, 0.0)
        assert len(errors) > 0

    def test_invalid_lon_returns_error(self) -> None:
        from app.validation import validate_coordinate

        errors = validate_coordinate(0.0, 181.0)
        assert len(errors) > 0

    @pytest.mark.parametrize("lat,lon", [(-90, -180), (90, 180), (0, 0)])
    def test_boundary_values_valid(self, lat: float, lon: float) -> None:
        from app.validation import validate_coordinate

        assert validate_coordinate(lat, lon) == []


class TestValidatePercentageExtended:
    def test_valid_percentage_no_errors(self) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(50.0) == []

    def test_over_100_returns_error(self) -> None:
        from app.validation import validate_percentage

        errors = validate_percentage(101.0)
        assert len(errors) > 0

    def test_negative_returns_error(self) -> None:
        from app.validation import validate_percentage

        errors = validate_percentage(-1.0)
        assert len(errors) > 0

    @pytest.mark.parametrize("pct", [0.0, 50.0, 100.0])
    def test_boundary_values_no_errors(self, pct: float) -> None:
        from app.validation import validate_percentage

        assert validate_percentage(pct) == []


class TestIsValidTemporalInput:
    def test_valid_input_returns_true(self) -> None:
        from app.validation import is_valid_temporal_input

        assert is_valid_temporal_input(hour=12, day_of_week=3, month=6) is True

    def test_invalid_hour_returns_false(self) -> None:
        from app.validation import is_valid_temporal_input

        assert is_valid_temporal_input(hour=25, day_of_week=0, month=1) is False

    @pytest.mark.parametrize("hour,dow,month", [(0, 0, 1), (23, 6, 12)])
    def test_boundary_values_valid(self, hour: int, dow: int, month: int) -> None:
        from app.validation import is_valid_temporal_input

        assert is_valid_temporal_input(hour=hour, day_of_week=dow, month=month) is True


class TestValidatePositiveExtended:
    def test_positive_value_no_errors(self) -> None:
        from app.validation import validate_positive

        assert validate_positive(1.0) == []

    def test_zero_returns_error(self) -> None:
        from app.validation import validate_positive

        assert len(validate_positive(0.0)) > 0

    def test_negative_returns_error(self) -> None:
        from app.validation import validate_positive

        assert len(validate_positive(-1.0)) > 0

    @pytest.mark.parametrize("value", [0.001, 1.0, 100.0])
    def test_strictly_positive_values(self, value: float) -> None:
        from app.validation import validate_positive

        assert validate_positive(value) == []


class TestValidateCoordinateExtended2:
    def test_valid_coord_no_errors(self) -> None:
        from app.validation import validate_coordinate

        assert validate_coordinate(51.5, -0.1) == []

    def test_invalid_lat_returns_error(self) -> None:
        from app.validation import validate_coordinate

        assert len(validate_coordinate(95.0, 0.0)) > 0

    def test_invalid_lon_returns_error(self) -> None:
        from app.validation import validate_coordinate

        assert len(validate_coordinate(0.0, 200.0)) > 0

    @pytest.mark.parametrize("lat,lon", [(0.0, 0.0), (-90.0, 180.0), (90.0, -180.0)])
    def test_boundary_coords_valid(self, lat: float, lon: float) -> None:
        from app.validation import validate_coordinate

        assert validate_coordinate(lat, lon) == []


class TestValidateEmail:
    def test_valid_email(self) -> None:
        from app.validation import validate_email

        assert validate_email("user@example.com") == []

    def test_missing_at_sign(self) -> None:
        from app.validation import validate_email

        errors = validate_email("userexample.com")
        assert len(errors) > 0

    def test_empty_string(self) -> None:
        from app.validation import validate_email

        assert len(validate_email("")) > 0

    def test_no_dot_in_domain(self) -> None:
        from app.validation import validate_email

        errors = validate_email("user@localhost")
        assert len(errors) > 0

    def test_custom_field_name_in_error(self) -> None:
        from app.validation import validate_email

        errors = validate_email("bad", field_name="contact_email")
        assert any("contact_email" in e for e in errors)


class TestValidateStringLength:
    def test_valid_length(self) -> None:
        from app.validation import validate_string_length

        assert validate_string_length("hello") == []

    def test_too_short(self) -> None:
        from app.validation import validate_string_length

        errors = validate_string_length("", min_length=1)
        assert len(errors) > 0

    def test_too_long(self) -> None:
        from app.validation import validate_string_length

        errors = validate_string_length("abc", max_length=2)
        assert len(errors) > 0

    def test_exact_min_length(self) -> None:
        from app.validation import validate_string_length

        assert validate_string_length("ab", min_length=2) == []


class TestValidateRange:
    def test_value_in_range(self) -> None:
        from app.validation import validate_range

        assert validate_range(5.0, "score", min_value=0.0, max_value=10.0) == []

    def test_value_below_min(self) -> None:
        from app.validation import validate_range

        errors = validate_range(-1.0, "score", min_value=0.0)
        assert len(errors) > 0

    def test_value_above_max(self) -> None:
        from app.validation import validate_range

        errors = validate_range(11.0, "score", max_value=10.0)
        assert len(errors) > 0

    def test_boundary_values_valid(self) -> None:
        from app.validation import validate_range

        assert validate_range(0.0, "x", min_value=0.0, max_value=1.0) == []
        assert validate_range(1.0, "x", min_value=0.0, max_value=1.0) == []


@pytest.mark.parametrize(
    "value,field,min_val,max_val,has_error",
    [
        (5.0, "score", 0.0, 10.0, False),
        (-1.0, "score", 0.0, 10.0, True),
        (11.0, "score", 0.0, 10.0, True),
        (0.0, "score", 0.0, 10.0, False),
        (10.0, "score", 0.0, 10.0, False),
    ],
)
def test_validate_range_parametrized(
    value: float, field: str, min_val: float, max_val: float, has_error: bool
) -> None:
    from app.validation import validate_range

    errors = validate_range(value, field, min_value=min_val, max_value=max_val)
    if has_error:
        assert len(errors) > 0
    else:
        assert errors == []


# ---------------------------------------------------------------------------
# Additional parametrized tests appended by improvement bot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,field,expected_errors",
    [
        (5.0, "metric", 0),
        (-0.1, "metric", 1),
        (101.0, "metric", 1),
        (0.0, "metric", 0),
        (100.0, "metric", 0),
    ],
)
def test_validate_percentage_parametrized(value: float, field: str, expected_errors: int) -> None:
    from app.validation import validate_percentage

    errors = validate_percentage(value, field)
    assert len(errors) == expected_errors


@pytest.mark.parametrize(
    "value,field,has_error",
    [
        (1.0, "power", False),
        (0.001, "power", False),
        (0.0, "power", True),
        (-5.0, "power", True),
    ],
)
def test_validate_positive_float_parametrized(value: float, field: str, has_error: bool) -> None:
    from app.validation import validate_positive_float

    errors = validate_positive_float(value, field)
    assert (len(errors) > 0) == has_error


@pytest.mark.parametrize(
    "value,field,has_error",
    [
        (0.0, "count", False),
        (10.5, "count", False),
        (-0.01, "count", True),
    ],
)
def test_validate_non_negative_float_parametrized(
    value: float, field: str, has_error: bool
) -> None:
    from app.validation import validate_non_negative_float

    errors = validate_non_negative_float(value, field)
    assert (len(errors) > 0) == has_error


@pytest.mark.parametrize(
    "email,has_error",
    [
        ("user@example.com", False),
        ("no_at_sign", True),
        ("missing_domain@", True),
        ("@nodomain.com", True),
        ("a@b.c", False),
    ],
)
def test_validate_email_parametrized(email: str, has_error: bool) -> None:
    from app.validation import validate_email

    errors = validate_email(email)
    assert (len(errors) > 0) == has_error


@pytest.mark.parametrize(
    "s,max_length,has_error",
    [
        ("hello", 10, False),
        ("a" * 255, 255, False),
        ("a" * 256, 255, True),
        ("", 10, False),
    ],
)
def test_validate_string_length_parametrized(s: str, max_length: int, has_error: bool) -> None:
    from app.validation import validate_string_length

    errors = validate_string_length(s, max_length=max_length)
    assert (len(errors) > 0) == has_error


@pytest.mark.parametrize(
    "value,allowed,has_error",
    [
        ("A", ["A", "B", "C"], False),
        ("D", ["A", "B", "C"], True),
        ("a", ["A", "B"], True),
    ],
)
def test_validate_enum_parametrized(value: str, allowed: list, has_error: bool) -> None:
    from app.validation import validate_enum

    errors = validate_enum(value, allowed)
    assert (len(errors) > 0) == has_error
