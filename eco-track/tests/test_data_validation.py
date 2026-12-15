"""Data validation tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.data_validation import FIELD_BOUNDS, validate_batch, validate_record


@pytest.fixture()
def valid_record():
    return {
        "transport_km": 50.0,
        "flight_hours": 2.0,
        "electricity_kwh": 300.0,
        "natural_gas_m3": 35.0,
        "meat_meals_per_week": 5.0,
        "dairy_servings_per_day": 2.0,
        "recycling_rate": 0.6,
    }


def test_valid_record_passes(valid_record):
    result = validate_record(valid_record)
    assert result.is_valid
    assert result.errors == []


def test_missing_field_adds_warning(valid_record):
    record = {k: v for k, v in valid_record.items() if k != "flight_hours"}
    result = validate_record(record)
    assert any("flight_hours" in w for w in result.warnings)
    assert result.cleaned_record["flight_hours"] == 0.0


def test_out_of_bounds_field_adds_error(valid_record):
    record = {**valid_record, "recycling_rate": 2.0}
    result = validate_record(record)
    assert not result.is_valid
    assert any("recycling_rate" in e for e in result.errors)


def test_non_numeric_field_adds_error(valid_record):
    record = {**valid_record, "transport_km": "not_a_number"}
    result = validate_record(record)
    assert not result.is_valid


def test_cleaned_record_clamps_out_of_bounds(valid_record):
    record = {**valid_record, "recycling_rate": 2.5}
    result = validate_record(record)
    assert result.cleaned_record["recycling_rate"] == 1.0


@pytest.mark.parametrize(
    "field,value",
    [
        ("transport_km", -10),
        ("transport_km", 6000),
        ("recycling_rate", -0.5),
        ("recycling_rate", 1.5),
    ],
)
def test_out_of_bounds_various_fields(valid_record, field, value):
    record = {**valid_record, field: value}
    result = validate_record(record)
    assert not result.is_valid


def test_batch_validation_all_valid(valid_record):
    batch = [valid_record.copy() for _ in range(5)]
    result = validate_batch(batch)
    assert result["invalid_count"] == 0
    assert len(result["valid_records"]) == 5


def test_batch_validation_counts_invalid():
    bad = {"transport_km": -100, "recycling_rate": 5.0}
    good = {"transport_km": 50.0, "recycling_rate": 0.5}
    result = validate_batch([bad, good, good])
    assert result["invalid_count"] == 1
    assert len(result["valid_records"]) == 2


def test_field_bounds_has_all_required_fields():
    from app.data_validation import REQUIRED_FIELDS

    for f in REQUIRED_FIELDS:
        assert f in FIELD_BOUNDS
