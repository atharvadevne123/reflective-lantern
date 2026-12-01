"""Tests for the schema_validator module."""

from __future__ import annotations

import pytest

from app.schema_validator import (
    FieldSchema,
    ValidationError,
    ValidationResult,
    validate,
)

# ---------------------------------------------------------------------------
# ValidationError / ValidationResult
# ---------------------------------------------------------------------------


def test_validation_error_to_dict() -> None:
    err = ValidationError(field="kwh", message="below minimum")
    d = err.to_dict()
    assert d == {"field": "kwh", "message": "below minimum"}


def test_validation_result_to_dict_valid() -> None:
    result = ValidationResult(valid=True)
    d = result.to_dict()
    assert d["valid"] is True
    assert d["error_count"] == 0
    assert d["errors"] == []


def test_validation_result_to_dict_with_errors() -> None:
    result = ValidationResult(
        valid=False,
        errors=[ValidationError(field="x", message="missing")],
    )
    d = result.to_dict()
    assert d["valid"] is False
    assert d["error_count"] == 1


# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------


BASIC_SCHEMA = [
    FieldSchema(name="meter_id", required=True, field_type=str),
    FieldSchema(name="kwh", required=True, field_type=float, min_value=0.0),
]


def test_valid_payload_passes() -> None:
    result = validate({"meter_id": "M1", "kwh": 1.5}, BASIC_SCHEMA)
    assert result.valid is True
    assert result.errors == []


def test_missing_required_field_fails() -> None:
    result = validate({"kwh": 1.5}, BASIC_SCHEMA)
    assert result.valid is False
    fields = [e.field for e in result.errors]
    assert "meter_id" in fields


def test_null_required_field_fails() -> None:
    result = validate({"meter_id": None, "kwh": 1.5}, BASIC_SCHEMA)
    assert result.valid is False


def test_optional_field_missing_does_not_fail() -> None:
    schema = [
        FieldSchema(name="meter_id", required=True, field_type=str),
        FieldSchema(name="note", required=False, field_type=str),
    ]
    result = validate({"meter_id": "M1"}, schema)
    assert result.valid is True


# ---------------------------------------------------------------------------
# Type checking
# ---------------------------------------------------------------------------


def test_wrong_type_fails() -> None:
    result = validate({"meter_id": 42, "kwh": 1.5}, BASIC_SCHEMA)
    assert result.valid is False
    assert any(e.field == "meter_id" for e in result.errors)


def test_correct_types_pass() -> None:
    result = validate({"meter_id": "M1", "kwh": 2.0}, BASIC_SCHEMA)
    assert result.valid is True


# ---------------------------------------------------------------------------
# Numeric range
# ---------------------------------------------------------------------------


def test_below_minimum_fails() -> None:
    result = validate({"meter_id": "M1", "kwh": -1.0}, BASIC_SCHEMA)
    assert result.valid is False
    assert any(e.field == "kwh" for e in result.errors)


def test_above_maximum_fails() -> None:
    schema = [FieldSchema(name="pf", field_type=float, min_value=0.0, max_value=1.0)]
    result = validate({"pf": 1.5}, schema)
    assert result.valid is False


def test_exactly_at_minimum_passes() -> None:
    result = validate({"meter_id": "M1", "kwh": 0.0}, BASIC_SCHEMA)
    assert result.valid is True


@pytest.mark.parametrize("kwh", [0.0, 0.5, 100.0, 9999.99])
def test_valid_kwh_range(kwh) -> None:
    result = validate({"meter_id": "M1", "kwh": kwh}, BASIC_SCHEMA)
    assert result.valid is True


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------


def test_pattern_match_passes() -> None:
    schema = [FieldSchema(name="ts", field_type=str, pattern=r"\d{4}-\d{2}-\d{2}")]
    result = validate({"ts": "2024-01-15"}, schema)
    assert result.valid is True


def test_pattern_mismatch_fails() -> None:
    schema = [FieldSchema(name="ts", field_type=str, pattern=r"\d{4}-\d{2}-\d{2}")]
    result = validate({"ts": "15/01/2024"}, schema)
    assert result.valid is False


def test_pattern_on_non_string_skipped() -> None:
    schema = [FieldSchema(name="val", field_type=float, pattern=r"\d+")]
    result = validate({"val": 3.14}, schema)
    assert result.valid is True


# ---------------------------------------------------------------------------
# Allowed values
# ---------------------------------------------------------------------------


def test_allowed_values_pass() -> None:
    schema = [FieldSchema(name="status", allowed_values=["active", "inactive"])]
    result = validate({"status": "active"}, schema)
    assert result.valid is True


def test_disallowed_value_fails() -> None:
    schema = [FieldSchema(name="status", allowed_values=["active", "inactive"])]
    result = validate({"status": "pending"}, schema)
    assert result.valid is False
    assert any("allowed values" in e.message for e in result.errors)


# ---------------------------------------------------------------------------
# Strict mode
# ---------------------------------------------------------------------------


def test_strict_mode_rejects_unknown_keys() -> None:
    schema = [FieldSchema(name="kwh", field_type=float)]
    result = validate({"kwh": 1.0, "extra": "oops"}, schema, strict=True)
    assert result.valid is False
    assert any(e.field == "extra" for e in result.errors)


def test_non_strict_mode_ignores_extra_keys() -> None:
    schema = [FieldSchema(name="kwh", field_type=float)]
    result = validate({"kwh": 1.0, "extra": "oops"}, schema, strict=False)
    assert result.valid is True


# ---------------------------------------------------------------------------
# SchemaValidator.validate multiple errors
# ---------------------------------------------------------------------------


def test_multiple_errors_all_reported() -> None:
    schema = [
        FieldSchema(name="a", required=True),
        FieldSchema(name="b", required=True),
        FieldSchema(name="c", required=True),
    ]
    result = validate({}, schema)
    assert len(result.errors) == 3


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_validation_result_to_dict_via_validate() -> None:
    result = validate({"kwh": 1.5}, [FieldSchema(name="kwh", field_type=float)])
    d = result.to_dict()
    assert d["valid"] is True
    assert d["error_count"] == 0


def test_validation_result_to_dict_invalid_via_validate() -> None:
    result = validate({}, [FieldSchema(name="kwh", field_type=float, required=True)])
    d = result.to_dict()
    assert d["valid"] is False
    assert d["error_count"] >= 1


def test_field_schema_min_value_rejects_low() -> None:
    from app.schema_validator import SchemaValidator

    sv = SchemaValidator([FieldSchema(name="temp", field_type=float, min_value=0.0)])
    assert sv.validate({"temp": -1.0}).valid is False


def test_field_schema_max_value_rejects_high() -> None:
    from app.schema_validator import SchemaValidator

    sv = SchemaValidator([FieldSchema(name="temp", field_type=float, max_value=100.0)])
    assert sv.validate({"temp": 150.0}).valid is False


def test_field_schema_allowed_values_rejects_unknown() -> None:
    from app.schema_validator import SchemaValidator

    sv = SchemaValidator([FieldSchema(name="status", allowed_values=["on", "off"])])
    assert sv.validate({"status": "maybe"}).valid is False


def test_field_schema_allowed_values_accepts_valid() -> None:
    from app.schema_validator import SchemaValidator

    sv = SchemaValidator([FieldSchema(name="status", allowed_values=["on", "off"])])
    assert sv.validate({"status": "on"}).valid is True
