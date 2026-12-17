"""Extended tests for app/schema_validator.py."""

from __future__ import annotations

from app.schema_validator import (
    FieldSchema,
    SchemaValidator,
    ValidationError,
    ValidationResult,
    validate,
)


def test_valid_data_passes():
    schema = [FieldSchema(name="age", required=True, field_type=int)]
    result = validate({"age": 30}, schema)
    assert result.valid


def test_missing_required_field_fails():
    schema = [FieldSchema(name="name", required=True)]
    result = validate({}, schema)
    assert not result.valid
    assert any(e.field == "name" for e in result.errors)


def test_wrong_type_fails():
    schema = [FieldSchema(name="count", required=True, field_type=int)]
    result = validate({"count": "ten"}, schema)
    assert not result.valid


def test_min_value_violation():
    schema = [FieldSchema(name="score", required=True, field_type=float, min_value=0.0)]
    result = validate({"score": -1.0}, schema)
    assert not result.valid


def test_max_value_violation():
    schema = [FieldSchema(name="pct", required=True, field_type=float, max_value=100.0)]
    result = validate({"pct": 150.0}, schema)
    assert not result.valid


def test_pattern_violation():
    schema = [FieldSchema(name="code", required=True, field_type=str, pattern=r"[A-Z]{3}")]
    result = validate({"code": "abc"}, schema)
    assert not result.valid


def test_allowed_values_violation():
    schema = [FieldSchema(name="status", required=True, allowed_values=["on", "off"])]
    result = validate({"status": "standby"}, schema)
    assert not result.valid


def test_strict_mode_rejects_unknown_keys():
    schema = [FieldSchema(name="x", required=True, field_type=int)]
    result = validate({"x": 1, "extra": "oops"}, schema, strict=True)
    assert not result.valid


def test_optional_field_missing_is_ok():
    schema = [FieldSchema(name="note", required=False)]
    result = validate({}, schema)
    assert result.valid


def test_validation_result_to_dict():
    r = ValidationResult(valid=False, errors=[ValidationError(field="f", message="bad")])
    d = r.to_dict()
    assert d["valid"] is False
    assert d["error_count"] == 1
    assert d["errors"][0]["field"] == "f"


def test_field_schema_defaults():
    fs = FieldSchema(name="x")
    assert fs.required is True
    assert fs.field_type is None


def test_schema_validator_no_errors_returns_valid():
    sv = SchemaValidator([FieldSchema(name="v", required=True, field_type=int)])
    res = sv.validate({"v": 5})
    assert res.valid
    assert res.errors == []
