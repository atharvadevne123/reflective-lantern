"""Extended tests for app.config_validator – validation edge cases."""

from __future__ import annotations

import pytest

from app.config_validator import (
    ConfigSchema,
    FieldSpec,
    ValidationError,
    has_required_fields,
    optional_field_names,
    schema_field_names,
    validate,
)


def _make_schema(*fields: FieldSpec) -> ConfigSchema:
    return ConfigSchema(fields=list(fields))


class TestValidate:
    def test_valid_config_passes(self) -> None:
        schema = _make_schema(FieldSpec("host", str, required=True))
        result = validate({"host": "localhost"}, schema)
        assert result["host"] == "localhost"

    def test_missing_required_field_raises(self) -> None:
        schema = _make_schema(FieldSpec("host", str, required=True))
        with pytest.raises(ValidationError):
            validate({}, schema)

    def test_wrong_type_raises(self) -> None:
        schema = _make_schema(FieldSpec("port", int, required=True))
        with pytest.raises(ValidationError):
            validate({"port": "not_a_number"}, schema)

    def test_optional_field_missing_uses_default(self) -> None:
        schema = _make_schema(FieldSpec("retries", int, required=False, default=3))
        result = validate({}, schema)
        assert result["retries"] == 3

    def test_optional_field_provided_overrides_default(self) -> None:
        schema = _make_schema(FieldSpec("retries", int, required=False, default=3))
        result = validate({"retries": 5}, schema)
        assert result["retries"] == 5


class TestSchemaHelpers:
    def test_schema_field_names_returns_all_names(self) -> None:
        schema = _make_schema(
            FieldSpec("a", str),
            FieldSpec("b", int),
        )
        names = schema_field_names(schema)
        assert "a" in names
        assert "b" in names

    def test_has_required_fields_true(self) -> None:
        schema = _make_schema(FieldSpec("x", str, required=True))
        assert has_required_fields(schema) is True

    def test_has_required_fields_false_all_optional(self) -> None:
        schema = _make_schema(FieldSpec("x", str, required=False, default="v"))
        assert has_required_fields(schema) is False

    def test_optional_field_names(self) -> None:
        schema = _make_schema(
            FieldSpec("req", str, required=True),
            FieldSpec("opt", int, required=False, default=0),
        )
        optionals = optional_field_names(schema)
        assert "opt" in optionals
        assert "req" not in optionals

    @pytest.mark.parametrize(
        "type_,value",
        [(str, "hello"), (int, 42), (float, 3.14), (bool, True)],
    )
    def test_valid_typed_fields(self, type_: type, value: object) -> None:
        schema = _make_schema(FieldSpec("field", type_, required=True))
        result = validate({"field": value}, schema)
        assert result["field"] == value
