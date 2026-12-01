"""Schema-based validation helpers for configuration dicts and API payloads.

Provides a lightweight ``SchemaValidator`` that checks required keys,
value types, numeric ranges, and string patterns without requiring
external schema libraries for simple use cases.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "FieldSchema",
    "ValidationError",
    "ValidationResult",
    "SchemaValidator",
    "validate",
]


@dataclass
class FieldSchema:
    """Schema definition for a single field.

    Attributes:
        name: Field name (key in the validated dict).
        required: Whether the field must be present and non-None.
        field_type: Expected Python type, e.g. ``int``, ``float``, ``str``.
        min_value: Minimum numeric value (inclusive).
        max_value: Maximum numeric value (inclusive).
        pattern: Regex the value must match (strings only).
        allowed_values: Explicit whitelist of accepted values.
    """

    name: str
    required: bool = True
    field_type: type | None = None
    min_value: float | None = None
    max_value: float | None = None
    pattern: str | None = None
    allowed_values: list[Any] | None = None


@dataclass
class ValidationError:
    """A single field validation failure.

    Attributes:
        field: Name of the field that failed.
        message: Human-readable description of the problem.
    """

    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """Serialise to a JSON-compatible dict."""
        return {"field": self.field, "message": self.message}


@dataclass
class ValidationResult:
    """Outcome of a schema validation pass.

    Attributes:
        valid: ``True`` when no errors were found.
        errors: List of :class:`ValidationError` objects.
    """

    valid: bool = True
    errors: list[ValidationError] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "valid": self.valid,
            "error_count": len(self.errors),
            "errors": [e.to_dict() for e in self.errors],
        }


class SchemaValidator:
    """Validate a dict against a list of :class:`FieldSchema` rules.

    Args:
        schema: Ordered list of field schemas to apply.
        strict: When ``True``, unknown keys in the data are reported as
            errors; when ``False``, extra keys are silently ignored.
    """

    def __init__(self, schema: list[FieldSchema], strict: bool = False) -> None:
        """Initialise the validator with a list of field schemas and strict mode flag."""
        self._schema = schema
        self._strict = strict
        self._known_fields = {s.name for s in schema}

    def validate(self, data: dict[str, Any]) -> ValidationResult:
        """Run all schema rules against *data* and return a :class:`ValidationResult`.

        Args:
            data: The dict to validate.

        Returns:
            A :class:`ValidationResult` with ``valid=True`` iff no errors were found.
        """
        errors: list[ValidationError] = []

        # Unknown keys
        if self._strict:
            for key in data:
                if key not in self._known_fields:
                    errors.append(ValidationError(field=key, message="unknown field"))

        for schema in self._schema:
            value = data.get(schema.name)

            # Required check
            if schema.required and value is None:
                errors.append(
                    ValidationError(field=schema.name, message="required field is missing or null")
                )
                continue

            if value is None:
                continue

            # Type check
            if schema.field_type is not None and not isinstance(value, schema.field_type):
                errors.append(
                    ValidationError(
                        field=schema.name,
                        message=(
                            f"expected {schema.field_type.__name__}, got {type(value).__name__}"
                        ),
                    )
                )
                continue

            # Numeric range checks
            if schema.min_value is not None:
                try:
                    if float(value) < schema.min_value:
                        errors.append(
                            ValidationError(
                                field=schema.name,
                                message=f"value {value} is below minimum {schema.min_value}",
                            )
                        )
                except (TypeError, ValueError):
                    pass

            if schema.max_value is not None:
                try:
                    if float(value) > schema.max_value:
                        errors.append(
                            ValidationError(
                                field=schema.name,
                                message=f"value {value} exceeds maximum {schema.max_value}",
                            )
                        )
                except (TypeError, ValueError):
                    pass

            # Pattern check (strings)
            if (
                schema.pattern is not None
                and isinstance(value, str)
                and not re.fullmatch(schema.pattern, value)
            ):
                errors.append(
                    ValidationError(
                        field=schema.name,
                        message=f"value {value!r} does not match pattern {schema.pattern!r}",
                    )
                )

            # Allowed values check
            if schema.allowed_values is not None and value not in schema.allowed_values:
                errors.append(
                    ValidationError(
                        field=schema.name,
                        message=(
                            f"value {value!r} is not in allowed values {schema.allowed_values}"
                        ),
                    )
                )

        result = ValidationResult(valid=len(errors) == 0, errors=errors)
        logger.debug(
            "Validation %s: %d error(s)",
            "passed" if result.valid else "failed",
            len(errors),
        )
        return result


def validate(
    data: dict[str, Any],
    schema: list[FieldSchema],
    strict: bool = False,
) -> ValidationResult:
    """Convenience wrapper around :class:`SchemaValidator`.

    Args:
        data: Dict to validate.
        schema: List of :class:`FieldSchema` rules.
        strict: Whether to flag unknown keys.

    Returns:
        A :class:`ValidationResult`.
    """
    return SchemaValidator(schema=schema, strict=strict).validate(data)
