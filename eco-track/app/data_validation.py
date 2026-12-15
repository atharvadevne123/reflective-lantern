"""Input data validation utilities for Eco-Track batch processing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = [
    "transport_km",
    "flight_hours",
    "electricity_kwh",
    "natural_gas_m3",
    "meat_meals_per_week",
    "dairy_servings_per_day",
    "recycling_rate",
]

FIELD_BOUNDS: dict[str, tuple[float, float]] = {
    "transport_km": (0.0, 5000.0),
    "flight_hours": (0.0, 100.0),
    "electricity_kwh": (0.0, 5000.0),
    "natural_gas_m3": (0.0, 1000.0),
    "meat_meals_per_week": (0.0, 21.0),
    "dairy_servings_per_day": (0.0, 10.0),
    "recycling_rate": (0.0, 1.0),
}


@dataclass
class ValidationResult:
    """Result of validating a single record."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cleaned_record: dict[str, Any] = field(default_factory=dict)


def validate_record(record: dict[str, Any]) -> ValidationResult:
    """Validate a single activity record against field bounds.

    Args:
        record: Raw dict with activity field values.

    Returns:
        ValidationResult with errors, warnings, and a cleaned version of the record.
    """
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, Any] = {}

    for field_name in REQUIRED_FIELDS:
        value = record.get(field_name)
        if value is None:
            warnings.append(f"Missing field '{field_name}', defaulting to 0.0")
            cleaned[field_name] = 0.0
            continue

        try:
            fval = float(value)
        except (TypeError, ValueError):
            errors.append(f"Field '{field_name}' is not numeric: {value!r}")
            cleaned[field_name] = 0.0
            continue

        low, high = FIELD_BOUNDS[field_name]
        if fval < low or fval > high:
            errors.append(f"Field '{field_name}' value {fval} out of bounds [{low}, {high}]")
            cleaned[field_name] = max(low, min(high, fval))
        else:
            cleaned[field_name] = fval

    # Carry through any extra fields (e.g. user_id)
    for k, v in record.items():
        if k not in FIELD_BOUNDS:
            cleaned[k] = v

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        cleaned_record=cleaned,
    )


def validate_batch(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate a batch of activity records.

    Args:
        records: List of raw activity dicts.

    Returns:
        Dict with 'valid_records', 'invalid_count', 'warnings_count', and 'errors'.
    """
    valid: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = []
    warnings_count = 0

    for i, record in enumerate(records):
        result = validate_record(record)
        if result.is_valid:
            valid.append(result.cleaned_record)
        else:
            all_errors.append({"index": i, "errors": result.errors})
            logger.warning("Invalid record at index %d: %s", i, result.errors)
        warnings_count += len(result.warnings)

    logger.info(
        "Batch validation: %d/%d valid, %d invalid, %d warnings",
        len(valid),
        len(records),
        len(all_errors),
        warnings_count,
    )
    return {
        "valid_records": valid,
        "invalid_count": len(all_errors),
        "warnings_count": warnings_count,
        "errors": all_errors,
    }
