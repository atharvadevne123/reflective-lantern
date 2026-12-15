"""Extended tests for Property-Sage validator functions."""

from __future__ import annotations

import pytest

from app.features import NEIGHBORHOODS, PROPERTY_TYPES
from app.validators import (
    normalize_neighborhood,
    sanitize_request_id,
    validate_neighborhood_value,
    validate_property_type_value,
    validate_sqft_vs_bedrooms,
    validate_year_built_value,
)

# ---------------------------------------------------------------------------
# validate_neighborhood_value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hood", NEIGHBORHOODS)
def test_validate_neighborhood_known(hood):
    result = validate_neighborhood_value(hood)
    assert result == hood.lower().strip()


def test_validate_neighborhood_case_insensitive():
    result = validate_neighborhood_value("DOWNTOWN")
    assert result == "downtown"


def test_validate_neighborhood_strips_whitespace():
    result = validate_neighborhood_value("  suburb  ")
    assert result == "suburb"


def test_validate_neighborhood_unknown_raises():
    with pytest.raises(ValueError, match="neighbourhood must be one of"):
        validate_neighborhood_value("outer-space")


# ---------------------------------------------------------------------------
# validate_property_type_value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ptype", PROPERTY_TYPES)
def test_validate_property_type_known(ptype):
    result = validate_property_type_value(ptype)
    assert result == ptype.lower().strip()


def test_validate_property_type_uppercase():
    result = validate_property_type_value("HOUSE")
    assert result == "house"


def test_validate_property_type_unknown_raises():
    with pytest.raises(ValueError, match="property_type must be one of"):
        validate_property_type_value("mansion")


# ---------------------------------------------------------------------------
# validate_sqft_vs_bedrooms
# ---------------------------------------------------------------------------


def test_validate_sqft_vs_bedrooms_valid():
    validate_sqft_vs_bedrooms(1200.0, 3)  # 400 sqft/bed → valid


def test_validate_sqft_vs_bedrooms_at_minimum():
    validate_sqft_vs_bedrooms(80.0, 1)  # exactly 80 → valid


def test_validate_sqft_vs_bedrooms_too_low():
    with pytest.raises(ValueError, match="sqft_per_bedroom"):
        validate_sqft_vs_bedrooms(200.0, 5)  # 40 sqft/bed → too low


def test_validate_sqft_vs_bedrooms_zero_bedrooms_treated_as_one():
    # max(0, 1) = 1 → 500/1 = 500 → valid
    validate_sqft_vs_bedrooms(500.0, 0)


# ---------------------------------------------------------------------------
# validate_year_built_value
# ---------------------------------------------------------------------------


def test_validate_year_built_valid():
    assert validate_year_built_value(1990) == 1990


def test_validate_year_built_too_old():
    with pytest.raises(ValueError, match="1800 or later"):
        validate_year_built_value(1799)


def test_validate_year_built_far_future():
    with pytest.raises(ValueError, match="future"):
        validate_year_built_value(9999)


def test_validate_year_built_boundary():
    result = validate_year_built_value(1800)
    assert result == 1800


# ---------------------------------------------------------------------------
# normalize_neighborhood
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("DOWNTOWN", "downtown"),
        ("  suburb  ", "suburb"),
        ("", "unknown"),
        ("Waterfront", "waterfront"),
    ],
)
def test_normalize_neighborhood(raw, expected):
    assert normalize_neighborhood(raw) == expected


# ---------------------------------------------------------------------------
# sanitize_request_id
# ---------------------------------------------------------------------------


def test_sanitize_request_id_removes_special_chars():
    result = sanitize_request_id("req-123#abc!$%")
    assert result == "req-123abc"


def test_sanitize_request_id_truncates_to_64():
    long_id = "a" * 100
    result = sanitize_request_id(long_id)
    assert len(result) == 64


def test_sanitize_request_id_allows_hyphens():
    result = sanitize_request_id("abc-def-123")
    assert result == "abc-def-123"


def test_sanitize_request_id_empty():
    assert sanitize_request_id("") == ""
