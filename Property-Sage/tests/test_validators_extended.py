"""Extended tests for Property-Sage validator utilities."""

from __future__ import annotations

import datetime

import pytest

from app.validators import (
    normalize_neighborhood,
    sanitize_request_id,
    validate_neighborhood_value,
    validate_property_type_value,
    validate_sqft_vs_bedrooms,
    validate_year_built_value,
)


class TestValidateNeighborhood:
    def test_valid_downtown(self):
        assert validate_neighborhood_value("downtown") == "downtown"

    def test_uppercased_normalized(self):
        assert validate_neighborhood_value("DOWNTOWN") == "downtown"

    def test_whitespace_stripped(self):
        assert validate_neighborhood_value("  suburb  ") == "suburb"

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="neighbourhood"):
            validate_neighborhood_value("unknown_place")

    @pytest.mark.parametrize("hood", ["downtown", "suburb", "midtown", "uptown", "waterfront"])
    def test_valid_neighborhoods(self, hood):
        assert validate_neighborhood_value(hood) == hood


class TestValidatePropertyType:
    def test_valid_apartment(self):
        assert validate_property_type_value("apartment") == "apartment"

    def test_case_insensitive(self):
        assert validate_property_type_value("HOUSE") == "house"

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="property_type"):
            validate_property_type_value("mansion")

    @pytest.mark.parametrize("ptype", ["apartment", "house", "condo", "townhouse", "studio"])
    def test_all_valid_types(self, ptype):
        assert validate_property_type_value(ptype) == ptype


class TestValidateSqftVsBedrooms:
    def test_valid_ratio(self):
        validate_sqft_vs_bedrooms(1000.0, 3)

    def test_ratio_too_low_raises(self):
        with pytest.raises(ValueError, match="sqft_per_bedroom"):
            validate_sqft_vs_bedrooms(100.0, 3)

    def test_zero_bedrooms_uses_1(self):
        validate_sqft_vs_bedrooms(500.0, 0)

    def test_exact_boundary(self):
        validate_sqft_vs_bedrooms(80.0, 1)

    def test_just_below_boundary_raises(self):
        with pytest.raises(ValueError):
            validate_sqft_vs_bedrooms(79.9, 1)


class TestValidateYearBuilt:
    def test_valid_year(self):
        assert validate_year_built_value(2000) == 2000

    def test_1800_valid(self):
        assert validate_year_built_value(1800) == 1800

    def test_before_1800_raises(self):
        with pytest.raises(ValueError, match="1800"):
            validate_year_built_value(1799)

    def test_far_future_raises(self):
        with pytest.raises(ValueError, match="future"):
            validate_year_built_value(3000)

    def test_current_year_valid(self):
        current = datetime.date.today().year
        assert validate_year_built_value(current) == current

    def test_next_year_valid(self):
        next_year = datetime.date.today().year + 1
        assert validate_year_built_value(next_year) == next_year


class TestNormalizeNeighborhood:
    def test_lowercases(self):
        assert normalize_neighborhood("DOWNTOWN") == "downtown"

    def test_strips(self):
        assert normalize_neighborhood("  suburb  ") == "suburb"

    def test_empty_returns_unknown(self):
        assert normalize_neighborhood("") == "unknown"

    def test_whitespace_only_returns_unknown(self):
        assert normalize_neighborhood("   ") == "unknown"

    def test_unknown_value_returned_as_is(self):
        result = normalize_neighborhood("some_new_place")
        assert result == "some_new_place"


class TestSanitizeRequestId:
    def test_alphanumeric_unchanged(self):
        assert sanitize_request_id("abc123") == "abc123"

    def test_hyphens_kept(self):
        assert sanitize_request_id("req-123-abc") == "req-123-abc"

    def test_special_chars_removed(self):
        result = sanitize_request_id("req@123!")
        assert "@" not in result
        assert "!" not in result

    def test_max_64_chars(self):
        long_id = "a" * 100
        result = sanitize_request_id(long_id)
        assert len(result) <= 64

    def test_empty_returns_empty(self):
        assert sanitize_request_id("") == ""

    @pytest.mark.parametrize("rid", ["req-001", "ABC-XYZ", "123456"])
    def test_valid_ids_preserved(self, rid):
        assert sanitize_request_id(rid) == rid
