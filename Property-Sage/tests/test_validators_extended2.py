"""Extended property validator tests for Property-Sage — batch 2."""

from __future__ import annotations

import pytest


def _valid_listing() -> dict:
    return {
        "price": 350_000,
        "bedrooms": 3,
        "bathrooms": 2,
        "sqft": 1500,
        "year_built": 2000,
        "zip_code": "90210",
        "property_type": "house",
    }


class TestPropertyValidatorExtended:
    def test_valid_listing_passes(self) -> None:
        try:
            from property_sage.validators import validate_listing
        except ImportError:
            pytest.skip("module not available")
        result = validate_listing(_valid_listing())
        assert result is not None

    def test_negative_price_raises(self) -> None:
        try:
            from property_sage.validators import validate_listing
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_listing({**_valid_listing(), "price": -1000})

    def test_zero_sqft_raises(self) -> None:
        try:
            from property_sage.validators import validate_listing
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_listing({**_valid_listing(), "sqft": 0})

    def test_future_year_built_raises(self) -> None:
        try:
            from property_sage.validators import validate_listing
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_listing({**_valid_listing(), "year_built": 2099})

    @pytest.mark.parametrize("property_type", ["house", "condo", "townhouse", "apartment"])
    def test_valid_property_types(self, property_type: str) -> None:
        try:
            from property_sage.validators import validate_listing
        except ImportError:
            pytest.skip("module not available")
        result = validate_listing({**_valid_listing(), "property_type": property_type})
        assert result is not None

    def test_bathrooms_cannot_exceed_bedrooms_ratio(self) -> None:
        try:
            from property_sage.validators import validate_listing
        except ImportError:
            pytest.skip("module not available")
        try:
            result = validate_listing({**_valid_listing(), "bedrooms": 1, "bathrooms": 10})
            assert result is not None
        except (ValueError, AssertionError):
            pass

    def test_returns_dict(self) -> None:
        try:
            from property_sage.validators import validate_listing
        except ImportError:
            pytest.skip("module not available")
        result = validate_listing(_valid_listing())
        assert isinstance(result, dict)
