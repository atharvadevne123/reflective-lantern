"""Second extended batch of tests for risk-sense input validators."""

from __future__ import annotations

import pytest

from app.validators import (
    VALID_RISK_CATEGORIES,
    validate_application,
    validate_dti,
    validate_income,
    validate_positive_integer,
    validate_probability_field,
)


class TestValidateDti:
    def test_zero_valid(self):
        assert validate_dti(0.0) == 0.0

    def test_max_valid(self):
        assert validate_dti(10.0) == pytest.approx(10.0)

    def test_midpoint_valid(self):
        assert validate_dti(5.0) == pytest.approx(5.0)

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="debt_to_income"):
            validate_dti(-0.1)

    def test_above_max_raises(self):
        with pytest.raises(ValueError, match="debt_to_income"):
            validate_dti(10.1)

    def test_returns_float(self):
        assert isinstance(validate_dti(2.5), float)

    @pytest.mark.parametrize("value", [0.0, 1.0, 5.0, 9.9, 10.0])
    def test_valid_range(self, value):
        assert validate_dti(value) == pytest.approx(value)


class TestValidateProbabilityField:
    def test_zero_valid(self):
        assert validate_probability_field(0.0, "field") == 0.0

    def test_one_valid(self):
        assert validate_probability_field(1.0, "field") == pytest.approx(1.0)

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="field"):
            validate_probability_field(-0.1, "field")

    def test_above_one_raises(self):
        with pytest.raises(ValueError, match="payment_history_score"):
            validate_probability_field(1.5, "payment_history_score")

    def test_field_name_in_error(self):
        with pytest.raises(ValueError, match="credit_utilization"):
            validate_probability_field(-0.5, "credit_utilization")

    @pytest.mark.parametrize("v", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_probabilities(self, v):
        assert validate_probability_field(v, "p") == pytest.approx(v)


class TestValidatePositiveInteger:
    def test_zero_valid(self):
        assert validate_positive_integer(0, "count") == 0

    def test_positive_valid(self):
        assert validate_positive_integer(5, "count") == 5

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="count"):
            validate_positive_integer(-1, "count")

    def test_field_name_in_error(self):
        with pytest.raises(ValueError, match="account_age_months"):
            validate_positive_integer(-10, "account_age_months")

    def test_returns_int(self):
        assert isinstance(validate_positive_integer(3, "v"), int)


class TestValidateIncome:
    def test_zero_valid(self):
        assert validate_income(0.0) == 0.0

    def test_positive_valid(self):
        assert validate_income(50000.0) == pytest.approx(50000.0)

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="annual_income"):
            validate_income(-1.0)

    def test_returns_float(self):
        assert isinstance(validate_income(10.0), float)


class TestValidateApplication:
    def _base_data(self) -> dict:
        return {
            "debt_to_income": 2.5,
            "payment_history_score": 0.8,
            "credit_utilization": 0.4,
            "account_age_months": 60,
            "num_open_accounts": 5,
            "num_derogatory_marks": 0,
            "annual_income": 50000.0,
        }

    def test_valid_application_returned(self):
        result = validate_application(self._base_data())
        assert isinstance(result, dict)

    def test_all_fields_present(self):
        data = self._base_data()
        result = validate_application(data)
        for key in data:
            assert key in result

    def test_invalid_dti_raises(self):
        data = {**self._base_data(), "debt_to_income": 15.0}
        with pytest.raises(ValueError):
            validate_application(data)

    def test_invalid_probability_raises(self):
        data = {**self._base_data(), "payment_history_score": 2.0}
        with pytest.raises(ValueError):
            validate_application(data)

    def test_negative_income_raises(self):
        data = {**self._base_data(), "annual_income": -100.0}
        with pytest.raises(ValueError):
            validate_application(data)

    def test_negative_account_age_raises(self):
        data = {**self._base_data(), "account_age_months": -1}
        with pytest.raises(ValueError):
            validate_application(data)


class TestValidRiskCategories:
    def test_has_expected_categories(self):
        for cat in ["low", "medium", "high", "very_high"]:
            assert cat in VALID_RISK_CATEGORIES

    def test_is_frozenset(self):
        assert isinstance(VALID_RISK_CATEGORIES, frozenset)
