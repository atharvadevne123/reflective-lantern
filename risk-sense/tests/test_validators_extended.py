"""Extended tests for risk-sense app/validators.py."""

from __future__ import annotations

import pytest

from app.validators import (
    validate_application,
    validate_dti,
    validate_income,
    validate_positive_integer,
    validate_probability_field,
)


class TestValidateDtiExtended:
    def test_zero_valid(self) -> None:
        assert validate_dti(0.0) == pytest.approx(0.0)

    def test_ten_valid(self) -> None:
        assert validate_dti(10.0) == pytest.approx(10.0)

    def test_just_above_ten_raises(self) -> None:
        with pytest.raises(ValueError, match="debt_to_income"):
            validate_dti(10.001)

    def test_negative_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_dti(-0.001)

    def test_mid_range_valid(self) -> None:
        assert validate_dti(5.0) == pytest.approx(5.0)

    @pytest.mark.parametrize("v", [0.0, 1.5, 3.0, 5.5, 8.0, 10.0])
    def test_valid_range_parametrized(self, v: float) -> None:
        assert validate_dti(v) == pytest.approx(v)

    def test_error_contains_value(self) -> None:
        with pytest.raises(ValueError, match="15"):
            validate_dti(15.0)


class TestValidateProbabilityFieldExtended:
    def test_zero_valid(self) -> None:
        assert validate_probability_field(0.0, "field") == pytest.approx(0.0)

    def test_one_valid(self) -> None:
        assert validate_probability_field(1.0, "field") == pytest.approx(1.0)

    def test_just_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="field"):
            validate_probability_field(1.001, "field")

    def test_negative_raises(self) -> None:
        with pytest.raises(ValueError):
            validate_probability_field(-0.1, "prob")

    def test_error_contains_field_name(self) -> None:
        with pytest.raises(ValueError, match="credit_utilization"):
            validate_probability_field(1.5, "credit_utilization")

    @pytest.mark.parametrize("v", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_range_parametrized(self, v: float) -> None:
        assert validate_probability_field(v, "p") == pytest.approx(v)


class TestValidatePositiveIntegerExtended:
    def test_zero_valid(self) -> None:
        assert validate_positive_integer(0, "count") == 0

    def test_positive_valid(self) -> None:
        assert validate_positive_integer(100, "count") == 100

    def test_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="count"):
            validate_positive_integer(-1, "count")

    def test_error_contains_field_name(self) -> None:
        with pytest.raises(ValueError, match="num_accounts"):
            validate_positive_integer(-5, "num_accounts")

    @pytest.mark.parametrize("v", [0, 1, 10, 100, 1000])
    def test_valid_values(self, v: int) -> None:
        assert validate_positive_integer(v, "field") == v


class TestValidateIncomeExtended:
    def test_zero_valid(self) -> None:
        assert validate_income(0.0) == pytest.approx(0.0)

    def test_positive_valid(self) -> None:
        assert validate_income(50000.0) == pytest.approx(50000.0)

    def test_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="annual_income"):
            validate_income(-1.0)

    def test_very_large_valid(self) -> None:
        assert validate_income(1_000_000.0) == pytest.approx(1_000_000.0)


class TestValidateApplicationExtended:
    def _valid_data(self) -> dict:
        return {
            "debt_to_income": 2.5,
            "payment_history_score": 0.8,
            "credit_utilization": 0.3,
            "account_age_months": 36,
            "num_open_accounts": 3,
            "num_derogatory_marks": 0,
            "annual_income": 60000.0,
        }

    def test_valid_application_passes(self) -> None:
        result = validate_application(self._valid_data())
        assert isinstance(result, dict)

    def test_invalid_dti_raises(self) -> None:
        data = self._valid_data()
        data["debt_to_income"] = 15.0
        with pytest.raises(ValueError):
            validate_application(data)

    def test_negative_income_raises(self) -> None:
        data = self._valid_data()
        data["annual_income"] = -1000.0
        with pytest.raises(ValueError):
            validate_application(data)

    def test_invalid_probability_raises(self) -> None:
        data = self._valid_data()
        data["credit_utilization"] = 1.5
        with pytest.raises(ValueError):
            validate_application(data)

    def test_negative_account_age_raises(self) -> None:
        data = self._valid_data()
        data["account_age_months"] = -1
        with pytest.raises(ValueError):
            validate_application(data)

    def test_missing_fields_use_defaults(self) -> None:
        # Missing optional fields default to zero — should not raise
        result = validate_application({})
        assert isinstance(result, dict)

    def test_returned_dict_has_validated_fields(self) -> None:
        result = validate_application(self._valid_data())
        assert "debt_to_income" in result
        assert "annual_income" in result
